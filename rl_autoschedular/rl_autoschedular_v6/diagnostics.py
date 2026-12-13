"""Optional rollout diagnostics; never sample actions or retain autograd tensors.

These records describe the policy's existing masked distributions. Parameter
entropy is conditional on the sampled action type, using the same component sum
as ActionSpace.distributions_stats; it is not averaged over all action types.
The PPO entropy bonus and reward values are left untouched.
"""

from collections import Counter
import json
import math
import os
from pathlib import Path


def _raw_config():
    path = os.environ.get('CONFIG_FILE_PATH')
    return json.loads(Path(path).read_text()) if path else {}


def diagnostics_enabled():
    """Read the opt-in flag without extending the policy Config/checkpoint schema."""
    return _raw_config().get('training_diagnostics', False) is True


def sampling_snapshot(selection_distribution, actions_index, total_entropies,
                      action_symbols, legal_mask, *, epsilon=None, greedy=False):
    """Detach already computed sampling results; no forward pass or random draws.

    Type probabilities are normalized over the legal action types. The behavior
    marginal includes epsilon exploration; policy entropy excludes that mixture,
    consistently with the existing entropy returned by model.sample.
    """
    probabilities = selection_distribution.probs.detach()
    legal = legal_mask.detach().bool()
    type_entropies = selection_distribution.entropy().detach()
    parameter_entropies = total_entropies.detach() - type_entropies
    uniform = legal.to(probabilities.dtype) / legal.sum(-1, keepdim=True)
    behavior = probabilities if epsilon is None else (
        probabilities * (1 - epsilon) + uniform * epsilon)
    selected = actions_index.detach().cpu().tolist()
    probabilities = probabilities.cpu().tolist()
    behavior = behavior.cpu().tolist()
    legal = legal.cpu().tolist()
    type_entropies = type_entropies.cpu().tolist()
    parameter_entropies = parameter_entropies.cpu().tolist()
    return [dict(
        action_symbols=list(action_symbols),
        selected_action=action_symbols[int(index[0])],
        sampled_action_index=index,
        legal_action_types=mask,
        policy_type_probabilities=probs,
        behavior_type_probabilities=behavior_probs,
        action_type_entropy_nats=type_entropy,
        selected_parameter_entropy_nats=parameter_entropy,
        epsilon=epsilon, greedy=greedy,
    ) for index, mask, probs, behavior_probs, type_entropy, parameter_entropy in zip(
        selected, legal, probabilities, behavior, type_entropies, parameter_entropies)]


class _Moments:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.minimum = None
        self.maximum = None
        self.nonfinite_count = 0

    def add(self, value):
        if value is None or not math.isfinite(value):
            self.nonfinite_count += 1
            return
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def result(self):
        return dict(count=self.count,
                    mean=self.total / self.count if self.count else None,
                    minimum=self.minimum, maximum=self.maximum,
                    nonfinite_count=self.nonfinite_count)


class _Decisions:
    def __init__(self):
        self.count = 0
        self.actions = {}
        self.constructed = Counter()
        self.type_entropy = _Moments()
        self.parameter_entropy = _Moments()

    def add(self, record, constructed_symbol):
        self.count += 1
        self.constructed[constructed_symbol] += 1
        self.type_entropy.add(record['action_type_entropy_nats'])
        self.parameter_entropy.add(record['selected_parameter_entropy_nats'])
        for symbol, legal, probability, behavior in zip(
                record['action_symbols'], record['legal_action_types'],
                record['policy_type_probabilities'], record['behavior_type_probabilities']):
            if symbol not in self.actions:
                self.actions[symbol] = dict(legal=0, selected=0, policy_sum=0.,
                                            behavior_sum=0., entropy=_Moments(),
                                            legal_type_entropy=_Moments())
            entry = self.actions[symbol]
            if legal:
                entry['legal'] += 1
                entry['policy_sum'] += probability
                entry['behavior_sum'] += behavior
                entry['legal_type_entropy'].add(record['action_type_entropy_nats'])
            if symbol == record['selected_action']:
                entry['selected'] += 1
                entry['entropy'].add(record['selected_parameter_entropy_nats'])

    def result(self):
        actions = {}
        for symbol, entry in self.actions.items():
            legal = entry['legal']
            actions[symbol] = dict(
                legal_count=legal, masked_count=self.count - legal,
                selected_count=entry['selected'],
                selection_frequency=entry['selected'] / self.count if self.count else None,
                selection_frequency_when_legal=entry['selected'] / legal if legal else None,
                mean_policy_probability_when_legal=entry['policy_sum'] / legal if legal else None,
                mean_behavior_probability_when_legal=entry['behavior_sum'] / legal if legal else None,
                action_type_entropy_when_legal_nats=entry['legal_type_entropy'].result(),
                selected_parameter_entropy_nats=entry['entropy'].result(),
            )
        return dict(decision_count=self.count, action_types=actions,
                    constructed_action_counts=dict(self.constructed),
                    action_type_entropy_nats=self.type_entropy.result(),
                    selected_parameter_entropy_nats=self.parameter_entropy.result())


class TrainingDiagnostics:
    """One bounded decision trace and aggregate record per training iteration."""

    def __init__(self, output_dir, iteration, decision_limit=200, execution_threads=None):
        self.output_dir = Path(output_dir)
        self.iteration = iteration
        self.decision_limit = decision_limit
        self.execution_threads = execution_threads
        self.global_decisions = _Decisions()
        self.families = {}
        self.records = []
        self.outcome_counts = Counter()
        self.transform_counts = Counter()
        self.execution_statuses = Counter()
        self.worker_evidence = []
        self.rewards = _Moments()
        self.cumulative_rewards = _Moments()
        self.speedups = _Moments()
        self.fresh_speedups = _Moments()

    @classmethod
    def from_config(cls, config, iteration):
        raw = _raw_config()
        if raw.get('training_diagnostics', False) is not True:
            return None
        limit = raw.get('diagnostics_decisions_per_iteration', 200)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError('diagnostics_decisions_per_iteration must be a nonnegative integer')
        return cls(Path(config.results_dir) / 'diagnostics', iteration, limit,
                   raw.get('execution_threads'))

    def record_decision(self, state, action, record):
        family = state.operation_features.operation_type.value or 'unknown'
        constructed_symbol = getattr(action, 'symbol', None) or str(action).split('(')[0]
        self.global_decisions.add(record, constructed_symbol)
        self.families.setdefault(family, _Decisions()).add(record, constructed_symbol)
        if len(self.records) < self.decision_limit:
            self.records.append(dict(
                iteration=self.iteration, benchmark=state.bench_name,
                operation_tag=state.operation_tag,
                operation_name=state.operation_features.operation_name,
                operation_family=family, step=state.step_count,
                constructed_action_symbol=constructed_symbol,
                constructed_action=str(action), **record,
            ))

    def record_outcome(self, benchmark, rewards, speedup, exec_time, cache_miss,
                       execution_diagnostics=None):
        """Keep unavailable/fallback values outside measured speedup statistics."""
        self.outcome_counts['benchmarks'] += 1
        for reward in rewards:
            self.rewards.add(reward)
        self.cumulative_rewards.add(sum(rewards))
        # Env overwrites the final entry. This counter is explicitly only a
        # lower bound; exact failures come from the worker transformation trace.
        self.outcome_counts['visible_transform_penalty_entries_lower_bound'] += sum(
            reward == -5.0 for reward in rewards[:-1])
        if exec_time is None:
            self.outcome_counts['execution_failures_or_unavailable'] += 1
        elif math.isfinite(exec_time) and exec_time > 0 and math.isfinite(speedup) and speedup > 0:
            self.outcome_counts['valid_execution_results'] += 1
            self.speedups.add(speedup)
            if cache_miss:
                self.outcome_counts['fresh_measurements'] += 1
                self.fresh_speedups.add(speedup)
            else:
                self.outcome_counts['cached_execution_results'] += 1
        else:
            self.outcome_counts['invalid_execution_results'] += 1
        if execution_diagnostics is None:
            self.outcome_counts['missing_worker_diagnostics'] += 1
        else:
            self.execution_statuses[execution_diagnostics.get('status', 'unknown')] += 1
            self.worker_evidence.append(dict(
                benchmark=benchmark,
                status=execution_diagnostics.get('status', 'unknown'),
                artifacts=execution_diagnostics.get('artifacts'),
            ))
            transformations = execution_diagnostics.get('transformations')
            if transformations is None:
                self.outcome_counts['missing_transformation_diagnostics'] += 1
            else:
                for record in transformations:
                    self.transform_counts[record['status']] += 1

    def flush(self):
        """Append only detached JSON data; full worker evidence stays in its logs."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        outcomes = {key: self.outcome_counts[key] for key in (
            'benchmarks', 'execution_failures_or_unavailable', 'valid_execution_results',
            'fresh_measurements', 'cached_execution_results', 'invalid_execution_results',
            'visible_transform_penalty_entries_lower_bound', 'missing_worker_diagnostics',
            'missing_transformation_diagnostics')}
        outcomes.update(rewards=self.rewards.result(),
                        cumulative_rewards=self.cumulative_rewards.result(),
                        valid_speedups=self.speedups.result(),
                        fresh_speedups=self.fresh_speedups.result(),
                        transformation_status_counts=dict(self.transform_counts),
                        execution_status_counts=dict(self.execution_statuses))
        summary = dict(
            schema_version=1, iteration=self.iteration, scope='training_rollout',
            execution_threads_configured=self.execution_threads,
            policy_process=dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
                                thread_environment={key: os.getenv(key) for key in (
                                    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_PLACES',
                                    'OMP_PROC_BIND', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}),
            parameter_entropy_definition=(
                'Policy parameter entropy conditional on the sampled action type and state; '
                'the existing sampler component sum, not the action-type-weighted entropy '
                'or the epsilon-mixture joint entropy. Units: nats.'),
            family_definition='OperationType observed by the agent after preprocessing',
            global_=self.global_decisions.result(),
            families={family: values.result() for family, values in self.families.items()},
            outcomes=outcomes, saved_decisions=len(self.records),
            worker_evidence=self.worker_evidence,
            decision_record_limit=self.decision_limit,
        )
        summary['global'] = summary.pop('global_')
        with (self.output_dir / 'iterations.jsonl').open('a') as output:
            output.write(json.dumps(summary, allow_nan=False) + '\n')
        if self.records:
            with (self.output_dir / 'decisions.jsonl').open('a') as output:
                for record in self.records:
                    output.write(json.dumps(record, allow_nan=False) + '\n')
