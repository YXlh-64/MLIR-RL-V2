"""Exercise failed worker results through real V6 collection and evaluation.

Only worker execution and allocation discovery are substituted. These checks use
the real single-node adapter, policy rollout and failure rewards, without native
compilation or launching a training campaign.
"""

import os
import unittest

import test_v6_learning as learning


ADAPTED_EXECUTION_FIXTURE = """
import json
import os
from unittest.mock import patch
from rl_autoschedular_v6.execution import Execution
from rl_autoschedular_v6.utils.file_logger import FileLogger
from scripts.train.benchmark_executor import install_dispatch

directory = Path(os.environ['V6_TEST_DIRECTORY'])
manifest = directory / 'manifest.json'
manifest.write_text(json.dumps({'entries': [
    {'id': benchmark.bench_name, 'estimated_memory_bytes': 1}
    for benchmark in data]}))
raw_config = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
raw_config['single_operations_manifest'] = str(manifest)
with patch('scripts.train.benchmark_executor.validate_training_baseline',
           return_value={'implementation': 'rl_autoschedular_v6', 'execution_threads': 1}), \\
     patch('scripts.train.benchmark_executor.allocated_cpus', return_value=[0]), \\
     patch('scripts.train.benchmark_executor.memory_budget', return_value=1024**3):
    manager = install_dispatch(raw_config, 'rl_autoschedular_v6')
logger = FileLogger()
execution = Execution(logger.exec_data_file, None)
model = HiearchyModel().eval()
result_names = {}

def mixed_results(function, terminal_states, benchmarks, main_exec_data, training, **kwargs):
    assert len(terminal_states) == 2
    valid, failed = terminal_states
    result_names.update(valid=valid.bench_name, failed=failed.bench_name)
    count = sum(1 + len(action.sub_actions)
                for sequence in valid.transformation_history for action in sequence)
    rewards = [0.0] * count
    rewards[-1] = 0.3
    return [(rewards, 2.0, 50, True, 0.01), None]
"""


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class V6TimeoutRecovery(unittest.TestCase):
    def run_case(self, source):
        learning.V6LearningContracts.run_case(self, ADAPTED_EXECUTION_FIXTURE + source)

    def test_collection_retains_valid_measurement_and_penalizes_failed_worker(self):
        self.run_case("""
from rl_autoschedular_v6.ppo import collect_trajectory

with patch.object(manager, 'map_objs', side_effect=mixed_results):
    with torch.no_grad():
        trajectory = collect_trajectory(data, model, 1)

assert len(trajectory) == 4
assert (trajectory.rewards == -20).sum().item() == 1
assert torch.isclose(trajectory.rewards, torch.tensor(0.3)).sum().item() == 1
assert trajectory.done.sum().item() == 2
cache = json.loads(Path(logger.exec_data_file).read_text())
assert set(cache) == {result_names['valid']}, cache
assert list(cache[result_names['valid']].values()) == [50], cache
assert result_names['failed'] not in cache
speedups = [float(value) for value in
            Path(logger.logs_dir, 'train/final_speedup').read_text().splitlines()]
assert speedups == [2.0, 1.0], speedups
""")

    def test_evaluation_records_missing_timing_for_failed_worker(self):
        self.run_case("""
from rl_autoschedular_v6.ppo import evaluate_benchmarks

with patch.object(manager, 'map_objs', side_effect=mixed_results):
    with torch.no_grad():
        times, speedups = evaluate_benchmarks(model, data)

assert times == {result_names['valid']: 50}, times
assert speedups == {result_names['valid']: 2.0}, speedups
cache = json.loads(Path(logger.exec_data_file).read_text())
assert set(cache) == {result_names['valid']}, cache
checkpoint = os.environ.get('EVAL_CHECKPOINT', '')
filename = f'eval_exec_times_{checkpoint}.json' if checkpoint else 'eval_exec_times.json'
saved = json.loads(Path(logger.logs_dir, 'eval', filename).read_text())
assert saved == {result_names['valid']: 50, result_names['failed']: None}, saved
rewards = [float(value) for value in
           Path(logger.logs_dir, 'eval/reward').read_text().splitlines()]
assert rewards.count(-20.0) == 1, rewards
""")


if __name__ == '__main__':
    unittest.main()
