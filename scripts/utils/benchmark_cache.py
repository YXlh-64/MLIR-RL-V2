"""Version timing caches by the validated benchmark resource contract.

Action strings alone do not identify a timing: CPU model, thread budget,
lowering/runtime sources and compiler binaries must also match. Historical
unversioned files are preserved and rejected when a resource context is active.
"""
import hashlib
import json
from pathlib import Path

from scripts.utils.benchmark_data import (RESOURCE_PROTOCOL, CONSTRAINED_TRAINING_PROTOCOL,
    positive_execution_threads, write_json)
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL

CONTEXT_ENV = 'MLIR_RL_EXECUTION_CACHE_CONTEXT'
THREADS_ENV = 'MLIR_RL_EXECUTION_THREADS'
_FIELDS = ('measurement_protocol', 'resource_protocol', 'cpu_model', 'inventory_sha256',
           'implementation', 'execution_threads', 'agent_sources', 'compiler',
           'execution_runtime_sources')
_INPUT_FIELDS = ('input_protocol', 'input_seed', 'manifest_sha256')


def _validate_inputs(context):
    if context.get('measurement_protocol') != CONSTRAINED_TRAINING_PROTOCOL:
        return
    if any(key not in context for key in _INPUT_FIELDS):
        raise ValueError('Constrained-input cache lacks input protocol, seed or manifest identity')
    if context['input_protocol'] != INPUT_PROTOCOL or isinstance(context['input_seed'], bool) \
            or not isinstance(context['input_seed'], int):
        raise ValueError('Constrained-input cache has an invalid input protocol or seed')


def build_cache_context(metadata, threads):
    """Use only metadata already checked against this campaign's environment."""
    threads = positive_execution_threads(threads)
    missing = [key for key in _FIELDS if key not in metadata]
    if missing:
        raise ValueError(f'Baseline lacks cache resource metadata: {missing}; regenerate baselines')
    if metadata['resource_protocol'] != RESOURCE_PROTOCOL:
        raise ValueError('Baseline uses an incompatible resource protocol; regenerate baselines')
    if metadata['execution_threads'] != threads:
        raise ValueError('Baseline cache context thread count differs from execution_threads')
    _validate_inputs(metadata)
    constrained = metadata['measurement_protocol'] == CONSTRAINED_TRAINING_PROTOCOL
    extra = {key: metadata[key] for key in _INPUT_FIELDS if key in metadata}
    return dict(schema=2 if constrained else 1, **{key: metadata[key] for key in _FIELDS}, **extra)


def cache_prefix(context):
    if context.get('schema') not in (1, 2) or context.get('resource_protocol') != RESOURCE_PROTOCOL:
        raise ValueError('Unsupported execution cache context')
    positive_execution_threads(context.get('execution_threads'))
    if any(key not in context for key in _FIELDS):
        raise ValueError('Incomplete execution cache context')
    _validate_inputs(context)
    if context['measurement_protocol'] == CONSTRAINED_TRAINING_PROTOCOL and context['schema'] != 2:
        raise ValueError('Constrained-input timings require execution cache schema 2')
    signature = hashlib.sha256(json.dumps(context, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return f'execution-resource-v{context["schema"]}:{signature}:'


def validate_cache_data(data, context, label='execution cache'):
    """Fail explicitly rather than silently consuming another execution budget."""
    prefix = cache_prefix(context)
    if not isinstance(data, dict):
        raise ValueError(f'{label}: incompatible cache format')
    for bench, timings in data.items():
        if not isinstance(timings, dict) or any(
                not isinstance(key, str) or not key.startswith(prefix) for key in timings):
            raise ValueError(f'{label}: incompatible or unversioned timings for {bench}; '
                             'use a fresh campaign cache and preserve the previous file')


def guard_cache_file(path, context):
    """Bind an empty/new file to a context; preserve every incompatible artifact."""
    path = Path(path)
    sidecar = Path(str(path) + '.context.json')
    if sidecar.exists() and json.loads(sidecar.read_text()) != context:
        raise ValueError(f'{path}: execution cache context differs; use a new campaign directory')
    if path.exists():
        validate_cache_data(json.loads(path.read_text()), context, str(path))
    else:
        write_json(path, {})
    if not sidecar.exists():
        write_json(sidecar, context)
