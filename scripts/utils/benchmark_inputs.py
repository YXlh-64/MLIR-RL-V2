"""Explicit synthetic fixtures shared by opted-in baseline/training/evaluation.

Readonly floating inputs are small, positive and varied. Destination/accumulator
inputs remain zero, including arguments that are both read and written. Integer
and boolean inputs retain zero initialization. This avoids the known extracted
normalization input-domain failures; it does not reconstruct model activations
or claim that arbitrary MLIR programs accept this domain.

Analyze the original tensor signature before bufferization changes SSA names or
destinations. Importing this module does not import NumPy, MLIR or a policy.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re


INPUT_PROTOCOL = 'positive_readonly_zero_outputs_v1'
FILL_CHUNK_ELEMENTS = 262144
DTYPES = {'f32': 'float32', 'f64': 'float64', 'i32': 'int32', 'i64': 'int64', 'i1': 'bool'}
SSA = r'%[A-Za-z0-9_.$-]+'


class InputProtocolError(ValueError):
    """A signature/fixture cannot satisfy the explicit input protocol."""


def _split_arguments(text):
    result, start, depth = [], 0, 0
    for index, char in enumerate(text):
        if char in '<([{':
            depth += 1
        elif char in '>)]}':
            depth -= 1
        elif char == ',' and depth == 0:
            result.append(text[start:index].strip())
            start = index + 1
    if depth:
        raise InputProtocolError('Unbalanced argument type syntax')
    if text[start:].strip():
        result.append(text[start:].strip())
    return result


def _argument_specs(code):
    signature = re.search(r'\bfunc\.func\s+@(?:main|"main")\s*\((.*?)\)\s*(?:->|attributes|\{)',
                          code, flags=re.DOTALL)
    if not signature:
        raise InputProtocolError('Expected one static tensor/memref @main signature')
    specs = []
    for index, declaration in enumerate(_split_arguments(signature[1])):
        match = re.fullmatch(rf'({SSA})\s*:\s*(?:tensor|memref)<((?:\d+x)*)(f32|f64|i32|i64|i1)>',
                             declaration)
        if not match:
            raise InputProtocolError(f'Unsupported or dynamic input declaration: {declaration[:160]}')
        shape = [int(n) for n in match[2].split('x') if n]
        specs.append(dict(name=f'a{index}', ssa_name=match[1], shape=shape, dtype=DTYPES[match[3]]))
    if len({s['ssa_name'] for s in specs}) != len(specs):
        raise InputProtocolError('Duplicate @main argument names')
    return specs


def _roles(code, specs):
    # Resolve simple shape/cast aliases so destination views remain accumulators.
    aliases = dict(re.findall(rf'({SSA})\s*=\s*(?:tensor|memref)\.'
        rf'(?:cast|expand_shape|collapse_shape|subview|reinterpret_cast)\s+({SSA})', code))

    def root(value):
        seen = set()
        while value in aliases:
            if value in seen:
                raise InputProtocolError('Cyclic shaped-value aliases')
            seen.add(value)
            value = aliases[value]
        return value

    def operands(keyword):
        return {root(value) for body in re.findall(rf'\b{keyword}\s*\(([^)]*)\)', code)
                for value in re.findall(SSA, body.split(':', 1)[0])}

    reads, destinations = operands('ins'), operands('outs')
    for source, destination in re.findall(rf'\bmemref\.copy\s+({SSA})\s*,\s*({SSA})', code):
        reads.add(root(source))
        destinations.add(root(destination))
    destinations.update(root(value) for value in re.findall(rf'\bmemref\.store\s+{SSA}\s*,\s*({SSA})', code))
    return {spec['ssa_name']: ('readwrite' if spec['ssa_name'] in reads else 'output')
            if spec['ssa_name'] in destinations else 'readonly' for spec in specs}


def _restore_known_epsilon(code, benchmark_name, specs):
    name = Path(str(benchmark_name or '')).name.split('__', 1)[0].removesuffix('.mlir')
    if name != 'llama3_2_1b_block_2':
        return
    expected = [('%arg_0_in_0', [1, 16, 2048]), ('%arg_0_out_0', [1, 16, 1]),
                ('%arg_1_out_0', [1, 16, 1]), ('%arg_2_in_1', []),
                ('%arg_2_out_0', [1, 16, 1]), ('%arg_3_out_0', [1, 16, 1]),
                ('%arg_4_out_0', [1, 16, 1])]
    observed = [(s['ssa_name'], s['shape']) for s in specs]
    starts = list(re.finditer(rf'(?m)^\s*{SSA}\s*=\s*linalg\.generic\b', code))
    tagged = {}
    for index, match in enumerate(starts):
        block = code[match.start():starts[index + 1].start() if index + 1 < len(starts) else len(code)]
        tag = re.search(r'\btag\s*=\s*"([^"]+)"', block)
        if tag:
            if tag[1] in tagged:
                raise InputProtocolError('Ambiguous operation tag in known normalization block')
            tagged[tag[1]] = block
    add = tagged.get('operation_12', '')
    sqrt = tagged.get('operation_13', '')
    reciprocal = tagged.get('operation_14', '')
    guarded = (observed == expected and all(s['dtype'] == 'float32' for s in specs)
        and specs[3]['role'] == 'readonly'
        and all(s['role'] == 'output' for i, s in enumerate(specs) if i not in (0, 3))
        and re.search(r'ins\s*\(\s*%v1\s*,\s*%arg_2_in_1\s*:', add)
        and 'arith.addf %in, %in_543' in add
        and re.search(r'ins\s*\(\s*%v2\s*:', sqrt) and 'math.sqrt' in sqrt
        and re.search(r'ins\s*\(\s*%v3\s*:', reciprocal)
        and 'cf.assert' in reciprocal and 'arith.divf' in reciprocal)
    if not guarded:
        raise InputProtocolError('Known Llama normalization signature/operations changed; epsilon provenance must be reviewed')
    specs[3].update(initializer='constant', value=9.99999974e-6,
        provenance=dict(kind='recovered_captured_scalar', source='data/full_models/llama3_2_1b_linalg.mlir',
            source_line=28, source_use_line=253, source_operation='operation_12',
            source_literal='9.99999974E-6', source_ssa='%cst_5',
            scope='Only the captured epsilon scalar is recovered; activation data remains synthetic'))


def analyze_inputs(code, benchmark_name=None):
    """Return ordered, JSON-serializable fixture specs from original tensor IR."""
    if not isinstance(code, str):
        raise InputProtocolError('Input analysis requires original MLIR text')
    specs = _argument_specs(code)
    roles = _roles(code, specs)
    source_hash = hashlib.sha256(code.encode()).hexdigest()
    for spec in specs:
        role = roles[spec['ssa_name']]
        positive = role == 'readonly' and spec['dtype'].startswith('float')
        spec.update(role=role, initializer='positive_uniform' if positive else 'zeros',
            input_protocol=INPUT_PROTOCOL, source_sha256=source_hash,
            provenance=dict(kind='synthetic_positive_readonly' if positive else 'synthetic_zero_initialization',
                scope='Synthetic benchmark inputs, not original model weights or activations',
                role_evidence='Original linalg ins/outs operands and simple shaped aliases',
                ambiguity='Read/write arguments retain zero initialization' if role == 'readwrite' else None))
    _restore_known_epsilon(code, benchmark_name, specs)
    return specs


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InputProtocolError(f'{name} must be a nonnegative integer')
    return value


def fill_input(array, spec, seed=42, case=0, index=0):
    """Fill an existing contiguous input in place with bounded temporary memory."""
    import numpy as np

    if not isinstance(spec, dict) or spec.get('dtype') not in DTYPES.values() \
            or spec.get('role') not in ('readonly', 'output', 'readwrite'):
        raise InputProtocolError('Incomplete or unsupported input fixture specification')
    if not isinstance(array, np.ndarray) or list(array.shape) != spec.get('shape') \
            or array.dtype != np.dtype(spec.get('dtype')):
        raise InputProtocolError('Input count/order, shape or dtype differs from the original fixture plan')
    if not array.flags.c_contiguous or not array.flags.writeable:
        raise InputProtocolError('Input fixtures require writable C-contiguous arrays')
    initializer = spec.get('initializer')
    if spec.get('role') != 'readonly' and initializer != 'zeros':
        raise InputProtocolError('Destination and read/write arguments must retain zero initialization')
    if initializer == 'zeros':
        array.fill(0)
    elif initializer == 'constant':
        value = spec.get('value')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise InputProtocolError('Captured scalar must be a finite numeric constant')
        array.fill(value)
    elif initializer == 'positive_uniform':
        if array.dtype.kind != 'f':
            raise InputProtocolError('Positive synthetic fixtures require floating input types')
        entropy = [_nonnegative_integer(v, n) for v, n in
                   ((seed, 'seed'), (case, 'case'), (index, 'argument index'))]
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        flat = array.reshape(-1)
        for start in range(0, flat.size, FILL_CHUNK_ELEMENTS):
            end = min(start + FILL_CHUNK_ELEMENTS, flat.size)
            flat[start:end] = rng.uniform(0.01, 0.1, end - start)
    else:
        raise InputProtocolError(f'Unsupported fixture initializer: {initializer!r}')
    return array


def make_inputs(specs, seed=42, case=0):
    """Convenience allocator for small/manual diagnostics; execution can fill in place."""
    import numpy as np

    return [fill_input(np.empty(spec['shape'], dtype=spec['dtype']), spec,
                       seed=seed, case=case, index=index) for index, spec in enumerate(specs)]
