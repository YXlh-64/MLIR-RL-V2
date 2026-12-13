"""Geometric speedups and explicit valid, failed and missing coverage."""
import json
import math


def valid_speedup(row):
    speedup = row.get('speedup')
    return (row.get('status') == 'valid' and isinstance(speedup, (int, float))
            and not isinstance(speedup, bool) and math.isfinite(speedup) and speedup > 0)


def comparison_summary(rows, labels=None):
    """Use a common valid intersection, including declared but missing policies."""
    names = list(labels) if labels is not None else sorted({r['checkpoint'] for r in rows})
    if len(names) != len(set(names)):
        raise ValueError('Duplicate checkpoint labels')
    if any(row['checkpoint'] not in names for row in rows):
        raise ValueError('Unknown checkpoint label')
    valid = {n: {r['benchmark']: r['speedup'] for r in rows if r['checkpoint'] == n
                 and valid_speedup(r)} for n in names}
    common = set.intersection(*(set(v) for v in valid.values())) if valid else set()
    checkpoints = {}
    for n in names:
        own = [r for r in rows if r['checkpoint'] == n]
        checkpoints[n] = dict(attempted=len(own), valid=len(valid[n]), failed=len(own) - len(valid[n]),
            common_geomean_speedup=math.exp(sum(math.log(valid[n][b]) for b in common) / len(common)) if common else None,
            common_regressions=sum(valid[n][b] < 1 for b in common))
    return dict(common_valid_benchmarks=sorted(common), checkpoints=checkpoints)


def operation_type_summary(rows, entries, labels):
    """Summarize each operation type on the valid intersection of all labels.

    A checkpoint's ``attempted`` count includes rows with failed or invalid
    measurements; ``missing`` counts manifest entries without any row. Only
    finite, positive numeric speedups with status ``valid`` enter geometric
    means. Types with no common valid rows remain visible with a ``None`` mean.
    """
    labels = list(labels)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError('Checkpoint labels must be nonempty strings')
    if len(set(labels)) != len(labels):
        raise ValueError('Duplicate checkpoint labels')

    def operation_type(value):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError('Invalid operation_types JSON') from exc
        if (not isinstance(value, list) or not value
                or any(not isinstance(kind, str) or not kind.strip() for kind in value)):
            raise ValueError('operation_types must contain nonempty operation names')
        return sorted(set(value))

    manifest, groups = {}, {}
    for entry in entries:
        identity = entry.get('id')
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError('Manifest benchmark IDs must be nonempty strings')
        if identity in manifest:
            raise ValueError(f'Duplicate manifest benchmark: {identity}')
        kind = operation_type(entry.get('operation_types'))
        manifest[identity] = (entry, kind)
        for operation in kind:
            groups.setdefault(operation, []).append(identity)

    records = {label: {} for label in labels}
    valid = {label: {} for label in labels}
    for row in rows:
        identity, label = row.get('benchmark'), row.get('checkpoint')
        if identity not in manifest:
            raise ValueError(f'Unknown benchmark: {identity}')
        if label not in records:
            raise ValueError(f'Unknown checkpoint label: {label}')
        if identity in records[label]:
            raise ValueError(f'Duplicate checkpoint/benchmark record: {(label, identity)}')
        entry, kind = manifest[identity]
        if 'operation_types' in row and operation_type(row['operation_types']) != kind:
            raise ValueError(f'Inconsistent operation_types metadata for {identity}')
        for row_key, entry_key in (('dataset', 'dataset'), ('original_benchmark', 'benchmark')):
            if row_key in row and entry_key in entry and row[row_key] != entry[entry_key]:
                raise ValueError(f'Inconsistent {row_key} metadata for {identity}')
        records[label][identity] = row
        if valid_speedup(row):
            valid[label][identity] = row['speedup']

    summaries = {}
    for kind, identities in sorted(groups.items()):
        common = set(identities) if labels else set()
        for label in labels:
            common.intersection_update(valid[label])
        common = sorted(common)
        checkpoints = {}
        for label in labels:
            attempted = sum(identity in records[label] for identity in identities)
            valid_count = sum(identity in valid[label] for identity in identities)
            checkpoints[label] = dict(
                attempted=attempted, valid=valid_count, failed=attempted - valid_count,
                missing=len(identities) - attempted,
                common_geomean_speedup=(math.exp(math.fsum(math.log(valid[label][identity])
                    for identity in common) / len(common)) if common else None),
                common_regressions=sum(valid[label][identity] < 1 for identity in common))
        summaries[kind] = dict(attempted_benchmarks=len(identities),
                               common_valid_benchmarks=common, checkpoints=checkpoints)
    return summaries
