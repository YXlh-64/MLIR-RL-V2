#!/usr/bin/env python3
"""Compact training/evaluation schedule reports, without importing policy code."""
import argparse
from html import escape
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import write_json
from scripts.utils.benchmark_metrics import valid_speedup


def _read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def _link(path, output):
    return f'[{path.name}]({quote(os.path.relpath(path, output))})'


def _spec_actions(sequence):
    actions = []
    for operation in sequence:
        for action in operation:
            if not action.get('ready', True):
                continue
            extras = action.get('extras', {})
            parameters = (str(extras.get('vectorized', True)) if action['symbol'] == 'V'
                          else ','.join(map(str, action.get('parameters') or [])))
            actions.append(dict(operation=extras.get('operation_tag', 'unknown'),
                                action=f"{action['symbol']}({parameters})"))
    return actions


def _section(title, record):
    lines = ['<details>', f'<summary>{escape(title)}</summary>', '',
             f"Status: **{record['status']}**", '']
    if record.get('note'):
        lines.extend([record['note'], ''])
    choices = record.get('choices', [])
    lines.extend(f"- Chosen: {action['operation']}: `{action['action']}`"
                 for action in choices if action.get('ready', True))
    if not choices:
        lines.append('No recorded schedule.')
    for action in record.get('returned', []):
        lines.append(f"- Returned: {action['operation']}: `{action['action']}`")
    for action in record.get('applied', []):
        lines.append(f"- Applied: {action['operation']}: `{action.get('actual', action['planned'])}`"
                     f" — {action['status']}")
    if record.get('reason'):
        lines.extend(['', f"Reason: {record['reason']}"])
    if record.get('links'):
        lines.extend(['', ' · '.join(record['links'])])
    return '\n'.join(lines + ['', '</details>', ''])


def _write_markdown(output, text):
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / 'SCHEDULE.md.tmp'
    temporary.write_text(text)
    temporary.replace(output / 'SCHEDULE.md')


def _training_record(case, output):
    request = _read(case / 'request.json')
    if request is None:
        return None
    result = _read(case / 'result.json', {})
    status = result.get('status', 'missing_result')
    if status == 'running':
        status = 'incomplete_result'
    record = dict(status=status, choices=_spec_actions(request['sequence']),
                  returned=_spec_actions(result.get('sequence', [])),
                  reason=result.get('reason'),
                  note=f'Collection: `{case.parent.parent.name}/{case.parent.name}`.',
                  links=[_link(path, output) for path in
                         (case / 'request.json', case / 'result.json', case / 'worker.log') if path.is_file()])
    execution = result.get('execution_result', [])
    if status == 'measured' and len(execution) == 5 and execution[2] is not None:
        speedup = execution[1]
        if isinstance(speedup, (int, float)) and not isinstance(speedup, bool) and math.isfinite(speedup) and speedup > 0:
            record['note'] += f' Training speedup: {speedup:.4g}× ({"new timing" if execution[3] else "cached timing"}).'
    if any(action['action'] == 'V(False)' for action in record['returned']):
        record['note'] += ' Vectorization fallback is present in the returned history.'
    return record


def _save_training(output, entries, records):
    write_json(output / 'schedules.json', dict(schema_version=1, records=records))
    header = ('# Training schedules\n\n'
              'Latest sampled schedule per benchmark, including across resumed sessions. '
              'These are exploratory training choices, not greedy schedules from the final checkpoint. '
              'Returned histories are not a per-action success audit. Training timings do not '
              'establish numerical correctness; failures and fallbacks remain explicit. '
              'Pointer decisions are retained in the linked request files.\n\n')
    sections = [_section(f"{entry['dataset']}/{entry['benchmark']}",
                         records.get(entry['id'], dict(status='not_recorded')))
                for entry in entries]
    _write_markdown(output, header + '\n'.join(sections))


def update_training_schedules(output, batch, entries):
    """Refresh one bounded report from a completed collection's worker artifacts."""
    output, batch = Path(output), Path(batch)
    records = _read(output / 'schedules.json', {}).get('records', {})
    for entry in entries:
        case = batch / entry['id']
        for occurrence in [case, *sorted(case.glob('replica_*'))]:
            record = _training_record(occurrence, output)
            if record is not None:
                records[entry['id']] = record
    _save_training(output, entries, records)


def backfill_training_schedules(output, artifacts, entries):
    """Recover each benchmark's latest available schedule, once, before resume."""
    output, artifacts = Path(output), Path(artifacts)
    saved = output / 'schedules.json'
    if saved.exists():
        _save_training(output, entries, _read(saved)['records'])
        return
    records = {}
    batches = sorted(artifacts.glob('*/batch_*'), key=lambda path: path.stat().st_mtime, reverse=True)
    for batch in batches:
        for entry in entries:
            if entry['id'] in records:
                continue
            case = batch / entry['id']
            record = None
            for occurrence in reversed([case, *sorted(case.glob('replica_*'))]):
                record = _training_record(occurrence, output)
                if record is not None:
                    break
            if record is not None:
                records[entry['id']] = record
        if len(records) == len(entries):
            break
    _save_training(output, entries, records)


def write_evaluation_schedules(output, entries, policies, rows):
    """Show every selected benchmark, chosen actions, actual application and IR."""
    output = Path(output)
    indexed = {(row['checkpoint'], row['benchmark']): row for row in rows}
    sections = []
    for policy in policies:
        for entry in entries:
            case = output / 'checkpoints' / policy['label'] / entry['id']
            stage = case / 'schedule'
            row = indexed.get((policy['label'], entry['id'])) or _read(case / 'evaluation.json', {})
            result = _read(stage / 'result.json', {})
            record = dict(status=row.get('status', result.get('status', 'not_evaluated')),
                choices=_read(stage / 'schedule.json', []),
                applied=_read(stage / 'applied_actions.json', []),
                reason=row.get('reason') or result.get('reason'),
                note=f"Checkpoint: `{policy.get('checkpoint', policy['label'])}`.",
                links=[_link(path, output) for path in (stage / name for name in
                    ('schedule.json', 'applied_actions.json', 'scheduled.mlir',
                     'dependency_graph.json', 'result.json')) if path.is_file()])
            if valid_speedup(row):
                record['note'] += f" Checked speedup: {row['speedup']:.4g}×."
            sections.append(_section(f"{policy['label']} — {entry['dataset']}/{entry['benchmark']}", record))
    _write_markdown(output, '# Evaluation schedules\n\nGreedy checkpoint choices followed by '
                    'actual application outcomes, using the Experiment 01 expandable format. '
                    'Failed, missing and partial schedules remain visible. Pointer decisions '
                    'are retained in schedule.json.\n\n' + '\n'.join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-artifacts', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / 'data').resolve()):
        parser.error('Schedule reports must be outside data/')
    backfill_training_schedules(args.output, args.training_artifacts, _read(args.manifest)['entries'])
    print(args.output / 'SCHEDULE.md')


if __name__ == '__main__':
    main()
