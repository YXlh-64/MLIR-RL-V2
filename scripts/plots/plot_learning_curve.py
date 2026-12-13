#!/usr/bin/env python3
"""Plot the verified training lineage using the dashboard's mean episode return."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dashboard.live_training import rollout_scalars


def trailing_mean(values, window):
    if window < 1:
        raise ValueError('Smoothing window must be positive')
    return [statistics.mean(values[max(0, i + 1 - window):i + 1]) for i in range(len(values))]


def load_history(run_root):
    run_root = Path(run_root).resolve()
    agent = run_root / 'train/agent'
    current = agent / 'diagnostics/iterations.jsonl'
    sources, resume = [], None
    metadata = dict(metric='rollout/return_mean',
        definition='Mean episode cumulative reward per training rollout; includes failure penalties.',
        segments=[], resume_iteration=None)
    receipt_path = run_root / 'cpu_resume.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        step, resume = receipt['checkpoint_step'], receipt['resume_start_iteration']
        if type(step) is not int or step < 1 or type(resume) is not int or resume != step + 1:
            raise ValueError('Resume checkpoint step and start iteration disagree')
        archive = Path(receipt['previous_attempt_archive']).resolve()
        checkpoint = Path(receipt['preserved_checkpoint']).resolve()
        if (not archive.is_relative_to(agent.resolve()) or archive == agent.resolve()
                or not checkpoint.is_relative_to(archive)
                or checkpoint.name != f'model_{step}.pt'
                or Path(receipt['checkpoint']).name != checkpoint.name):
            raise ValueError('Resume archive/checkpoint must belong to this training agent')
        with checkpoint.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        if checksum != receipt['checkpoint_sha256']:
            raise ValueError('Preserved resume checkpoint hash changed')
        sources.append((archive / 'diagnostics/iterations.jsonl', 1, step))
        metadata.update(resume_iteration=resume, resume_receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                        preserved_checkpoint_sha256=checksum)
    sources.append((current, resume or 1, None))
    rows = []
    for source, first, last in sources:
        selected, checksum, incomplete = [], hashlib.sha256(), False
        with source.open('rb') as stream:
            for line in stream:
                checksum.update(line)
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if not line.endswith(b'\n'):
                        incomplete = True
                        break
                    raise ValueError(f'Malformed complete diagnostics record: {source}') from None
                iteration = record['iteration']
                if type(iteration) is not int or iteration < 1:
                    raise ValueError('Training iterations must be positive integers')
                if iteration < first or last is not None and iteration > last:
                    continue
                value = rollout_scalars(record)['rollout/return_mean']
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f'Invalid mean episode return at iteration {iteration}')
                selected.append(dict(iteration=iteration, return_mean=value))
        if last is not None and (not selected or selected[-1]['iteration'] != last):
            raise ValueError('Archived diagnostics do not reach the resume checkpoint')
        rows.extend(selected)
        metadata['segments'].append(dict(source=str(source), sha256=checksum.hexdigest(),
            records=len(selected), first_iteration=selected[0]['iteration'] if selected else None,
            last_iteration=selected[-1]['iteration'] if selected else None,
            incomplete_final_record_skipped=incomplete))
    if not rows or [row['iteration'] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Training lineage must contain unique contiguous completed iterations beginning at 1')
    return rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'results/v6_training')
    parser.add_argument('--window', type=int, default=25)
    parser.add_argument('--output', type=Path, help='PNG destination; default: plots/v6_learning curves.png')
    args = parser.parse_args()
    if args.window < 1:
        parser.error('--window must be positive')
    output = (args.output or ROOT / 'plots/v6_learning curves.png').resolve()
    if output.suffix.lower() != '.png':
        parser.error('--output must be a .png file')
    rows, metadata = load_history(args.run_root)
    values = [row['return_mean'] for row in rows]
    smoothed = trailing_mean(values, args.window)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mlir-rl-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.5, 4.6), layout='constrained')
    iterations = [row['iteration'] for row in rows]
    ax.plot(iterations, values, color='#0072B2', alpha=.23, linewidth=.7, label='Per iteration')
    ax.plot(iterations, smoothed, color='#0072B2', linewidth=1.8,
            label=f'{args.window}-iteration trailing mean')
    ax.axhline(0, color='0.4', linewidth=.8, linestyle='--')
    if metadata['resume_iteration'] is not None:
        ax.axvline(metadata['resume_iteration'], color='0.45', linewidth=.9, linestyle=':',
                   label=f"CPU resume: iteration {metadata['resume_iteration']}")
    ax.set(xlabel='Training iteration', ylabel='Mean episode return',
           title='Training learning curve', xlim=(1, max(2, iterations[-1])))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.15)
    ax.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    with output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['iteration', 'return_mean', 'trailing_mean'])
        writer.writeheader()
        writer.writerows(dict(row, trailing_mean=mean) for row, mean in zip(rows, smoothed))
    metadata.update(window=args.window, smoothing='Trailing arithmetic mean; partial initial windows.',
                    iterations=len(rows), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Plotted verified iterations 1–{iterations[-1]}: {output}')


if __name__ == '__main__':
    main()
