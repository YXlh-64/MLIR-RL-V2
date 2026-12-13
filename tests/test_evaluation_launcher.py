"""Manual-run launcher contracts using stub executables; no evaluation payloads."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EvaluationLauncher(unittest.TestCase):
    def launch(self, *, slurm, canonical=False, bound=False, canonical_timeout=1200,
               evaluation_timeout=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'scripts/eval').mkdir(parents=True)
            (root / 'scripts/utils').mkdir(parents=True)
            (root / 'bin').mkdir()
            script = root / 'scripts/eval/eval.sh'
            script.write_text((ROOT / 'scripts/eval/eval.sh').read_text())
            (root / 'scripts/utils/environment.sh').write_text('export PATH="$STUB_BIN:$PATH"\n')
            python = root / 'bin/python'
            python.write_text('#!/bin/bash\nif [[ "$1" == -c ]]; then exec "$REAL_PYTHON" "$@"; '
                              'else printf "%s\\n" "$@" > "$ARGV_LOG"; fi\n')
            python.chmod(0o755)
            step = root / 'bin/srun'
            step.write_text('#!/bin/bash\nprintf "%s\\n" "$1" > "$STEP_LOG"\nshift\nexec "$@"\n')
            step.chmod(0o755)
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith('SLURM_')}
            env.update(STUB_BIN=str(root / 'bin'), ARGV_LOG=str(root / 'argv'),
                       STEP_LOG=str(root / 'step'), REAL_PYTHON=sys.executable)
            env.pop('RUN_ROOT', None)
            if canonical:
                config = root / 'results/v6_training/train/config.json'
                config.parent.mkdir(parents=True)
                values = dict(nb_iterations=1200, benchmark_timeout_seconds=canonical_timeout)
                if evaluation_timeout is not None:
                    values['evaluation_timeout_seconds'] = evaluation_timeout
                config.write_text(json.dumps(values))
            if slurm:
                env.update(SLURM_JOB_ID='fixture', SLURM_SUBMIT_DIR=str(root))
                if bound:
                    env['SLURM_STEP_ID'] = '0'
            arguments = ['config.json', 'rl_autoschedular_v5', '--checkpoint',
                         '1200', '--threads', '24', '--workers', '2', '--timeout', '73']
            if canonical:
                arguments = []
            result = subprocess.run(['bash', str(script), *arguments], cwd=root,
                                    env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            expected = ['scripts/eval/eval.py', *arguments]
            if canonical:
                expected = ['scripts/eval/eval.py', 'results/v6_training/train/config.json',
                    'rl_autoschedular_v6', '--checkpoint',
                    'results/v6_training/train/agent/models/model_1200.pt', '--manifest',
                    'results/v6_training/eval/manifest.json', '--output',
                    'results/v6_training/evaluation/model_1200',
                    '--timeout', str(evaluation_timeout if evaluation_timeout is not None
                                     else max(3600, canonical_timeout))]
            self.assertEqual((root / 'argv').read_text().splitlines(), expected)
            if slurm and not bound:
                self.assertEqual((root / 'step').read_text().strip(), '--cpu-bind=cores')
            else:
                self.assertFalse((root / 'step').exists())

    def test_local_launcher_passes_checkpoint_and_resource_options_unchanged(self):
        self.launch(slurm=False)

    def test_slurm_launcher_uses_a_bound_step(self):
        self.launch(slurm=True)

    def test_no_arguments_evaluates_the_standard_v6_final_checkpoint(self):
        self.launch(slurm=True, canonical=True)

    def test_canonical_evaluation_allows_more_time_than_training_workers(self):
        self.launch(slurm=False, canonical=True, canonical_timeout=1800)

    def test_canonical_evaluation_preserves_a_larger_training_worker_timeout(self):
        self.launch(slurm=False, canonical=True, canonical_timeout=5400)

    def test_canonical_evaluation_honors_an_explicit_evaluation_timeout(self):
        self.launch(slurm=False, canonical=True, evaluation_timeout=1800)

    def test_existing_bound_step_does_not_launch_a_nested_slurm_step(self):
        self.launch(slurm=True, bound=True)


if __name__ == '__main__':
    unittest.main()
