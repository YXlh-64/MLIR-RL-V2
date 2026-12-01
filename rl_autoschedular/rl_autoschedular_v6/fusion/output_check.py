"""Output check of the agent's final program in full-model evaluation (rows blocks7, 2026-12-02).

Why: the smoke check of 2026-11-30 found that Tiled Fusion of a producer whose result is also used
outside the forall can produce wrong outputs (also with the v5 TF), and execution never compares
outputs. This check tells, per evaluated model, whether the program the agent produced computes the
same outputs as the RAW model (no fusion), so a speedup can be trusted.

How:
- Off unless the environment variable FUSION_OUTPUT_CHECK_DIR is set (only the evaluation jobs set
  it). Training and everything else are unchanged.
- `Env.apply_and_run_sequence` calls `check_after_eval` AFTER the timed execution, so the check can
  never change a measured time or a reward. Any error of the check itself is recorded, never raised.
- The comparison runs in a separate process (an MLIR crash cannot kill the evaluation):
  `fusion.check.check_equivalent(raw model file, final program)` on random inputs (uniform 0.5-1.5),
  rtol 1e-3, atol 1e-4. With prefuse on, the reference is still the raw model, so the check covers
  pre-fusion + agent end to end.
- Weak check: models whose weights were not exported (`dense_resource<__elided__>`) run with zero
  weights (as for timing), so most activations are zero after the first layer. Recorded as
  `elided_weights` > 0 and `strength: weak`.

Output: FUSION_OUTPUT_CHECK_DIR/<bench>.json =
  {bench, allclose, max_abs_err, elided_weights, strength, seconds, exec_time_ns, error}

CLI (what the subprocess runs; also usable by hand):
    python -m rl_autoschedular_v6.fusion.output_check --raw RAW.mlir --transformed T.mlir --out R.json
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ENV_DIR = 'FUSION_OUTPUT_CHECK_DIR'
ENV_TIMEOUT = 'FUSION_OUTPUT_CHECK_TIMEOUT'   # seconds, default 6 h (two JIT compiles of a large model)


def _write(path: str, record: dict) -> None:
    with open(path, 'w') as f:
        json.dump(record, f, indent=1)


def check_after_eval(bench_name: str, transformed_module, exec_time_ns) -> None:
    """Env hook (evaluation only): compare the final program with the raw model in a subprocess."""
    out_dir = os.environ.get(ENV_DIR)
    if not out_dir:
        return
    record = {'bench': bench_name, 'allclose': None, 'max_abs_err': None, 'elided_weights': None,
              'strength': None, 'seconds': None, 'exec_time_ns': exec_time_ns, 'error': None}
    out = os.path.join(out_dir, f'{bench_name}.json')
    try:
        from rl_autoschedular_v6.utils.config import Config
        os.makedirs(out_dir, exist_ok=True)
        raw = os.path.join(Config().benchmarks_folder_path, f'{bench_name}.mlir')
        with tempfile.NamedTemporaryFile('w', suffix='.mlir', dir=out_dir, delete=False) as f:
            f.write(str(transformed_module))
            transformed = f.name
        try:
            timeout = int(os.environ.get(ENV_TIMEOUT, 6 * 3600))
            proc = subprocess.run([sys.executable, '-m', 'rl_autoschedular_v6.fusion.output_check', '--raw', raw,
                                   '--transformed', transformed, '--out', out, '--exec-time', str(exec_time_ns)],
                                  capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0 or not os.path.exists(out):
                record['error'] = f'check process exit {proc.returncode}: {proc.stderr[-2000:]}'
                _write(out, record)
        finally:
            os.remove(transformed)
    except Exception as e:  # noqa: BLE001  (the check must never break the evaluation)
        record['error'] = f'{type(e).__name__}: {str(e)[:2000]}'
        try:
            _write(out, record)
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw', required=True)
    parser.add_argument('--transformed', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--exec-time', default=None)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    from rl_autoschedular_v6.fusion.check import check_equivalent

    raw = open(args.raw).read()
    elided = raw.count('dense_resource<__elided__>')
    record = {'bench': os.path.basename(args.raw)[:-len('.mlir')], 'allclose': None, 'max_abs_err': None,
              'elided_weights': elided, 'strength': 'weak' if elided else 'full', 'seconds': None,
              'exec_time_ns': None if args.exec_time in (None, 'None') else float(args.exec_time), 'error': None}
    start = time.time()
    try:
        ok, err = check_equivalent(raw, open(args.transformed).read(), seed=args.seed)
        record.update(allclose=bool(ok), max_abs_err=float(err))
    except Exception as e:  # noqa: BLE001
        record['error'] = f'{type(e).__name__}: {str(e)[:2000]}'
    record['seconds'] = round(time.time() - start, 1)
    _write(args.out, record)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
