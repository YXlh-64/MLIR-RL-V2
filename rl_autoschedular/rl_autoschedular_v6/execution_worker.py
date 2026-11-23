"""Fresh-interpreter entry point for the V6 benchmark timing ABI."""

import argparse
import json
from pathlib import Path

from rl_autoschedular_v6.execution import _exec_child_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-path', type=Path, required=True)
    parser.add_argument('--pipeline-path', type=Path, required=True)
    parser.add_argument('--result-path', type=Path, required=True)
    args = parser.parse_args()
    result = {}
    _exec_child_worker(args.code_path.read_text(), result, args.pipeline_path.read_text())
    # stdout can contain binding/import diagnostics; the supervisor reads only this file.
    args.result_path.write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
