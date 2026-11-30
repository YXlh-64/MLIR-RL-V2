"""Rows blocks7 A, B, C, D: the four configs differ ONLY in the fusion flags of the design (2 x 2: prefuse x all producers)."""

import json
import os
import subprocess
import sys

import pytest

from conftest import REPO
from rl_autoschedular_v6.fusion.config import FusionConfig

CONFIG_DIR = REPO / 'config' / 'fusion'
ROWS = {  # row -> (prefuse, multi_producer_tf); producer_select and tile_guard are off everywhere
    'A': (False, False),
    'B': (True, False),
    'C': (True, True),
    'D': (False, True),
}


def load(name):
    return json.loads((CONFIG_DIR / name).read_text())


@pytest.mark.parametrize('row', ROWS)
def test_flags(row):
    for suffix in ('', '_eval_fullmodel'):
        fusion = FusionConfig.from_dict(load(f'blocks7_{row}{suffix}.json')['fusion'])
        assert (fusion.prefuse, fusion.multi_producer_tf) == ROWS[row]
        assert not fusion.producer_select and not fusion.tile_guard and fusion.sampling_weights == ''


def test_rows_differ_only_in_flags_tags_and_results_dir():
    def strip(cfg):
        cfg = dict(cfg)
        cfg['fusion'] = {k: v for k, v in cfg['fusion'].items() if k not in ('prefuse', 'multi_producer_tf')}
        return {k: v for k, v in cfg.items() if k not in ('tags', 'results_dir')}
    for suffix in ('', '_eval_fullmodel'):
        base = strip(load(f'blocks7_A{suffix}.json'))
        for row in 'BCD':
            assert strip(load(f'blocks7_{row}{suffix}.json')) == base, (row, suffix)


def test_training_setup():
    dirs = set()
    for row in ROWS:
        train, evaluation = load(f'blocks7_{row}.json'), load(f'blocks7_{row}_eval_fullmodel.json')
        assert train['nb_iterations'] == 1200 and train['seed'] == 42
        assert train['benchmarks_folder_path'] == 'data/fusion_blocks7/blocks'
        assert train['json_file'] == 'results/fusion_blocks7_results/baselines/mlir/base_train.json'
        assert train['results_dir'] == f'/scratch/mh8826/fusion_runs/blocks7_{row}'
        assert evaluation['results_dir'] == train['results_dir'] + '_fullmodel_eval'
        assert evaluation['fusion'] == train['fusion']
        dirs.add(train['results_dir'])
    assert len(dirs) == len(ROWS)


@pytest.mark.parametrize('row', ROWS)
def test_loads_through_v6_config(row):
    code = ('from rl_autoschedular_v6.utils.config import Config; Config(); '
            'from rl_autoschedular_v6.fusion.config import load_fusion_config; '
            'f = load_fusion_config(); print(f.prefuse, f.multi_producer_tf)')
    env = {**os.environ, 'CONFIG_FILE_PATH': str(CONFIG_DIR / f'blocks7_{row}.json')}
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True, env=env, cwd=REPO)
    assert out.stdout.split()[-2:] == [str(v) for v in ROWS[row]]
