from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=False)
load_dotenv('.env.debug')

import os
import logging
import signal
import torch
import json
import tempfile

# Catch SIGABRT from MLIR native code — convert to Python exception
def _sigabrt_handler(signum, frame):
    raise RuntimeError("MLIR native code crashed (SIGABRT) — caught and continuing")
signal.signal(signal.SIGABRT, _sigabrt_handler)
from utils.log import print_info, print_success
from utils.config import Config
from utils.dask_manager import DaskManager
from utils.file_logger import FileLogger
from utils.implementation import get_autoschedular_impl, import_autoschedular_module
from typing import Optional
from time import time
from datetime import timedelta
import shutil
from scripts.utils.benchmark_data import write_json


def _validate_policy_device(selected_device, model=None):
    """Honor the driver's explicit request instead of accepting CUDA fallback."""
    requested = os.getenv('MLIR_RL_POLICY_DEVICE', 'auto').strip().lower()
    if requested not in ('auto', 'cpu', 'cuda'):
        raise ValueError(f'Unsupported policy device request: {requested}')
    expected = selected_device.type if requested == 'auto' else requested
    if selected_device.type != expected:
        raise RuntimeError(f'Requested policy device {expected}, but the implementation selected '
                           f'{selected_device}; refusing device fallback')
    if model is not None:
        misplaced = sorted({str(parameter.device) for parameter in model.parameters()
                            if parameter.device.type != expected})
        if misplaced:
            raise RuntimeError(f'Policy parameters must all use {expected}; found {misplaced}')


def _training_device_metadata(selected_device, model):
    """Record actual policy placement separately from CPU benchmark resources."""
    _validate_policy_device(selected_device, model)
    return dict(requested_policy_device=os.getenv('MLIR_RL_POLICY_DEVICE', 'auto'),
        policy_device=str(selected_device),
        parameter_devices=sorted({str(parameter.device) for parameter in model.parameters()}),
        gpu_name=torch.cuda.get_device_name(selected_device) if selected_device.type == 'cuda' else None,
        torch_version=str(torch.__version__), CUDA_VISIBLE_DEVICES=os.getenv('CUDA_VISIBLE_DEVICES'))


def _atomic_checkpoint(model, optimizer, models_dir, completed_step):
    """Publish a complete checkpoint without exposing an incomplete .pt file."""
    target = os.path.join(models_dir, f'model_{completed_step}.pt')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=models_dir,
                                         prefix=f'.model_{completed_step}.',
                                         suffix='.tmp', delete=False) as output:
            temporary = output.name
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'step': completed_step}, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    print_info(f'Checkpoint saved after completed step {completed_step}: {target}', flush=True)
    return target


def _checkpoint_candidates(models_dir):
    """Ignore partial writes and unrelated files when finding resume checkpoints."""
    import re
    return sorted((int(match.group(1)), filename)
                  for filename in os.listdir(models_dir)
                  if (match := re.fullmatch(r'model_(\d+)\.pt', filename)))


def _require_training_completion(completed_step, expected_step):
    """Let afterok dependents run only after the configured final update."""
    if completed_step != expected_step:
        raise RuntimeError(f'Training stopped at completed step {completed_step}; '
                           f'expected completed step {expected_step}. '
                           'The last safe checkpoint is preserved; resume training before evaluation.')


class _TrainingStop:
    """A first signal requests a safe stop; a second signal forces interruption."""

    def __init__(self):
        self.requested = False

    def __call__(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt('Forced training interruption requested')
        self.requested = True
        print_info(f'{signal.Signals(signum).name}: stopping at the next safe boundary; '
                   'waiting for current collection/update before saving. '
                   'A second signal forces interruption and may lose unsaved updates.', flush=True)


def _training_loop(cfg, model, optimizer, train_data, start_step, fl, stop):
    """Save only fully updated policies, including on an orderly signal stop."""
    completed_step = start_step - 1
    completed_here = 0
    policy_safe = True
    old_trajectory = None
    overall_start = time()
    print_info(f'Training loop: start={start_step}, end={cfg.nb_iterations}, '
               f'steps={max(0, cfg.nb_iterations - start_step + 1)}', flush=True)
    try:
        for step in range(start_step, cfg.nb_iterations + 1):
            if stop.requested:
                break
            main_start = time()
            print_info(f'- Main Loop {step}/{cfg.nb_iterations} '
                       f'({100 * step / cfg.nb_iterations:.2f}%)', flush=True)
            print_info(f'Iteration {step}: collecting trajectories and executing benchmarks', flush=True)
            try:
                trajectory = collect_trajectory(train_data, model, step)
            except RuntimeError as error:
                print_info(f'Iteration {step} collection failed; no policy update: {error}', flush=True)
                continue

            # Collection does not update weights. A stop here discards this rollout,
            # preserving the previous complete model/optimizer pair and step number.
            if stop.requested:
                break
            if cfg.reuse_experience != 'none':
                reuse_start = time()
                if old_trajectory is not None:
                    trajectory = old_trajectory + trajectory
                old_trajectory = trajectory.copy()
                print_info(f'Reuse time: {int((time() - reuse_start) * 1000)}ms')

            policy_safe = False
            if cfg.value_epochs > 0:
                print_info(f'Iteration {step}: updating value model', flush=True)
                value_update(trajectory, model, optimizer)
            print_info(f'Iteration {step}: PPO update', flush=True)
            ppo_update(trajectory, model, optimizer)
            completed_step = step
            completed_here += 1
            policy_safe = True
            if step % 50 == 0:
                _atomic_checkpoint(model, optimizer, fl.models_dir, completed_step)

            main_end = time()
            elapsed = main_end - overall_start
            eta = elapsed * (cfg.nb_iterations - step) / completed_here
            print_info(f'Iteration {step} complete: {timedelta(seconds=main_end - main_start)}/it, '
                       f'elapsed {timedelta(seconds=int(elapsed))}, '
                       f'remaining {timedelta(seconds=int(eta))}', flush=True)
    except KeyboardInterrupt:
        if not policy_safe:
            print_info('Forced interruption during an update: partial model/optimizer changes '
                       'will not be checkpointed. Resume from the latest existing checkpoint.', flush=True)
            raise
        print_info(f'Collection interrupted; preserving policy from completed step {completed_step}.', flush=True)
    finally:
        if policy_safe:
            _atomic_checkpoint(model, optimizer, fl.models_dir, completed_step)
    return completed_step


AUTOSCHEDULER_IMPL = get_autoschedular_impl()
device = import_autoschedular_module("", AUTOSCHEDULER_IMPL).device
_validate_policy_device(device)
Benchmarks = import_autoschedular_module("benchmarks", AUTOSCHEDULER_IMPL).Benchmarks
Execution = import_autoschedular_module("execution", AUTOSCHEDULER_IMPL).Execution
Model = import_autoschedular_module("model", AUTOSCHEDULER_IMPL).HiearchyModel
TrajectoryData = import_autoschedular_module("trajectory", AUTOSCHEDULER_IMPL).TrajectoryData
ppo_module = import_autoschedular_module("ppo", AUTOSCHEDULER_IMPL)
collect_trajectory = ppo_module.collect_trajectory
ppo_update = ppo_module.ppo_update
value_update = ppo_module.value_update
# Distributed PPO (V5.1): Dask enabled (config dask_node_count > 0 or DASK_NODES env)
# → collect across Dask workers, update on the driver.
if import_autoschedular_module("utils.dask_manager", AUTOSCHEDULER_IMPL).ENABLED:
    collect_trajectory = import_autoschedular_module("distributed", AUTOSCHEDULER_IMPL).collect_distributed_trajectory

logging.basicConfig(
    filename=os.path.join(FileLogger().logs_dir,
                          f"{os.getenv('SLURM_JOB_NAME', 'interactive')}_{os.environ['SLURM_JOB_ID']}.debug"),
    filemode="w",
    format="${asctime} - [${levelname}]    ${name}: ${message}",
    datefmt="%m-%d %H:%M",
    style='$',
    level=logging.DEBUG
)

# Initialize singleton classes
cfg = Config()
fl = FileLogger()
dm = DaskManager()

# Optional manifest-based resource adapter. It changes dispatch only;
# selected-package model, rollout, optimizer, execution and rewards are retained.
with open(os.environ['CONFIG_FILE_PATH']) as _config_file:
    _raw_config = json.load(_config_file)
_benchmark_manifest = _raw_config.get('benchmark_manifest') or _raw_config.get('single_operations_manifest')
_benchmark_dispatch = None
if _benchmark_manifest:
    from scripts.train.benchmark_executor import install_dispatch
    _benchmark_dispatch = install_dispatch(_raw_config, AUTOSCHEDULER_IMPL)

# Safety: refuse fresh training if experiment already has results
resume_from = os.getenv("RESUME_FROM")
force_new = os.getenv("FORCE_NEW")
if (resume_from is None and force_new is None
        and ((os.path.isfile(fl.train_results_file)
              and os.path.getsize(fl.train_results_file) > 2)
             or any(name.endswith('.pt') for name in os.listdir(fl.models_dir)))):
    raise RuntimeError(
        f"Experiment at {fl.run_dir} already has training results. "
        "Use --resume to continue training, or set FORCE_NEW=1 to overwrite."
    )

# Clear per-iteration log files on fresh start to prevent accumulation
if resume_from is None:
    fl.clear_per_iter_logs()


# Data loading
def load_train_data():
    return Benchmarks()




def load_main_exec_data() -> Optional[dict[str, dict[str, int]]]:
    main_exec_data = None
    if Config().main_exec_data_file:
        with open(Config().main_exec_data_file) as f:
            main_exec_data = json.load(f)
    return main_exec_data


train_data = dm.run_and_register_to_workers(load_train_data)
if _benchmark_manifest:
    with open(_benchmark_manifest) as _manifest_file:
        _expected_benchmarks = {e['id'] for e in json.load(_manifest_file)['entries']}
    _loaded_benchmarks = {b.bench_name for b in train_data.data}
    if _expected_benchmarks != _loaded_benchmarks:
        raise ValueError(f'Loaded inventory mismatch: {len(_loaded_benchmarks)}/{len(_expected_benchmarks)}; refusing partial training')
main_exec_data = dm.run_and_register_to_workers(load_main_exec_data)

# Initialize execution singleton
_execution_options = (dict(input_protocol=_raw_config.get('benchmark_input_protocol'),
                           input_seed=_raw_config.get('seed', 42))
                      if AUTOSCHEDULER_IMPL == 'rl_autoschedular_v6' else {})
Execution(fl.exec_data_file, main_exec_data, **_execution_options)

# Setup signal handler again (MLIR imports / initialization overrides Python's signal handler)
signal.signal(signal.SIGABRT, _sigabrt_handler)

print_info(f"Config: {cfg}")
print_info(f"Autoscheduler implementation: {AUTOSCHEDULER_IMPL}")
print_success(f'Logging to: {fl.run_dir}')
if cfg.main_exec_data_file:
    print_info(f"Global execution data located in: {cfg.main_exec_data_file}")

# Setup torch
torch.set_grad_enabled(False)
torch.set_num_threads(4)
if cfg.debug:
    torch.autograd.set_detect_anomaly(True)

# Reproducibility: seed all RNGs before model init (matched seeds for paired runs)
if cfg.seed is not None:
    import random
    import numpy as np
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    print_info(f"Seeded all RNGs with {cfg.seed}")

# Initiate model
model = Model().to(device)
policy_device_metadata = _training_device_metadata(device, model)
write_json(os.path.join(cfg.results_dir, 'training_device.json'), policy_device_metadata)
print_info(f"Policy device: {policy_device_metadata['policy_device']}; "
           f"GPU: {policy_device_metadata['gpu_name'] or 'none'}; "
           f"parameter devices: {policy_device_metadata['parameter_devices']}")
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=cfg.lr
)
print_success("Model initialized")

# Check for --resume flag (external checkpoint path)
start_step = 1
resume_from = os.getenv("RESUME_FROM")
if resume_from:
    resume_models_dir = os.path.join(resume_from, "models")
    if os.path.isdir(resume_models_dir):
        resume_models_list = _checkpoint_candidates(resume_models_dir)
        if resume_models_list:
            filename_step, latest_model_file = resume_models_list[-1]
            checkpoint = torch.load(
                os.path.join(resume_models_dir, latest_model_file),
                map_location=device,
                weights_only=False
            )
            # Historical final checkpoints used model_(step + 1).pt; the saved
            # payload, when present, records the update that actually completed.
            latest_step = int(checkpoint.get('step', filename_step))
            model.load_state_dict(checkpoint['model'])
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
                print_success(
                    f"Resumed model + optimizer from --resume {resume_from}/models/{latest_model_file}"
                )
            except Exception:
                print_success(
                    f"Resumed model from --resume {resume_from}/models/{latest_model_file} (no optimizer)"
                )
            start_step = latest_step + 1
        else:
            print_info(f"Warning: --resume {resume_from} has no model files in models/")
    else:
        print_info(f"Warning: --resume {resume_from}/models/ directory not found")

stop = _TrainingStop()
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
try:
    completed_step = _training_loop(cfg, model, optimizer, train_data, start_step, fl, stop)
    _require_training_completion(completed_step, cfg.nb_iterations)
finally:
    if _benchmark_dispatch is not None:
        _benchmark_dispatch.close_benchmark_dispatch()
