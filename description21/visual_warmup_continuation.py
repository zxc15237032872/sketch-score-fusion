"""Bounded visible Notebook launch for the authorized cumulative epoch10 run."""
from pathlib import Path
import os
import shutil
import json

from ablation_experiments import ensure_idle
from experiment_runner import build_command, run_foreground, start_training, _write
from followup_epoch2_queue import verify_online_login
from visual_warmup_queue import check_version

PARENT = Path('/app/trained_models/description21/sgin_tag_visual_warmup_graph_only_f0_s42_e1_20261219_173413_1257bf/checkpoints/grounded_fold0_20261219_173423/last')
RUNS_ROOT = Path('/app/trained_models/description21')


def options():
    return {'resume-checkpoint': str(PARENT), 'epochs': 10, 'swanlab-project': 'two_pass_collaborative'}


def preflight(source, python):
    version = check_version(source)
    ensure_idle(RUNS_ROOT)
    if shutil.disk_usage(RUNS_ROOT).free < 11 * 1024 ** 3:
        raise RuntimeError('Need at least 11 GiB for all complete epoch archives')
    run_foreground(build_command(Path(source), str(python), {**options(),
        'output-dir': str(RUNS_ROOT / 'preflight/visual_resume_to_epoch10'), 'check-resume-only': True},
        entrypoint='train_sgin_tag_resume.py'), Path(source))
    verify_online_login(python)
    return version


def run(source, python):
    directory = RUNS_ROOT / 'visual_continuations/epoch1_to_10_20261220'
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'control.json'
    record = {'state': 'preparing', 'target_epoch': 10, 'new_epochs': 9,
              'parent_checkpoint': str(PARENT), 'execution_mode': 'notebook'}
    with manifest.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
    try:
        version = preflight(source, python)
        record.update(state='running', source_commit=version['commit']); _write(manifest, record)
        status = start_training(Path(source), str(python), options(), RUNS_ROOT,
            'sgin_tag_visual_resume_f0_s42_to_e10', env=os.environ.copy(),
            require_swanlab=True, in_notebook=True, entrypoint='train_sgin_tag_resume.py')
        record.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
        return status
    except BaseException as error:
        record.update(state='stopped' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error_type=type(error).__name__)
        raise
    finally:
        _write(manifest, record)
