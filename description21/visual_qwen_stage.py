"""One-shot Notebook launcher: visual epoch4 -> one joint Qwen epoch."""
import json
import os
from pathlib import Path
import shutil

from ablation_experiments import ensure_idle
from experiment_runner import build_command, run_foreground, start_training, _write
from followup_epoch2_queue import verify_online_login
from visual_warmup_queue import check_version

ROOT = Path('/app/trained_models/description21')
PARENT = ROOT / 'sgin_tag_visual_resume_f0_s42_to_e10_20261220_200623_df64ee/checkpoints/grounded_fold0_20261220_200634/epoch4'


def options():
    return {'visual-warmup-checkpoint': str(PARENT), 'epochs': 1, 'freeze-sgin': True,
            'sgin-train-augmentation': 'first_point', 'gradient-accumulation-steps': 16,
            'batch-size': 1, 'tag-micro-batch-size': 4, 'fold': 0, 'seed': 42,
            'sgin-lr': 1e-5, 'sgin-weight-decay': 2e-5, 'lr': 8e-5, 'weight-decay': .01,
            'scheduler-type': 'constant', 'warmup-ratio': 0., 'lambda-tag': .3,
            'lambda-text': 1., 'lambda-semantic-tag': 0., 'sgin-base-loss-weight': .2,
            'swanlab-project': 'two_pass_collaborative', 'gen-eval-batches': 1}


def preflight(source, python):
    version = check_version(source)
    for root in (ROOT, Path('/workspace/runs/description21')):
        ensure_idle(root)
    status = json.loads((PARENT.parents[2] / 'result.json').read_text())
    if status.get('state') != 'completed' or status.get('exit_code') != 0:
        raise RuntimeError('Parent visual epoch10 run is not successfully complete')
    if shutil.disk_usage(ROOT).free < 20 * 1024 ** 3:
        raise RuntimeError('Need 20 GiB free for complete joint best/last')
    verify_online_login(python)
    report = ROOT / 'preflight/visual_epoch4_qwen_stage1/parent_replay.json'
    run_foreground([str(python), '-u', str(Path(source) / 'audit_visual_qwen_parent.py'),
                    '--checkpoint', str(PARENT), '--output', str(report)], Path(source))
    run_foreground(build_command(Path(source), str(python), {**options(),
        'check-training-protocol-only': True}), Path(source))
    return version


def run(source, python):
    directory = ROOT / 'visual_qwen_stages/visual_epoch4_joint1_20261220'
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'control.json'
    record = {'state': 'preparing', 'parent_checkpoint': str(PARENT), 'parent_visual_epoch': 4,
              'new_joint_epochs': 1, 'execution_mode': 'notebook'}
    with manifest.open('x', encoding='utf-8') as file:
        json.dump(record, file, indent=2)
    try:
        version = preflight(source, python)
        record.update(state='running', source_commit=version['commit']); _write(manifest, record)
        status = start_training(Path(source), str(python), options(), ROOT,
            'visual_epoch4_qwen_joint_stage1_f0_s42', env=os.environ.copy(),
            require_swanlab=True, in_notebook=True, entrypoint='train_two_pass.py')
        record.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
        return status
    except BaseException as error:
        record.update(state='stopped' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error_type=type(error).__name__)
        raise
    finally:
        _write(manifest, record)
