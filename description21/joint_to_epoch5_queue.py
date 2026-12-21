"""Wait in a server Notebook, then continue joint epoch1 -> epoch5 exactly once."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from ablation_experiments import ensure_idle
from experiment_runner import active_run, build_command, run_status, start_training, _write
from followup_epoch2_queue import verify_online_login
from visual_qwen_stage import options as stage_options
from visual_warmup_queue import check_version

ROOT = Path('/app/trained_models/description21')
PARENT_RUN = ROOT / 'visual_epoch4_qwen_joint_stage1_f0_s42_20261220_205337_b5bf6b'
PARENT_CHECKPOINT = PARENT_RUN / 'checkpoints/grounded_fold0_20261220_205357/last'
PARENT_SOURCE = Path('/workspace/experiment_versions/visual_epoch4_qwen_stage1_v1_20261220/description21')
PARENT_COMMIT = 'd277a00e22042216d886026b756c91c2234aee34'
PARENT_CONTROL = ROOT / 'visual_qwen_stages/visual_epoch4_joint1_20261220/control.json'


def read(path):
    return json.loads(Path(path).read_text())


def options():
    return {**stage_options(), 'resume-checkpoint': str(PARENT_CHECKPOINT),
            'epochs': 5, 'archive-each-epoch': True}


def plan(source):
    version = check_version(source)
    old = check_version(PARENT_SOURCE)
    if old['commit'] != PARENT_COMMIT:
        raise ValueError('Predecessor source commit changed')
    status = run_status(PARENT_RUN / 'run.json')
    if status['label'] != 'visual_epoch4_qwen_joint_stage1_f0_s42' or status['options']['epochs'] != 1:
        raise ValueError('Wrong predecessor run')
    latest = active_run(ROOT)
    if not latest or Path(latest['manifest']).resolve() != (PARENT_RUN / 'run.json').resolve():
        raise RuntimeError('Another task was inserted; do not schedule this continuation')
    if status['state'] in ('failed', 'stopped', 'exited_without_result'):
        raise RuntimeError('Predecessor is not running or successfully complete')
    return {'source_commit': version['commit'], 'predecessor_state': status['state'],
            'predecessor_run': str(PARENT_RUN), 'inherited_joint_epochs': 1,
            'new_joint_epochs': [2, 3, 4, 5], 'target_joint_epoch': 5,
            'trigger': 'successful predecessor completion and full validation/checkpoint export'}


def validate_completed(run_dir, control):
    run_dir = Path(run_dir)
    result = read(run_dir / 'result.json')
    if result.get('state') != 'completed' or result.get('exit_code') != 0:
        raise RuntimeError('Predecessor failed; continuation is forbidden')
    launch = read(control)
    if launch.get('state') != 'completed' or Path(launch.get('run_dir', '')).resolve() != run_dir.resolve():
        raise RuntimeError('Predecessor Notebook has not exported its completed control record')
    histories = list(run_dir.glob('checkpoints/*/epoch_metrics.json'))
    if len(histories) != 1:
        raise RuntimeError('Expected one complete predecessor epoch history')
    cp = histories[0].parent
    history = read(histories[0])
    if len(history) != 1 or int(history[0]['epoch']) != 1:
        raise RuntimeError('Predecessor must have exactly one completed joint epoch')
    row = history[0]
    if int(row.get('Val_Images', -1)) != 268 or int(row.get('Val_TagRows', -1)) != 6700:
        raise RuntimeError('Predecessor full validation missing')
    for key in ('Val_Avg_Attr_QWK', 'Val_Image_Total_SROCC', 'Val_Selection_Score'):
        if not math.isfinite(float(row.get(key, float('nan')))):
            raise RuntimeError('Predecessor selection metrics missing')
    for name in ('grounded_two_pass_heads.pt', 'trainer_state.pt', 'adapter_config.json', 'adapter_model.safetensors'):
        if not (cp / 'last' / name).is_file():
            raise RuntimeError('Predecessor complete joint last missing: ' + name)
    for name, count in (('val_scores_epoch1.jsonl', 268), ('val_tag_predictions_epoch1.jsonl', 6700)):
        with (cp / name).open() as stream:
            if sum(bool(line.strip()) for line in stream) != count:
                raise RuntimeError('Predecessor prediction count mismatch: ' + name)
    if not (cp / 'visual4_vs_joint1_metrics.csv').is_file():
        raise RuntimeError('Predecessor comparison CSV missing')
    audit = read(cp / 'sgin_freeze_audit.json')
    if audit['trainable_sgin_parameters'] != 0 or len(audit['epochs']) != 1:
        raise RuntimeError('Predecessor freeze audit incomplete')
    if not audit['epochs'][0]['unchanged'] or audit['epochs'][0]['after_sha256'] != audit['before_sha256']:
        raise RuntimeError('Frozen predecessor SGIN changed')
    migration = read(cp / 'visual_stage_transfer.json')
    if migration['parent_visual_epoch'] != 4 or migration['restored_visual_optimizer_states'] != 59:
        raise RuntimeError('Wrong visual parent migration')
    swa = read(cp / 'swanlab_status.json')
    if swa.get('mode') != 'online' or not swa.get('url'):
        raise RuntimeError('Predecessor online SwanLab evidence missing')
    return {'checkpoint': str(cp / 'last'), 'metrics': row, 'sgin_sha256': audit['before_sha256']}


def wait_for_completion(record, manifest, poll_seconds=15, timeout_hours=24):
    deadline = time.monotonic() + timeout_hours * 3600
    last_print = -float('inf')
    while True:
        state = run_status(PARENT_RUN / 'run.json')
        latest = active_run(ROOT)
        if not latest or Path(latest['manifest']).resolve() != (PARENT_RUN / 'run.json').resolve():
            raise RuntimeError('Another training task was inserted; queue stopped')
        if state['state'] in ('failed', 'stopped', 'exited_without_result') or state.get('stop_requested'):
            raise RuntimeError('Predecessor failed/interrupted; queue stopped')
        record.update(state='waiting', predecessor_state=state['state'],
                      heartbeat_at=dt.datetime.now(dt.timezone.utc).isoformat())
        _write(manifest, record)
        if state['state'] == 'completed':
            if state.get('exit_code') != 0:
                raise RuntimeError('Predecessor exit code is not zero')
            control = read(PARENT_CONTROL)
            if control.get('state') == 'completed':
                return validate_completed(PARENT_RUN, PARENT_CONTROL)
            if control.get('state') in ('failed', 'stopped'):
                raise RuntimeError('Predecessor Notebook failed during final export')
        if time.monotonic() >= deadline:
            raise TimeoutError('Predecessor not ready in 24h; no continuation launched')
        if time.monotonic() - last_print >= 60:
            print('等待当前联合epoch1成功结束；随后完整续训epoch2—5（追加4轮），尚未启动后续训练。', flush=True)
            last_print = time.monotonic()
        time.sleep(poll_seconds)


def resume_preflight(source, python, directory):
    check_version(source)
    check_version(PARENT_SOURCE)
    for root in (ROOT, Path('/workspace/runs/description21')):
        ensure_idle(root)
    if shutil.disk_usage(ROOT).free < 25 * 1024 ** 3:
        raise RuntimeError('Need 25 GiB for per-epoch joint archives')
    verify_online_login(python)
    command = build_command(Path(source), str(python), {**options(), 'check-resume-only': True})
    process = subprocess.run(command, cwd=source, capture_output=True, text=True, timeout=180)
    (Path(directory) / 'resume_preflight.log').write_text(process.stdout + process.stderr)
    if process.returncode:
        raise RuntimeError('Joint resume preflight failed; see resume_preflight.log')
    lines = [x for x in process.stdout.splitlines() if x.startswith('[ResumeCheck] ')]
    if len(lines) != 1:
        raise RuntimeError('Resume preflight evidence missing')
    report = json.loads(lines[0].removeprefix('[ResumeCheck] '))
    if (report['completed_epoch'], report['next_epoch'], report['target_epoch'], report['global_step']) != (1, 2, 5, 67):
        raise RuntimeError('Wrong joint epoch boundary')
    if report['option_changes'] or report['legacy_rng_missing']:
        raise RuntimeError('Joint continuation must preserve configuration and full RNG')
    if (not report['data_loader_state_saved'] or report['optimizer_states'] < 59
            or report['scheduler_total_steps'] != 67 or report['scheduler_warmup_steps'] != 0):
        raise RuntimeError('Joint loader/optimizer/original constant schedule evidence missing')
    _write(Path(directory) / 'resume_preflight.json', report)
    print('[ResumeQueueCheck] ' + json.dumps(report), flush=True)
    return report


def run(source, python, poll_seconds=15):
    specification = plan(source)
    directory = ROOT / 'joint_continuation_queues/visual_epoch4_joint_to5_20261220'
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'queue.json'
    record = {**specification, 'state': 'waiting', 'execution_mode': 'notebook',
              'project_dir': str(source), 'created_at': dt.datetime.now(dt.timezone.utc).isoformat()}
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    try:
        audit = wait_for_completion(record, manifest, poll_seconds=poll_seconds)
        _write(directory / 'parent_audit.json', audit)
        resume_preflight(source, python, directory)
        record.update(state='running'); _write(manifest, record)
        status = start_training(Path(source), str(python), options(), ROOT,
            'visual_epoch4_qwen_joint_resume_to_e5_f0_s42', env=os.environ.copy(),
            require_swanlab=True, in_notebook=True)
        record.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
        return status
    except BaseException as error:
        record.update(state='stopped' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error_type=type(error).__name__, error=str(error))
        raise
    finally:
        _write(manifest, record)
