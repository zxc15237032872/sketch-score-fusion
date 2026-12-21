"""One-shot, full-state joint continuation from completed epoch5 through epoch10."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from ablation_experiments import ensure_idle
from experiment_runner import active_run, build_command, run_status, start_training, _write
from followup_epoch2_queue import verify_online_login
from visual_warmup_queue import check_version

ROOT = Path('/app/trained_models/description21')
PARENT_RUN = ROOT / 'visual_epoch4_qwen_joint_resume_to_e5_f0_s42_20261221_110857_8bab82'
PARENT_CP = PARENT_RUN / 'checkpoints/grounded_fold0_20261221_110917'
PARENT_SOURCE = Path('/workspace/experiment_versions/visual_qwen_joint_to5_v1_20261220/description21')
PARENT_COMMIT = '006643f32b6236668d5e29fc399abf182b8f951b'
PARENT_QUEUE = ROOT / 'joint_continuation_queues/visual_epoch4_joint_to5_20261220/queue.json'
CONTROL_DIR = ROOT / 'joint_continuation_queues/visual_epoch4_joint_to10_20261222'
REQUIRED_FILES = ('grounded_two_pass_heads.pt', 'trainer_state.pt', 'adapter_config.json',
                  'adapter_model.safetensors')


def read(path):
    return json.loads(Path(path).read_text())


def options():
    saved = dict(read(PARENT_RUN / 'run.json')['options'])
    return {**saved, 'resume-checkpoint': str(PARENT_CP / 'last'),
            'epochs': 10, 'archive-each-epoch': True}


def validate_parent():
    result = read(PARENT_RUN / 'result.json')
    queue = read(PARENT_QUEUE)
    if result.get('state') != 'completed' or result.get('exit_code') != 0:
        raise RuntimeError('Parent joint run did not finish successfully')
    if queue.get('state') != 'completed' or Path(queue.get('run_dir', '')) != PARENT_RUN:
        raise RuntimeError('Parent formal Notebook continuation did not complete')
    rows = read(PARENT_CP / 'epoch_metrics.json')
    if [int(r['epoch']) for r in rows] != list(range(1, 6)):
        raise RuntimeError('Expected exactly the completed joint epochs1-5')
    archives = {}
    for epoch, row in enumerate(rows, 1):
        if row.get('Val_Images') != 268 or row.get('Val_TagRows') != 6700:
            raise RuntimeError('Parent full validation is incomplete')
        score = row['Val_Avg_Attr_QWK'] + row['Val_Image_Total_SROCC']
        if not math.isfinite(score) or abs(score-row['Val_Selection_Score']) > 1e-12:
            raise RuntimeError('Parent selection rule is inconsistent')
        for prefix, count in [('val_scores', 268), ('val_tag_predictions', 6700)]:
            with (PARENT_CP / f'{prefix}_epoch{epoch}.jsonl').open() as stream:
                if sum(bool(line.strip()) for line in stream) != count:
                    raise RuntimeError('Parent prediction count mismatch')
        archive = PARENT_CP / f'epoch{epoch}'
        for filename in REQUIRED_FILES:
            if not (archive / filename).is_file() or not (archive / filename).stat().st_size:
                raise RuntimeError('Missing full inherited checkpoint: ' + str(archive / filename))
        archives[str(epoch)] = str(archive)
    for filename in REQUIRED_FILES:
        if not (PARENT_CP / 'last' / filename).is_file():
            raise RuntimeError('Parent last is incomplete')
    best = read(PARENT_CP / 'best_selection.json')
    if best['epoch'] != 5 or best['score'] != max(r['Val_Selection_Score'] for r in rows):
        raise RuntimeError('Expected the retained epoch5 joint best')
    audit = read(PARENT_CP / 'sgin_freeze_audit.json')
    if audit['trainable_sgin_parameters'] != 0:
        raise RuntimeError('Parent SGIN was not fully frozen')
    by_epoch = {int(r['epoch']): r for r in audit['epochs']}
    for epoch in range(2, 6):
        row = by_epoch[epoch]
        if not row['unchanged'] or row['after_sha256'] != audit['before_sha256']:
            raise RuntimeError('Parent frozen SGIN changed')
    transfer = read(PARENT_CP / 'visual_stage_transfer.json')
    if (transfer['parent_visual_epoch'] != 4 or not transfer['query_embeddings_equal']
            or transfer['restored_visual_optimizer_states'] != 59):
        raise RuntimeError('Parent visual-stage provenance is inconsistent')
    swanlab = read(PARENT_CP / 'swanlab_status.json')
    if swanlab.get('mode') != 'online' or not swanlab.get('url'):
        raise RuntimeError('Parent online SwanLab evidence missing')
    if not (PARENT_CP / 'joint_epochs1_5_metrics.csv').is_file():
        raise RuntimeError('Parent epoch table is missing')
    return {'parent_checkpoint': str(PARENT_CP / 'last'), 'parent_metrics': rows[-1],
            'inherited_epoch_archives': archives, 'frozen_sgin_sha256': audit['before_sha256']}


def plan(source):
    source = Path(source)
    current = check_version(source)
    old = check_version(PARENT_SOURCE)
    if old['commit'] != PARENT_COMMIT:
        raise RuntimeError('Parent immutable source commit differs')
    permitted = {'visual_to_qwen.py', 'train_two_pass_grounded.py', 'test_joint_to_epoch5_queue.py'}
    for name, digest in old['source_sha256'].items():
        if name in permitted:
            continue
        if current['source_sha256'].get(name) != digest:
            raise RuntimeError('Unrelated training source changed: ' + name)
    latest = active_run(ROOT)
    if not latest or Path(latest['manifest']).resolve() != (PARENT_RUN / 'run.json').resolve():
        raise RuntimeError('Another training task was inserted')
    for root in (ROOT, Path('/workspace/runs/description21')):
        ensure_idle(root)
    parent = validate_parent()
    checkpoint_bytes = sum(p.stat().st_size for p in (PARENT_CP / 'last').rglob('*') if p.is_file())
    required = max(25 * 1024**3, 9 * checkpoint_bytes + 2 * 1024**3)
    free = shutil.disk_usage(ROOT).free
    if free < required:
        raise RuntimeError(f'Insufficient free space for retained checkpoints: {free}/{required}')
    return {'source_commit': current['commit'], 'parent_source_commit': old['commit'],
            'parent_checkpoint': parent['parent_checkpoint'], 'inherited_joint_epochs': list(range(1, 6)),
            'new_joint_epochs': list(range(6, 11)), 'target_joint_epoch': 10,
            'free_gib': free / 1024**3, 'required_gib': required / 1024**3}


def resume_preflight(source, python, directory):
    verify_online_login(python)
    command = build_command(Path(source), str(python), {**options(), 'check-resume-only': True})
    process = subprocess.run(command, cwd=source, capture_output=True, text=True, timeout=180)
    (Path(directory) / 'resume_preflight.log').write_text(process.stdout + process.stderr)
    if process.returncode:
        raise RuntimeError('Full-state epoch5 resume preflight failed')
    lines = [line for line in process.stdout.splitlines() if line.startswith('[ResumeCheck] ')]
    if len(lines) != 1:
        raise RuntimeError('Resume preflight evidence missing')
    report = json.loads(lines[0].removeprefix('[ResumeCheck] '))
    if tuple(report[k] for k in ('completed_epoch', 'next_epoch', 'target_epoch', 'global_step')) != (5, 6, 10, 335):
        raise RuntimeError('Wrong continuation epoch boundary')
    if report['option_changes'] or report['legacy_rng_missing'] or not report['data_loader_state_saved']:
        raise RuntimeError('Continuation must preserve options and complete random state')
    if (report['optimizer_states'] != 816 or report['scheduler_total_steps'] != 67
            or report['scheduler_warmup_steps'] != 0):
        raise RuntimeError('Parent optimizer or original constant schedule is incomplete')
    _write(Path(directory) / 'resume_preflight.json', report)
    print('[Joint10ResumeCheck] ' + json.dumps(report), flush=True)
    return report


def run(source, python):
    specification = plan(source)
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    control = CONTROL_DIR / 'control.json'
    record = {**specification, 'state': 'preflight', 'execution_mode': 'notebook',
              'created_at': dt.datetime.now(dt.timezone.utc).isoformat()}
    with control.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    try:
        parent = validate_parent()
        _write(CONTROL_DIR / 'parent_audit.json', parent)
        resume_preflight(source, python, CONTROL_DIR)
        record['state'] = 'running'; _write(control, record)
        status = start_training(Path(source), str(python), options(), ROOT,
                                'visual_epoch4_qwen_joint_resume_to_e10_f0_s42',
                                env=os.environ.copy(), require_swanlab=True, in_notebook=True)
        record.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
        return status
    except BaseException as error:
        record.update(state='stopped' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error_type=type(error).__name__, error=str(error))
        raise
    finally:
        _write(control, record)
