"""One-shot Notebook queue: no_A -> no_B -> no_AB, each its own joint epochs1-10."""
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from ablation_experiments import ensure_idle
from checkpoint_selection import best_epoch, SELECTION_RULE, selection_score
from experiment_runner import _write, active_run, build_command, run_foreground, start_training
from followup_epoch2_queue import verify_online_login
from visual_qwen_stage import PARENT
from visual_warmup_queue import check_version

ROOT = Path('/app/trained_models/description21')
REFERENCE = ROOT / 'visual_epoch4_qwen_joint_resume_to_e10_f0_s42_20261222_004424_5eb14a'
INITIAL = ROOT / 'visual_epoch4_qwen_joint_stage1_f0_s42_20261220_205337_b5bf6b'
REFERENCE_SOURCE = Path('/workspace/experiment_versions/visual_qwen_joint_to10_v1_20261222/description21')
REFERENCE_COMMIT = 'c0090579cab6ad607b4a702d0f29523d766a147d'
DIRECTORY = ROOT / 'ablation_suites/visual4_bridges_to10_20261222'
VARIANTS = ('no_A', 'no_B', 'no_AB')
FILES = ('grounded_two_pass_heads.pt', 'trainer_state.pt', 'adapter_config.json', 'adapter_model.safetensors')


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint_root(run):
    paths = list(Path(run).glob('checkpoints/*/epoch_metrics.json'))
    if len(paths) != 1:
        raise RuntimeError('Expected exactly one complete epoch history: ' + str(run))
    return paths[0].parent


def options(variant, parent=None):
    if variant not in VARIANTS:
        raise ValueError('Only the three authorized bridge ablations are allowed')
    saved = dict(read(INITIAL / 'run.json')['options'])
    for key in ('output-dir', 'swanlab-name', 'resume-checkpoint'):
        saved.pop(key, None)
    saved.update({'epochs': 1 if parent is None else 10, 'archive-each-epoch': True,
                  'visual-ablation': variant, 'disable-language-feedback': variant in ('no_A', 'no_AB'),
                  'disable-visual-bridge': variant in ('no_B', 'no_AB')})
    if parent is not None:
        saved['resume-checkpoint'] = str(parent)
    return saved


def assert_latest(expected):
    current = active_run(ROOT)
    if not current or Path(current['run_dir']).resolve() != Path(expected).resolve():
        raise RuntimeError('Another training task was inserted; stop the ablation queue')
    for root in (ROOT, Path('/workspace/runs/description21')):
        ensure_idle(root)


def check_space():
    free = shutil.disk_usage(ROOT).free
    if free < 65 * 1024**3:
        raise RuntimeError('Need 65 GiB free for three ten-epoch complete archives; no old files deleted')
    return free / 1024**3


def validate_completed(run, target, variant=None, *, new_epoch_start=None):
    run = Path(run)
    result = read(run / 'result.json')
    if result.get('state') != 'completed' or result.get('exit_code') != 0:
        raise RuntimeError('Preceding stage failed or was interrupted')
    cp = checkpoint_root(run)
    rows = read(cp / 'epoch_metrics.json')
    if [int(r['epoch']) for r in rows] != list(range(1, target + 1)):
        raise RuntimeError('Incomplete or duplicated epoch history')
    for r in rows:
        if r.get('Val_Images') != 268 or r.get('Val_TagRows') != 6700 or selection_score(r) is None:
            raise RuntimeError('Incomplete full-fold validation')
        if not math.isclose(selection_score(r), r['Val_Selection_Score'], abs_tol=1e-12):
            raise RuntimeError('Selection rule mismatch')
        epoch = int(r['epoch'])
        for prefix, expected in (('val_scores', 268), ('val_tag_predictions', 6700)):
            with (cp / f'{prefix}_epoch{epoch}.jsonl').open() as stream:
                if sum(bool(line.strip()) for line in stream) != expected:
                    raise RuntimeError('Prediction row count mismatch')
        # Full reference has its earlier epochs in the immutable predecessor.
        if variant:
            for filename in FILES:
                p = cp / f'epoch{epoch}' / filename
                if not p.is_file() or not p.stat().st_size:
                    raise RuntimeError('Missing complete per-epoch checkpoint: ' + str(p))
    for label in ('last', 'best'):
        for filename in FILES:
            if not (cp / label / filename).is_file():
                raise RuntimeError('Missing full joint checkpoint')
    selection = read(cp / 'best_selection.json')
    winner = best_epoch(rows)
    if selection['epoch'] != int(winner['epoch']) or abs(selection['score']-selection_score(winner)) > 1e-12:
        raise RuntimeError('Best epoch does not obey the common selection rule')
    config = read(cp / 'run_config.json')
    transfer = read(cp / 'visual_stage_transfer.json')
    if (Path(transfer['parent_checkpoint']).resolve() != PARENT.resolve()
            or not transfer['query_embeddings_equal'] or transfer['restored_visual_optimizer_states'] != 59):
        raise RuntimeError('Visual epoch4 transfer provenance mismatch')
    freeze = read(cp / 'sgin_freeze_audit.json')
    if freeze['trainable_sgin_parameters'] or any(not r['unchanged'] for r in freeze['epochs']):
        raise RuntimeError('Frozen SGIN changed')
    start = new_epoch_start if new_epoch_start is not None else (1 if target == 1 else (2 if variant else 6))
    if [int(r['epoch']) for r in freeze['epochs']] != list(range(start, target + 1)):
        raise RuntimeError('Freeze audit epoch coverage mismatch')
    swanlab = read(cp / 'swanlab_status.json')
    if swanlab.get('mode') != 'online' or swanlab.get('state') != 'finished' or not swanlab.get('url'):
        raise RuntimeError('Completed online SwanLab evidence missing')
    if variant:
        if config.get('visual_ablation') != variant or transfer.get('visual_ablation') != variant:
            raise RuntimeError('Wrong ablation lineage')
        audit = read(cp / 'visual_ablation_audit.json')
        if audit['variant'] != variant or [r['epoch'] for r in audit['epochs']] != list(range(start,target+1)):
            raise RuntimeError('Bridge execution audit is incomplete')
        if any(not r['disabled_unchanged'] for r in audit['epochs']):
            raise RuntimeError('Disabled bridge changed')
        for row in rows:
            if variant in ('no_A', 'no_AB'):
                parent = transfer['parent_visual_metrics']
                for key in ('Val_Avg_Attr_QWK','Val_Image_Total_SROCC','Val_Image_Total_RMSE'):
                    if abs(row[key]-parent[key]) > 1e-5:
                        raise RuntimeError('No-A final scoring differs from frozen visual parent: '+key)
        if target == 10:
            resume = read(cp / 'resume_manifest.json')
            if (resume['completed_epoch'],resume['next_epoch'],resume['target_epoch'],resume['global_step']) != (1,2,10,67):
                raise RuntimeError('Wrong within-arm continuation boundary')
            if resume['option_changes'] or not resume.get('rng_restored'):
                raise RuntimeError('Within-arm configuration or RNG was reset')
    return {'run_dir': str(run), 'checkpoint_root': str(cp), 'last': str(cp/'last'),
            'best': str(cp/'best'), 'best_epoch': int(winner['epoch']), 'swanlab_url': swanlab['url']}


def plan(source):
    current = check_version(source)
    old = check_version(REFERENCE_SOURCE)
    if old['commit'] != REFERENCE_COMMIT:
        raise RuntimeError('Reference immutable source changed')
    allowed = {'train_two_pass_grounded.py','visual_to_qwen.py','training_resume.py','experiment_results.py'}
    for name, digest in old['source_sha256'].items():
        if name not in allowed and current['source_sha256'].get(name) != digest:
            raise RuntimeError('Unrelated training implementation changed: ' + name)
    assert_latest(REFERENCE)
    reference = validate_completed(REFERENCE, 10)
    if reference['best_epoch'] != 5:
        raise RuntimeError('Unexpected completed full reference')
    return {'source_commit': current['commit'], 'variants': list(VARIANTS),
            'parent_visual_checkpoint': str(PARENT), 'joint_epochs_per_variant': 10,
            'selection_rule': SELECTION_RULE, 'reference': reference,
            'free_gib': check_space(), 'execution_mode': 'notebook',
            'stage_schedule': 'joint1 then full-state joint2-10; constant67/warmup0 retained'}


def resume_preflight(source, python, variant, parent, directory):
    command = build_command(source, python, {**options(variant,parent), 'check-resume-only':True})
    p = subprocess.run(command, cwd=source, capture_output=True, text=True, timeout=180)
    (directory / f'{variant}_resume_preflight.log').write_text(p.stdout+p.stderr)
    reports = [json.loads(x.removeprefix('[ResumeCheck] ')) for x in p.stdout.splitlines() if x.startswith('[ResumeCheck] ')]
    if p.returncode or len(reports) != 1:
        raise RuntimeError('Full-state within-arm resume preflight failed')
    r = reports[0]
    if tuple(r[k] for k in ('completed_epoch','next_epoch','target_epoch','global_step')) != (1,2,10,67):
        raise RuntimeError('Wrong within-arm resume boundary')
    if (r['option_changes'] or r['legacy_rng_missing'] or not r['data_loader_state_saved']
            or r['optimizer_states'] < 59 or r['scheduler_total_steps'] != 67 or r['scheduler_warmup_steps']):
        raise RuntimeError('Incomplete optimizer/schedule/random-state restoration')
    _write(directory / f'{variant}_resume_preflight.json', r)
    print('[AblationResumeCheck] '+json.dumps(r), flush=True)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix('.tmp')
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(temporary,path)


def export_results(directory, record):
    completed = [('Full',record['reference'])] + [(x['name'],x['validation']) for x in record['experiments'] if x['state']=='completed']
    best, fixed, all_rows = [], [], []
    for name, info in completed:
        cp=Path(info['checkpoint_root']);history=read(cp/'epoch_metrics.json')
        common={'experiment':name,'checkpoint_root':str(cp),'swanlab_url':info['swanlab_url']}
        best.append({**common,**best_epoch(history),'checkpoint':str(cp/'best')})
        fixed.append({**common,**history[-1],'checkpoint':str(cp/'last')})
        all_rows.extend({**common,**row} for row in history)
    write_csv(directory/'score_best_comparison.csv',best)
    write_csv(directory/'fixed_epoch10_comparison.csv',fixed)
    write_csv(directory/'all_epoch_metrics.csv',all_rows)


def run(source, python):
    source = Path(source)
    specification = plan(source)
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    manifest = DIRECTORY/'queue.json'
    record={**specification,'state':'preflight','created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
            'experiments':[{'name':name,'state':'pending','stages':[]} for name in VARIANTS]}
    with manifest.open('x',encoding='utf-8') as stream:
        json.dump(record,stream,indent=2)
    stage = experiment = None
    try:
        verify_online_login(python)
        report=DIRECTORY/'visual_parent_replay.json'
        run_foreground([str(python),'-u',str(source/'audit_visual_qwen_parent.py'),
                        '--checkpoint',str(PARENT),'--output',str(report)],source)
        expected=REFERENCE
        record['state']='running';_write(manifest,record)
        export_results(DIRECTORY,record)
        for experiment in record['experiments']:
            variant=experiment['name'];experiment['state']='running'
            parent=None
            for target in (1,10):
                assert_latest(expected);check_version(source);check_version(REFERENCE_SOURCE);check_space()
                if parent:
                    resume_preflight(source,str(python),variant,parent,DIRECTORY)
                else:
                    run_foreground(build_command(source,str(python),{**options(variant),
                                   'check-training-protocol-only':True}),source)
                stage={'target_epoch':target,'state':'running'}
                experiment['stages'].append(stage);record['current_experiment']=variant;_write(manifest,record)
                label=f'visual4_ablation_{variant}_f0_s42_'+('joint1' if target==1 else 'resume_to_e10')
                status=start_training(source,str(python),options(variant,parent),ROOT,label,
                                      env=os.environ.copy(),require_swanlab=True,in_notebook=True)
                stage.update(state=status['state'],run_dir=status['run_dir'],manifest=status['manifest'])
                _write(manifest,record)
                info=validate_completed(status['run_dir'],target,variant)
                parent=Path(info['last']);expected=Path(status['run_dir'])
                _write(DIRECTORY/f'{variant}_epoch{target}_completion.json',info)
            experiment.update(state='completed',validation=info)
            export_results(DIRECTORY,record);_write(manifest,record)
        record['state']='completed'
        return record
    except BaseException as error:
        state='stopped' if isinstance(error,KeyboardInterrupt) else 'failed'
        record.update(state=state,error_type=type(error).__name__,error=str(error))
        if experiment is not None and experiment['state']!='completed':experiment['state']=state
        if stage is not None and stage['state']=='running':stage['state']=state
        raise
    finally:
        _write(manifest,record)
