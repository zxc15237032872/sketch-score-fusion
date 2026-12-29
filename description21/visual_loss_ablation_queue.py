"""One-shot Notebook queue: two loss ablations, independently from visual epoch4."""
import datetime as dt
import json
import os
from pathlib import Path
import shutil

from ablation_experiments import ensure_idle
from checkpoint_selection import SELECTION_RULE, best_epoch
from experiment_runner import _write, active_run, build_command, run_foreground, start_training
from followup_epoch2_queue import verify_online_login
from visual_warmup_queue import check_version
from visual_loss_ablation import VARIANTS
import visual_ablation_queue as bridges

ROOT = bridges.ROOT
PARENT = bridges.PARENT
MAX_EPOCHS = 5
DIRECTORY = ROOT / 'ablation_suites/visual4_losses_to5_20261229'
BRIDGE_SUITE = bridges.DIRECTORY
BASE_SOURCE = Path('/workspace/experiment_versions/visual4_ablation_v1_20261222/description21')
BASE_COMMIT = 'bd78469ba33ab87c9081d152b6f4c228645bc0e0'


def options(variant, parent=None):
    if variant not in VARIANTS:
        raise ValueError('Only the two authorized loss ablations are allowed')
    values = dict(bridges.read(bridges.INITIAL / 'run.json')['options'])
    for key in ('output-dir', 'swanlab-name', 'resume-checkpoint'):
        values.pop(key, None)
    text, tag = VARIANTS[variant]
    values.update({'epochs': 1 if parent is None else MAX_EPOCHS, 'archive-each-epoch': True,
                   'visual-loss-ablation': variant, 'lambda-text': text, 'lambda-tag': tag,
                   'disable-language-feedback': False, 'disable-visual-bridge': False})
    if parent is not None:
        values['resume-checkpoint'] = str(parent)
    return values


def check_space():
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 25:
        raise RuntimeError('Need 25 GiB for two five-epoch archives; no old weights deleted')
    return free


def assert_latest(expected):
    current = active_run(ROOT)
    if not current or Path(current['run_dir']).resolve() != Path(expected).resolve():
        raise RuntimeError('Another training task was inserted; stop loss-ablation queue')
    for root in (ROOT, Path('/workspace/runs/description21')):
        ensure_idle(root)


def plan(source):
    version = check_version(source)
    old = check_version(BASE_SOURCE)
    if old['commit'] != BASE_COMMIT:
        raise RuntimeError('Bridge reference source commit changed')
    changed = {'train_two_pass_grounded.py', 'visual_to_qwen.py', 'training_resume.py',
               'experiment_results.py', 'visual_ablation_queue.py'}
    for name, digest in old['source_sha256'].items():
        if name not in changed and version['source_sha256'].get(name) != digest:
            raise RuntimeError('Unrelated common implementation changed: ' + name)
    previous = bridges.read(BRIDGE_SUITE / 'queue.json')
    if previous['state'] != 'completed' or [x['name'] for x in previous['experiments']] != ['no_A','no_B','no_AB']:
        raise RuntimeError('Previous three bridge ablations must already be complete')
    for arm in previous['experiments']:
        if arm['state'] != 'completed':
            raise RuntimeError('Bridge ablation is incomplete')
        bridges.validate_completed(arm['validation']['run_dir'], 10, arm['name'])
    expected = previous['experiments'][-1]['validation']['run_dir']
    assert_latest(expected)
    reference = bridges.validate_completed(bridges.REFERENCE, 10)
    if reference['best_epoch'] != 5:
        raise RuntimeError('Full reference best must remain joint epoch5')
    return {'source_commit': version['commit'], 'variants': list(VARIANTS), 'expected_latest': expected,
            'reference': reference, 'parent_visual_checkpoint': str(PARENT), 'free_gib': check_space(),
            'selection_rule': SELECTION_RULE, 'joint_epochs_per_variant': MAX_EPOCHS, 'execution_mode': 'notebook',
            'bridge_references': [{'name': x['name'], **x['validation']} for x in previous['experiments']],
            'comparison_window': 'joint epochs1-5 for all arms; original ten-epoch histories untouched',
            'scope': 'remove one joint-stage loss only; visual4 supervision/Adam states retained',
            'schedule': 'joint1 then own full-state joint2-5, constant67/warmup0'}


def validate_completed(run, target, variant):
    info = bridges.validate_completed(run, target, new_epoch_start=1 if target == 1 else 2)
    cp = Path(info['checkpoint_root'])
    configuration = bridges.read(cp / 'run_config.json')
    report = bridges.read(cp / 'visual_stage_transfer.json')
    audit = bridges.read(cp / 'visual_loss_ablation_audit.json')
    text, tag = VARIANTS[variant]
    if (configuration.get('visual_loss_ablation') != variant or report.get('visual_loss_ablation') != variant
            or configuration['lambda_text'] != text or configuration['lambda_tag'] != tag
            or configuration['disable_language_feedback'] or configuration['disable_visual_bridge']
            or configuration['score_gradient_mode'] != 'replay'):
        raise RuntimeError('Loss ablation configuration/lineage differs from declared arm')
    expected = list(range(1 if target == 1 else 2, target + 1))
    if audit['variant'] != variant or [x['epoch'] for x in audit['epochs']] != expected:
        raise RuntimeError('Loss audit epoch coverage mismatch')
    for row in audit['epochs']:
        if not row['weighted_loss_verified'] or not all(x > 0 for x in row['forward_calls_cumulative'].values()):
            raise RuntimeError('Loss/bridge execution audit failed')
        key = 'loss_text_weighted' if variant == 'no_text_ce' else 'loss_tag_bce_weighted'
        if row[key] != 0.:
            raise RuntimeError('Removed loss has nonzero effective contribution')
    for epoch in range(1, target + 1):
        for filename in bridges.FILES:
            if not (cp / f'epoch{epoch}' / filename).is_file():
                raise RuntimeError('Missing complete per-epoch checkpoint')
    if target == MAX_EPOCHS:
        resume = bridges.read(cp / 'resume_manifest.json')
        if (tuple(resume[k] for k in ('completed_epoch','next_epoch','target_epoch','global_step')) != (1,2,MAX_EPOCHS,67)
                or resume['option_changes'] or not resume.get('rng_restored')):
            raise RuntimeError('Within-arm full-state continuation was reset or changed')
    return info


def export_results(directory, record):
    completed = [('Full', record['reference'])]
    completed += [(x['name'], x) for x in record.get('bridge_references', [])]
    completed += [(x['name'], x['validation']) for x in record['experiments'] if x['state']=='completed']
    selected, fixed, all_rows = [], [], []
    for name, info in completed:
        cp = Path(info['checkpoint_root'])
        history = [r for r in bridges.read(cp/'epoch_metrics.json') if int(r['epoch'])<=MAX_EPOCHS]
        if [int(r['epoch']) for r in history] != list(range(1,MAX_EPOCHS+1)):
            raise RuntimeError('Incomplete common five-epoch comparison window')
        common = {'experiment': name, 'checkpoint_root': str(cp), 'swanlab_url': info['swanlab_url'],
                  'comparison_window': 'joint1-5'}
        winner = best_epoch(history)
        selected.append({**common, **winner, 'checkpoint': str(cp/f"epoch{int(winner['epoch'])}")})
        fixed.append({**common, **history[-1], 'checkpoint': str(cp/f'epoch{MAX_EPOCHS}')})
        all_rows.extend({**common, **r} for r in history)
    bridges.write_csv(directory/'score_best_comparison.csv',selected)
    bridges.write_csv(directory/'fixed_epoch5_comparison.csv',fixed)
    bridges.write_csv(directory/'all_epoch_metrics.csv',all_rows)


def run(source, python):
    source = Path(source)
    specification = plan(source)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = DIRECTORY / 'queue.json'
    record = {**specification, 'state': 'preflight', 'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'experiments': [{'name': name, 'state': 'pending', 'stages': []} for name in VARIANTS]}
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2)
    stage = experiment = None
    try:
        verify_online_login(python)
        run_foreground([str(python), '-u', str(source / 'audit_visual_qwen_parent.py'),
                        '--checkpoint', str(PARENT), '--output', str(DIRECTORY / 'visual_parent_replay.json')], source)
        expected = specification['expected_latest']
        record['state'] = 'running'; _write(manifest, record)
        export_results(DIRECTORY, record)
        for experiment in record['experiments']:
            variant = experiment['name']; experiment['state'] = 'running'; parent = None
            for target in (1, MAX_EPOCHS):
                assert_latest(expected); check_version(source); check_version(BASE_SOURCE); check_space()
                if parent:
                    # Same common optimizer/RNG checks, using this arm's own options.
                    import subprocess
                    command = build_command(source, str(python), {**options(variant, parent), 'check-resume-only': True})
                    result = subprocess.run(command, cwd=source, capture_output=True, text=True, timeout=180)
                    (DIRECTORY / f'{variant}_resume_preflight.log').write_text(result.stdout + result.stderr)
                    reports = [json.loads(line.removeprefix('[ResumeCheck] ')) for line in result.stdout.splitlines()
                               if line.startswith('[ResumeCheck] ')]
                    if result.returncode or len(reports) != 1:
                        raise RuntimeError('Within-arm resume preflight failed')
                    proof = reports[0]
                    if (tuple(proof[k] for k in ('completed_epoch','next_epoch','target_epoch','global_step')) != (1,2,MAX_EPOCHS,67)
                            or proof['option_changes'] or proof['legacy_rng_missing']
                            or not proof['data_loader_state_saved'] or proof['optimizer_states'] < 59
                            or proof['scheduler_total_steps'] != 67 or proof['scheduler_warmup_steps']):
                        raise RuntimeError('Incomplete within-arm Adam/scheduler/RNG/loader restoration')
                    _write(DIRECTORY / f'{variant}_resume_preflight.json', proof)
                    print('[LossAblationResumeCheck] ' + json.dumps(proof), flush=True)
                else:
                    run_foreground(build_command(source, str(python), {**options(variant),
                                   'check-training-protocol-only': True}), source)
                stage = {'target_epoch': target, 'state': 'running'}
                experiment['stages'].append(stage); record['current_experiment'] = variant; _write(manifest, record)
                label = f'visual4_loss_{variant}_f0_s42_' + ('joint1' if target == 1 else f'resume_to_e{MAX_EPOCHS}')
                status = start_training(source, str(python), options(variant, parent), ROOT, label,
                                        env=os.environ.copy(), require_swanlab=True, in_notebook=True)
                stage.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
                _write(manifest, record)
                info = validate_completed(status['run_dir'], target, variant)
                _write(DIRECTORY / f'{variant}_epoch{target}_completion.json', info)
                expected = status['run_dir']; parent = Path(info['last'])
            experiment.update(state='completed', validation=info)
            export_results(DIRECTORY, record); _write(manifest, record)
        record['state'] = 'completed'
        return record
    except BaseException as error:
        state = 'stopped' if isinstance(error, KeyboardInterrupt) else 'failed'
        record.update(state=state, error_type=type(error).__name__, error=str(error))
        if experiment is not None and experiment['state'] != 'completed': experiment['state'] = state
        if stage is not None and stage['state'] == 'running': stage['state'] = state
        raise
    finally:
        _write(manifest, record)
