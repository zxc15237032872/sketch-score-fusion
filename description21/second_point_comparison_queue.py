"""Notebook-owned serial Full epoch5 cases -> native Qwen zero-shot/LoRA5 baseline."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil

from ablation_experiments import ensure_idle
from experiment_runner import _write,active_run,build_command,run_foreground,start_training
from followup_epoch2_queue import verify_online_login
from visual_warmup_queue import check_version
from qwen_defect_baseline import ROOT,REFERENCE,KIND

DIRECTORY=ROOT/'comparison_suites/qwen_native_and_full5_20270101'
BASE_SOURCE=Path('/workspace/experiment_versions/visual4_loss_ablation_5epochs_v1_20261229/description21')
BASE_COMMIT='7469cbcce67e4938a4f84dca4ec2f01c5134c59a'
PREVIOUS=ROOT/'visual4_loss_no_tag_bce_f0_s42_resume_to_e5_20261230_154055_44881a'
STAGES=('full_epoch5_cases','qwen_native_baseline')


def read(path):return json.loads(Path(path).read_text())


def options(stage):
    if stage=='full_epoch5_cases':
        return {'checkpoint':str(REFERENCE/'epoch5'),'expected-epoch':5,'count':10,'seed':42,
                'max-new-tokens':128,'execution-mode':'notebook'}
    if stage=='qwen_native_baseline':
        return {'epochs':5,'fold':0,'seed':42,'gradient-accumulation-steps':16,'tag-micro-batch-size':4,
                'lr':8e-5,'weight-decay':.01,'lora-rank':64,'lora-dropout':.05,
                'swanlab-project':'two_pass_collaborative'}
    raise ValueError('Unknown comparison stage')


def entrypoint(stage):
    return {'full_epoch5_cases':'infer_selected_checkpoint_cases.py',
            'qwen_native_baseline':'train_qwen_defect_baseline.py'}[stage]


def assert_idle(expected):
    current=active_run(ROOT)
    if not current or Path(current['run_dir']).resolve()!=Path(expected).resolve():
        raise RuntimeError('Another task was inserted; stop rather than run over it')
    for root in (ROOT,Path('/workspace/runs/description21')):ensure_idle(root)


def resources():
    free=shutil.disk_usage(ROOT).free/2**30
    if free<25:raise RuntimeError('Need 25 GiB free for full five-epoch LoRA archives; no files deleted')
    return free


def case_setup_repair_plan(failed_run):
    """Explicitly reviewed repair of the known pre-inference compatibility error.

    Preserve the stopped queue; never infer a retry from an arbitrary failure.
    This creates a separate one-shot queue, and does not resume or repeat a
    trained epoch. The caller must explicitly pass the failed run directory.
    """
    import hashlib
    failed_run=Path(failed_run).resolve()
    if failed_run.parent!=ROOT.resolve():raise RuntimeError('Repair run must belong to this project')
    original=DIRECTORY/'queue.json';queue=read(original)
    if (queue.get('state')!='failed' or queue.get('source_commit')!='f7e678752609e5a5c15d5dfb83af2cf0dfe607fa'
            or [(r['name'],r['state']) for r in queue['experiments']]!=[
                ('full_epoch5_cases','failed'),('qwen_native_baseline','pending')]):
        raise RuntimeError('Only the stopped original case-setup attempt can be repaired here')
    final=read(failed_run/'result.json');status=read(failed_run/'checkpoints/status.json')
    manifest=read(failed_run/'run.json')
    if (final.get('state')!='failed' or final.get('exit_code')!=1 or status.get('state')!='failed'
            or status.get('completed_images')!=0 or status.get('completed_tags')!=0
            or status.get('error')!="'Namespace' object has no attribute 'visual_ablation'"
            or Path(status['checkpoint']).resolve()!=(REFERENCE/'epoch5').resolve()
            or Path(manifest['command'][2]).name!='infer_selected_checkpoint_cases.py'
            or (failed_run/'checkpoints/cases.json').exists()):
        raise RuntimeError('Repair is limited to the exact missing-argument error before any cases or training')
    return {'failed_run':str(failed_run),'stopped_queue':str(original),
            'stopped_queue_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),
            'case_setup_failure':status['error'],'images_previously_inferred':0,'training_epochs_repeated':0,
            'queue_directory':str(DIRECTORY.with_name('qwen_native_and_full5_case_compat_v2_20270101'))}


def plan(source,*,case_setup_repair=None):
    version=check_version(source);old=check_version(BASE_SOURCE)
    if old['commit']!=BASE_COMMIT:raise RuntimeError('Historical Full source changed')
    allowed={'experiment_runner.py','experiment_results.py','infer_epoch10_cases.py'}
    for name,digest in old['source_sha256'].items():
        if name not in allowed and version['source_sha256'].get(name)!=digest:
            raise RuntimeError('Unrelated fixed-model implementation changed: '+name)
    completed=read(ROOT/'ablation_suites/visual4_losses_to5_20261229/queue.json')
    if completed['state']!='completed':raise RuntimeError('Previous loss ablations are not complete')
    result=read(PREVIOUS/'result.json')
    if result['state']!='completed' or result['exit_code']!=0:raise RuntimeError('Previous last run failed')
    repair=case_setup_repair_plan(case_setup_repair) if case_setup_repair is not None else None
    expected=Path(repair['failed_run']) if repair else PREVIOUS
    assert_idle(expected)
    selected=read(REFERENCE/'best_selection.json')
    if selected['epoch']!=5:raise RuntimeError('Fixed Full reference must remain epoch5')
    for filename in ('grounded_two_pass_heads.pt','trainer_state.pt','adapter_model.safetensors','adapter_config.json'):
        if not (REFERENCE/'epoch5'/filename).is_file():raise RuntimeError('Complete Full epoch5 missing')
    return {'source_commit':version['commit'],'stages':list(STAGES),'expected_latest':str(expected),
            'queue_directory':repair['queue_directory'] if repair else str(DIRECTORY),
            'case_setup_repair':repair,
            'full_checkpoint':str(REFERENCE/'epoch5'),'classification_training_epochs':5,
            'initial_evaluation_epoch':0,'classification_selection':'fixed_epoch5',
            'main_scoring_selection':'unchanged: average attribute QWK + total SROCC',
            'execution_mode':'notebook','free_gib':resources(),
            'first_point_scores':'historical five-fold means kept separate from Fold0 comparisons'}


def validate_cases(run):
    run=Path(run);result=read(run/'result.json');root=run/'checkpoints'
    if result['state']!='completed' or result['exit_code']!=0:raise RuntimeError('Case inference failed')
    status=read(root/'status.json');proof=read(root/'provenance.json');cases=read(root/'cases.json')
    if (status['state']!='completed' or status['completed_images']!=10 or status['completed_tags']!=250
            or proof['epoch']!=5 or proof['reference_text_used_as_input'] or proof['reference_scores_used_as_input']
            or proof['sgin_digest_before']!=proof['sgin_digest_after'] or len(cases)!=10):
        raise RuntimeError('Case provenance or complete coverage failed')
    if any(len(c['tags'])!=25 or c['saved_validation_total_difference']>.001 for c in cases):
        raise RuntimeError('Case Tag count or score replay failed')
    tracking=read(root/'swanlab_status.json')
    if tracking.get('mode')!='online' or tracking.get('state')!='finished':raise RuntimeError('Cases SwanLab did not finish')
    if not (root/'epoch5_cases_data.zip').is_file():raise RuntimeError('Case archive missing')
    return {'run_dir':str(run),'case_directory':str(root),'images':10,'tags':250,
            'swanlab_url':tracking['url'],'qualitative_only':True}


def validate_native(run):
    run=Path(run);result=read(run/'result.json');files=list(run.glob('checkpoints/*/epoch_metrics.json'))
    if result['state']!='completed' or result['exit_code']!=0 or len(files)!=1:raise RuntimeError('Native Qwen baseline failed')
    root=files[0].parent;rows=read(files[0]);config=read(root/'run_config.json')
    if [int(r['epoch']) for r in rows]!=list(range(6)):raise RuntimeError('Need evaluation0 plus five training epochs')
    if config['training_kind']!=KIND or config['epochs']!=5 or config['selection_policy']!='fixed_epoch5':
        raise RuntimeError('Native baseline scope/selection changed')
    for r in rows:
        if r['Val_Images']!=268 or r['Val_TagRows']!=6700 or not math.isfinite(r['Val_Tag_F1']):
            raise RuntimeError('Incomplete defect validation')
        if any(key in r for key in ('Val_Avg_Attr_QWK','Val_Image_Total_SROCC','Val_Selection_Score')):
            raise RuntimeError('Classification baseline must not fabricate scoring outputs')
        epoch=int(r['epoch'])
        with (root/f'val_tag_predictions_epoch{epoch}.jsonl').open() as stream:
            if sum(bool(line.strip()) for line in stream)!=6700:raise RuntimeError('Incomplete prediction rows')
        if epoch:
            if r['Train_Optimizer_Steps']!=67 or r['Train_Images']!=1071:raise RuntimeError('Image-level optimization budget changed')
            for name in ('qwen_defect_state.pt','trainer_state.pt','adapter_model.safetensors','adapter_config.json'):
                if not (root/f'epoch{epoch}'/name).is_file():raise RuntimeError('Complete epoch archive missing')
    audit=read(root/'vision_freeze_audit.json')
    if not audit.get('unchanged') or audit['before']!=audit['after'] or len(audit['epochs'])!=5:
        raise RuntimeError('Native vision freeze audit incomplete')
    final=read(root/'training_status.json');tracking=read(root/'swanlab_status.json')
    if final.get('state')!='completed' or final['global_step']!=335:raise RuntimeError('Training did not finish all five epochs')
    if tracking.get('mode')!='online' or tracking.get('state')!='finished':raise RuntimeError('Native SwanLab did not finish')
    return {'run_dir':str(run),'checkpoint_root':str(root),'fixed_epoch':5,
            'zero_shot':rows[0],'epoch5':rows[-1],'swanlab_url':tracking['url']}


def export(directory,record):
    from visual_ablation_queue import write_csv
    native=next((s.get('validation') for s in record['experiments'] if s['name']=='qwen_native_baseline' and s['state']=='completed'),None)
    rows=[]
    reference=read(REFERENCE/'epoch_metrics.json')
    full=next(r for r in reference if int(r['epoch'])==5)
    keys=('Val_Tag_F1','Val_Tag_Macro_F1','Val_Tag_Macro_AP','Val_Tag_Macro_AUROC')
    rows.append({'method':'Full','epoch':5,'selection':'scoring-selected Full epoch5',**{k:full.get(k) for k in keys}})
    if native:
        for method,metrics in [('Qwen_zero_shot',native['zero_shot']),('Qwen_LoRA_fixed5',native['epoch5'])]:
            rows.append({'method':method,'epoch':int(metrics['epoch']),'selection':'predeclared fixed epoch',
                         **{k:metrics.get(k) for k in keys},'swanlab_url':native['swanlab_url']})
        initial=native['zero_shot']
        rows.append({'method':'train_label_prior','epoch':0,'selection':'training labels only',
                     **{k:initial.get(k.replace('Val_Tag','Val_TrainPrior_Tag')) for k in keys}})
    write_csv(directory/'defect_baseline_comparison.csv',rows)


def run(source,python,*,case_setup_repair=None):
    source=Path(source)
    specification=plan(source,case_setup_repair=case_setup_repair) if case_setup_repair is not None else plan(source)
    directory=Path(specification.get('queue_directory',DIRECTORY))
    directory.mkdir(parents=True,exist_ok=True);manifest=directory/'queue.json'
    record={**specification,'state':'preflight','created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
            'experiments':[{'name':name,'state':'pending'} for name in STAGES]}
    with manifest.open('x',encoding='utf-8') as stream:json.dump(record,stream,indent=2)
    current=None
    try:
        verify_online_login(python)
        run_foreground(build_command(source,str(python),{**options('qwen_native_baseline'),
            'check-data-only':True,'output-dir':str(directory/'data_check')},entrypoint=entrypoint('qwen_native_baseline')),source)
        expected=Path(specification['expected_latest']);record['state']='running';_write(manifest,record)
        export(directory,record)
        for current in record['experiments']:
            assert_idle(expected);check_version(source);check_version(BASE_SOURCE);resources()
            name=current['name'];current['state']='running';record['current_experiment']=name;_write(manifest,record)
            status=start_training(source,str(python),options(name),ROOT,
                'second_point_'+name+'_f0_s42',env=os.environ.copy(),require_swanlab=True,
                in_notebook=True,entrypoint=entrypoint(name))
            current.update(state=status['state'],run_dir=status['run_dir'],manifest=status['manifest']);_write(manifest,record)
            proof=validate_cases(status['run_dir']) if name=='full_epoch5_cases' else validate_native(status['run_dir'])
            current.update(state='completed',validation=proof);expected=Path(status['run_dir'])
            export(directory,record);_write(manifest,record)
        record['state']='completed';return record
    except BaseException as error:
        state='stopped' if isinstance(error,KeyboardInterrupt) else 'failed'
        record.update(state=state,error_type=type(error).__name__,error=str(error))
        if current and current['state']!='completed':current['state']=state
        raise
    finally:_write(manifest,record)
