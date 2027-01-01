"""Leakage boundaries, fixed evaluation budget and serial Notebook launch gates."""
import copy,csv,json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from qwen_defect_baseline import prompt,token_ids,validate_budget,KIND
from infer_epoch10_cases import restore_case_args
import second_point_comparison_queue as Q
import experiment_results as results


class ProtocolTests(unittest.TestCase):
    def test_old_full_case_args_get_only_the_missing_ablation_declaration(self):
        saved={'fold':0,'seed':42,'disable_language_feedback':False,'disable_visual_bridge':False,
               'qformer_layers':12,'sgin_feedback_strength':.1}
        before=copy.deepcopy(saved)
        restored=restore_case_args(saved)
        self.assertEqual(vars(restored),saved|{'visual_ablation':None})
        self.assertEqual(saved,before)
        declared=restore_case_args(saved|{'visual_ablation':'no_A','disable_language_feedback':True})
        self.assertEqual(declared.visual_ablation,'no_A')
        self.assertTrue(declared.disable_language_feedback)

    def test_prompt_cannot_read_labels_scores_or_template_targets(self):
        question={'dimension':'构图','tag':'动态僵硬','prompt':'是否存在动态僵硬？'}
        a=prompt('一幅人物素描。',question|{'has_defect':0,'target_text':'NEGATIVE_SECRET','gt_total':10})
        b=prompt('一幅人物素描。',question|{'has_defect':1,'target_text':'POSITIVE_SECRET','gt_total':99})
        self.assertEqual(a,b);self.assertNotIn('SECRET',a)
        self.assertIn('动态僵硬',a);self.assertIn('Yes',a)

    def test_verbalizers_must_be_distinct_single_tokens(self):
        tokenizer=SimpleNamespace(encode=lambda s,**kw: {'Yes':[9],'No':[7]}[s])
        self.assertEqual(token_ids(tokenizer),(9,7))
        for mapping in ({'Yes':[9,8],'No':[7]},{'Yes':[7],'No':[7]}):
            tokenizer.encode=lambda s,**kw:mapping[s]
            with self.assertRaises(ValueError):token_ids(tokenizer)

    def test_five_epoch_image_budget_is_not_a_tag_row_budget(self):
        values=dict(epochs=5,fold=0,seed=42,gradient_accumulation_steps=16,tag_micro_batch_size=4,
                    lr=8e-5,weight_decay=.01,lora_rank=64,lora_dropout=.05)
        validate_budget(SimpleNamespace(**values))
        for change in ({'epochs':6},{'fold':1},{'seed':43},{'gradient_accumulation_steps':4},{'lr':1e-3}):
            with self.assertRaises(ValueError):validate_budget(SimpleNamespace(**(values|change)))


class ClassificationLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def make(self,name,classification=False):
        run=self.root/name;cp=run/'checkpoints'/'model';cp.mkdir(parents=True)
        options=dict(fold=0,seed=42,epochs=5)
        if classification:options.update(training_kind=KIND,selection_policy='fixed_epoch5',classification_initial_epoch=0)
        history=[]
        for epoch in range(0 if classification else 1,6):
            row={'epoch':epoch,'Val_Images':268,'Val_TagRows':6700,'Val_Tag_F1':.9 if epoch==2 else .7,
                 'Val_Tag_Macro_F1':.65,'Val_Tag_Macro_AP':.75}
            if not classification:row.update(Val_Avg_Attr_QWK=.8,Val_Image_Total_SROCC=.9)
            history.append(row)
        for p,obj in [(run/'run.json',{'options':options,'label':name}),
                      (run/'result.json',{'state':'completed','exit_code':0,'finished_at':'fixed'}),
                      (cp/'run_config.json',options),(cp/'epoch_metrics.json',history)]:
            p.write_text(json.dumps(obj))
        last=cp/'last';last.mkdir()
        names=('qwen_defect_state.pt','adapter_config.json','adapter_model.safetensors','trainer_state.pt') if classification else ('grounded_two_pass_heads.pt',)
        for name in names:(last/name).write_bytes(b'fixture')
        return run,cp

    def test_zero_shot_is_not_inherited_training_and_fixed5_does_not_select_peak_f1(self):
        run,_=self.make('native',True)
        collected=results.collect_run(run/'run.json')
        self.assertEqual(collected['scope'],'classification_only_fold0_seed42')
        self.assertIsNone(collected['best_history']);self.assertIsNone(collected['best_new'])
        self.assertEqual(collected['last_new']['epoch'],5)
        self.assertEqual(collected['saved_checkpoints']['last']['epoch'],5)
        status=results.update_results([self.root],self.root/'ledger')
        self.assertFalse(status['errors'])
        with (self.root/'ledger/epoch_metrics.csv').open(encoding='utf-8-sig') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(rows[0]['epoch_role'],'initial_evaluation')
        self.assertTrue(all(not r['Val_Avg_Attr_QWK'] and not r['Val_Selection_Score'] for r in rows))
        self.assertIn('固定第5轮',(self.root/'ledger/EXPERIMENT_RESULTS.md').read_text())

    def test_adding_classification_preserves_immutable_scoring_records(self):
        self.make('scoring')
        out=self.root/'ledger';results.update_results([self.root],out)
        before=(out/'results.jsonl').read_bytes()
        self.make('native',True)
        status=results.update_results([self.root],out)
        self.assertFalse(status['errors']);self.assertEqual(status['records'],2)
        self.assertTrue((out/'results.jsonl').read_bytes().startswith(before))
        again=(out/'results.jsonl').read_bytes();results.update_results([self.root],out)
        self.assertEqual((out/'results.jsonl').read_bytes(),again)

    def test_invented_scoring_outputs_or_changed_selection_are_rejected(self):
        run,cp=self.make('native',True)
        rows=json.loads((cp/'epoch_metrics.json').read_text())
        rows[0].update(Val_Avg_Attr_QWK=.8,Val_Image_Total_SROCC=.9)
        (cp/'epoch_metrics.json').write_text(json.dumps(rows))
        with self.assertRaises(ValueError):results.collect_run(run/'run.json')


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.enterContext(patch.object(Q,'DIRECTORY',self.root/'queue'))

    def exercise(self,failure=None):
        calls=[]
        def launch(source,python,options,root,label,**kwargs):
            calls.append((copy.deepcopy(options),kwargs))
            if len(calls)==failure:raise RuntimeError('injected stage failure')
            run=self.root/f'run{len(calls)}'
            return {'state':'completed','run_dir':str(run),'manifest':str(run/'run.json')}
        with patch.object(Q,'plan',return_value={'expected_latest':'previous'}), \
             patch.object(Q,'verify_online_login'),patch.object(Q,'run_foreground'),patch.object(Q,'build_command'), \
             patch.object(Q,'assert_idle'),patch.object(Q,'check_version'),patch.object(Q,'resources'), \
             patch.object(Q,'export'),patch.object(Q,'validate_cases',return_value={'images':10}), \
             patch.object(Q,'validate_native',return_value={'fixed_epoch':5}),patch.object(Q,'start_training',side_effect=launch):
            try:Q.run(self.root,'python')
            except RuntimeError:
                if failure is None:raise
        return calls,json.loads((self.root/'queue/queue.json').read_text())

    def test_cases_then_native_baseline_are_not_launched_in_parallel(self):
        calls,record=self.exercise()
        self.assertEqual(record['state'],'completed');self.assertEqual(len(calls),2)
        self.assertEqual(calls[0][0]['expected-epoch'],5);self.assertEqual(calls[0][0]['count'],10)
        self.assertEqual(calls[1][0]['epochs'],5);self.assertNotIn('resume-checkpoint',calls[1][0])
        self.assertEqual([x[1]['entrypoint'] for x in calls],['infer_selected_checkpoint_cases.py','train_qwen_defect_baseline.py'])
        self.assertTrue(all(x[1]['in_notebook'] and x[1]['require_swanlab'] for x in calls))

    def test_failed_cases_stop_baseline_without_retry(self):
        calls,record=self.exercise(1)
        self.assertEqual(len(calls),1);self.assertEqual(record['state'],'failed')
        self.assertEqual([r['state'] for r in record['experiments']],['failed','pending'])

    def test_one_shot_activation_cannot_run_twice(self):
        self.exercise()
        with patch.object(Q,'plan',return_value={}),self.assertRaises(FileExistsError):Q.run(self.root,'python')

    def test_case_setup_repair_is_explicit_and_rejects_partial_inference_or_other_failures(self):
        old=self.root/'queue/queue.json';old.parent.mkdir()
        old.write_text(json.dumps({'state':'failed','source_commit':'f7e678752609e5a5c15d5dfb83af2cf0dfe607fa',
            'experiments':[{'name':'full_epoch5_cases','state':'failed'},{'name':'qwen_native_baseline','state':'pending'}]}))
        failed=self.root/'failed';(failed/'checkpoints').mkdir(parents=True)
        (failed/'result.json').write_text(json.dumps({'state':'failed','exit_code':1}))
        (failed/'run.json').write_text(json.dumps({'command':['python','-u','infer_selected_checkpoint_cases.py']}))
        status={'state':'failed','completed_images':0,'completed_tags':0,
                'error':"'Namespace' object has no attribute 'visual_ablation'",'checkpoint':str(self.root/'reference/epoch5')}
        target=failed/'checkpoints/status.json';target.write_text(json.dumps(status));before=old.read_bytes()
        with patch.object(Q,'ROOT',self.root),patch.object(Q,'REFERENCE',self.root/'reference'):
            proof=Q.case_setup_repair_plan(failed)
            self.assertEqual(proof['training_epochs_repeated'],0)
            self.assertNotEqual(Path(proof['queue_directory']),old.parent)
            self.assertEqual(old.read_bytes(),before)
            for change in ({'completed_images':1},{'completed_tags':4},{'error':'CUDA out of memory'}):
                target.write_text(json.dumps(status|change))
                with self.assertRaises(RuntimeError):Q.case_setup_repair_plan(failed)


if __name__=='__main__':unittest.main()
