"""Serial execution, lineage and selection gates without loading a real Qwen."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import visual_ablation_queue as Q
from checkpoint_selection import best_epoch
from training_resume import validate_resume_options
from visual_to_qwen import validate_joint_stage_request


class RequestTests(unittest.TestCase):
    def args(self, **changes):
        return SimpleNamespace(**dict(dict(epochs=1,resume_checkpoint=None,eval_checkpoint=None,
            scoring_model='sgin',freeze_sgin=True,interaction_mode='qformer',disable_language_feedback=False,
            disable_visual_bridge=False,lambda_semantic_tag=0.,attribute_gated_feedback=False,
            sgin_graph_only=False,max_train_steps=0,max_val_batches=0,small=False,visual_ablation=None),**changes))

    def test_explicit_variant_flags_and_ten_epoch_bound(self):
        for name,a,b in [('no_A',True,False),('no_B',False,True),('no_AB',True,True)]:
            options=dict(visual_ablation=name,disable_language_feedback=a,disable_visual_bridge=b)
            validate_joint_stage_request(self.args(**options))
            validate_joint_stage_request(self.args(**options,epochs=10,resume_checkpoint='own_epoch1'))
            for changes in ({'epochs':11,'resume_checkpoint':'own_epoch1'},
                            {'epochs':10},{'freeze_sgin':False},{'small':True},
                            {'disable_language_feedback':not a},{'disable_visual_bridge':not b}):
                with self.subTest(name=name,changes=changes),self.assertRaises(ValueError):
                    validate_joint_stage_request(self.args(**(options|changes)))
        with self.assertRaises(ValueError):validate_joint_stage_request(self.args(disable_language_feedback=True))

    def test_variant_cannot_change_during_full_state_resume(self):
        saved={'visual_ablation':'no_A','disable_language_feedback':True,'seed':42,'epochs':1}
        self.assertEqual(validate_resume_options(saved,saved|{'epochs':10}),{})
        for change in ({'visual_ablation':'no_B'},{'disable_language_feedback':False},{'seed':43}):
            with self.assertRaises(ValueError):validate_resume_options(saved,saved|change|{'epochs':10})

    def test_score_ties_choose_earlier_not_later_higher_f1(self):
        history=[{'epoch':e,'Val_Avg_Attr_QWK':.8,'Val_Image_Total_SROCC':.9,'Val_Tag_F1':e/10} for e in range(1,11)]
        self.assertEqual(best_epoch(history)['epoch'],1)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.initial=self.root/'initial';self.initial.mkdir()
        (self.initial/'run.json').write_text(json.dumps({'options':{'epochs':1,'freeze-sgin':True,
            'visual-warmup-checkpoint':'visual4','lr':8e-5,'lambda-tag':.3,'output-dir':'old','swanlab-name':'old'}}))
        self.enterContext(patch.multiple(Q,INITIAL=self.initial,DIRECTORY=self.root/'queue'))

    def test_each_arm_gets_fresh_visual_parent_then_only_its_own_resume(self):
        for name in Q.VARIANTS:
            first=Q.options(name);second=Q.options(name,self.root/name/'last')
            self.assertNotIn('resume-checkpoint',first)
            self.assertEqual(first['visual-warmup-checkpoint'],'visual4')
            self.assertEqual((first['epochs'],second['epochs']),(1,10))
            self.assertEqual(second['resume-checkpoint'],str(self.root/name/'last'))
            for key in first.keys()-{'epochs'}:self.assertEqual(first[key],second[key])
            self.assertNotIn('output-dir',first);self.assertNotIn('swanlab-name',first)

    def run_mock(self, failure=None):
        calls=[]
        def launch(source,python,options,root,label,**kwargs):
            calls.append(copy.deepcopy(options))
            if len(calls)==failure:raise RuntimeError('injected training failure')
            run=self.root/f'run{len(calls)}'
            return {'state':'completed','exit_code':0,'run_dir':str(run),'manifest':str(run/'run.json')}
        def validate(run,target,variant):
            return {'last':str(Path(run)/'last'),'checkpoint_root':str(run),'best_epoch':1}
        with patch.object(Q,'plan',return_value={'reference':{'checkpoint_root':'full'}}), \
             patch.object(Q,'verify_online_login'),patch.object(Q,'run_foreground'), \
             patch.object(Q,'assert_latest'),patch.object(Q,'check_version'),patch.object(Q,'check_space'), \
             patch.object(Q,'resume_preflight'),patch.object(Q,'validate_completed',side_effect=validate), \
             patch.object(Q,'export_results'),patch.object(Q,'build_command'), \
             patch.object(Q,'start_training',side_effect=launch) as start:
            try:result=Q.run(self.root,'python')
            except RuntimeError:result=None
            self.assertTrue(all(c.kwargs['in_notebook'] and c.kwargs['require_swanlab'] for c in start.call_args_list))
        return calls,result

    def test_three_arms_are_serial_and_independently_initialized(self):
        calls,result=self.run_mock()
        self.assertEqual([c['visual-ablation'] for c in calls],['no_A','no_A','no_B','no_B','no_AB','no_AB'])
        self.assertEqual([c['epochs'] for c in calls],[1,10]*3)
        for index in (0,2,4):
            self.assertNotIn('resume-checkpoint',calls[index])
            self.assertIn(f'run{index+1}/last',calls[index+1]['resume-checkpoint'].replace('\\','/'))
        self.assertEqual(result['state'],'completed')
        self.assertTrue(all(x['state']=='completed' for x in result['experiments']))
        with patch.object(Q,'plan',return_value={'reference':{}}),self.assertRaises(FileExistsError):Q.run(self.root,'python')

    def test_failure_stops_remaining_arms_without_retry(self):
        calls,_=self.run_mock(failure=2)
        self.assertEqual(len(calls),2)
        record=Q.read(self.root/'queue/queue.json')
        self.assertEqual(record['state'],'failed')
        self.assertEqual([x['state'] for x in record['experiments']],['failed','pending','pending'])

    def test_incomplete_completion_audit_stops_before_next_launch(self):
        with patch.object(Q,'plan',return_value={'reference':{}}),patch.object(Q,'verify_online_login'), \
             patch.object(Q,'run_foreground'),patch.object(Q,'assert_latest'),patch.object(Q,'check_version'), \
             patch.object(Q,'check_space'),patch.object(Q,'export_results'),patch.object(Q,'build_command'), \
             patch.object(Q,'start_training',return_value={'state':'completed','run_dir':'one','manifest':'m'}) as launch, \
             patch.object(Q,'validate_completed',side_effect=RuntimeError('missing predictions')):
            with self.assertRaisesRegex(RuntimeError,'missing predictions'):Q.run(self.root,'python')
        self.assertEqual(launch.call_count,1)


if __name__=='__main__':unittest.main()
