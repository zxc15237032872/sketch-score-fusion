"""Loss-only protocol, serial execution and immutable history checks (stdlib)."""
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import visual_loss_ablation_queue as Q
from visual_loss_ablation import validate_request, update_audit
from training_resume import validate_resume_options


class LossProtocolTests(unittest.TestCase):
    def args(self, **changes):
        values = dict(visual_loss_ablation='no_text_ce', lambda_text=0., lambda_tag=.3,
                      visual_ablation=None, disable_language_feedback=False, disable_visual_bridge=False,
                      score_gradient_mode='replay', sgin_base_loss_weight=.2)
        return SimpleNamespace(**(values | changes))

    def test_only_named_loss_changes_and_both_bridges_remain_active(self):
        validate_request(self.args())
        validate_request(self.args(visual_loss_ablation='no_tag_bce', lambda_text=1., lambda_tag=0.))
        for change in ({'lambda_text': .2}, {'lambda_tag': 0.}, {'disable_language_feedback': True},
                       {'disable_visual_bridge': True}, {'visual_ablation': 'no_A'},
                       {'score_gradient_mode': 'detached'}, {'sgin_base_loss_weight': 0.}, {'epochs':6}):
            with self.subTest(change=change), self.assertRaises(ValueError): validate_request(self.args(**change))

    def test_resume_forbids_switching_loss_or_its_identity(self):
        saved = dict(visual_loss_ablation='no_text_ce', lambda_text=0., lambda_tag=.3, epochs=1)
        self.assertEqual(validate_resume_options(saved, saved | {'epochs':5}), {})
        for change in ({'visual_loss_ablation':'no_tag_bce'}, {'lambda_text':1.}, {'lambda_tag':0.}):
            with self.assertRaises(ValueError): validate_resume_options(saved, saved | change | {'epochs':5})

    def test_actual_weighted_contribution_and_executed_bridges_are_required(self):
        model = SimpleNamespace(_visual_loss_ablation_calls={'A':2, 'B':5})
        metrics = dict(loss_text=2., loss_text_weighted=0., loss_tag_bce=.6, loss_tag_bce_weighted=.18)
        audit = dict(lambda_text=0., lambda_tag=.3, epochs=[])
        self.assertTrue(update_audit(model, audit, 1, metrics)['weighted_loss_verified'])
        for change in ({'loss_text_weighted':1e-4}, {'loss_tag_bce_weighted':0.}, {'loss_text':float('nan')}):
            with self.assertRaises(RuntimeError): update_audit(model, audit, 2, metrics | change)
        model._visual_loss_ablation_calls['B'] = 0
        with self.assertRaises(RuntimeError): update_audit(model, audit, 2, metrics)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.initial = self.root/'initial'; self.initial.mkdir()
        self.original = dict(epochs=1, **{'freeze-sgin':True, 'visual-warmup-checkpoint':'visual4',
                             'lambda-text':1., 'lambda-tag':.3, 'lr':8e-5,
                             'output-dir':'old', 'swanlab-name':'old'})
        (self.initial/'run.json').write_text(json.dumps({'options':self.original}))
        self.enterContext(patch.object(Q.bridges, 'INITIAL', self.initial))
        self.enterContext(patch.object(Q, 'DIRECTORY', self.root/'queue'))

    def test_independent_initialization_only_one_loss_differs_from_full(self):
        for arm, key in [('no_text_ce','lambda-text'), ('no_tag_bce','lambda-tag')]:
            first = Q.options(arm); second = Q.options(arm, self.root/arm/'last')
            self.assertNotIn('resume-checkpoint', first)
            self.assertEqual((first['epochs'],second['epochs']), (1,5))
            self.assertEqual(first['visual-warmup-checkpoint'], 'visual4')
            self.assertEqual(first[key], 0.)
            for k in self.original.keys()-{'output-dir','swanlab-name',key}: self.assertEqual(first[k], self.original[k])
            for k in first.keys()-{'epochs'}: self.assertEqual(first[k], second[k])
            self.assertFalse(first['disable-language-feedback']); self.assertFalse(first['disable-visual-bridge'])

    def exercise(self, failure=None):
        calls=[]
        def launch(source,python,options,root,label,**kw):
            calls.append(copy.deepcopy(options))
            self.assertTrue(kw['in_notebook'] and kw['require_swanlab'])
            if failure == len(calls): raise RuntimeError('injected failure')
            return dict(state='completed', run_dir=str(self.root/f'run{len(calls)}'), manifest='run.json')
        proof = dict(completed_epoch=1,next_epoch=2,target_epoch=5,global_step=67,option_changes={},
                     legacy_rng_missing=False,data_loader_state_saved=True,optimizer_states=800,
                     scheduler_total_steps=67,scheduler_warmup_steps=0)
        result = SimpleNamespace(returncode=0, stdout='[ResumeCheck] '+json.dumps(proof), stderr='')
        with patch.object(Q, 'plan', return_value={'reference':{}, 'expected_latest':'previous'}), \
             patch.object(Q, 'verify_online_login'), patch.object(Q, 'run_foreground'), \
             patch.object(Q, 'assert_latest'), patch.object(Q, 'check_version'), patch.object(Q, 'check_space'), \
             patch.object(Q, 'export_results'), patch.object(Q, 'build_command'), \
             patch('subprocess.run', return_value=result), \
             patch.object(Q, 'validate_completed', side_effect=lambda run,*args: {'last':run+'/last'}), \
             patch.object(Q, 'start_training', side_effect=launch):
            try: Q.run(self.root, 'python')
            except RuntimeError:
                if not failure: raise
        return calls, json.loads((self.root/'queue/queue.json').read_text())

    def test_two_serial_arms_resume_only_their_own_last(self):
        calls, result = self.exercise()
        self.assertEqual([x['visual-loss-ablation'] for x in calls], ['no_text_ce']*2+['no_tag_bce']*2)
        self.assertEqual([x['epochs'] for x in calls], [1,5,1,5])
        for n in (0,2):
            self.assertNotIn('resume-checkpoint', calls[n])
            self.assertIn(f'run{n+1}/last', calls[n+1]['resume-checkpoint'].replace('\\','/'))
        self.assertEqual(result['state'],'completed')

    def test_failure_stops_remaining_arm_without_retry(self):
        calls, result = self.exercise(failure=2)
        self.assertEqual(len(calls),2)
        self.assertEqual(result['state'],'failed')
        self.assertEqual([x['state'] for x in result['experiments']], ['failed','pending'])

    def test_existing_queue_cannot_be_activated_twice(self):
        self.exercise()
        with patch.object(Q,'plan',return_value={'reference':{}}), self.assertRaises(FileExistsError): Q.run(self.root,'python')

    def test_comparison_restricts_old_ten_epoch_reference_to_same_five_epoch_budget(self):
        old = self.root/'old'; new = self.root/'new'; out = self.root/'tables'
        for path in (old,new,out): path.mkdir()
        rows = [{'epoch':e,'Val_Avg_Attr_QWK':.7+e/100,'Val_Image_Total_SROCC':.9,'Val_Tag_F1':e/20}
                for e in range(1,11)]
        (old/'epoch_metrics.json').write_text(json.dumps(rows))
        (new/'epoch_metrics.json').write_text(json.dumps(rows[:5]))
        info = lambda p: dict(checkpoint_root=str(p),swanlab_url='https://example.test/run')
        Q.export_results(out, dict(reference=info(old),bridge_references=[],experiments=[
            dict(name='no_text_ce',state='completed',validation=info(new))]))
        with (out/'score_best_comparison.csv').open(encoding='utf-8-sig',newline='') as stream:
            winners = list(csv.DictReader(stream))
        self.assertEqual([int(float(r['epoch'])) for r in winners],[5,5])
        self.assertTrue((out/'fixed_epoch5_comparison.csv').is_file())
        self.assertFalse((out/'fixed_epoch10_comparison.csv').exists())
        with (out/'all_epoch_metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual(len(history),10)
        self.assertTrue(all(int(float(r['epoch']))<=5 for r in history))


if __name__ == '__main__': unittest.main()
