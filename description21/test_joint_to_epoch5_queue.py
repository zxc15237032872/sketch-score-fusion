"""Bounded continuation, completion gates and one-shot queue CPU checks."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joint_to_epoch5_queue as Q
from visual_to_qwen import validate_joint_stage_request, inherit_transfer_report


class JointQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.parent = self.root / 'parent'
        self.cp = self.parent / 'checkpoints/grounded'; self.cp.mkdir(parents=True)
        self.control = self.root / 'control.json'
        self.write(self.parent / 'result.json', {'state': 'completed', 'exit_code': 0})
        self.write(self.control, {'state': 'completed', 'run_dir': str(self.parent)})
        self.write(self.cp / 'epoch_metrics.json', [{'epoch':1,'Val_Images':268,'Val_TagRows':6700,
            'Val_Avg_Attr_QWK':.8,'Val_Image_Total_SROCC':.9,'Val_Selection_Score':1.7}])
        (self.cp/'last').mkdir()
        for n in ['grounded_two_pass_heads.pt','trainer_state.pt','adapter_config.json','adapter_model.safetensors']:
            (self.cp/'last'/n).write_text('synthetic fixture, not a real model')
        (self.cp/'val_scores_epoch1.jsonl').write_text('{}\n'*268)
        (self.cp/'val_tag_predictions_epoch1.jsonl').write_text('{}\n'*6700)
        (self.cp/'visual4_vs_joint1_metrics.csv').write_text('stage,epoch\nparent,4\njoint,1\n')
        self.write(self.cp/'sgin_freeze_audit.json', {'trainable_sgin_parameters':0,'before_sha256':'same',
            'epochs':[{'epoch':1,'unchanged':True,'after_sha256':'same'}]})
        self.write(self.cp/'visual_stage_transfer.json', {'parent_visual_epoch':4,
            'restored_visual_optimizer_states':59,'query_embeddings_equal':True})
        self.write(self.cp/'swanlab_status.json', {'mode':'online','url':'https://example.test/run'})

    def write(self, path, value):path.write_text(json.dumps(value))

    def test_completed_parent_has_full_validation_and_all_artifacts(self):
        result=Q.validate_completed(self.parent,self.control)
        self.assertEqual(result['checkpoint'],str(self.cp/'last'))
        self.assertEqual(result['metrics']['Val_TagRows'],6700)

    def test_failed_incomplete_or_unfrozen_parent_is_rejected(self):
        with self.subTest('failed'):
            self.write(self.parent/'result.json',{'state':'failed','exit_code':1})
            with self.assertRaises(RuntimeError):Q.validate_completed(self.parent,self.control)
        self.write(self.parent/'result.json',{'state':'completed','exit_code':0})
        with self.subTest('prediction missing'):
            (self.cp/'val_tag_predictions_epoch1.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(RuntimeError,'count mismatch'):Q.validate_completed(self.parent,self.control)
        (self.cp/'val_tag_predictions_epoch1.jsonl').write_text('{}\n'*6700)
        with self.subTest('freeze changed'):
            self.write(self.cp/'sgin_freeze_audit.json',{'trainable_sgin_parameters':0,'before_sha256':'same',
                'epochs':[{'epoch':1,'unchanged':False,'after_sha256':'changed'}]})
            with self.assertRaisesRegex(RuntimeError,'SGIN changed'):Q.validate_completed(self.parent,self.control)

    def test_interrupted_predecessor_or_inserted_job_stops_wait(self):
        manifest=self.root/'queue.json'
        with patch.object(Q,'PARENT_RUN',self.parent), patch.object(Q,'run_status',return_value={'state':'failed'}), \
             patch.object(Q,'active_run',return_value={'manifest':str(self.parent/'run.json')}):
            with self.assertRaisesRegex(RuntimeError,'failed/interrupted'):Q.wait_for_completion({},manifest)
        with patch.object(Q,'PARENT_RUN',self.parent), patch.object(Q,'run_status',return_value={'state':'running'}), \
             patch.object(Q,'active_run',return_value={'manifest':str(self.root/'other/run.json')}):
            with self.assertRaisesRegex(RuntimeError,'inserted'):Q.wait_for_completion({},manifest)

    def test_wait_does_not_start_a_second_job_while_parent_runs(self):
        status=[{'state':'running'},{'state':'completed','exit_code':0}]
        with patch.object(Q,'PARENT_RUN',self.parent), patch.object(Q,'PARENT_CONTROL',self.control), \
             patch.object(Q,'run_status',side_effect=status), \
             patch.object(Q,'active_run',return_value={'manifest':str(self.parent/'run.json')}), \
             patch.object(Q.time,'sleep') as sleep:
            result=Q.wait_for_completion({},self.root/'queue.json')
        sleep.assert_called_once_with(15)
        self.assertEqual(result['metrics']['epoch'],1)

    def test_single_launch_resumes_to_five_and_duplicate_queue_is_rejected(self):
        specification={'source_commit':'synthetic','new_joint_epochs':[2,3,4,5]}
        status={'state':'completed','run_dir':'synthetic-result','manifest':'synthetic-manifest'}
        with patch.object(Q,'ROOT',self.root), patch.object(Q,'plan',return_value=specification), \
             patch.object(Q,'wait_for_completion',return_value={}),patch.object(Q,'resume_preflight'), \
             patch.object(Q,'start_training',return_value=status) as launch:
            Q.run(self.root,'python')
            with self.assertRaises(FileExistsError):Q.run(self.root,'python')
        self.assertEqual(launch.call_count,1)
        options=launch.call_args.args[2]
        self.assertEqual(options['epochs'],5)
        self.assertTrue(options['archive-each-epoch'])
        self.assertTrue(options['resume-checkpoint'].endswith('/last'))
        self.assertTrue(launch.call_args.kwargs['in_notebook'])
        self.assertTrue(launch.call_args.kwargs['require_swanlab'])

    def test_resume_report_is_inherited_without_visual_reinitialization(self):
        report=inherit_transfer_report(self.cp/'last')
        self.assertTrue(report['stage_entry_migration_inherited'])
        self.assertEqual(report['parent_visual_epoch'],4)
        self.assertEqual(report['joint_resume_checkpoint'],str(self.cp/'last'))

    def test_fresh_one_or_joint_resume_to_ten_is_bounded(self):
        args=SimpleNamespace(epochs=1,resume_checkpoint=None,eval_checkpoint=None,scoring_model='sgin',
            freeze_sgin=True,interaction_mode='qformer',disable_language_feedback=False,
            disable_visual_bridge=False,lambda_semantic_tag=0,attribute_gated_feedback=False,
            sgin_graph_only=False,max_train_steps=0,max_val_batches=0,small=False)
        validate_joint_stage_request(args)
        args.epochs=5
        with self.assertRaises(ValueError):validate_joint_stage_request(args)
        args.resume_checkpoint='complete_joint_last';validate_joint_stage_request(args)
        args.epochs=6
        validate_joint_stage_request(args)
        args.epochs=10
        validate_joint_stage_request(args)
        args.epochs=11
        with self.assertRaises(ValueError):validate_joint_stage_request(args)


if __name__ == '__main__':unittest.main()
