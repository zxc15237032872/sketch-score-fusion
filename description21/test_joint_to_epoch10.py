"""Continuation lineage, completeness, option preservation and duplicate-launch gates."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joint_to_epoch10 as Q


class JointTenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parent = self.root / 'parent'; self.cp = self.parent / 'checkpoints/grounded'
        self.cp.mkdir(parents=True)
        self.queue = self.root / 'parent_queue.json'; self.control = self.root / 'new_control'
        self.enterContext(patch.multiple(Q, ROOT=self.root, PARENT_RUN=self.parent, PARENT_CP=self.cp,
                                        PARENT_QUEUE=self.queue, CONTROL_DIR=self.control))
        self.write(self.parent/'result.json', {'state':'completed','exit_code':0})
        self.write(self.parent/'run.json', {'options':{'epochs':5,'resume-checkpoint':'old_last',
            'freeze-sgin':True,'lambda-tag':.3,'lambda-text':1.,'seed':42,'preserve-extra-option':17}})
        self.write(self.queue, {'state':'completed','run_dir':str(self.parent)})
        rows = [{'epoch':e,'Val_Images':268,'Val_TagRows':6700,'Val_Avg_Attr_QWK':.8,
                 'Val_Image_Total_SROCC':.9+e*.0001,'Val_Selection_Score':1.7+e*.0001} for e in range(1,6)]
        self.write(self.cp/'epoch_metrics.json',rows)
        self.write(self.cp/'best_selection.json',{'epoch':5,'score':rows[-1]['Val_Selection_Score']})
        self.write(self.cp/'sgin_freeze_audit.json',{'trainable_sgin_parameters':0,'before_sha256':'same',
            'epochs':[{'epoch':e,'unchanged':True,'after_sha256':'same'} for e in range(2,6)]})
        self.write(self.cp/'visual_stage_transfer.json',{'parent_visual_epoch':4,
            'query_embeddings_equal':True,'restored_visual_optimizer_states':59})
        self.write(self.cp/'swanlab_status.json',{'mode':'online','url':'https://example.test/run'})
        (self.cp/'joint_epochs1_5_metrics.csv').write_text('epoch\n1\n2\n3\n4\n5\n')
        for e in range(1,6):
            for stem,n in [('val_scores',268),('val_tag_predictions',6700)]:
                (self.cp/f'{stem}_epoch{e}.jsonl').write_text('{}\n'*n)
            p=self.cp/f'epoch{e}';p.mkdir()
            for name in Q.REQUIRED_FILES:(p/name).write_text('test fixture')
        p=self.cp/'last';p.mkdir()
        for name in Q.REQUIRED_FILES:(p/name).write_text('test fixture')

    def write(self,path,value):path.write_text(json.dumps(value))

    def test_all_five_parent_validations_and_archives_are_retained(self):
        result=Q.validate_parent()
        self.assertEqual(result['parent_metrics']['epoch'],5)
        self.assertEqual(set(result['inherited_epoch_archives']),{'1','2','3','4','5'})

    def test_failed_parent_and_incomplete_notebook_are_rejected(self):
        self.write(self.parent/'result.json',{'state':'failed','exit_code':1})
        with self.assertRaises(RuntimeError):Q.validate_parent()
        self.write(self.parent/'result.json',{'state':'completed','exit_code':0})
        self.write(self.queue,{'state':'running','run_dir':str(self.parent)})
        with self.assertRaises(RuntimeError):Q.validate_parent()

    def test_missing_old_archive_or_predictions_rejected(self):
        target=self.cp/'epoch2/trainer_state.pt';target.unlink()
        with self.assertRaisesRegex(RuntimeError,'inherited checkpoint'):Q.validate_parent()
        target.write_text('test fixture')
        (self.cp/'val_tag_predictions_epoch5.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(RuntimeError,'count mismatch'):Q.validate_parent()

    def test_frozen_parent_change_rejected(self):
        audit=Q.read(self.cp/'sgin_freeze_audit.json');audit['epochs'][-1]['unchanged']=False
        self.write(self.cp/'sgin_freeze_audit.json',audit)
        with self.assertRaisesRegex(RuntimeError,'SGIN changed'):Q.validate_parent()

    def test_only_runtime_resume_target_and_archive_options_change(self):
        old=Q.read(self.parent/'run.json')['options'];new=Q.options()
        self.assertEqual(new['epochs'],10)
        self.assertEqual(new['resume-checkpoint'],str(self.cp/'last'))
        self.assertTrue(new['archive-each-epoch'])
        for name,value in old.items():
            if name not in {'epochs','resume-checkpoint'}:self.assertEqual(new[name],value)

    def test_second_launch_is_rejected_before_training(self):
        status={'state':'completed','run_dir':'test_run','manifest':'test_manifest'}
        with patch.object(Q,'plan',return_value={'new_joint_epochs':list(range(6,11))}), \
             patch.object(Q,'resume_preflight'),patch.object(Q,'start_training',return_value=status) as launch:
            Q.run(self.root,'python')
            with self.assertRaises(FileExistsError):Q.run(self.root,'python')
        self.assertEqual(launch.call_count,1)
        self.assertTrue(launch.call_args.kwargs['in_notebook'])
        self.assertTrue(launch.call_args.kwargs['require_swanlab'])
        self.assertEqual(launch.call_args.args[2]['epochs'],10)

    def test_interrupted_training_is_recorded_without_retry(self):
        with patch.object(Q,'plan',return_value={}),patch.object(Q,'resume_preflight'), \
             patch.object(Q,'start_training',side_effect=KeyboardInterrupt) as launch:
            with self.assertRaises(KeyboardInterrupt):Q.run(self.root,'python')
        self.assertEqual(launch.call_count,1)
        self.assertEqual(Q.read(self.control/'control.json')['state'],'stopped')


if __name__=='__main__':unittest.main()
