"""Actual tiny Q-Former forward/gradient and shared initialization checks on CPU."""
import copy
from unittest.mock import patch
import unittest
import torch

from test_visual_to_qwen import VisualToQwenTests
from visual_to_qwen import transfer_visual, migrate_optimizer
from visual_ablation_audit import begin_audit, update_audit


class BridgeAblationTests(unittest.TestCase):
    def setUp(self):
        self.fixture=VisualToQwenTests();self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.f=self.fixture

    def test_disabled_A_keeps_exact_native_scores_and_zero_language_gradient(self):
        model=self.f.model;model.language_feedback=False;model.visual_ablation='no_A'
        transfer_visual(model,self.f.directory,self.f.tokenizer)
        audit=begin_audit(model,'no_A');model.eval()
        nodes=torch.randn(1,6,8);tags=torch.randn(25,12,requires_grad=True)
        evidence={'score_nodes':nodes}
        with patch.object(model.feedback,'forward',side_effect=AssertionError('A executed')):
            refined,_=model.aggregate_tag_features(tags,torch.zeros(25,dtype=torch.long),1,evidence)
            torch.testing.assert_close(refined,nodes,rtol=0,atol=0)
            attrs,total=model.predict_image_scores(refined,evidence)
            native=model.decode_scores(*model.sgin.score_nodes(nodes))
            torch.testing.assert_close(total,native[1],rtol=0,atol=0)
            (total.sum()+attrs.sum()).backward()
            self.assertEqual(torch.count_nonzero(tags.grad).item(),0)
        # Execute the enabled B path, then verify actual call witnesses.
        model.soft_prompt_adapter(torch.randn(25,8),torch.randn(25,5),
            graph_nodes=torch.randn(25,6,8),patch_features=torch.randn(25,49,8))
        update_audit(model,audit,1)
        self.assertEqual(audit['epochs'][0]['forward_calls_cumulative']['A'],0)

    def test_disabled_B_is_zero_prefix_without_qformer_execution_or_gradients(self):
        model=self.f.model;model.soft_prompt_adapter.enabled=False;model.visual_ablation='no_B'
        transfer_visual(model,self.f.directory,self.f.tokenizer)
        optimizer=self.f.optimizer();migrate_optimizer(model,optimizer,self.f.directory)
        audit=begin_audit(model,'no_B')
        with patch.object(model.soft_prompt_adapter.qformer,'forward',side_effect=AssertionError('B executed')):
            prefix=model.soft_prompt_adapter(torch.randn(25,8),torch.randn(25,5))
        self.assertEqual(tuple(prefix.shape),(25,3,12))
        self.assertEqual(torch.count_nonzero(prefix).item(),0)
        self.assertFalse(prefix.requires_grad)
        nodes=torch.randn(1,6,8)
        tags=torch.randn(25,12,requires_grad=True)
        refined,_=model.aggregate_tag_features(tags,torch.zeros(25,dtype=torch.long),1,{'score_nodes':nodes})
        refined.sum().backward();optimizer.step()
        update_audit(model,audit,1)
        self.assertTrue(all(p.grad is None for p in model.soft_prompt_adapter.parameters()))

    def test_switching_flags_preserves_all_common_initial_state_tensors(self):
        model=self.f.model
        original=copy.deepcopy(model.state_dict())
        for no_a,no_b in [(True,False),(False,True),(True,True)]:
            fork=copy.deepcopy(model);fork.language_feedback=not no_a;fork.soft_prompt_adapter.enabled=not no_b
            for key,value in fork.state_dict().items():torch.testing.assert_close(value,original[key],rtol=0,atol=0)

    def test_both_disabled_audit_rejects_weight_mutation(self):
        model=self.f.model;model.language_feedback=False;model.soft_prompt_adapter.enabled=False
        audit=begin_audit(model,'no_AB');update_audit(model,audit,1)
        with torch.no_grad():model.feedback.output_projection.bias.add_(1.)
        with self.assertRaisesRegex(RuntimeError,'weights changed'):update_audit(model,audit,2)


if __name__=='__main__':unittest.main()
