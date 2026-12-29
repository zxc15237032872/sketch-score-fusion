"""Actual tensor gradients and optimizer-momentum behavior for removed losses."""
import unittest
import torch
from grounded_two_pass_framework import JointAttributeTextConsistencyLoss


class LossGradientTests(unittest.TestCase):
    def objective(self, text_weight, tag_weight):
        return JointAttributeTextConsistencyLoss(1., .02, tag_weight, 0., 0., lambda_text=text_weight)

    def test_no_text_ce_has_zero_ce_gradient_but_tag_gradient_survives(self):
        text = torch.tensor(2., requires_grad=True); logits = torch.tensor([.4,-.3], requires_grad=True)
        loss, components = self.objective(0., .3).tag_objective(text, logits, torch.tensor([1.,0.]), None)
        loss.backward()
        self.assertEqual(text.grad.item(),0.)
        self.assertGreater(logits.grad.abs().sum().item(),0.)
        self.assertEqual(components['loss_text_weighted'].item(),0.)

    def test_no_tag_bce_has_zero_bce_gradient_but_ce_gradient_survives(self):
        text = torch.tensor(2., requires_grad=True); logits = torch.tensor([.4,-.3], requires_grad=True)
        loss, components = self.objective(1., 0.).tag_objective(text, logits, torch.tensor([1.,0.]), None)
        loss.backward()
        self.assertEqual(text.grad.item(),1.)
        self.assertEqual(logits.grad.abs().sum().item(),0.)
        self.assertEqual(components['loss_tag_bce_weighted'].item(),0.)

    def test_zero_loss_gradient_does_not_imply_zero_inherited_adam_update(self):
        value = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.AdamW([value], lr=.01, weight_decay=.01)
        value.grad = torch.ones_like(value); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        before = value.detach().clone()
        (0.*value).backward(); optimizer.step()
        self.assertNotEqual(value.item(),before.item())


if __name__ == '__main__': unittest.main()
