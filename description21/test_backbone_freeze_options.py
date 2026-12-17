"""Standard-library checks for explicit, single-change ResNet freeze forks."""
import unittest

from training_resume import validate_resume_options


class BackboneFreezeOptionTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(seed=42, fold=0, epochs=1, lr=8e-5, sgin_lr=1e-5,
                          lambda_text=1., freeze_sgin=False, sgin_frozen_eval=False)
        self.current = {**self.saved, 'epochs': 10, 'freeze_sgin_backbone': True,
                        'fork_freeze_sgin_backbone': True}

    def test_old_parent_missing_new_flag_has_exactly_one_change(self):
        self.assertEqual(validate_resume_options(self.saved, self.current),
                         {'freeze_sgin_backbone': {'from': False, 'to': True}})

    def test_unrelated_changes_or_undeclared_fork_are_rejected(self):
        for change in ({'lr': .001}, {'sgin_lr': 5e-5}, {'seed': 43},
                       {'lambda_text': .2}, {'fork_freeze_sgin_backbone': False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_resume_options(self.saved, {**self.current, **change})

    def test_scope_conflicts_and_multiple_forks_are_rejected(self):
        for change in ({'freeze_sgin': True}, {'sgin_frozen_eval': True},
                       {'fork_freeze_sgin': True}, {'fork_text_loss': True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_resume_options(self.saved, {**self.current, **change})

    def test_ordinary_continuation_preserves_backbone_freezing(self):
        continued = {**self.current, 'epochs': 10, 'fork_freeze_sgin_backbone': False}
        self.assertEqual(validate_resume_options(self.current, continued), {})
        with self.assertRaises(ValueError):
            validate_resume_options(self.current, {**continued, 'freeze_sgin_backbone': False})

    def test_cannot_silently_unfreeze_a_full_frozen_parent(self):
        with self.assertRaises(ValueError):
            validate_resume_options({**self.saved, 'freeze_sgin': True}, self.current)

    def test_saved_warmup_ratio_is_preserved_even_when_effective_steps_are_zero(self):
        saved = {**self.saved, 'warmup_ratio': .01}
        current = {**self.current, 'warmup_ratio': .01}
        self.assertEqual(validate_resume_options(saved, current),
                         {'freeze_sgin_backbone': {'from': False, 'to': True}})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**current, 'warmup_ratio': 0.})


if __name__ == '__main__':
    unittest.main()
