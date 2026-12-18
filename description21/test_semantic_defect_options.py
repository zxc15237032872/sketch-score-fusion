"""Explicit, fixed-budget semantic forks; these tests require no ML runtime."""
import unittest

from training_resume import validate_resume_options


class SemanticDefectOptionTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(scoring_model='sgin', seed=42, fold=0, epochs=1,
                          lambda_tag=.3, lambda_text=1., lr=8e-5, sgin_lr=1e-5,
                          warmup_ratio=.01, freeze_sgin=False)
        self.fork = {**self.saved, 'epochs': 2, 'freeze_sgin': True, 'lambda_tag': .15,
                     'lambda_semantic_tag': .15, 'fork_semantic_defect': True}

    def test_explicit_three_declared_changes_only(self):
        self.assertEqual(set(validate_resume_options(self.saved, self.fork)),
                         {'freeze_sgin', 'lambda_tag', 'lambda_semantic_tag'})

    def test_already_frozen_parent_has_only_two_loss_changes(self):
        self.assertEqual(set(validate_resume_options({**self.saved, 'freeze_sgin': True}, self.fork)),
                         {'lambda_tag', 'lambda_semantic_tag'})

    def test_ordinary_resume_cannot_silently_add_head(self):
        with self.assertRaises(ValueError):
            validate_resume_options(self.saved, {**self.fork, 'fork_semantic_defect': False})

    def test_continuation_of_semantic_variant_is_strict(self):
        current = {**self.fork, 'epochs': 3, 'fork_semantic_defect': False}
        self.assertEqual(validate_resume_options(self.fork, current), {})
        with self.assertRaises(ValueError):
            validate_resume_options(self.fork, {**current, 'lambda_semantic_tag': .1})

    def test_rejects_extra_changes_loss_budget_and_combined_forks(self):
        for diff in ({'seed': 43}, {'lr': 1e-4}, {'lambda_text': .2}, {'warmup_ratio': 0},
                     {'lambda_tag': .3}, {'lambda_semantic_tag': .2}, {'lambda_tag': 0},
                     {'freeze_sgin': False}, {'sgin_frozen_eval': True},
                     {'fork_freeze_sgin': True}, {'fork_text_loss': True}):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                validate_resume_options(self.saved, {**self.fork, **diff})


if __name__ == '__main__':
    unittest.main()
