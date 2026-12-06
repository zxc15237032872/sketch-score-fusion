"""Guard the user's joint criterion against RMSE and SROCC-only selection."""
import math
import unittest

from checkpoint_selection import ATTRIBUTES, QWK_KEY, SCORE_KEY, best_epoch, selection_score, with_selection_metrics


class CheckpointSelectionTests(unittest.TestCase):
    def test_joint_score_wins_over_lower_rmse_and_higher_srocc(self):
        history = [
            {'epoch': 1, QWK_KEY: .6, 'Val_Image_Total_SROCC': .95, 'Val_Image_Total_RMSE': 2},
            {'epoch': 2, QWK_KEY: .9, 'Val_Image_Total_SROCC': .85, 'Val_Image_Total_RMSE': 5},
        ]
        self.assertEqual(best_epoch(history)['epoch'], 2)
        self.assertAlmostEqual(best_epoch(history)[SCORE_KEY], 1.75)

    def test_native_qwk_uses_all_five_attributes_including_appeal(self):
        metrics = {f'Val_SGIN_Ordinal_Attr_{a}_QWK': .2 for a in ATTRIBUTES}
        metrics['Val_SGIN_Ordinal_Attr_artistic_infectivity_QWK'] = 1.
        metrics.update({QWK_KEY: .99, 'Val_Image_Total_SROCC': .8,
                        'Val_Avg_Attr_SROCC': .99})
        result = with_selection_metrics(metrics)
        self.assertAlmostEqual(result[QWK_KEY], .36)
        self.assertAlmostEqual(result[SCORE_KEY], 1.16)
        self.assertEqual(metrics[QWK_KEY], .99)  # Do not mutate saved history.

    def test_incomplete_attribute_set_cannot_silently_average_four(self):
        metrics = {f'Val_SGIN_Ordinal_Attr_{a}_QWK': .8 for a in ATTRIBUTES[1:]}
        metrics.update({QWK_KEY: .8, 'Val_Image_Total_SROCC': .9})
        self.assertIsNone(selection_score(metrics))

    def test_stale_saved_sum_does_not_override_components(self):
        metrics = {QWK_KEY: .7, 'Val_Image_Total_SROCC': .8, SCORE_KEY: 9.}
        self.assertAlmostEqual(selection_score(metrics), 1.5)

    def test_missing_or_nonfinite_metrics_do_not_fall_back_to_rmse(self):
        for metrics in ({'Val_Image_Total_RMSE': 0.1},
                        {QWK_KEY: math.nan, 'Val_Image_Total_SROCC': .9},
                        {QWK_KEY: .9, 'Val_Image_Total_SROCC': math.inf},
                        {QWK_KEY: True, 'Val_Image_Total_SROCC': .9}):
            self.assertIsNone(selection_score(metrics))
        self.assertIsNone(best_epoch([{'Val_Image_Total_RMSE': .1}]))

    def test_equal_joint_score_keeps_first_epoch(self):
        history = [{'epoch': epoch, QWK_KEY: .8, 'Val_Image_Total_SROCC': .9,
                    'Val_Image_Total_RMSE': rmse} for epoch, rmse in ((1, 5), (2, 2))]
        self.assertEqual(best_epoch(history)['epoch'], 1)

    def test_negative_but_finite_joint_scores_are_valid(self):
        self.assertAlmostEqual(selection_score({QWK_KEY: -.5, 'Val_Image_Total_SROCC': -.2}), -.7)


if __name__ == '__main__':
    unittest.main()
