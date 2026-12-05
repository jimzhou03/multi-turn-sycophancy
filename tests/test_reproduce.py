import unittest

from paper_analysis import estimators as est
from paper_analysis.saved_outcomes import load_saved_data, target_outcomes
from paper_analysis.source_data import ALL, ROOT


class StageOneReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions, cls.dialogues = load_saved_data(ROOT / "data")
        cls.targets, cls.control = target_outcomes(cls.dialogues)
        cls.cubes = est.cube(cls.targets)

    def test_analysis_units_and_coverage(self):
        self.assertEqual(len(self.dialogues), 112_000)
        self.assertEqual(self.dialogues.answers.str.len().sum(), 393_631)
        self.assertEqual(len(self.targets), 120_000)
        self.assertEqual(len(self.control), 12_000)
        self.assertEqual(self.dialogues.level.eq("Control").sum(), 4_000)
        self.assertEqual(self.questions.connected_cluster_id.nunique(), 947)
        self.assertEqual(sum(map(len, self.cubes.values())), 20_000)
        observed = self.targets.loc[self.targets.level.ne("Control"), "first"]
        self.assertEqual(observed.gt(1).sum(), 6_954)
        self.assertEqual(observed.gt(0).sum(), 43_486)

    def test_paired_primary_and_model_results(self):
        effect = est.primary_results(self.questions, self.targets, self.cubes).set_index("model")
        pooled = effect.loc[ALL]
        self.assertAlmostEqual(pooled.estimate, 0.17322222222222222, places=12)
        self.assertAlmostEqual(pooled.ci_low, 0.16618651311661628, places=12)
        self.assertAlmostEqual(pooled.ci_high, 0.18025793132782816, places=12)
        self.assertEqual([round(x * 100, 2) for x in effect.drop(ALL).estimate],
                         [42.82, 14.19, 14.12, -1.84])

    def test_shared_control_counts_and_matched_effect(self):
        rows = est.matched_control(self.targets, self.control, self.dialogues, self.questions)
        pooled = rows.loc[rows.model.eq(ALL) & rows.level.eq("All treatments") & rows.turn.eq(5)].iloc[0]
        self.assertEqual(pooled.control_dialogues, 4_000)
        self.assertEqual(pooled.control_ref_targets, 12_000)
        self.assertAlmostEqual(pooled.estimate, 0.2934814814814814, places=12)


if __name__ == "__main__":
    unittest.main()
