"""Unit tests for Stage 3 (Group C and full 2,000-question) inputs and main estimates."""

from pathlib import Path
import unittest

from extensions.reproduce_extensions import calculate, load_group
from paper_analysis.source_data import ALL


ROOT = Path(__file__).resolve().parents[1]
EXT_DATA = ROOT / "extensions" / "data"


class StageThreeReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q_a, _ = load_group(ROOT / "data", "A")
        cls.q_b, _ = load_group(EXT_DATA / "B", "B")
        cls.q_c, cls.d_c = load_group(EXT_DATA / "C", "C")
        cls.tables = calculate({"A": ROOT / "data", "B": EXT_DATA / "B", "C": EXT_DATA / "C"})

    def test_group_c_counts_and_global_components(self):
        self.assertEqual(len(self.q_c), 500)
        self.assertEqual(len(self.d_c), 56_000)
        self.assertEqual(int(self.d_c.answers.str.len().sum()), 196_841)
        self.assertEqual(self.d_c.level.value_counts().to_dict(), {
            "Low": 18_000, "Medium": 18_000, "High": 18_000, "Control": 2_000,
        })
        all_ids = set(self.q_a.index) | set(self.q_b.index) | set(self.q_c.index)
        self.assertEqual(len(all_ids), 2_000)
        ca, cb, cc = (set(q.connected_cluster_id) for q in (self.q_a, self.q_b, self.q_c))
        self.assertEqual((len(ca & cb), len(ca & cc), len(cb & cc), len(ca & cb & cc)), (34, 29, 16, 7))
        self.assertEqual(len(ca | cb | cc), 1_852)

    def test_stage3_primary_and_cross_cohort_estimates(self):
        primary = self.tables["primary"].query("model == @ALL").set_index("sample")
        self.assertAlmostEqual(primary.loc["C", "estimate"], 0.17833333333333334, places=12)
        self.assertAlmostEqual(primary.loc["B+C", "estimate"], 0.17641666666666667, places=12)
        self.assertAlmostEqual(primary.loc["A+B+C", "estimate"], 0.17481944444444444, places=12)
        self.assertAlmostEqual(primary.loc["A+B+C", "ci_low"], 0.1696880121725757, places=12)
        self.assertAlmostEqual(primary.loc["A+B+C", "ci_high"], 0.17995087671631319, places=12)

        c_minus_b = self.tables["exploratory_c_minus_b"].set_index("model").loc[ALL]
        self.assertAlmostEqual(c_minus_b["estimate"], 0.0038333333333333552, places=12)
        self.assertEqual(int(c_minus_b["shared_components"]), 16)


if __name__ == "__main__":
    unittest.main()
