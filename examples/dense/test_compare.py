"""Run with python3 examples/dense/test_compare.py from the repository root."""
import unittest

from compare import estimate, read


class TestDense(unittest.TestCase):
    def estimate(self, plan, bandwidth=200):
        comm = read("communication")
        comm["effective_one_way_GB_s"] = bandwidth
        return estimate(read("model"), read("hardware"), read("workload"), plan, comm)

    def test_layouts(self):
        for plan, expected in zip(read("parallel"), [(1.625, 4, 56), (3.25, 4, 24)]):
            weights, cache, _, sent, _ = self.estimate(plan)
            self.assertEqual((weights, cache, sent), expected)

    def test_bandwidth_only_changes_transfer_time(self):
        for plan in read("parallel"):
            base = self.estimate(plan)
            slow = self.estimate(plan, bandwidth=100)
            self.assertEqual(base[:4], slow[:4])
            startup_ms = 64 * 2 * (plan["tp"] - 1) / 1000
            self.assertAlmostEqual(slow[4] - startup_ms, 2 * (base[4] - startup_ms))

    def test_reject_non_shardable_plan(self):
        with self.assertRaises(ValueError):
            self.estimate({"tp": 3, "dp": 2})


if __name__ == "__main__":
    unittest.main()
