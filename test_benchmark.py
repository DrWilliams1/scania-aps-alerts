import unittest

import numpy as np

from benchmark import choose_policy, measure, operating_curve


class PolicyTests(unittest.TestCase):
    def test_ties_are_not_split(self):
        y, p = [0, 1, 1, 0], [.8, .8, .7, .1]
        curve = operating_curve(y, p)
        self.assertEqual(curve.alerts.tolist(), [0, 2, 3, 4])
        for r in curve.itertuples():
            measured = measure(y, p, r.threshold)
            for field in ("alerts", "detected", "false_alerts", "missed", "challenge_cost"):
                self.assertEqual(measured[field], getattr(r, field))

    def test_no_alerts_is_a_valid_policy(self):
        y, p = [1, 0], [1., .2]
        curve = operating_curve(y, p)
        policy = choose_policy(curve, len(y))["validation_budget_2pct"]
        self.assertGreater(policy.threshold, 1.)
        self.assertEqual(measure(y, p, policy.threshold)["alerts"], 0)
        self.assertEqual(measure(y, p, policy.threshold)["challenge_cost"], 500)

    def test_capacity_and_minimum_are_distinct(self):
        y, p = np.zeros(100, dtype=int), np.linspace(.999, 0, 100)
        y[[0, 2, 3]] = 1
        policies = choose_policy(operating_curve(y, p), len(y))
        self.assertEqual(policies["minimum_challenge_cost"].alerts, 4)
        self.assertLessEqual(policies["validation_budget_2pct"].alerts, 2)


if __name__ == "__main__":
    unittest.main()
