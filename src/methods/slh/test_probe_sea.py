"""Training-free forecasting invariants. No model or dataset required."""

import unittest

from .probe_sea import forecast, spearman, summarize


def observation(step, scale, refresh=False, mass=0.5, terminal=False):
    return dict(
        step=step,
        refresh=refresh,
        terminal=terminal,
        edit_mass=mass,
        distance=dict(full=0.5, edit=0.25, bg=0.75),
        error=dict(full=scale * 0.5, edit=scale * 0.5, bg=scale * 0.25),
    )


class TestSeaProbe(unittest.TestCase):
    def test_refresh_precedes_update_and_skips_cannot_train(self):
        rows = [observation(2, 2, True), observation(3, 99), observation(4, 4, True), observation(5, 3)]
        forecast(rows, 0.5, 0.05)
        self.assertFalse(rows[0]["predictions"])
        self.assertEqual(rows[1]["predictions"], rows[2]["predictions"])
        self.assertFalse(rows[1]["gains"])
        self.assertEqual(rows[2]["predictions"]["full"]["global_ema"], 1.0)
        self.assertEqual(rows[3]["predictions"]["full"]["global_ema"], 1.5)
        self.assertEqual(rows[3]["predictions"]["edit"]["regional"], 1.5)
        self.assertEqual(rows[3]["predictions"]["edit"]["shared"], 0.75)
        self.assertEqual(rows[3]["predictions"]["full"]["frozen"], 1.0)

    def test_small_region_fallback_and_forced_terminal(self):
        rows = [
            observation(2, 2, True),
            observation(3, 5, True, 0.99),
            observation(4, 2),
            observation(5, 1, True, terminal=True),
        ]
        forecast(rows, 0.5, 0.05)
        self.assertEqual(set(rows[1]["gains"]), {"full"})
        self.assertFalse(rows[2]["predictions"]["edit"]["regional_ready"])
        self.assertFalse(rows[3]["gains"])
        summary = summarize([{"rows": rows, "anchors": [1, 2, 3, 5]}])
        self.assertEqual(summary["edit"]["scored_skips"], 1)
        self.assertEqual(summary["edit"]["regional_ready_skips"], 0)
        self.assertEqual(summary["full"]["scored_skips"], 1)

    def test_replay_and_missing_observations(self):
        rows = [observation(2, 2, True), observation(3, 4, True), observation(4, 4)]
        forecast(rows, 0.5, 0.05)
        forecast(rows, 1.0, 0.05)
        result = summarize([{"rows": rows, "anchors": [1, 2, 3]}])
        self.assertAlmostEqual(result["full"]["ema_mae_reduction"], 1)
        self.assertAlmostEqual(result["edit"]["ema_mae_reduction"], 1)
        self.assertIsNone(spearman([(1, 1), (1, 2), (1, 3)]))
        self.assertAlmostEqual(spearman([(1, 4), (1, 4), (2, 2), (3, 1)]), -1.0)
