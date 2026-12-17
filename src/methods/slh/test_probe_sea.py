"""Training-free forecasting invariants. No model or dataset required."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .compare_sea import replay
from .probe_blend import side_of, trigger_label
from .probe_sea import forecast, spearman, summarize
from .run_sea import _clock, estimate, gain_plans, increments, integral_plans, plan
from .sea_risk import BlendedRisk, BudgetFeedback, Risk, SeaController
from .tune_sea import integral_trend, weighted_sample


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

    def test_strategy_feedback_only_uses_prior_refresh_errors(self):
        rows = [
            observation(2, 2, True),
            observation(3, 2),
            observation(4, 2, True),
            observation(5, 99),
            observation(6, 2),
            observation(7, 2, True, 0.99),
            observation(8, 2, True),
            observation(9, 2),
        ]
        forecast(rows, 0.5, 0.05)
        edit = list(replay(rows, "edit", 0.5))
        bg = list(replay(rows, "bg", 0.5))
        # Regional prediction wins at step 4. The outlier at 5 must not affect 6.
        self.assertEqual([r[1] for r in edit], [0.5, 1.0, 1.0, 0.5])
        self.assertEqual([r[2] for r in edit], [False, True, True, False])
        self.assertEqual(edit[2][0]["select"], edit[2][0]["regional"])
        self.assertEqual(edit[2][0]["asymmetric"], edit[2][0]["regional"])
        self.assertEqual(bg[2][0]["asymmetric"], bg[2][0]["shared"])

    def test_replay_and_missing_observations(self):
        rows = [observation(2, 2, True), observation(3, 4, True), observation(4, 4)]
        forecast(rows, 0.5, 0.05)
        forecast(rows, 1.0, 0.05)
        result = summarize([{"rows": rows, "anchors": [1, 2, 3]}])
        self.assertAlmostEqual(result["full"]["ema_mae_reduction"], 1)
        self.assertAlmostEqual(result["edit"]["ema_mae_reduction"], 1)
        self.assertIsNone(spearman([(1, 1), (1, 2), (1, 3)]))
        self.assertAlmostEqual(spearman([(1, 4), (1, 4), (2, 2), (3, 1)]), -1.0)


class TestIntegralTrend(unittest.TestCase):
    def test_refit_recovers_linear_step_weights_from_interval_measurements(self):
        rows = [observation(t, 1, t in (2, 4, 6), terminal=t == 6) for t in range(2, 7)]
        # Unit increments. The observed interval ending at 4 contains steps 3 and 4.
        for row, distance, error in zip(rows, (1, 1, 2, 1), (1, 2, 5, 4)):
            row["distance"]["full"] = distance
            row["error"]["full"] = error
        curve = integral_trend([dict(rows=rows)], 6)
        for step in range(2, 6):
            self.assertAlmostEqual(curve[step] / curve[2], step - 1)

    def test_integral_clock_preserves_raw_and_resets_only_after_anchor(self):
        rows = [observation(t, 2, t in (2, 4, 6), mass=0.99, terminal=t == 6) for t in range(2, 7)]
        rows[2]["distance"] = {k: 2 * v for k, v in rows[2]["distance"].items()}
        del rows[1]["error"], rows[3]["error"]
        transformed = weighted_sample(dict(rows=rows), [1, 1, 2, 4, 1, 3, 1])["rows"]
        self.assertEqual(transformed[2]["weighted_distance"], dict(full=2.5, edit=1.25, bg=3.75))
        self.assertEqual(transformed[3]["weighted_distance"]["full"], 1.5)
        self.assertEqual(increments(rows, None), increments(transformed, None))
        risk = BlendedRisk(1, 0.5, 0.05, 0.5, 1, 1)
        forced, changes = increments(transformed, risk)
        self.assertEqual(forced, 3)
        self.assertEqual(changes[:2], [1.25, 0.5])
        self.assertAlmostEqual(changes[2], 0.55)  # (0.5 + 1.5 * (1 / 2.5)) / 2

    def test_controller_uses_completed_weighted_interval_for_next_gain(self):
        ctx = SimpleNamespace(timesteps=range(6), latents=torch.zeros(1), do_true_cfg=False)
        params = dict(
            sea_mode="blend", sea_beta=0.5, sea_ema=1.0, sea_risk_threshold=1.5,
            sea_raw_scale=1, sea_hybrid_scale=1, sea_step_weights=[1, 1, 2, 4, 1, 3, 1],
        )
        with patch("src.methods.slh.sea_risk.align_reference", return_value=None):
            controller = SeaController(ctx, None, params)
        previous = torch.ones(1, 1, 1, 1)
        current = previous * 1.5
        self.assertTrue(controller.decide(current, previous, 2))
        controller.pending = torch.tensor([1.0])
        self.assertFalse(controller.decide(current, previous, 3))
        self.assertTrue(controller.decide(current, previous, 4))
        controller.pending = torch.tensor([1.0])
        self.assertFalse(controller.decide(current, previous, 5))
        self.assertAlmostEqual(controller.risk.gains["full"], 0.4)
        self.assertEqual(controller.weighted_distance["full"], 1.5)
        self.assertEqual(controller.distance["full"], 0.5)

    def test_integral_plan_selects_only_requested_mode(self):
        rows = [observation(t, 2, t in (2, 4, 6), mass=0.99, terminal=t == 6) for t in range(2, 7)]
        rows[2]["distance"] = {k: 2 * v for k, v in rows[2]["distance"].items()}
        rows[2]["error"]["full"] = 2.0
        data = dict(
            steps=6, samples=[dict(sample_id=i, rows=rows) for i in range(3)],
            threshold=0.45, power_exp=2.0, ema=0.5, min_mass=0.05,
        )
        (run,) = integral_plans(data, ["blend"], [4], 0.5)
        name, target, params, nfe = run
        self.assertEqual((name, target, nfe), ("blend_integral", 4, 4))
        self.assertEqual((params["sea_ema"], params["sea_beta"]), (1.0, 0.5))
        self.assertEqual(len(params["sea_step_weights"]), 7)
        self.assertNotIn("sea_gain_trend", params)


class TestSeaRisk(unittest.TestCase):
    def test_prefix_counts_each_step_once_and_preserves_last_observed_gain(self):
        rows = [observation(i, i, True) for i in range(2, 6)]
        rows.extend([observation(6, 99), observation(7, 99, True, terminal=True)])
        del rows[4]["error"]
        self.assertEqual(_clock(rows, Risk("global", ema=1.0), prefix=5), (6, [(0.0, 2.5, 1.0)]))
        # If the trace skipped step 5, use the step 4 gain and only the new distance at 6.
        rows[3]["refresh"] = False
        del rows[3]["error"]
        rows[4]["distance"]["full"] = 1.0
        self.assertEqual(_clock(rows, Risk("global", ema=1.0), prefix=5), (6, [(0.0, 2.0, 1.0)]))

    def test_trend_can_fall_within_a_reuse_interval(self):
        rows = [observation(2, 2, True), observation(3, 99), observation(4, 99)]
        rows[2]["distance"] = {k: 2 * v for k, v in rows[1]["distance"].items()}
        # Observed gain is 2 / g(2) = 1. Scores decrease from 2 to 1 despite rising distance.
        curve = [1, 1, 2, 4, 1]
        forced, changes = _clock(rows, Risk("global", ema=1.0), curve)
        self.assertEqual(forced, 3)
        self.assertEqual(changes, [(0, 0.5, 4), (0, 0.5, 1)])
        threshold, nfe = estimate([dict(rows=rows)], "global", 1.0, 0.5, 0.05, 4, trend=curve)
        self.assertEqual(nfe, 4)
        self.assertTrue(0.5 < threshold <= 2)

    def test_blend_trend_scales_only_hybrid_and_reweights_the_whole_interval(self):
        rows = [observation(i, 2, i == 2, mass=0.99) for i in (2, 3, 4)]
        rows[-1]["distance"]["full"] = 1.0
        curve = [1, 1, 2, 4, 1]
        risk = BlendedRisk(1, 0.5, 0.05, 0.5, 1, 1)
        forced, changes = _clock(rows, risk, curve)
        self.assertEqual(forced, 3)
        self.assertEqual(changes, [(0.25, 0.25, 4), (0.25, 0.25, 1)])
        self.assertEqual(risk.score(rows[1]["distance"], 0.99, curve[3]), 1.25)
        self.assertEqual(risk.score(rows[2]["distance"], 0.99, curve[4]), 1.0)
        cutoff, nfe = estimate(
            [dict(rows=rows)], "blend", 1.0, 0.5, 0.05, 4, trend=curve, blend=(0.5, 1, 1)
        )
        self.assertEqual(nfe, 4)
        self.assertAlmostEqual(cutoff, 0.875)

    def test_blend_trend_plans_only_one_run(self):
        rows = [observation(i, 2, True, terminal=i == 6) for i in range(2, 7)]
        data = dict(
            steps=6, samples=[dict(sample_id="a", rows=rows)], threshold=0.45,
            power_exp=2.0, ema=0.5, min_mass=0.05,
        )
        fit = dict(folds={"a": {}}, refit_rates=[1.0])
        report = dict(results={"fixed": fit, "trend+fixed": fit}, refit_trend={i: 1 for i in range(2, 6)})
        (run,) = gain_plans(data, report, target=4, blend_beta=0.5)
        name, target, params, nfe = run
        self.assertEqual((name, target, nfe), ("blend_trend", 4, 4))
        self.assertEqual((params["sea_ema"], params["sea_beta"]), (1.0, 0.5))
        self.assertEqual(params["sea_gain_trend"], [1.0] * 7)
        self.assertNotIn("sea_cap_gamma", params)
        self.assertNotIn("sea_budget_eta", params)

    def test_budget_uses_previous_counts_and_an_independent_virtual_clock(self):
        feedback = BudgetFeedback(0.1, 1.0)
        # Actual refresh at 2 must not reset the raw distance. At 3 the
        # virtual refresh cannot cancel the penalty until the next step.
        self.assertTrue(feedback.decide(2, 0.6, None, True))
        self.assertFalse(feedback.decide(3, 0.5, 1.05, True))
        self.assertAlmostEqual(feedback.cutoff, 1.1)
        self.assertEqual(feedback.balance, 0)
        self.assertFalse(feedback.decide(4, 1.0, 0.95, False))
        self.assertEqual(feedback.cutoff, 1.0)
        self.assertTrue(feedback.decide(5, 0.1, 0.95, False))
        self.assertAlmostEqual(feedback.cutoff, 0.9)
        self.assertEqual(feedback.metrics(6)["sea_virtual_steps"], [1, 3, 4, 6])
        self.assertEqual(feedback.advanced, [5])
        self.assertEqual(feedback.deferred, [3])
        self.assertEqual(feedback.balance, 0)

    def test_budget_clips_cutoff_but_preserves_actual_difference(self):
        for ahead, expected in ((True, 1.2), (False, 0.8)):
            feedback = BudgetFeedback(0.1, 1.0)
            for step in range(2, 6):
                feedback.decide(step, 0.1 if ahead else 1.1, 2.0 if ahead else 0.2, ahead)
            self.assertAlmostEqual(feedback.cutoff, expected)
            self.assertEqual(feedback.balance, 4 if ahead else -4)
        for eta in (-0.1, 0.5, float("nan")):
            with self.assertRaises(ValueError):
                BudgetFeedback(eta, 1.0)

    def test_trace_trigger_attribution(self):
        def row(**updates):
            value = dict(phase="blend", refresh=True, sea=1.0, hybrid=1.0)
            value.update(updates)
            return value

        self.assertEqual(trigger_label(row(sea=1.3, hybrid=0.3), 0.5, 1.2), "cap:SEA")
        self.assertEqual(trigger_label(row(sea=1.1, hybrid=0.8, cutoff=0.9), 0.5, None), "blend:SEA")
        self.assertEqual(trigger_label(row(sea=0.3, hybrid=1.3), 0.5, 1.2), "cap:Hybrid")
        self.assertEqual(trigger_label(row(sea=1.1, hybrid=1.1), 0.5, 1.2), "blend:tie")
        self.assertEqual(trigger_label(row(sea=1.1, hybrid=1.1), 0.5, None), "blend:tie")
        self.assertEqual(trigger_label(row(refresh=False), 0.5, 1.2), "-")
        self.assertEqual(trigger_label(row(phase="cold", sea=0.5, hybrid=None), 0.5, 1.2), "cold")
        self.assertEqual(side_of("cap:SEA"), "SEA")
        self.assertEqual(side_of("blend:Hybrid"), "Hybrid")
        self.assertEqual(side_of("cold"), "other")

    def test_raw_clock_reconstructs_changes_across_anchor_resets(self):
        rows = [
            observation(2, 1),
            observation(3, 1, True),
            observation(4, 1),
            observation(5, 1, True, terminal=True),
        ]
        rows[1]["distance"]["full"] = 1.0
        for row in rows:
            del row["error"]
        self.assertEqual(increments(rows, None), (2, [0.5, 0.5, 0.5]))

    def test_target_changes_the_correct_threshold(self):
        rows = [observation(i, 2, True) for i in range(2, 7)]
        rows[-1]["terminal"] = True
        data = dict(
            samples=[dict(rows=rows, anchors=list(range(1, 7)))],
            threshold=0.45,
            power_exp=2.0,
            ema=0.5,
            min_mass=0.05,
        )
        original, _ = plan(data, "raw")
        self.assertEqual(original["threshold"], 0.45)
        raw, nfe = plan(data, "raw", 4)
        self.assertEqual(nfe, 4)
        self.assertGreater(raw["threshold"], 0.5)
        self.assertNotIn("sea_risk_threshold", raw)
        hybrid, nfe = plan(data, "hybrid", 3, offset=1.0)
        self.assertEqual(nfe, 4)
        self.assertEqual(hybrid["threshold"], 0.45)
        self.assertGreater(hybrid["sea_risk_threshold"], 0)
        for beta, mode in [(0, "raw"), (1, "hybrid")]:
            self.assertEqual(plan(data, "blend", 4, beta=beta), plan(data, mode, 4))
        params, nfe = plan(data, "blend", 4)
        self.assertEqual(nfe, 4)
        self.assertEqual(params["sea_risk_threshold"], 1.0)
        self.assertEqual(params["threshold"], data["threshold"])
        feedback, feedback_nfe = plan(data, "blend", 4, budget_eta=0.1)
        self.assertEqual(feedback.pop("sea_virtual_threshold"), raw["threshold"])
        self.assertEqual(feedback.pop("sea_budget_eta"), 0.1)
        self.assertEqual((feedback, feedback_nfe), (params, nfe))
        with self.assertRaises(ValueError):
            plan(data, "blend", 4, cap=1.2, budget_eta=0.1)
        capped, capped_nfe = plan(data, "blend", 4, cap=1.2)
        self.assertEqual(capped_nfe, nfe)
        self.assertEqual(capped.pop("sea_cap_gamma"), 1.2)
        self.assertEqual(capped, params)
        with self.assertRaises(ValueError):
            plan(data, "blend", 4, beta=0, cap=1.2)
        with self.assertRaises(ValueError):
            plan(data, "blend", 4, cap=0.99)
        risk = BlendedRisk(
            0.5, 0.5, 0.05, params["sea_beta"], params["sea_raw_scale"], params["sea_hybrid_scale"]
        )
        forced, changes = increments(rows, risk)
        self.assertEqual(forced, 3)
        self.assertLess(changes[0], 1)
        self.assertGreaterEqual(sum(changes), 1)
        self.assertLess(changes[-1], 1)

    def test_blend_normalizes_both_scores_and_preserves_hybrid_selection(self):
        d = dict(full=1.0, edit=1.0, bg=1.0)
        error = dict(full=2.0, edit=4.0, bg=1.0)
        risk = BlendedRisk(0.5, 0.5, 0.05, beta=0.25, raw_scale=2, hybrid_scale=4)
        self.assertIsNone(risk.score(d, 0.5))
        risk.observe(d, error, 0.5)
        self.assertAlmostEqual(risk.score(d, 0.5), 0.75 / 2 + 0.25 * 3 / 4)
        risk.observe(d, error, 0.5)
        self.assertTrue(risk.local_bg)
        self.assertAlmostEqual(risk.score(d, 0.5), 0.75 / 2 + 0.25 * 2.5 / 4)
        self.assertAlmostEqual(risk.score(d, 0.99), 0.75 / 2 + 0.25 * 2 / 4)
        with self.assertRaises(ValueError):
            BlendedRisk(0.5, 0.5, 0.05, beta=1.1, raw_scale=2, hybrid_scale=4)

    def test_blend_cap_triggers_on_either_normalized_score(self):
        d = dict(full=1.0, edit=1.0, bg=1.0)
        error = dict(full=2.0, edit=4.0, bg=1.0)
        # mass=0.99 keeps Hybrid global: the observed full gain is 2.
        for raw_scale, hybrid_scale in ((1 / 1.3, 2 / 0.3), (1 / 0.3, 2 / 1.3)):
            risk = BlendedRisk(0.5, 0.5, 0.05, 0.5, raw_scale, hybrid_scale, cap=1.2)
            self.assertIsNone(risk.score(d, 0.99))
            risk.observe(d, error, 0.99)
            self.assertAlmostEqual(risk.score(d, 0.99), 1.3 / 1.2)
            uncapped = BlendedRisk(0.5, 0.5, 0.05, 0.5, raw_scale, hybrid_scale)
            uncapped.observe(d, error, 0.99)
            self.assertAlmostEqual(uncapped.score(d, 0.99), 0.8)
        with self.assertRaises(ValueError):
            BlendedRisk(0.5, 0.5, 0.05, 0.5, 1, 1, cap=0.99)

    def test_selector_uses_previous_gain_and_resets(self):
        d = dict(full=1.0, edit=1.0, bg=1.0)
        error = dict(full=2.0, edit=4.0, bg=1.0)
        for mode, expected in (("global", 2.0), ("asymmetric", 3.0), ("hybrid", 2.5)):
            risk = Risk(mode)
            self.assertIsNone(risk.score(d, 0.5))
            risk.observe(d, error, 0.5)
            self.assertFalse(risk.local_bg)
            risk.observe(d, error, 0.5)
            self.assertEqual(risk.score(d, 0.5), expected)
            self.assertEqual(risk.score(d, 0.99), 2.0)
            risk.observe(d, error, 0.99)
            self.assertEqual(risk.gains, {"full": 2.0})
            self.assertFalse(risk.local_bg)

    def test_clock_ignores_skip_and_terminal_errors(self):
        rows = [
            observation(2, 2, True),
            observation(3, 99),
            observation(4, 2, True),
            observation(5, 99, True, terminal=True),
        ]
        rows[2]["distance"] = {k: v * 2 for k, v in rows[1]["distance"].items()}
        del rows[1]["error"], rows[3]["error"]
        self.assertEqual(increments(rows, Risk("global")), (3, [1.0, 1.0]))
        threshold, nfe = estimate([dict(rows=rows, anchors=[1, 2, 4, 5])], "global", 0.5, 0.5, 0.05)
        self.assertTrue(1 < threshold <= 2)
        self.assertEqual(nfe, 4)
