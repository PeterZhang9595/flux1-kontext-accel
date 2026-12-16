"""Test projected dynamics, probe isolation, fixed NFE and diagnostics without FLUX weights."""

import json
import unittest
from pathlib import Path

import torch

from src.config import load_config
from .adapter import Adapter
from .replay_projection import future_change, interpolated_endpoint, project_change
from .projection import Anchor, Feedback, Window, estimate
from .probe_projection import Probe, summarize
from .test_idea4 import simulate


def config(mode, limit=0.5):
    return load_config(
        Path(__file__).resolve().parents[3] / "configs/methods/slh.yaml",
        {
            "method.params.variant": "fixed_post",
            "method.params.projection_mode": mode,
            "method.params.projection_max_delta": limit,
        },
    )


class TestProjection(unittest.TestCase):
    def test_interpolated_endpoint_and_projection(self):
        a = Anchor(0, None, torch.tensor([2.0, 4.0]))
        b = Anchor(3, None, torch.tensor([6.0, 8.0]))
        sigmas = [1.0, 0.9, 0.7, 0.6, 0.4, 0.0]
        ref = interpolated_endpoint(torch.zeros(2), a, b, sigmas)
        # The first step at a already ran. Remaining velocities are [3,5] and [5,7].
        torch.testing.assert_close(ref, torch.tensor([-1.1, -1.7]))
        raw, clipped, _ = project_change(ref, torch.tensor([1.0, 0.0]), 0.5)
        self.assertAlmostEqual(raw.item(), -1.1, places=5)
        self.assertEqual(clipped.item(), -0.5)

    def test_three_anchor_innovation(self):
        sigmas = [1.0, 0.9, 0.7, 0.6, 0.4, 0.0]
        # q(k) = k^2. Subtract the PoST line 3*k and integrate over k=1,2.
        b = torch.tensor([9.0])
        c = torch.tensor([16.0])
        correction = future_change(0, 3, 4, b, c, sigmas)
        self.assertAlmostEqual(correction.item(), 0.6, places=6)
        self.assertAlmostEqual(future_change(0, 3, 4, b, 0.75 * c, sigmas).item(), 0.0, places=6)

    def test_alternative_budgets_and_timing(self):
        base, _, common = simulate(Adapter(config("disabled")), 50, 12)
        for mode in ("linear", "v2", "v3", "future"):
            adapter = Adapter(config(mode))
            image, count, metrics = simulate(adapter, 50, 12)
            self.assertEqual(count, 16)
            self.assertEqual(metrics["refresh_steps"], common["refresh_steps"])
            self.assertTrue(torch.isfinite(image).all())
            self.assertEqual(len(metrics["projection"]), 0 if mode == "linear" else 8)
            if mode != "linear":
                self.assertEqual(metrics["projection"][0]["applied_at"], 11 if mode == "v3" else 16)
                self.assertTrue(torch.equal(base, simulate(Adapter(config(mode, 0)), 50, 12)[0]))

    def test_affine_field_both_signs_and_orthogonal_component(self):
        sigmas = [1, 0.95, 0.87, 0.78, 0.7, 0.55, 0]
        d = torch.tensor([0.05, 0.0])

        def f(x, i):
            return torch.tensor([1.3 * x[0] + 0.7 * sigmas[i] + 0.1, 100 * i])

        a = Anchor(0, torch.tensor([0.5, 0.0]), f(torch.tensor([0.5, 0.0]), 0))
        # A nonzero replay at a must be accounted for.
        start = a.x + (sigmas[1] - sigmas[0]) * a.velocity + torch.tensor([0.03, 0.0])
        target = start
        for k in [1, 2]:
            target = target + (sigmas[k + 1] - sigmas[k]) * f(target, k)
        c = Anchor(5, torch.tensor([0.9, 3.0]), f(torch.tensor([0.9, 3.0]), 5))
        for alpha in [0.7, 1.0, 1.25, 2.0]:
            x = target - alpha * d
            b = Anchor(3, x, f(x, 3))
            fit = estimate(Window(a, start, d), b, c, sigmas, 0.5)
            self.assertTrue(fit.accepted)
            self.assertAlmostEqual(float(fit.slope), 1.3, places=5)
            self.assertAlmostEqual(float(fit.alpha), alpha, places=5)
            post = c.x + torch.tensor([0.11, 0.46])
            changed = fit.apply(post, d)
            self.assertEqual(changed[1], post[1])
            self.assertAlmostEqual(float(changed[0] - post[0]), min(alpha - 1, 0.5) * 0.05, places=6)

    def test_unidentifiable_and_zero_direction(self):
        x = torch.tensor([1.0])
        a, b, c = [Anchor(i, (4 - i) * x, i * x) for i in (0, 2, 3)]
        for d in (x, x * 0):
            fit = estimate(Window(a, 3 * x, d), b, c, [1, 0.75, 0.5, 0.25, 0], 0.5)
            self.assertFalse(fit.accepted)
            self.assertTrue(torch.equal(fit.apply(x, d), x))

    def test_adjacent_next_anchor_does_not_drop_pending_update(self):
        f = Feedback("apply", 0.5)
        x = torch.tensor([1.0])
        s = [1, 0.75, 0.5, 0.25, 0]
        f.advance(Anchor(0, x, x), x, None, False, s)
        f.advance(Anchor(2, x, x), x + 0.2, x - 0.25, True, s)
        result = f.advance(Anchor(3, 2 * x, x), 2 * x, x, False, s)
        self.assertAlmostEqual(result.item(), 1.9, places=6)
        self.assertIsNone(f.pending)
        self.assertEqual(len(f.metrics()), 1)

    def test_fixed_budget_and_sample_reset(self):
        baseline, calls, metrics = simulate(Adapter(config("disabled")), 50, 12)
        self.assertEqual(calls, 16)
        for mode in ("probe", "apply"):
            adapter = Adapter(config(mode))
            actual, calls, rows = simulate(adapter, 50, 12)
            self.assertEqual(calls, 16)
            self.assertEqual(rows["refresh_steps"], metrics["refresh_steps"])
            self.assertEqual([r["b"] for r in rows["projection"]], [11, 16, 21, 28, 36, 43, 47, 49])
            self.assertEqual(rows["projection"][-1]["c"], 50)
            if mode == "probe":
                self.assertTrue(torch.equal(actual, baseline))
            simulate(adapter, 50, 9)
            self.assertTrue(torch.equal(actual, simulate(adapter, 50, 12)[0]))
        self.assertTrue(torch.equal(baseline, simulate(Adapter(config("apply", 0)), 50, 12)[0]))

    def test_probe_same_input_extra_calls_never_enter_sampler(self):
        class Ref:
            inputs = {i: torch.zeros(1, 4, 2) for i in range(50)}

        Ref.inputs[0] = torch.randn((1, 4, 2), generator=torch.Generator().manual_seed(3))
        baseline = simulate(Adapter(config("disabled")), 50, 3)[0]
        for check in [False, True]:
            actual, calls, metrics = simulate(Probe(config("probe"), Ref(), check), 50, 3)
            self.assertTrue(torch.equal(actual, baseline))
            self.assertEqual(calls, 24 if check else 16)
            rows = metrics["projection"]
            self.assertEqual("observed_slope" in rows[0], check)
            summary = summarize([dict(rows=rows, base_mse=1.0, apply_mse=0.95)])
            self.assertAlmostEqual(summary["final_latent_reduction"], 0.05)
            json.dumps(summary, allow_nan=False)
