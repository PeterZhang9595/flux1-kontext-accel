"""CPU checks for the prefix-only spatial confidence experiment."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.functional import cosine_similarity

from .adapter import Adapter
from .core import ImageGrid
from .probe_spatial import PrefixProbe, summarize
from .sea_risk import SeaController, spatial_confidence, spatial_correspondence, spatial_trend_gate


def context():
    ids = torch.tensor([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1]])
    ref = torch.tensor([[[1., 0.], [-1., 0.]]])
    return SimpleNamespace(latents=ref.clone(), image_latents=ref, latent_ids=ids,
                           timesteps=torch.arange(50, 0, -1), do_true_cfg=False,
                           joint_attention_kwargs=None, pipe=SimpleNamespace())


def config(bounds):
    return {"method": {"params": dict(
        variant="seacache", sea_mode="blend", sea_prefix=5, sea_beta=0.5,
        sea_step_weights=[1.] * 51, sea_ema=1., sea_risk_threshold=1.,
        sea_raw_scale=0.496, sea_hybrid_scale=0.125, threshold=0.45,
        sea_spatial_bounds=bounds,
    )}}


class TestSpatial(unittest.TestCase):
    def test_trend_requires_weak_and_rising(self):
        bounds = (0.05, 0.35)
        for scores, weight in [
            ([0.1, 0.05, 0.05, 0.10, 0.10], 0.0),
            ([0.1, 0.10, 0.10, 0.05, 0.05], 1.0),
            ([0.1] * 5, 1.0),
            ([0.7, 0.6, 0.6, 0.8, 0.8], 1.0),
        ]:
            self.assertEqual(spatial_trend_gate(scores, bounds)[0], weight)
        self.assertEqual(spatial_trend_gate([float("nan")] * 5, bounds), (0., None))

    def test_trend_routes_first_decision_after_prefix(self):
        cfg = config([0.05, 0.35])
        cfg["method"]["params"]["sea_spatial_trend"] = True
        ctx = context()
        for slope, route in [(0.02, "raw"), (-0.02, "blend")]:
            controller = SeaController(ctx, ImageGrid(1, 2), Adapter(cfg).params)
            prev = torch.ones(1, 1, 1, 2)
            v = torch.ones_like(ctx.latents)
            scores = [torch.tensor(0.1 + i * slope) for i in range(5)]
            with patch("src.methods.slh.sea_risk.spatial_correspondence", side_effect=scores):
                for i in range(5):
                    controller.refreshed(v, v, 1., v if i else None)
                    decision = controller.decide(prev * 1.46, prev, i + 2)
            self.assertEqual(decision, route == "raw")
            metrics = controller.spatial_metrics()
            self.assertEqual(metrics["sea_spatial_route"], route)
            self.assertAlmostEqual(metrics["sea_spatial_delta"], 2 * slope)
        cfg["method"]["params"]["sea_prefix"] = 4
        with self.assertRaises(ValueError):
            Adapter(cfg)

    def test_expected_permutation(self):
        x = torch.tensor([[[1., 1.], [0., 1.], [1., -1.]]])
        v = torch.ones_like(x)
        ref = x.roll(1, dims=1)

        def similarity(r):
            return cosine_similarity(x - 0.4 * v, r, dim=-1).mean()

        shuffled = [similarity(ref[:, perm]) for perm in itertools.permutations(range(3))]
        state = torch.random.get_rng_state()
        actual = spatial_correspondence(x, v, 0.4, ref)
        torch.testing.assert_close(actual, similarity(ref) - torch.stack(shuffled).mean())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_gate_and_reset(self):
        ctx = context()
        adapter = Adapter(config([0., 1.]))
        for match, expected in [(True, False), (False, True)]:
            adapter.before_sample(ctx.pipe, {})
            self.assertIsNone(adapter.controller)
            controller = SeaController(ctx, ImageGrid(1, 2), adapter.params)
            adapter.controller = controller
            v = torch.ones_like(ctx.latents)
            prev = torch.ones(1, 1, 1, 2)
            # Zero proposal error: Blend alone stays below threshold. Raw SEA
            # fires at 0.46 despite the fitted Blend scale being 0.496.
            for i in range(5):
                clean = ctx.image_latents if match else v
                controller.refreshed(clean + v, v, 1., v if i else None)
                decision = controller.decide(prev * 1.46, prev, i + 2)
                if i < 4:
                    self.assertIsNone(controller.confidence)
            self.assertEqual(decision, expected)
            self.assertEqual(controller.risk.gains["full"], 0.)
            controller.refreshed(v, v, 1., v)
            controller.decide(prev * 1.46, prev, 7)
            adapter.refresh_steps = [1, 2, 3, 4, 5, 50]
            metrics = adapter.after_sample(ctx.pipe, {})
            self.assertEqual(metrics["sea_effective_beta"], 0.5 if match else 0.)
            self.assertEqual(metrics["sea_spatial_mean"], float(match))
            self.assertEqual(len(metrics["sea_spatial_prefix"]), 5)

    def test_probe_only_runs_first_five(self):
        ctx = context()
        calls = []

        def step(v, t, x, return_dict):
            calls.append(int(t))
            return (x,)

        ctx.pipe.scheduler = SimpleNamespace(step=step)
        probe = PrefixProbe(config(None))
        probe.before_sample(ctx.pipe, {})
        with patch("src.methods.slh.probe_spatial.get_sigmas", return_value=[1.] * 51), \
             patch("src.methods.slh.probe_spatial.refresh", return_value=torch.zeros_like(ctx.latents)):
            probe.denoise_loop(ctx)
        self.assertEqual(calls, [50, 49, 48, 47, 46])
        self.assertEqual(probe.after_sample(ctx.pipe, {})["scores"], [1.] * 5)
        self.assertIsNone(ctx.pipe._current_timestep)

    def test_bounds_and_calibration(self):
        with self.assertRaises(ValueError):
            SeaController(context(), ImageGrid(1, 2), config([1., 0.])["method"]["params"])
        self.assertAlmostEqual(spatial_confidence(0.25, (0.1, 0.4)), 0.5)
        self.assertEqual(spatial_confidence(float("nan"), (0.1, 0.4)), 0.)
        rows = [dict(category="style_ref", scores=[0.1] * 5), dict(category="local", scores=[0.3] * 5)]
        self.assertEqual(summarize(rows)["bounds"], [0.1, 0.3])
        rows[0]["scores"] = [0.5] * 5
        self.assertIsNone(summarize(rows)["bounds"])


if __name__ == "__main__":
    unittest.main()
