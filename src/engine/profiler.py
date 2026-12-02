from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import torch


class StageProfiler:
    """
    Non-blocking three-level stage timer built on `torch.cuda.Event(enable_timing=True)`.

    Timing levels:
    - L1 (`category="top"`): End-to-end & 4 top-level pipeline stages (`timings_ms`).
      Always recorded when `enabled=True`.
    - L2/L3 (`category="denoise_breakdown"`): Sub-stages inside denoising (`denoise_breakdown_ms`),
      including engine sub-stages (`denoise_setup_ms`, `denoise_dit_cond_ms`, `denoise_scheduler_ms`, ...)
      and adapter custom stages (`method_*_ms`). Recorded only when `denoise_breakdown_timing=True`.
    - L3 (`step(step_idx)`): Per-step denoising latency array (`step_timings_ms`).
      Recorded only when `step_level_timing=True`.

    Design note:
    - Recording CUDA events never triggers CPU-GPU synchronization, keeping kernel launches and
      `torch.compile` unblocked.
    - `torch.cuda.synchronize()` is called ONCE inside `finalize()` / `finalize_detailed()`.
    """

    def __init__(
        self,
        enabled: bool = True,
        measure_vram: bool = True,
        device: str | torch.device = "cuda",
        denoise_breakdown_timing: bool = False,
        step_level_timing: bool = False,
    ) -> None:
        self.enabled = enabled
        self.measure_vram = measure_vram
        self.denoise_breakdown_timing = denoise_breakdown_timing
        self.step_level_timing = step_level_timing
        self.use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
        self.device = torch.device(device) if self.use_cuda else torch.device("cpu")

        # Separate storage keeps L1 top stages strictly isolated from L2/L3 breakdown & steps
        self._top_cuda_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._top_cpu_spans: dict[str, float] = {}

        self._breakdown_cuda_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._breakdown_cpu_spans: dict[str, float] = {}

        self._step_cuda_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        self._step_cpu_spans: list[tuple[int, float]] = []

        # Populated on finalize
        self.timings_ms: dict[str, float] = {}
        self.denoise_breakdown_ms: dict[str, float] = {}
        self.step_timings_ms: list[float] = []
        self.peak_vram_gb: float = 0.0

        if self.use_cuda and self.measure_vram:
            torch.cuda.reset_peak_memory_stats(self.device)

    @contextmanager
    def stage(self, name: str, category: str = "top") -> Iterator[None]:
        """Record a named stage under `category='top'` (L1) or `category='denoise_breakdown'` (L2/L3)."""
        if not self.enabled:
            yield
            return
        if category == "denoise_breakdown" and not self.denoise_breakdown_timing:
            yield
            return
        if category not in ("top", "denoise_breakdown"):
            raise ValueError(f"Unsupported profiler stage category '{category}'. Use 'top' or 'denoise_breakdown'.")

        if self.use_cuda:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            try:
                yield
            finally:
                end_ev.record()
                if category == "top":
                    self._top_cuda_events.append((name, start_ev, end_ev))
                else:
                    self._breakdown_cuda_events.append((name, start_ev, end_ev))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                target = self._top_cpu_spans if category == "top" else self._breakdown_cpu_spans
                target[name] = target.get(name, 0.0) + elapsed_ms

    @contextmanager
    def step(self, step_idx: int) -> Iterator[None]:
        """Record per-step denoising latency (L3). No-op unless `step_level_timing=True`."""
        if not (self.enabled and self.step_level_timing):
            yield
            return

        if self.use_cuda:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            try:
                yield
            finally:
                end_ev.record()
                self._step_cuda_events.append((step_idx, start_ev, end_ev))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._step_cpu_spans.append((step_idx, elapsed_ms))

    def finalize_detailed(
        self, num_steps: int | None = None
    ) -> tuple[dict[str, float], dict[str, float], list[float], float]:
        """
        Synchronize once and return:
        `(timings_ms, denoise_breakdown_ms, step_timings_ms, peak_vram_gb)`.
        """
        timings_ms: dict[str, float] = {}
        denoise_breakdown_ms: dict[str, float] = {}
        step_timings_ms: list[float] = []

        if self.enabled:
            has_cuda_events = bool(self._top_cuda_events or self._breakdown_cuda_events or self._step_cuda_events)
            if self.use_cuda and has_cuda_events:
                torch.cuda.synchronize(self.device)
                for name, start_ev, end_ev in self._top_cuda_events:
                    timings_ms[name] = timings_ms.get(name, 0.0) + float(start_ev.elapsed_time(end_ev))
                for name, start_ev, end_ev in self._breakdown_cuda_events:
                    denoise_breakdown_ms[name] = denoise_breakdown_ms.get(name, 0.0) + float(
                        start_ev.elapsed_time(end_ev)
                    )
                for _, start_ev, end_ev in self._step_cuda_events:
                    step_timings_ms.append(float(start_ev.elapsed_time(end_ev)))
            else:
                timings_ms.update(self._top_cpu_spans)
                denoise_breakdown_ms.update(self._breakdown_cpu_spans)
                step_timings_ms = [elapsed for _, elapsed in self._step_cpu_spans]

            if "total_ms" not in timings_ms and timings_ms:
                timings_ms["total_ms"] = sum(v for k, v in timings_ms.items() if k.endswith("_ms"))

            if num_steps and num_steps > 0 and "denoise_ms" in timings_ms:
                timings_ms["ms_per_step"] = timings_ms["denoise_ms"] / float(num_steps)

        peak_vram_gb = 0.0
        if self.use_cuda and self.measure_vram:
            peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024**3)

        self.timings_ms = timings_ms
        self.denoise_breakdown_ms = denoise_breakdown_ms
        self.step_timings_ms = step_timings_ms
        self.peak_vram_gb = peak_vram_gb
        return timings_ms, denoise_breakdown_ms, step_timings_ms, peak_vram_gb

    def finalize(self, num_steps: int | None = None) -> tuple[dict[str, float], float]:
        """Backwards-compatible entry returning `(timings_ms, peak_vram_gb)`."""
        timings_ms, _, _, peak_vram_gb = self.finalize_detailed(num_steps=num_steps)
        return timings_ms, peak_vram_gb
