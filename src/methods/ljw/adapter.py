from __future__ import annotations

from typing import Any

from src.methods.base import BaseAdapter
from src.methods.ljw.core import TgateFluxAttnProcessor
from src.methods.ljw.scheduling_momentum import MomentumDEISMultistepScheduler


def _is_flux_attn(module: Any) -> bool:
    return (
        hasattr(module, "set_processor")
        and callable(getattr(module, "set_processor", None))
        and hasattr(module, "processor")
    )


def _reset_tgate_processors(pipe: Any) -> None:
    """对 pipe 里所有 TGATE processor 调 reset()（不区分 ds/ss）。"""
    for module in pipe.transformer.modules():
        if _is_flux_attn(module):
            proc = module.processor
            if hasattr(proc, "reset") and getattr(proc, "_tgate_kind", None) in (
                "double_stream", "single_stream",
            ):
                proc.reset()


class Adapter(BaseAdapter):
    name = "ljw"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self._orig_scheduler: Any | None = None
        self._orig_processors: dict[str, Any] = {}
        self._strategy: str = "full"

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        p = self.params

        # ---------- TADA ----------
        self._orig_scheduler = pipe.scheduler
        pipe.scheduler = MomentumDEISMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=float(p.get("flow_shift", 3.0)),
            solver_order=int(p.get("solver_order", 3)),
            nd=int(p.get("nd", 2)),
            k=float(p.get("k", 1.0)),
            final_sigmas_type="zero",
            benchmark=int(p.get("benchmark", 1)),
        )

        # ---------- TGATE ----------
        self._strategy = str(p.get("strategy", "full")).lower()
        self._orig_processors = {}

        if self._strategy == "disabled":
            return

        if self._strategy in ("full", "double_only"):
            gate_step = int(p.get("gate_step", 12))
            for name, module in pipe.transformer.named_modules():
                if not _is_flux_attn(module):
                    continue
                if "single_transformer_blocks" in name:
                    continue
                self._orig_processors[name] = module.processor
                module.set_processor(TgateFluxAttnProcessor(gate_step=gate_step))

        elif self._strategy == "layered":
            from src.methods.ljw.core_layered import (
                TgateDoubleStreamProcessor,
                TgateSingleStreamProcessor,
            )
            ds_gate = int(p.get("ds_gate_step", p.get("gate_step", 12)))
            ss_warmup = int(p.get("ss_warmup", 2))
            ss_interval = int(p.get("ss_interval", 2))
            ss_gate = int(p.get("ss_gate_step", ds_gate))

            for name, module in pipe.transformer.named_modules():
                if not _is_flux_attn(module):
                    continue
                self._orig_processors[name] = module.processor
                if "single_transformer_blocks" in name:
                    module.set_processor(
                        TgateSingleStreamProcessor(
                            warmup=ss_warmup, interval=ss_interval, gate_step=ss_gate
                        )
                    )
                else:
                    module.set_processor(TgateDoubleStreamProcessor(gate_step=ds_gate))

        elif self._strategy == "single_only":
            from src.methods.ljw.core_layered import TgateSingleStreamProcessor
            ss_warmup = int(p.get("ss_warmup", 2))
            ss_interval = int(p.get("ss_interval", 2))
            ss_gate = int(p.get("ss_gate_step", 12))

            for name, module in pipe.transformer.named_modules():
                if not _is_flux_attn(module):
                    continue
                if "single_transformer_blocks" not in name:
                    continue
                self._orig_processors[name] = module.processor
                module.set_processor(
                    TgateSingleStreamProcessor(
                        warmup=ss_warmup, interval=ss_interval, gate_step=ss_gate
                    )
                )
        else:
            raise ValueError(
                f"Unknown TGATE strategy: '{self._strategy}'. "
                "Choose from: full | layered | single_only | double_only | disabled."
            )

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        s = pipe.scheduler
        if isinstance(s, MomentumDEISMultistepScheduler):
            s._Xs = None
            s.prev_force = [None] * (s.config.solver_order - 1)
            s.lower_order_nums = 0
            s._step_index = None
            s._begin_index = None
        _reset_tgate_processors(pipe)

    def prepare_timesteps(self, pipe, image_seq_len, num_inference_steps, device):
        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        return pipe.scheduler.timesteps, num_inference_steps

    def after_sample(self, pipe, sample_meta):
        metrics: dict[str, Any] = {
            "tgate_strategy": self._strategy,
            "tgate_gate_step": int(self.params.get("gate_step", 12)),
        }
        s = pipe.scheduler
        if isinstance(s, MomentumDEISMultistepScheduler):
            metrics.update({
                "tada_nd": int(s.config.nd),
                "tada_solver_order": int(s.config.solver_order),
                "tada_flow_shift": float(s.config.flow_shift),
                "tada_benchmark": int(s.config.benchmark),
                "tada_num_steps": int(s.num_inference_steps or 0),
            })

        ds_hits = ds_blocks = 0
        ss_hits = ss_blocks = 0
        for module in pipe.transformer.modules():
            if not _is_flux_attn(module):
                continue
            proc = module.processor
            kind = getattr(proc, "_tgate_kind", None)
            if kind == "double_stream":
                ds_hits += proc._cache_hits
                ds_blocks += 1
            elif kind == "single_stream":
                ss_hits += proc._cache_hits
                ss_blocks += 1
        metrics["tgate_ds_cache_hits"] = ds_hits
        metrics["tgate_ds_blocks"] = ds_blocks
        metrics["tgate_ss_cache_hits"] = ss_hits
        metrics["tgate_ss_blocks"] = ss_blocks
        # 兼容字段（旧脚本若读 tgate_cache_hits / tgate_num_double_blocks）
        metrics["tgate_cache_hits"] = ds_hits + ss_hits
        metrics["tgate_num_double_blocks"] = ds_blocks
        return metrics

    def teardown(self, pipe: Any) -> None:
        if self._orig_scheduler is not None:
            pipe.scheduler = self._orig_scheduler
            self._orig_scheduler = None
        for name, module in pipe.transformer.named_modules():
            if name in self._orig_processors:
                module.set_processor(self._orig_processors[name])
        self._orig_processors.clear()