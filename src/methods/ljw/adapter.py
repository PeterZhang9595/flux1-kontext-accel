from __future__ import annotations

from typing import Any

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.tada.scheduling_momentum import MomentumDEISMultistepScheduler


class Adapter(BaseAdapter):
    """
    TADA (Training-free Augmented DynAmics) 适配器。

    接入方式（纯插件式，不改 engine）：
      1. `setup`               -> 把 FlowMatchEulerDiscreteScheduler 换成 MomentumDEISMultistepScheduler
      2. `before_sample`       -> 每张图生成前重置 scheduler 内部多变量状态 _Xs / prev_force / _step_index
      3. `prepare_timesteps`   -> 直接调 scheduler.set_timesteps，绕过 retrieve_timesteps（TADA scheduler 不接受 sigmas/mu）
      4. 不覆盖 denoise_step / denoise_loop -> 引擎默认循环即可，因为 TADA scheduler.step 的签名
         (model_output, timestep, sample, return_dict) 与 FlowMatchEulerDiscreteScheduler 完全兼容。

    加速来源：
      - `pipeline.num_inference_steps` 从 50 降到 25（TADA 的主要加速手段是更少步数下保持画质）
      - 单步开销与 baseline 基本一致（transformer 前向主导），scheduler 内部多变量状态更新可忽略。
    """

    name = "ljw"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self._orig_scheduler: Any | None = None

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        self._orig_scheduler = pipe.scheduler
        p = self.params
        pipe.scheduler = MomentumDEISMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=float(p.get("flow_shift", 3.0)),
            solver_order=int(p.get("solver_order", 3)),
            nd=int(p.get("nd", 2)),
            k=float(p.get("k", 1.0)),
            final_sigmas_type="zero",
            # benchmark=1: 第一次 step 时用当前 latents 反推多变量状态 _Xs（deterministic，无额外随机性）
            # benchmark=0: 需外部先调用 scheduler.init_tada_latent(...)，会引入额外 randn
            benchmark=int(p.get("benchmark", 1)),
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

    def prepare_timesteps(
        self,
        pipe: Any,
        image_seq_len: int,
        num_inference_steps: int,
        device: Any,
    ) -> tuple[Any, int] | None:
        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        return pipe.scheduler.timesteps, num_inference_steps

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        s = pipe.scheduler
        return {
            "tada_nd": int(s.config.nd),
            "tada_solver_order": int(s.config.solver_order),
            "tada_flow_shift": float(s.config.flow_shift),
            "tada_benchmark": int(s.config.benchmark),
            "tada_num_steps": int(s.num_inference_steps or 0),
        }

    def teardown(self, pipe: Any) -> None:
        if self._orig_scheduler is not None:
            pipe.scheduler = self._orig_scheduler
            self._orig_scheduler = None