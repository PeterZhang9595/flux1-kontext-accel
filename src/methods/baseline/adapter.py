from __future__ import annotations

from src.methods.base import BaseAdapter


class Adapter(BaseAdapter):
    """
    Standard unaccelerated Baseline adapter.
    All baseline parameters (`configs/baseline.yaml`) are configured by `KontextEngine` & `builder.py`.
    """

    name = "baseline"
