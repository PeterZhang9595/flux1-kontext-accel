from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Locked evaluation backbones (see docs/EVAL_METRICS.md)
CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
DINO_MODEL_ID = "facebook/dinov2-base"
LPIPS_NET = "alex"


class EvalBackbones:
    """
    Lazy-loaded manager for locked offline evaluation models:
    - CLIP ViT-L/14 (`openai/clip-vit-large-patch14`)
    - DINOv2 ViT-B/14 (`facebook/dinov2-base`)
    - LPIPS (`net="alex"`)

    Supports local path overrides via `CLIP_MODEL_PATH` and `DINOV2_MODEL_PATH` env vars.
    """

    def __init__(self, device: str | torch.device = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._clip_model = None
        self._clip_processor = None
        self._dino_model = None
        self._dino_processor = None
        self._lpips_fn = None

    @property
    def clip_model_name(self) -> str:
        return os.environ.get("CLIP_MODEL_PATH") or CLIP_MODEL_ID

    @property
    def dino_model_name(self) -> str:
        return os.environ.get("DINOV2_MODEL_PATH") or DINO_MODEL_ID

    def _ensure_clip(self) -> None:
        if self._clip_model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor

        model_ref = self.clip_model_name
        self._clip_processor = CLIPProcessor.from_pretrained(model_ref)
        self._clip_model = CLIPModel.from_pretrained(model_ref).to(self.device).eval()

    def _ensure_dino(self) -> None:
        if self._dino_model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        model_ref = self.dino_model_name
        self._dino_processor = AutoImageProcessor.from_pretrained(model_ref)
        self._dino_model = AutoModel.from_pretrained(model_ref).to(self.device).eval()

    def _ensure_lpips(self) -> None:
        if self._lpips_fn is not None:
            return
        import lpips

        self._lpips_fn = lpips.LPIPS(net=LPIPS_NET).to(self.device).eval()

    @torch.no_grad()
    def encode_clip_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Encode RGB PIL images into L2-normalized CLIP ViT-L/14 embeddings `(N, D)` on CPU."""
        self._ensure_clip()
        feats: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start : start + batch_size])
            inputs = self._clip_processor(images=batch, return_tensors="pt").to(self.device)
            emb = self._clip_model.get_image_features(**inputs).float()
            emb = F.normalize(emb, p=2, dim=-1)
            feats.append(emb.cpu())
        return torch.cat(feats, dim=0) if feats else torch.empty((0, 768))

    @torch.no_grad()
    def encode_clip_texts(self, texts: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        """Encode text prompts into L2-normalized CLIP ViT-L/14 embeddings `(N, D)` on CPU."""
        self._ensure_clip()
        feats: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            inputs = self._clip_processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)
            emb = self._clip_model.get_text_features(**inputs).float()
            emb = F.normalize(emb, p=2, dim=-1)
            feats.append(emb.cpu())
        return torch.cat(feats, dim=0) if feats else torch.empty((0, 768))

    @torch.no_grad()
    def encode_dino_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Encode RGB PIL images into L2-normalized DINOv2 ViT-B/14 `[CLS]` embeddings `(N, D)` on CPU."""
        self._ensure_dino()
        feats: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start : start + batch_size])
            inputs = self._dino_processor(images=batch, return_tensors="pt").to(self.device)
            outputs = self._dino_model(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :].float()
            cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            feats.append(cls_emb.cpu())
        return torch.cat(feats, dim=0) if feats else torch.empty((0, 768))

    @torch.no_grad()
    def compute_lpips_pair(self, img_a: np.ndarray, img_b: np.ndarray) -> float:
        """Compute LPIPS (AlexNet) between two float32 RGB arrays of shape `(H, W, 3)` in `[0, 1]`."""
        self._ensure_lpips()
        t_a = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) * 2.0 - 1.0
        t_b = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) * 2.0 - 1.0
        val = self._lpips_fn(t_a, t_b)
        return float(val.squeeze().item())

    def metadata(self) -> dict[str, str]:
        return {
            "clip": CLIP_MODEL_ID,
            "dino": DINO_MODEL_ID,
            "lpips": f"lpips-{LPIPS_NET}",
        }
