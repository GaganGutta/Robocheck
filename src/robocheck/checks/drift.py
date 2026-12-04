"""Check 6: camera setup drift, measured as distance from the camera's median embedding."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.image import group_key
from robocheck.checks.signals import robust_center_scale
from robocheck.data.episode import Episode

Embedder = Callable[[np.ndarray], np.ndarray]  # (K, H, W, 3) uint8 -> (K, D) float


class ResNetEmbedder:
    """ImageNet ResNet-18 penultimate features, CPU, with a content-hash cache."""

    def __init__(self, input_height: int = 160, threads: int = 0) -> None:
        import torch
        import torchvision

        if threads:
            torch.set_num_threads(threads)
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        model = torchvision.models.resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval()
        self.torch = torch
        self.input_height = input_height
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self._cache: dict[str, np.ndarray] = {}

    def __call__(self, images: np.ndarray) -> np.ndarray:
        key = hashlib.blake2b(images.tobytes(), digest_size=16).hexdigest()
        if key in self._cache:
            return self._cache[key]
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255.0
        h = self.input_height
        w = int(round(images.shape[2] * h / images.shape[1]))
        x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        with torch.inference_mode():
            out = self.model((x - self.mean) / self.std).numpy()
        self._cache[key] = out
        return out


def pixel_embedder(images: np.ndarray) -> np.ndarray:
    """Cheap baseline embedding: 8x8 average-pooled gray pixels. Used in tests and when
    `camera_drift.embedder: pixels`."""
    k, h, w = images.shape[:3]
    g = images.astype(np.float64).mean(axis=-1) if images.ndim == 4 else images.astype(np.float64)
    g = g[:, : h - h % 8, : w - w % 8]
    g = g.reshape(k, 8, (h - h % 8) // 8, 8, (w - w % 8) // 8).mean(axis=(2, 4))
    return g.reshape(k, -1) - 128.0


def episode_embedding(embed: Embedder, thumbs: np.ndarray) -> np.ndarray:
    z = embed(thumbs).astype(np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    m = z.mean(axis=0)
    return m / (np.linalg.norm(m) + 1e-12)


class CameraDriftCheck(Check):
    """An episode whose view differs from that camera's usual view.

    Each camera's episode embedding is the normalized mean of its thumbnail embeddings. The
    baseline is the elementwise median of clean tuning episodes, per camera and (by default)
    per task. Distance is cosine distance to that median, turned into a robust z-score using
    the tuning episodes' own distances. Score: the largest z over the cameras.
    """

    name = "camera_drift"

    def __init__(self, cfg: dict[str, Any], embedder: Embedder | None = None) -> None:
        super().__init__(cfg)
        self._embedder = embedder

    def __getstate__(self) -> dict[str, Any]:
        # The CNN is rebuilt lazily in each worker process instead of being pickled.
        state = self.__dict__.copy()
        if isinstance(state.get("_embedder"), ResNetEmbedder):
            state["_embedder"] = None
        return state

    @property
    def embed(self) -> Embedder:
        if self._embedder is None:
            if self.cfg.get("embedder", "resnet18") == "pixels":
                self._embedder = pixel_embedder
            else:
                self._embedder = ResNetEmbedder(int(self.cfg.get("input_height", 160)))
        return self._embedder

    def _key(self, cam: str, task: str) -> str:
        return group_key(cam, task, bool(self.cfg.get("per_task", True)))

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._obs: dict[str, list[np.ndarray]] = {}
        self.center: dict[str, np.ndarray] = {}
        self.dist: dict[str, tuple[float, float]] = {}

    def fit_observe(self, ep: Episode) -> None:
        for cam, fr in ep.frames.items():
            if len(fr.thumbs):
                emb = episode_embedding(self.embed, fr.thumbs)
                self._obs.setdefault(self._key(cam, ep.task), []).append(emb)
                self._obs.setdefault(cam, []).append(emb)

    def fit_end(self) -> None:
        min_group = int(self.cfg.get("min_group", 5))
        for key, embs in self._obs.items():
            if len(embs) < min_group:
                continue
            e = np.stack(embs)
            c = np.median(e, axis=0)
            c /= np.linalg.norm(c) + 1e-12
            self.center[key] = c
            self.dist[key] = robust_center_scale(1.0 - e @ c)

    def fitted_state(self) -> dict[str, Any]:
        return {k: {"median_dist": m, "scale": s} for k, (m, s) in self.dist.items()}

    def run(self, ep: Episode) -> CheckResult:
        details: dict[str, Any] = {}
        worst = 0.0
        for cam, fr in ep.frames.items():
            key = self._key(cam, ep.task)
            if key not in self.center:
                key = cam
            if key not in self.center or not len(fr.thumbs):
                continue
            d = 1.0 - float(episode_embedding(self.embed, fr.thumbs) @ self.center[key])
            med, scale = self.dist[key]
            z = (d - med) / max(scale, 1e-6)
            details[f"z_{cam}"] = round(z, 3)
            details[f"dist_{cam}"] = round(d, 4)
            worst = max(worst, z)
        if not details:
            return self.not_applicable("no fitted baseline")
        return self.result(worst, details=details)
