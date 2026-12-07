"""Synthetic episodes built directly as arrays, for check and fault tests."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from robocheck.checks.base import FitContext
from robocheck.checks.drift import pixel_embedder  # noqa: F401 - re-exported for tests
from robocheck.checks.signals import RobotNorm
from robocheck.data.episode import CameraFrames, Episode
from robocheck.data.framestats import stats_for_frames

H, W = 48, 64
BLUR_SIGMAS = (1.5, 3.0, 6.0)  # native pixels, as in checks.yaml


def _background(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 200, size=(H // 4, W // 4)).astype(np.float32)
    return np.kron(base, np.ones((4, 4), np.float32))


def make_episode(**kwargs) -> Episode:
    """Cached builder; returns a fresh copy so tests can modify it."""
    return _make_episode(**kwargs).copy()


@lru_cache(maxsize=256)
def _make_episode(
    seed: int = 0,
    length: int = 400,
    fps: float = 50.0,
    stride: int = 5,
    cams: tuple[str, ...] = ("cam_high", "cam_left_wrist"),
    task: str = "stack",
) -> Episode:
    """A two-joint arm that rests, moves smoothly, then rests again. Each camera sees a bright
    square whose position follows joint 0 over a fixed textured background, plus sensor noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(length) / fps
    rest = int(0.1 * length)
    phase = np.clip((np.arange(length) - rest) / (length - 2 * rest), 0, 1)
    j0 = np.sin(2 * np.pi * 1.5 * phase + seed) * (phase > 0) * (phase < 1)
    j1 = np.cos(2 * np.pi * 1.0 * phase) * 0.5
    grip = (phase > 0.5).astype(np.float64)
    states = np.stack([j0, j1, grip], axis=1).astype(np.float32)
    actions = np.roll(states, -1, axis=0)
    actions[-1] = states[-1]
    effort = (0.3 + 0.05 * rng.standard_normal((length, 3))).astype(np.float32)

    idx = np.arange(0, length, stride)
    frames = {}
    for ci, cam in enumerate(cams):
        bg = _background(100 + ci)
        full = np.empty((length, H, W), np.uint8)
        for i in range(length):
            img = bg.copy()
            x = int((W - 12) * (0.5 + 0.45 * states[i, 0]))
            y = int((H - 12) * (0.5 + 0.4 * states[i, 1]))
            img[y : y + 12, x : x + 12] = 250
            img += rng.normal(0, 2.0, img.shape)
            full[i] = np.clip(img, 0, 255).astype(np.uint8)
        gray = full[idx]
        thumb_pos = np.linspace(0, len(idx) - 1, 4).round().astype(int)
        thumbs = np.repeat(gray[thumb_pos][..., None], 3, axis=-1)
        frames[cam] = CameraFrames(
            gray=gray,
            frame_idx=idx.astype(np.int64),
            pts=t.copy(),
            thumbs=thumbs,
            thumb_idx=idx[thumb_pos].astype(np.int64),
            **stats_for_frames(full, BLUR_SIGMAS),
            blur_sigmas=BLUR_SIGMAS,
            stats_hw=(H, W),
        )
    names = ("waist", "shoulder", "gripper")
    return Episode(
        uid=f"synth/{seed:06d}",
        dataset="synth",
        repo_id="test/synth",
        episode_index=seed,
        task=task,
        fps=fps,
        timestamps=t,
        frame_index=np.arange(length),
        actions=actions,
        states=states,
        effort=effort,
        action_names=names,
        state_names=names,
        frames=frames,
        meta={"declared_length": length},
    )


def fit(check, episodes: list[Episode]):
    ctx = FitContext(norm=RobotNorm.fit(episodes), fps=episodes[0].fps)
    check.fit_begin(ctx)
    for ep in episodes:
        check.fit_observe(ep)
    check.fit_end()
    return check
