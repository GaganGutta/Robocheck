"""Inject known faults into clean episodes at known locations.

Every fault has three strengths (mild, medium, severe) whose parameters live in checks.yaml
under `faults`. Locations are drawn from a generator seeded by (seed, fault, strength,
episode uid), so a run is reproducible whatever order episodes are processed in, and every
injection returns a log record describing exactly what was changed.

Durations are in seconds of native video. Image faults edit the full-rate per-frame stats that
the blank, frozen and blur checks read (one entry per decoded frame), and also the subsampled
low resolution frames and thumbnails, so every check sees a consistent faulty episode. How each
stat is edited is documented on the helper that does it.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from robocheck.checks.signals import is_wrist
from robocheck.data.episode import CameraFrames, Episode
from robocheck.data.framestats import frame_stats

STRENGTHS = ("mild", "medium", "severe")
FaultFn = Callable[[Episode, dict[str, Any], np.random.Generator], dict[str, Any]]


@dataclass(frozen=True)
class FaultSpec:
    name: str
    target: str  # the check meant to catch it
    fn: FaultFn


def _rng(seed: int, fault: str, strength: str, uid: str) -> np.random.Generator:
    parts = [seed, zlib.crc32(fault.encode()), STRENGTHS.index(strength), zlib.crc32(uid.encode())]
    return np.random.default_rng(parts)


def _span(ep: Episode, dur_s: float, rng: np.random.Generator) -> tuple[int, int]:
    """A random [start, end) span of native frames inside the middle 80% of the episode."""
    n = max(1, int(round(dur_s * ep.fps)))
    lo, hi = int(0.1 * ep.length), int(0.9 * ep.length) - n
    start = int(rng.integers(lo, max(lo + 1, hi)))
    return start, min(ep.length, start + n)


def _pick_camera(ep: Episode, rng: np.random.Generator) -> str:
    return str(rng.choice(sorted(ep.frames)))


def _cached_mask(fr: CameraFrames, s: int, e: int) -> np.ndarray:
    return (fr.frame_idx >= s) & (fr.frame_idx < e)


def _thumb_mask(fr: CameraFrames, s: int, e: int) -> np.ndarray:
    return (fr.thumb_idx >= s) & (fr.thumb_idx < e)


def _cache_scale(ep: Episode, cam: str) -> float:
    """Cached width divided by native width, to convert native pixel sizes."""
    native = ep.meta.get("frame_shapes", {}).get(cam)
    return ep.frames[cam].gray.shape[2] / native[1] if native else 1.0


# ---------------------------------------------------------------- image faults


def _stat_mask(fr: CameraFrames, s: int, e: int) -> np.ndarray:
    return (fr.stat_idx >= s) & (fr.stat_idx < e)


def black_stats(
    fr: CameraFrames,
    s: int,
    e: int,
    level: int,
    rng: np.random.Generator,
    sigmas_px: tuple[float, ...],
) -> int:
    """Turn native frames [s, e) of one camera black (uniform noise in [0, level]).

    The per-frame stats of the black frames are computed from real noise frames at the stats
    resolution. The difference into and out of the burst is approximated as the neighbour's mean
    minus the black mean, which is exact whenever the neighbour's pixels are all brighter than
    `level`.
    """
    m = np.flatnonzero(_stat_mask(fr, s, e))
    if not len(m):
        return 0
    h, w = fr.stats_hw
    prev = None
    for i in m:
        g = rng.integers(0, level + 1, size=(h, w), dtype=np.uint8)
        mean, std, diff, lap, lb = frame_stats(g, prev, sigmas_px)
        fr.stat_mean[i], fr.stat_std[i], fr.stat_lap[i] = mean, std, lap
        fr.stat_lap_blur[i] = lb
        if prev is not None:
            fr.stat_diff[i] = diff
        prev = g
    black_mean = level / 2 / 255.0
    first, last = m[0], m[-1]
    if first > 0:
        fr.stat_diff[first] = max(fr.stat_mean[first - 1] - black_mean, 0.0)
    if last + 1 < len(fr.stat_diff):
        fr.stat_diff[last + 1] = max(fr.stat_mean[last + 1] - black_mean, 0.0)
    return len(m)


def _stats_sigmas(ep: Episode, cam: str) -> tuple[float, ...]:
    """The cache's blur sigmas converted from native pixels to stats pixels."""
    fr = ep.frames[cam]
    native = ep.meta.get("frame_shapes", {}).get(cam)
    scale = fr.stats_hw[1] / native[1] if native else 1.0
    return tuple(sg * scale for sg in fr.blur_sigmas)


def freeze_stats(fr: CameraFrames, s: int, e: int) -> int:
    """Native frames [s, e) repeat frame s-1.

    Inside the freeze every stat equals the held frame's and the frame difference is zero.
    The difference at the first frame after the freeze is set to the summed original differences
    across the span (an upper bound on the true jump, by the triangle inequality), capped at 1.
    """
    m = np.flatnonzero(_stat_mask(fr, s, e))
    if not len(m) or m[0] == 0:
        return 0
    hold = m[0] - 1
    for f in ("stat_mean", "stat_std", "stat_lap", "stat_lap_blur"):
        arr = getattr(fr, f)
        arr[m] = arr[hold]
    jump = float(fr.stat_diff[m].sum())
    fr.stat_diff[m] = 0.0
    if m[-1] + 1 < len(fr.stat_diff):
        fr.stat_diff[m[-1] + 1] = min(1.0, jump + float(fr.stat_diff[m[-1] + 1]))
    return len(m)


def black(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    cam = _pick_camera(ep, rng)
    s, e = _span(ep, float(p["duration_s"]), rng)
    fr = ep.frames[cam]
    level = int(p.get("level", 4))
    n = black_stats(fr, s, e, level, rng, _stats_sigmas(ep, cam))
    m = _cached_mask(fr, s, e)
    fr.gray[m] = rng.integers(0, level + 1, size=fr.gray[m].shape, dtype=np.uint8)
    fr.thumbs[_thumb_mask(fr, s, e)] = level
    return {"camera": cam, "start": s, "end": e, "frames_affected": n}


def frozen(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    cam = _pick_camera(ep, rng)
    s, e = _span(ep, float(p["duration_s"]), rng)
    fr = ep.frames[cam]
    n = freeze_stats(fr, s, e)
    m = np.flatnonzero(_cached_mask(fr, s, e))
    if len(m):
        fr.gray[m] = fr.gray[max(m[0] - 1, 0)]
    return {"camera": cam, "start": s, "end": e, "frames_affected": n}


def blur_stats(fr: CameraFrames, s: int, e: int, sigma_native: float) -> int:
    """Frames [s, e) get the Laplacian variance they have after a Gaussian blur of
    `sigma_native` pixels, which the cache computed on the real frames during decoding.

    Mean, spread and frame difference are left unchanged: a blur barely moves the mean and only
    slightly lowers the other two, and the checks that read them are not blur detectors.
    """
    matches = [k for k, sg in enumerate(fr.blur_sigmas) if abs(sg - sigma_native) < 1e-6]
    if not matches:
        raise ValueError(
            f"blur sigma {sigma_native} is not in cache.blur_sigmas_native_px {fr.blur_sigmas}; "
            "add it there and rebuild the cache"
        )
    m = _stat_mask(fr, s, e)
    fr.stat_lap[m] = fr.stat_lap_blur[m, matches[0]]
    return int(m.sum())


def blur(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    cam = _pick_camera(ep, rng)
    s, e = _span(ep, float(p["fraction"]) * ep.duration_s, rng)
    fr = ep.frames[cam]
    sigma = float(p["sigma_native_px"])
    n = blur_stats(fr, s, e, sigma)
    cache_sigma = sigma * _cache_scale(ep, cam)
    for i in np.flatnonzero(_cached_mask(fr, s, e)):
        fr.gray[i] = cv2.GaussianBlur(fr.gray[i], (0, 0), cache_sigma)
    native_w = fr.gray.shape[2] / _cache_scale(ep, cam)
    tsigma = sigma * fr.thumbs.shape[2] / native_w
    for i in np.flatnonzero(_thumb_mask(fr, s, e)):
        fr.thumbs[i] = cv2.GaussianBlur(fr.thumbs[i], (0, 0), tsigma)
    return {"camera": cam, "start": s, "end": e, "frames_affected": n}


def _affine(img: np.ndarray, tx: float, ty: float, deg: float, zoom: float) -> np.ndarray:
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), deg, zoom)
    mat[:, 2] += (tx * w, ty * h)
    return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT)


def camera_shift(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """The camera was bumped before the episode: a fixed translation, rotation and zoom."""
    cam = _pick_camera(ep, rng)
    sign = rng.choice([-1.0, 1.0], size=3)
    tx = sign[0] * float(p["translate"])
    ty = sign[1] * float(p["translate"]) * 0.5
    deg = sign[2] * float(p["rotate_deg"])
    zoom = float(p.get("zoom", 1.0))
    fr = ep.frames[cam]
    for arr in (fr.gray, fr.thumbs):
        for i in range(len(arr)):
            arr[i] = _affine(arr[i], tx, ty, deg, zoom)
    return {"camera": cam, "tx": tx, "ty": ty, "rotate_deg": deg, "zoom": zoom}


def camera_swap(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Two cameras' streams were plugged into each other's slots.

    `pair`: wrist_wrist (similar views), static_static, or static_wrist (very different).
    """
    wrist = sorted(c for c in ep.frames if is_wrist(c))
    static = sorted(c for c in ep.frames if not is_wrist(c))
    pools = {
        "wrist_wrist": (wrist, wrist),
        "static_static": (static, static),
        "static_wrist": (static, wrist),
    }
    a_pool, b_pool = pools[str(p["pair"])]
    if not a_pool or not b_pool or (a_pool is b_pool and len(a_pool) < 2):
        return {"skipped": f"no {p['pair']} camera pair"}
    if a_pool is b_pool:
        a, b = (str(x) for x in rng.choice(a_pool, size=2, replace=False))
    else:
        a, b = str(rng.choice(a_pool)), str(rng.choice(b_pool))
    fa, fb = ep.frames[a], ep.frames[b]
    if fa.gray.shape[1:] != fb.gray.shape[1:]:
        return {"skipped": "camera resolutions differ"}
    ep.frames[a], ep.frames[b] = fb, fa
    return {"cameras": [a, b]}


def camera_desync(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """One camera runs late by a fixed offset: at every step it shows what it saw k frames earlier.

    Nothing is held or repeated. The episode is trimmed instead: the robot data and the other
    cameras lose their first k frames, the late camera loses its last k frames, and times and
    indices are re-based so the episode still starts at its original start time. Every stream
    keeps its own frame-to-frame content, so only the lag between streams changes (and the
    episode gets k frames shorter).
    """
    cam = _pick_camera(ep, rng)
    n = ep.length
    k = int(round(float(p["offset_s"]) * ep.fps))
    if not 0 < k < n - 2:
        return {"skipped": "episode not longer than the offset"}
    t0, f0 = ep.timestamps[0], ep.frame_index[0]
    _drop_rows(ep, 0, k)
    ep.timestamps = ep.timestamps - (ep.timestamps[0] - t0)
    ep.frame_index = ep.frame_index - (ep.frame_index[0] - f0)
    half = 0.5 / ep.fps
    for name, fr in ep.frames.items():
        lo, hi = (0, n - k) if name == cam else (k, n)
        m = (fr.frame_idx >= lo) & (fr.frame_idx < hi)
        fr.gray, fr.frame_idx = fr.gray[m], fr.frame_idx[m] - lo
        tm = (fr.thumb_idx >= lo) & (fr.thumb_idx < hi)
        fr.thumbs, fr.thumb_idx = fr.thumbs[tm], fr.thumb_idx[tm] - lo
        pm = (fr.pts >= lo / ep.fps - half) & (fr.pts < hi / ep.fps - half)
        fr.pts = fr.pts[pm] - lo / ep.fps
        fr.select_stats((fr.stat_idx >= lo) & (fr.stat_idx < hi))
        fr.stat_idx = fr.stat_idx - lo
        if len(fr.stat_diff) > 1:
            fr.stat_diff[0] = fr.stat_diff[1]  # the first frame has no predecessor
    return {"camera": cam, "offset_frames": k, "trimmed_frames": k}


# ---------------------------------------------------------------- robot data faults


def _segment(ep: Episode, fraction: float, rng: np.random.Generator) -> tuple[int, int]:
    if fraction >= 1.0:
        return 0, ep.length
    return _span(ep, fraction * ep.duration_s, rng)


def actions_zeroed(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    s, e = _segment(ep, float(p["fraction"]), rng)
    ep.actions[s:e] = 0.0
    return {"start": s, "end": e}


def actions_shuffled(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    s, e = _segment(ep, float(p["fraction"]), rng)
    ep.actions[s:e] = ep.actions[s:e][rng.permutation(e - s)]
    return {"start": s, "end": e}


def _drop_rows(ep: Episode, s: int, e: int) -> None:
    keep = np.r_[0:s, e : ep.length]
    ep.timestamps = ep.timestamps[keep]
    ep.frame_index = ep.frame_index[keep]
    ep.actions = ep.actions[keep]
    ep.states = ep.states[keep]
    if ep.effort is not None:
        ep.effort = ep.effort[keep]


def timestamp_gap(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Consecutive data rows were dropped, leaving a gap in the timestamps."""
    n = int(p["dropped_frames"])
    s, e = _span(ep, n / ep.fps, rng)
    _drop_rows(ep, s, e)
    return {"start": s, "end": e, "dropped_frames": e - s}


def truncation(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """The recording stopped early: only the first `keep_fraction` survives."""
    n = max(2, int(round(float(p["keep_fraction"]) * ep.length)))
    _drop_rows(ep, n, ep.length)
    for fr in ep.frames.values():
        m = fr.frame_idx < n
        fr.gray, fr.frame_idx = fr.gray[m], fr.frame_idx[m]
        tm = fr.thumb_idx < n
        fr.thumbs, fr.thumb_idx = fr.thumbs[tm], fr.thumb_idx[tm]
        fr.pts = fr.pts[fr.pts < n / ep.fps - 0.25 / ep.fps]
        fr.select_stats(fr.stat_idx < n)
    return {"kept_frames": n}


def _channel(ep: Episode, rng: np.random.Generator, kinds: tuple[str, ...]) -> tuple[str, int]:
    """Pick a non-gripper channel from the requested kinds that actually moves."""
    options = []
    for kind in kinds:
        arr = ep.states if kind == "state" else ep.effort
        if arr is None:
            continue
        for i, name in enumerate(ep.state_names[: arr.shape[1]]):
            if "gripper" not in name.lower() and np.ptp(arr[:, i]) > 0:
                options.append((kind, i))
    if not options:
        options = [("state", 0)]
    kind, i = options[int(rng.integers(len(options)))]
    return kind, i


def _series(ep: Episode, kind: str) -> np.ndarray:
    return ep.states if kind == "state" else ep.effort


def sensor_nan(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    kind, i = _channel(ep, rng, ("state", "effort"))
    s, e = _span(ep, int(p["samples"]) / ep.fps, rng)
    _series(ep, kind)[s:e, i] = np.nan
    return {"channel": f"{kind}.{ep.state_names[i]}", "start": s, "end": e}


def sensor_spike(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    kind, i = _channel(ep, rng, ("state", "effort"))
    x = _series(ep, kind)
    q75, q25 = np.percentile(x[:, i], [75, 25])
    amp = float(p["amplitude_iqr"]) * max(q75 - q25, 1e-6)
    lo, hi = int(0.05 * ep.length), int(0.95 * ep.length)
    at = rng.choice(np.arange(lo, hi), size=int(p["count"]), replace=False)
    x[at, i] += amp * rng.choice([-1.0, 1.0], size=len(at))
    return {"channel": f"{kind}.{ep.state_names[i]}", "frames": sorted(int(a) for a in at)}


def sensor_flatline(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    kind, i = _channel(ep, rng, ("state", "effort"))
    x = _series(ep, kind)
    s, e = _span(ep, float(p["duration_s"]), rng)
    x[s:e, i] = x[s, i]
    return {"channel": f"{kind}.{ep.state_names[i]}", "start": s, "end": e}


def sensor_clip(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """A state channel saturates: the top (or bottom) `range_fraction` of its range reads as
    the clip level."""
    _, i = _channel(ep, rng, ("state",))
    x = ep.states[:, i].copy()
    upper = bool(rng.integers(2))
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    cut = float(p["range_fraction"]) * (hi - lo)
    level = hi - cut if upper else lo + cut
    clipped = x > level if upper else x < level
    ep.states[:, i] = np.minimum(x, level) if upper else np.maximum(x, level)
    return {
        "channel": f"state.{ep.state_names[i]}",
        "side": "upper" if upper else "lower",
        "level": level,
        "frames_clipped": int(clipped.sum()),
    }


FAULTS: dict[str, FaultSpec] = {
    f.name: f
    for f in (
        FaultSpec("black", "blank", black),
        FaultSpec("frozen", "frozen", frozen),
        FaultSpec("blur", "blur", blur),
        FaultSpec("actions_zeroed", "motion_mismatch", actions_zeroed),
        FaultSpec("actions_shuffled", "motion_mismatch", actions_shuffled),
        FaultSpec("timestamp_gap", "timing", timestamp_gap),
        FaultSpec("camera_desync", "timing", camera_desync),
        FaultSpec("camera_shift", "camera_drift", camera_shift),
        FaultSpec("camera_swap", "camera_drift", camera_swap),
        FaultSpec("truncation", "idle", truncation),
        FaultSpec("sensor_nan", "sensor", sensor_nan),
        FaultSpec("sensor_spike", "sensor", sensor_spike),
        FaultSpec("sensor_flatline", "sensor", sensor_flatline),
        FaultSpec("sensor_clip", "sensor", sensor_clip),
    )
}


def inject(
    ep: Episode, fault: str, strength: str, params: dict[str, Any], seed: int
) -> tuple[Episode | None, dict[str, Any]]:
    """Return a faulty copy of `ep` and a log record. The copy is None if the fault does not
    apply to this episode (for example a wrist camera swap without two wrist cameras)."""
    spec = FAULTS[fault]
    out = ep.copy()
    info = spec.fn(out, params, _rng(seed, fault, strength, ep.uid))
    record = {
        "base_uid": ep.uid,
        "fault": fault,
        "strength": strength,
        "target": spec.target,
        "seed": seed,
        "params": params,
        **info,
    }
    if "skipped" in info:
        return None, record
    out.uid = f"{ep.uid}#{fault}:{strength}"
    out.meta["injected"] = {"fault": fault, "strength": strength, "target": spec.target}
    record["uid"] = out.uid
    return out, record
