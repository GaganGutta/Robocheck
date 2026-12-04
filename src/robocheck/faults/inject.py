"""Inject known faults into clean episodes at known locations.

Every fault has three strengths (mild, medium, severe) whose parameters live in checks.yaml
under `faults`. Locations are drawn from a generator seeded by (seed, fault, strength,
episode uid), so a run is reproducible whatever order episodes are processed in, and every
injection returns a log record describing exactly what was changed.

Durations are in seconds of native video. Image faults are applied to the cached frames that
fall inside the faulty span, so a span shorter than the cache stride may touch no cached frame
at all. That is logged (`cached_frames_affected`) and still counts as a fault: a pipeline
that subsamples frames really would miss it.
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


def black(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    cam = _pick_camera(ep, rng)
    s, e = _span(ep, float(p["duration_s"]), rng)
    fr = ep.frames[cam]
    m = _cached_mask(fr, s, e)
    level = int(p.get("level", 4))
    fr.gray[m] = rng.integers(0, level + 1, size=fr.gray[m].shape, dtype=np.uint8)
    fr.thumbs[_thumb_mask(fr, s, e)] = level
    return {"camera": cam, "start": s, "end": e, "cached_frames_affected": int(m.sum())}


def frozen(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    cam = _pick_camera(ep, rng)
    s, e = _span(ep, float(p["duration_s"]), rng)
    fr = ep.frames[cam]
    m = np.flatnonzero(_cached_mask(fr, s, e))
    if len(m):
        hold = max(m[0] - 1, 0)  # repeat the last good frame before the span
        fr.gray[m] = fr.gray[hold]
    return {"camera": cam, "start": s, "end": e, "cached_frames_affected": int(len(m))}


def blur(ep: Episode, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    cam = _pick_camera(ep, rng)
    s, e = _span(ep, float(p["fraction"]) * ep.duration_s, rng)
    fr = ep.frames[cam]
    sigma = float(p["sigma_native_px"]) * _cache_scale(ep, cam)
    m = np.flatnonzero(_cached_mask(fr, s, e))
    for i in m:
        fr.gray[i] = cv2.GaussianBlur(fr.gray[i], (0, 0), sigma)
    native_w = fr.gray.shape[2] / _cache_scale(ep, cam)
    tsigma = float(p["sigma_native_px"]) * fr.thumbs.shape[2] / native_w
    for i in np.flatnonzero(_thumb_mask(fr, s, e)):
        fr.thumbs[i] = cv2.GaussianBlur(fr.thumbs[i], (0, 0), tsigma)
    return {
        "camera": cam,
        "start": s,
        "end": e,
        "sigma_cache_px": round(sigma, 3),
        "cached_frames_affected": int(len(m)),
    }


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
    """One camera's frames arrive late by a fixed offset."""
    cam = _pick_camera(ep, rng)
    fr = ep.frames[cam]
    step = float(np.median(np.diff(fr.frame_idx))) if len(fr.frame_idx) > 1 else 1.0
    k = int(round(float(p["offset_s"]) * ep.fps / step))
    if 0 < k < len(fr.gray):
        fr.gray[:] = np.concatenate([np.repeat(fr.gray[:1], k, axis=0), fr.gray[:-k]])
    return {"camera": cam, "offset_cached_frames": k}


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
