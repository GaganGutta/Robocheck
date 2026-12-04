"""Decode a short color preview of one camera for one episode, straight from the raw video."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def decode_preview(
    video: Path, from_ts: float, to_ts: float, fps: float, width: int = 320, step: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Every `step`-th frame of [from_ts, to_ts) as RGB at `width` pixels wide.

    Returns (frames (N, H, W, 3) uint8, native frame indices (N,)).
    """
    import av

    tol = 0.25 / fps
    frames, idx = [], []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        if from_ts > 1.0:
            container.seek(int(from_ts / tb), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = frame.pts * tb
            if t < from_ts - tol:
                continue
            if t >= to_ts - tol:
                break
            i = int(round((t - from_ts) * fps))
            if i % step:
                continue
            h = int(round(frame.height * width / frame.width / 2)) * 2
            frames.append(frame.reformat(width=width, height=h, format="rgb24").to_ndarray())
            idx.append(i)
    if not frames:
        return np.zeros((0, 2, width, 3), np.uint8), np.zeros(0, np.int64)
    return np.stack(frames), np.asarray(idx, np.int64)
