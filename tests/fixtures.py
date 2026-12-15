"""Build tiny synthetic LeRobot datasets (v2.0 and v3.0 layouts) for loader tests."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

H, W = 96, 128


def frame_level(global_frame: int) -> int:
    """Gray level painted into every synthetic frame, so tests can check frame identity."""
    return 40 + (global_frame * 7) % 160


def make_frame(global_frame: int) -> np.ndarray:
    img = np.full((H, W, 3), frame_level(global_frame), np.uint8)
    x = (global_frame * 5) % (W - 16)
    img[40:56, x : x + 16] = 255
    return img


def encode(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libsvtav1", rate=fps)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.codec_context.gop_size = 2
        stream.options = {"crf": "20", "preset": "12"}
        for i, img in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = i
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _features(cams: list[str], effort: bool) -> dict:
    vec = {"dtype": "float32", "shape": [3], "names": ["j0", "j1", "gripper"]}
    feats = {"action": vec, "observation.state": dict(vec)}
    if effort:
        feats["observation.effort"] = dict(vec)
    for c in cams:
        feats[f"observation.images.{c}"] = {
            "dtype": "video",
            "shape": [H, W, 3],
            "names": ["height", "width", "channels"],
        }
    for k in ("timestamp",):
        feats[k] = {"dtype": "float32", "shape": [1]}
    for k in ("frame_index", "episode_index", "index", "task_index"):
        feats[k] = {"dtype": "int64", "shape": [1]}
    return feats


def _robot_rows(lengths: list[int], fps: int, effort: bool) -> pa.Table:
    rows: dict[str, list] = {
        "episode_index": [],
        "frame_index": [],
        "timestamp": [],
        "index": [],
        "task_index": [],
        "action": [],
        "observation.state": [],
    }
    if effort:
        rows["observation.effort"] = []
    g = 0
    for e, n in enumerate(lengths):
        for f in range(n):
            q = [np.sin(f / 5 + e), np.cos(f / 7), float(f % 10 < 5)]
            rows["episode_index"].append(e)
            rows["frame_index"].append(f)
            rows["timestamp"].append(f / fps)
            rows["index"].append(g)
            rows["task_index"].append(0)
            rows["action"].append([float(v) for v in q])
            rows["observation.state"].append([float(v) * 0.99 for v in q])
            if effort:
                rows["observation.effort"].append([0.1, -0.2, 0.3 + 0.01 * f])
            g += 1
    types = {
        k: pa.list_(pa.float32()) for k in ("action", "observation.state", "observation.effort")
    }
    return pa.table({k: pa.array(v, type=types.get(k)) for k, v in rows.items()})


def make_v3(
    root: Path,
    lengths: list[int],
    fps: int = 20,
    cams=("cam_a", "cam_b"),
    tasks: list[str] | None = None,
    effort: bool = True,
) -> Path:
    cams = list(cams)
    tasks = tasks or ["fold the towel"] * len(lengths)
    names = sorted(set(tasks))
    info = {
        "codebase_version": "v3.0",
        "robot_type": "test",
        "fps": fps,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": _features(cams, effort=effort),
    }
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table({"task_index": list(range(len(names))), "task": names}),
        root / "meta" / "tasks.parquet",
    )
    data = root / "data" / "chunk-000" / "file-000.parquet"
    data.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_robot_rows(lengths, fps, effort=effort), data)

    total = sum(lengths)
    for ci, c in enumerate(cams):
        offset = 1000 * ci  # different content per camera
        frames = [make_frame(offset + g) for g in range(total)]
        encode(
            root / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4", frames, fps
        )

    ep: dict[str, list] = {
        "episode_index": list(range(len(lengths))),
        "tasks": [[t] for t in tasks],
        "length": lengths,
        "data/chunk_index": [0] * len(lengths),
        "data/file_index": [0] * len(lengths),
    }
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    for c in cams:
        key = f"videos/observation.images.{c}"
        ep[f"{key}/chunk_index"] = [0] * len(lengths)
        ep[f"{key}/file_index"] = [0] * len(lengths)
        ep[f"{key}/from_timestamp"] = [float(s / fps) for s in starts]
        ep[f"{key}/to_timestamp"] = [
            float((s + n) / fps) for s, n in zip(starts, lengths, strict=True)
        ]
    path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(ep), path)
    return root


def make_v2(root: Path, lengths: list[int], fps: int = 15, cams=("cam_a",)) -> Path:
    cams = list(cams)
    info = {
        "codebase_version": "v2.0",
        "robot_type": "test",
        "fps": fps,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": _features(cams, effort=False),
    }
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    lines = [
        json.dumps({"episode_index": e, "tasks": ["pick the cup"], "length": n})
        for e, n in enumerate(lengths)
    ]
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    table = _robot_rows(lengths, fps, effort=False)
    ep_col = table.column("episode_index").to_numpy()
    for e, n in enumerate(lengths):
        path = root / "data" / "chunk-000" / f"episode_{e:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.filter(pa.array(ep_col == e)), path)
        for c in cams:
            frames = [make_frame(100 * e + f) for f in range(n)]
            vpath = (
                root / "videos" / "chunk-000" / f"observation.images.{c}" / f"episode_{e:06d}.mp4"
            )
            encode(vpath, frames, fps)
    return root
