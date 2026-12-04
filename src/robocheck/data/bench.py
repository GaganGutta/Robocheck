"""Measure decode throughput on a random sample of episodes and extrapolate."""

from __future__ import annotations

import os
import platform
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from robocheck.data.cache import CacheParams, make_jobs, run_jobs, write_robot_cache
from robocheck.data.lerobot import DatasetMeta


def bench_decode(
    metas: list[DatasetMeta],
    dataset: str,
    params: CacheParams,
    scratch: Path,
    n_episodes: int = 16,
    workers_list: tuple[int, ...] = (0,),
    modes: tuple[bool, ...] = (False, True),
    seed: int = 0,
) -> dict[str, Any]:
    refs = [r for m in metas for r in m.episodes]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(refs), size=min(n_episodes, len(refs)), replace=False)
    uids = {refs[i].uid for i in pick}
    total_cam_frames = sum(m.total_frames * len(m.cameras) for m in metas)
    total_episodes = len(refs)

    rows: list[dict[str, Any]] = []
    for keyframes_only in modes:
        for w in workers_list:
            workers = w or os.cpu_count() or 1
            p = replace(params, keyframes_only=keyframes_only, segments_per_job=1)
            out = scratch / f"kf{int(keyframes_only)}_w{workers}"
            shutil.rmtree(out, ignore_errors=True)
            jobs = make_jobs(metas, dataset, out, p, uids)
            t0 = time.perf_counter()
            stats = run_jobs(jobs, p, workers)
            wall = time.perf_counter() - t0
            covered = sum(s.frames_covered for s in stats)
            decoded = sum(s.frames_decoded for s in stats)
            rate = covered / wall
            rows.append(
                {
                    "keyframes_only": keyframes_only,
                    "workers": workers,
                    "threads_per_worker": p.threads_per_worker,
                    "camera_frames_covered": covered,
                    "frames_decoded": decoded,
                    "wall_s": round(wall, 2),
                    "camera_frames_per_s": round(rate, 1),
                    "est_full_decode_min": round(total_cam_frames / rate / 60, 2),
                }
            )
            shutil.rmtree(out, ignore_errors=True)

    out = scratch / "robot"
    t0 = time.perf_counter()
    n = write_robot_cache(metas, dataset, out, uids)
    robot_s = time.perf_counter() - t0
    shutil.rmtree(out, ignore_errors=True)
    return {
        "dataset": dataset,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "sample_episodes": sorted(uids),
        "total_episodes": total_episodes,
        "total_camera_frames": total_cam_frames,
        "decode": rows,
        "robot_cache_s_per_episode": round(robot_s / max(n, 1), 4),
        "est_robot_cache_min": round(robot_s / max(n, 1) * total_episodes / 60, 2),
    }
