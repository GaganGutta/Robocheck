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
    stats_widths: tuple[int, ...] = (0,),
    seed: int = 0,
) -> dict[str, Any]:
    refs = [r for m in metas for r in m.episodes]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(refs), size=min(n_episodes, len(refs)), replace=False)
    uids = {refs[i].uid for i in pick}
    total_cam_frames = sum(m.total_frames * len(m.cameras) for m in metas)
    total_episodes = len(refs)

    rows: list[dict[str, Any]] = []
    for stats_width in stats_widths:
        for w in workers_list:
            workers = w or os.cpu_count() or 1
            p = replace(params, stats_width=stats_width, segments_per_job=1)
            out = scratch / f"sw{stats_width}_w{workers}"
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
                    "stats_width": stats_width or "native",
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


def bench_pipeline(
    cfg: Any,
    spec: Any,
    metas: list[DatasetMeta],
    scratch: Path,
    n_episodes: int,
    workers: int,
    seed: int = 0,
    inject_faults: bool = True,
    efficiency: float = 0.85,
) -> dict[str, Any]:
    """Run the whole pipeline on a task-stratified sample and scale each stage to the full set.

    Scaling rules (all linear):
      decode         camera-frames
      robot cache    episodes
      fit            tuning episodes
      checks         summed per-episode check time over (real + injected) episodes, divided by
                     workers and by an assumed parallel efficiency (`efficiency`)
      evaluate       result rows (bootstrap cost grows with rows)
    """
    import copy

    import pandas as pd

    from robocheck.config import Config
    from robocheck.data.cache import write_manifest
    from robocheck.pipeline import run_pipeline, stratified_sample
    from robocheck.report.build import evaluate_all, write_report

    refs = [r for m in metas for r in m.episodes]
    df = pd.DataFrame({"uid": [r.uid for r in refs], "task": [r.task for r in refs]})
    rng = np.random.default_rng(seed)
    uids = set(stratified_sample(df, n_episodes, "task", rng)["uid"])
    n_sample = len(uids)

    raw = copy.deepcopy(cfg.raw)
    shutil.rmtree(scratch, ignore_errors=True)
    raw.setdefault("paths", {})
    raw["paths"]["cache"] = str(scratch / "cache")
    raw["paths"]["reports"] = str(scratch / "reports")
    tune_fraction = float(raw.get("eval", {}).get("tune_fraction", 0.5))
    held_full = max(1, round(len(refs) * (1 - tune_fraction)))
    held_sample = max(1, round(n_sample * (1 - tune_fraction)))
    n_per_full = int(raw.get("faults", {}).get("episodes_per_config", 60))
    n_per_sample = max(1, round(min(n_per_full, held_full) * held_sample / held_full))
    raw.setdefault("faults", {})["episodes_per_config"] = n_per_sample
    sub = Config(raw, cfg.root)
    params = CacheParams.from_config(sub.section("cache", spec))

    t0 = time.perf_counter()
    write_robot_cache(metas, spec.name, sub.cache_root, uids)
    robot_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    stats = run_jobs(make_jobs(metas, spec.name, sub.cache_root, params, uids), params, workers)
    decode_s = time.perf_counter() - t0
    write_manifest(sub.cache_root, spec.name, params, {"bench": True})
    frames_sample = sum(s.frames_covered for s in stats)

    # Load the embedding model once first, so a one-time weight download is not counted as
    # per-episode fitting time and then multiplied up.
    drift_cfg = sub.check("camera_drift", spec)
    if "camera_drift" not in spec.disabled_checks and drift_cfg.get("embedder") != "pixels":
        from robocheck.checks.drift import ResNetEmbedder

        ResNetEmbedder()
    out = run_pipeline(sub, spec, workers, log=lambda m: None, inject_faults=inject_faults)
    t0 = time.perf_counter()
    res = evaluate_all(out, sub, spec)
    eval_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    from robocheck.checks import build_checks
    from robocheck.pipeline import fit_checks

    checks = build_checks(sub, spec)
    tune_dirs = list(out["table"].loc[out["table"]["split"] == "tune", "dir"])
    fit_checks(checks, tune_dirs, lambda m: None, out.get("prep"))
    write_report(out, res, sub, spec, checks, scratch / "reports" / spec.name, dict(out["timings"]))
    report_s = time.perf_counter() - t0

    tm = out["timings"]
    n_tune_sample = int((out["table"]["split"] == "tune").sum())
    n_tune_full = len(refs) - held_full
    from robocheck.faults.inject import FAULTS, STRENGTHS

    n_inj_full = (
        len([f for f in FAULTS if f in raw["faults"]]) * len(STRENGTHS) * min(n_per_full, held_full)
        if inject_faults
        else 0
    )
    units_sample = tm["n_checked_real"] + tm["n_checked_injected"]
    units_full = len(refs) + n_inj_full
    frames_full = sum(m.total_frames * len(m.cameras) for m in metas)
    est = {
        "decode_and_stats": decode_s * frames_full / max(frames_sample, 1),
        "robot_cache": robot_s * len(refs) / n_sample,
        "fit": tm["fit_s"] * n_tune_full / max(n_tune_sample, 1),
        "checks_and_injection": tm["checks_busy_s"]
        / max(units_sample, 1)
        * units_full
        / max(workers, 1)
        / efficiency,
        "evaluate": eval_s * units_full / max(units_sample, 1),
        "report": report_s,
    }
    shutil.rmtree(scratch, ignore_errors=True)
    return {
        "sample_episodes": n_sample,
        "sample_injected": int(tm["n_checked_injected"]),
        "full_episodes": len(refs),
        "full_injected": n_inj_full,
        "workers": workers,
        "assumed_parallel_efficiency": efficiency,
        "measured_s": {
            "decode_and_stats": round(decode_s, 1),
            "robot_cache": round(robot_s, 1),
            "fit": round(tm["fit_s"], 1),
            "checks_wall": round(tm["checks_s"], 1),
            "checks_busy_sum": round(tm["checks_busy_s"], 1),
            "evaluate": round(eval_s, 1),
            "report": round(report_s, 1),
        },
        "estimated_full_min": {k: round(v / 60, 1) for k, v in est.items()},
        "estimated_total_min_excluding_download": round(sum(est.values()) / 60, 1),
        "sample_results_dataset": res.get("dataset"),
    }
