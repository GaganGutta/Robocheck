"""Run every check on every cached episode, plus injected copies, and collect one long table.

Steps:
  1. split episodes 50/50 into tune and held-out, stratified by task
  2. fit robot speed scales and per-check baselines on the tune split
  3. run all checks on every real episode and on injected copies of sampled held-out episodes
  4. tune each check's threshold on the tune split (see `tune_thresholds`)
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from robocheck.checks import Check, FitContext, build_checks
from robocheck.checks.signals import RobotNorm
from robocheck.config import Config, DatasetSpec
from robocheck.data.episode import META_FILE, ROBOT_FILE, Episode, iter_episode_dirs, load_episode
from robocheck.faults.inject import FAULTS, STRENGTHS, inject

Log = Callable[[str], None]


def episode_table(cache_root: Path, dataset: str) -> pd.DataFrame:
    rows = []
    for d in iter_episode_dirs(cache_root, dataset):
        m = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        rows.append(
            {
                "uid": m["uid"],
                "dir": str(d),
                "repo_id": m["repo_id"],
                "episode_index": m["episode_index"],
                "task": m["task"],
                "fps": m["fps"],
                "length": m["declared_length"],
                "duration_s": m["declared_length"] / m["fps"],
            }
        )
    if not rows:
        raise FileNotFoundError(f"no cached episodes for {dataset} under {cache_root}")
    return pd.DataFrame(rows).sort_values("uid").reset_index(drop=True)


def split_episodes(
    table: pd.DataFrame, seed: int, tune_fraction: float = 0.5, min_task_stratum: int = 4
) -> pd.Series:
    """Assign each episode to 'tune' or 'heldout', stratified by task, reproducibly.

    Tasks with fewer than `min_task_stratum` episodes are pooled into one stratum, so datasets
    where most tasks have a single episode (DROID) still split close to `tune_fraction`.
    """
    counts = table["task"].map(table["task"].value_counts())
    strata = table["task"].where(counts >= min_task_stratum, "__small_tasks__")
    split = pd.Series("heldout", index=table.index)
    for stratum, grp in table.groupby(strata, sort=True):
        rng = np.random.default_rng([seed, zlib.crc32(str(stratum).encode())])
        order = grp.index.to_numpy()[rng.permutation(len(grp))]
        exact = tune_fraction * len(grp)
        n_tune = int(exact) + int(rng.random() < exact - int(exact))
        split.loc[order[:n_tune]] = "tune"
    return split


def length_bins(table: pd.DataFrame) -> pd.Series:
    """Short / medium / long by tertiles of duration."""
    q = table["duration_s"].quantile([1 / 3, 2 / 3]).to_numpy()
    return pd.Series(
        np.where(
            table["duration_s"] <= q[0],
            "short",
            np.where(table["duration_s"] <= q[1], "medium", "long"),
        ),
        index=table.index,
    )


def load_robot_only(directory: Path) -> Episode:
    """Episode without frames, for fitting robot speed scales quickly."""
    meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    meta["cameras"] = []
    with np.load(directory / ROBOT_FILE) as r:
        robot = {k: r[k] for k in r.files}
    return Episode(
        uid=meta["uid"],
        dataset=meta["dataset"],
        repo_id=meta["repo_id"],
        episode_index=int(meta["episode_index"]),
        task=meta["task"],
        fps=float(meta["fps"]),
        timestamps=robot["timestamps"],
        frame_index=robot["frame_index"],
        actions=robot["actions"],
        states=robot["states"],
        effort=robot.get("effort"),
        action_names=tuple(meta["action_names"]),
        state_names=tuple(meta["state_names"]),
        frames={},
    )


def prepare(ep: Episode, prep: dict[str, Any] | None) -> Episode:
    """Dataset-specific preparation before any check runs (checks.yaml `preprocess`).

    channel_names: names for state and action channels (effort reuses the state names),
      applied when a repo uses generic names (motor_0, motor_1, ...). Some ALOHA repos do and
      some do not, and per-channel baselines and the gripper exclusions are keyed by name.
    unwrap_state: state channels that are angles wrapping at +/- pi (for example DROID's
      Euler angles). They are unwrapped so a wrap is not mistaken for a jump in the signal.
    """
    prep = prep or {}
    names = prep.get("channel_names")
    if names:
        names = tuple(str(n) for n in names)
        for attr in ("state_names", "action_names"):
            cur = getattr(ep, attr)
            if len(cur) == len(names) and all(n.startswith("motor_") for n in cur):
                setattr(ep, attr, names)
    for name in prep.get("unwrap_state", []) or []:
        if name in ep.state_names:
            i = ep.state_names.index(name)
            col = ep.states[:, i].astype(np.float64)
            ok = np.isfinite(col)
            col[ok] = np.unwrap(col[ok])
            ep.states = ep.states.astype(np.float64)
            ep.states[:, i] = col
    return ep


def fit_checks(
    checks: list[Check], tune_dirs: list[str], log: Log, prep: dict[str, Any] | None = None
) -> FitContext:
    t0 = time.perf_counter()
    robots = [prepare(load_robot_only(Path(d)), prep) for d in tune_dirs]
    ctx = FitContext(norm=RobotNorm.fit(robots), fps=float(robots[0].fps))
    for c in checks:
        c.fit_begin(ctx)
    for i, d in enumerate(tune_dirs):
        ep = prepare(load_episode(Path(d)), prep)
        for c in checks:
            c.fit_observe(ep)
        if (i + 1) % 50 == 0:
            log(f"  fitted on {i + 1}/{len(tune_dirs)} tune episodes")
    for c in checks:
        c.fit_end()
    log(
        f"fit {len(checks)} checks on {len(tune_dirs)} episodes in {time.perf_counter() - t0:.1f} s"
    )
    return ctx


@dataclass
class EpisodeTask:
    directory: str
    injections: list[tuple[str, str]] = field(default_factory=list)


_WORKER: dict[str, Any] = {}


def _init_worker(
    checks: list[Check],
    faults_cfg: dict[str, Any],
    torch_threads: int,
    prep: dict[str, Any] | None = None,
) -> None:
    import cv2

    cv2.setNumThreads(1 if torch_threads == 1 else 0)
    try:
        import torch

        torch.set_num_threads(torch_threads)
    except ImportError:
        pass
    _WORKER["checks"] = checks
    _WORKER["faults"] = faults_cfg
    _WORKER["prep"] = prep


def _run_checks(checks: list[Check], ep: Episode, base: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for c in checks:
        r = c.run(ep)
        rows.append(
            {
                **base,
                "check": c.name,
                "score": r.score,
                "applicable": r.applicable,
                "details": json.dumps(r.details, default=float),
            }
        )
    return rows


def _process(task: EpisodeTask) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    checks: list[Check] = _WORKER["checks"]
    faults_cfg: dict[str, Any] = _WORKER["faults"]
    ep = prepare(load_episode(Path(task.directory)), _WORKER.get("prep"))
    rows = _run_checks(checks, ep, {"uid": ep.uid, "base_uid": ep.uid, "kind": "real"})
    records = []
    seed = int(faults_cfg.get("seed", 0))
    for fault, strength in task.injections:
        bad, rec = inject(ep, fault, strength, faults_cfg[fault][strength], seed)
        records.append(rec)
        if bad is None:
            continue
        base = {
            "uid": bad.uid,
            "base_uid": ep.uid,
            "kind": "synthetic",
            "fault": fault,
            "strength": strength,
            "target": FAULTS[fault].target,
            "fault_camera": rec.get("camera") or ",".join(rec.get("cameras", [])) or None,
            "fault_channel": rec.get("channel"),
        }
        rows += _run_checks(checks, bad, base)
    return rows, records, time.perf_counter() - t0


def stratified_sample(df: pd.DataFrame, n: int, by: str, rng: np.random.Generator) -> pd.DataFrame:
    """Sample n rows with each group represented in proportion to its size."""
    if n >= len(df):
        return df
    sizes = df.groupby(by, sort=True).size()
    exact = sizes / sizes.sum() * n
    alloc = np.floor(exact).astype(int)
    rest = n - int(alloc.sum())
    order = np.argsort(-(exact - alloc).to_numpy(), kind="stable")
    alloc.iloc[order[:rest]] += 1
    parts = []
    for key, grp in df.groupby(by, sort=True):
        k = int(alloc.loc[key])
        parts.append(grp.iloc[rng.permutation(len(grp))[:k]])
    return pd.concat(parts)


def plan_injections(
    table: pd.DataFrame, faults_cfg: dict[str, Any], log: Log
) -> dict[str, list[tuple[str, str]]]:
    """For every fault x strength, sample held-out episodes (stratified by task)."""
    n_per = int(faults_cfg.get("episodes_per_config", 60))
    seed = int(faults_cfg.get("seed", 0))
    held = table[table["split"] == "heldout"]
    plan: dict[str, list[tuple[str, str]]] = {}
    for fault in FAULTS:
        if fault not in faults_cfg:
            continue
        for strength in STRENGTHS:
            rng = np.random.default_rng([seed, zlib.crc32(f"{fault}:{strength}".encode())])
            for d in stratified_sample(held, n_per, "task", rng)["dir"]:
                plan.setdefault(d, []).append((fault, strength))
    total = sum(len(v) for v in plan.values())
    log(f"planned {total} injected episodes across {len(plan)} held-out base episodes")
    return plan


def run_all(
    checks: list[Check],
    table: pd.DataFrame,
    plan: dict[str, list[tuple[str, str]]],
    faults_cfg: dict[str, Any],
    workers: int,
    log: Log,
    prep: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    tasks = [EpisodeTask(d, plan.get(d, [])) for d in table["dir"]]
    tasks.sort(key=lambda t: -len(t.injections))  # heavy tasks first
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    busy = 0.0  # summed per-episode processing time across workers
    pool = None
    if workers <= 1:
        _init_worker(checks, faults_cfg, os.cpu_count() or 1, prep)
        results = map(_process, tasks)
    else:
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(checks, faults_cfg, 1, prep),
        )
        results = pool.map(_process, tasks, chunksize=1)
    try:
        for i, (r, rec, dt) in enumerate(results):
            busy += dt
            rows += r
            records += rec
            if (i + 1) % 25 == 0:
                elapsed = time.perf_counter() - t0
                log(f"  checked {i + 1}/{len(tasks)} episodes ({elapsed:.0f} s)")
    finally:
        if pool is not None:
            pool.shutdown()
    log(f"ran checks on {len(tasks)} episodes in {time.perf_counter() - t0:.1f} s")
    df = pd.DataFrame(rows)
    for col in ("fault", "strength", "target", "fault_camera", "fault_channel"):
        if col not in df:
            df[col] = None
    df.attrs["busy_s"] = busy
    return df, records


def clean_fpr_threshold(scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold t such that at most target_fpr of `scores` are > t."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    k = int(np.floor(target_fpr * len(s) + 1e-9))  # episodes the budget allows to be flagged
    return float(s[max(len(s) - 1 - k, 0)])


def tune_thresholds(
    results: pd.DataFrame, checks: list[Check], eval_cfg: dict[str, Any]
) -> dict[str, dict[str, float | str]]:
    """Pick one threshold per check from the tune split.

    clean_fpr (default): the smallest threshold that flags at most `target_fpr` of the real
    tune episodes. This treats tune episodes as mostly clean, which is what a delivery
    pipeline needs: a cap on how much good data each check throws away.
    max_f1: the threshold with the best F1 on injected tune episodes versus their clean
    originals (requires faults injected into the tune split).
    """
    rule = str(eval_cfg.get("threshold_rule", "clean_fpr"))
    target_fpr = float(eval_cfg.get("target_fpr", 0.02))
    out: dict[str, dict[str, float | str]] = {}
    tune = results[(results["split"] == "tune") & results["applicable"]]
    for c in checks:
        real = tune[(tune["check"] == c.name) & (tune["kind"] == "real")]["score"].to_numpy()
        entry: dict[str, float | str] = {"default": c.threshold, "rule": rule}
        if rule == "clean_fpr" and real.size:
            thr = clean_fpr_threshold(real, target_fpr)
            entry["tuned"] = thr
            entry["tune_flag_rate"] = float(np.mean(real > thr))
        elif rule == "max_f1":
            syn = tune[(tune["check"] == c.name) & (tune["target"] == c.name)]
            neg = tune[(tune["check"] == c.name) & (tune["kind"] == "real")]
            neg = neg[neg["base_uid"].isin(syn["base_uid"])]
            scores = np.concatenate([syn["score"].to_numpy(), neg["score"].to_numpy()])
            y = np.concatenate([np.ones(len(syn), bool), np.zeros(len(neg), bool)])
            best, best_f1 = c.threshold, -1.0
            for t in np.unique(scores):
                yhat = scores > t
                tp = (y & yhat).sum()
                f1 = 2 * tp / max(2 * tp + (~y & yhat).sum() + (y & ~yhat).sum(), 1)
                if f1 > best_f1:
                    best, best_f1 = float(t), float(f1)
            entry["tuned"] = best
        else:
            entry["tuned"] = c.threshold
        out[c.name] = entry
    return out


def run_pipeline(
    cfg: Config, spec: DatasetSpec, workers: int, log: Log, inject_faults: bool = True
) -> dict[str, Any]:
    """Everything up to the long results table. Evaluation happens in robocheck.eval.report."""
    eval_cfg = cfg.section("eval", spec)
    faults_cfg = cfg.section("faults", spec)
    seed = int(eval_cfg.get("seed", 0))
    timings: dict[str, float] = {}

    t = time.perf_counter()
    table = episode_table(cfg.cache_root, spec.name)
    table["split"] = split_episodes(
        table,
        seed,
        float(eval_cfg.get("tune_fraction", 0.5)),
        int(eval_cfg.get("min_task_stratum", 4)),
    )
    table["length_bin"] = length_bins(table)
    log(
        f"{len(table)} episodes: {int((table['split'] == 'tune').sum())} tune, "
        f"{int((table['split'] == 'heldout').sum())} held-out"
    )

    checks = build_checks(cfg, spec)
    prep = cfg.section("preprocess", spec)
    fit_checks(checks, list(table.loc[table["split"] == "tune", "dir"]), log, prep)
    timings["fit_s"] = time.perf_counter() - t

    t = time.perf_counter()
    plan = plan_injections(table, faults_cfg, log) if inject_faults else {}
    results, records = run_all(checks, table, plan, faults_cfg, workers, log, prep)
    timings["checks_s"] = time.perf_counter() - t
    timings["checks_busy_s"] = float(results.attrs.get("busy_s", 0.0))
    timings["n_checked_real"] = float(len(table))
    timings["n_checked_injected"] = float(sum(len(v) for v in plan.values()))

    info = table.set_index("uid")[["split", "task", "repo_id", "duration_s", "length_bin"]]
    results = results.join(info, on="base_uid")
    thresholds = tune_thresholds(results, checks, eval_cfg)
    results["threshold"] = results["check"].map({k: v["tuned"] for k, v in thresholds.items()})
    results["flag"] = results["applicable"] & (results["score"] > results["threshold"])
    return {
        "table": table,
        "results": results,
        "injections": records,
        "thresholds": thresholds,
        "fitted": {c.name: c.fitted_state() for c in checks},
        "checks": [c.name for c in checks],
        "timings": timings,
        "prep": prep,
    }
