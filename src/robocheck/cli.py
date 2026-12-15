"""robocheck command line interface."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from robocheck.config import Config, DatasetSpec


def _metas(cfg: Config, spec: DatasetSpec):
    from robocheck.data.download import local_root
    from robocheck.data.lerobot import load_meta

    return [load_meta(local_root(cfg.data_root, r), r) for r in spec.repos]


def cmd_download(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    from robocheck.data.download import download

    t0 = time.perf_counter()
    download(spec, cfg.data_root)
    print(f"download finished in {time.perf_counter() - t0:.1f} s")


def cmd_info(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    for m in _metas(cfg, spec):
        lengths = [e.length for e in m.episodes]
        print(
            f"{m.repo_id}: {m.version}, {len(m.episodes)} episodes, {m.total_frames} frames, "
            f"{m.fps:g} fps, cameras={list(m.cameras)}, effort={m.has_effort}, "
            f"length min/max={min(lengths)}/{max(lengths)}"
        )


def cmd_cache(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    from robocheck.data.cache import (
        CacheParams,
        make_jobs,
        run_jobs,
        write_manifest,
        write_robot_cache,
    )
    from robocheck.data.download import read_revisions

    params = CacheParams.from_config(cfg.section("cache", spec))
    metas = _metas(cfg, spec)
    workers = args.workers or int(cfg.section("cache", spec).get("workers", 0)) or os.cpu_count()
    t0 = time.perf_counter()
    n = write_robot_cache(metas, spec.name, cfg.cache_root)
    t1 = time.perf_counter()
    jobs = make_jobs(metas, spec.name, cfg.cache_root, params)

    def progress(i: int, total: int, s) -> None:
        if i == total or i % max(1, total // 20) == 0:
            print(f"  decoded {i}/{total} jobs ({time.perf_counter() - t1:.0f} s)", flush=True)

    stats = run_jobs(jobs, params, workers or 1, progress)
    t2 = time.perf_counter()
    write_manifest(
        cfg.cache_root,
        spec.name,
        params,
        {
            "repos": list(spec.repos),
            "revisions": {r: read_revisions(cfg.data_root).get(r, "unknown") for r in spec.repos},
            "episodes": n,
            "camera_frames": sum(s.frames_covered for s in stats),
            "robot_cache_s": round(t1 - t0, 2),
            "decode_s": round(t2 - t1, 2),
            "workers": workers,
        },
    )
    print(f"cached {n} episodes: robot {t1 - t0:.1f} s, video {t2 - t1:.1f} s")


def cmd_bench(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    from robocheck.data.bench import bench_decode, bench_pipeline
    from robocheck.data.cache import CacheParams

    params = CacheParams.from_config(cfg.section("cache", spec))
    metas = _metas(cfg, spec)
    workers = tuple(int(w) for w in args.workers_list.split(","))
    widths = tuple(int(w) for w in args.stats_widths.split(","))
    scratch = cfg.cache_root / "_bench"
    result = {
        "decode": bench_decode(
            metas,
            spec.name,
            params,
            scratch,
            n_episodes=args.decode_episodes,
            workers_list=workers,
            stats_widths=widths,
            seed=args.seed,
        )
    }
    if args.episodes > 0:
        inject = spec.name not in cfg.section("eval").get("no_faults", [])
        result["pipeline"] = bench_pipeline(
            cfg,
            spec,
            metas,
            scratch / "pipeline",
            args.episodes,
            workers=max(workers) or os.cpu_count() or 1,
            seed=args.seed,
            inject_faults=inject,
        )
    out = cfg.reports_root / "bench" / f"{spec.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


def _ensure_data(cfg: Config, spec: DatasetSpec, timings: dict[str, float], workers: int) -> None:
    from robocheck.data.download import local_root

    missing = [
        r for r in spec.repos if not (local_root(cfg.data_root, r) / "meta" / "info.json").exists()
    ]
    if missing:
        t0 = time.perf_counter()
        cmd_download(cfg, spec, argparse.Namespace())
        timings["download_s"] = time.perf_counter() - t0
    if not (cfg.cache_root / spec.name / "manifest.json").exists():
        t0 = time.perf_counter()
        cmd_cache(cfg, spec, argparse.Namespace(workers=workers))
        timings["cache_s"] = time.perf_counter() - t0


def cmd_run(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    from robocheck.checks import build_checks
    from robocheck.pipeline import run_pipeline
    from robocheck.report.build import evaluate_all, write_report

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    workers = args.workers or os.cpu_count() or 1
    _ensure_data(cfg, spec, timings, workers)
    inject = not args.no_faults and spec.name not in cfg.section("eval").get("no_faults", [])
    out = run_pipeline(cfg, spec, workers, log=lambda m: print(m, flush=True), inject_faults=inject)
    timings.update(out["timings"])
    t0 = time.perf_counter()
    res = evaluate_all(out, cfg, spec)
    timings["evaluate_s"] = time.perf_counter() - t0
    report_dir = Path(args.out) if args.out else cfg.reports_root / spec.name
    # rebuild fitted checks for the failure strips (cheap compared with the run itself)
    from robocheck.pipeline import fit_checks

    checks = build_checks(cfg, spec)
    tune_dirs = list(out["table"].loc[out["table"]["split"] == "tune", "dir"])
    fit_checks(checks, tune_dirs, log=lambda m: None, prep=out.get("prep"))
    for c in checks:
        c.threshold = float(out["thresholds"][c.name]["tuned"])
    timings["total_s"] = time.perf_counter() - t_start
    write_report(out, res, cfg, spec, checks, report_dir, timings)
    print(f"report written to {report_dir} ({time.perf_counter() - t_start:.0f} s total)")


def cmd_sample(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    import pandas as pd

    from robocheck.labeling.sample import draw_sample, write_sample

    report_dir = Path(args.report) if args.report else cfg.reports_root / spec.name
    results = pd.read_csv(report_dir / "results_long.csv.gz")
    table = pd.read_csv(report_dir / "episodes.csv")
    lcfg = cfg.section("labeling", spec)
    sample = draw_sample(results, table, lcfg, int(lcfg.get("seed", 0)))
    label_dir = cfg.root / "labels" / spec.name
    write_sample(sample, label_dir)
    counts = sample.groupby(["split", "stratum"]).size().to_dict()
    print(f"sampled {len(sample)} episodes ({int(sample['overlap'].sum())} overlap) -> {label_dir}")
    print(counts)


def cmd_label(cfg: Config, spec: DatasetSpec, args: argparse.Namespace) -> None:
    import subprocess
    import sys

    from robocheck.labeling import app

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        app.__file__,
        "--",
        "--config",
        str(cfg.root / "checks.yaml"),
        "--dataset",
        spec.name,
        "--labeler",
        args.labeler,
    ]
    subprocess.run(cmd, check=False)


def cmd_readme(cfg: Config, spec: DatasetSpec | None, args: argparse.Namespace) -> None:
    from robocheck.report.readme import render_readme

    reports = {}
    for item in args.reports.split(","):
        alias, _, path = item.partition("=")
        reports[alias.strip()] = (cfg.root / path.strip()).resolve()
    print(f"wrote {render_readme(cfg, reports)}")


COMMANDS = {
    "run": (cmd_run, "download, cache, check, inject, evaluate and write a report folder"),
    "sample": (cmd_sample, "draw the score-weighted episode sample for hand labeling"),
    "label": (cmd_label, "open the labeling tool"),
    "readme": (cmd_readme, "render README.md from report folders (no --dataset)"),
    "download": (cmd_download, "download every repo of a dataset group"),
    "info": (cmd_info, "print dataset metadata"),
    "cache": (cmd_cache, "decode videos once into the low resolution cache"),
    "bench": (cmd_bench, "measure decode throughput and estimate full cache time"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robocheck", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name != "readme":
            p.add_argument("--dataset", required=True, help="group name in checks.yaml or Hub id")
        p.add_argument("--config", default="checks.yaml")
        if name == "readme":
            p.add_argument(
                "--reports",
                default=(
                    "A=reports/aloha_static,B=reports/droid_100,"
                    "A0=docs/first_run/aloha_static,B0=docs/first_run/droid_100,"
                    "C=reports/so100"
                ),
                help="comma separated alias=report_folder pairs used by the template",
            )
        if name in ("cache", "run"):
            p.add_argument("--workers", type=int, default=0)
        if name == "run":
            p.add_argument("--out", default="", help="report folder (default reports/<dataset>)")
            p.add_argument("--no-faults", action="store_true", help="skip synthetic faults")
        if name == "sample":
            p.add_argument("--report", default="", help="report folder of a finished run")
        if name == "label":
            p.add_argument("--labeler", default="a", choices=["a", "b"])
        if name == "bench":
            p.add_argument("--decode-episodes", type=int, default=16)
            p.add_argument("--episodes", type=int, default=32, help="0 skips the pipeline bench")
            p.add_argument("--workers-list", default="0", help="comma separated, 0 = all cores")
            p.add_argument("--stats-widths", default="0", help="comma separated, 0 = native")
            p.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config)
    spec = cfg.dataset(args.dataset) if getattr(args, "dataset", None) else None
    COMMANDS[args.command][0](cfg, spec, args)


if __name__ == "__main__":
    main()
