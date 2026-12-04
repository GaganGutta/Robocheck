"""robocheck command line interface."""

from __future__ import annotations

import argparse
import json
import os
import time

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
    from robocheck.data.bench import bench_decode
    from robocheck.data.cache import CacheParams

    params = CacheParams.from_config(cfg.section("cache", spec))
    workers = tuple(int(w) for w in args.workers_list.split(","))
    result = bench_decode(
        _metas(cfg, spec),
        spec.name,
        params,
        cfg.cache_root / "_bench",
        n_episodes=args.episodes,
        workers_list=workers,
        seed=args.seed,
    )
    out = cfg.reports_root / "bench" / f"{spec.name}_decode.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


COMMANDS = {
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
        p.add_argument("--dataset", required=True, help="group name in checks.yaml or Hub id")
        p.add_argument("--config", default="checks.yaml")
        if name == "cache":
            p.add_argument("--workers", type=int, default=0)
        if name == "bench":
            p.add_argument("--episodes", type=int, default=16)
            p.add_argument("--workers-list", default="0", help="comma separated, 0 = all cores")
            p.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config)
    spec = cfg.dataset(args.dataset)
    COMMANDS[args.command][0](cfg, spec, args)


if __name__ == "__main__":
    main()
