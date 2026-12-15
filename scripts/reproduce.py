"""Reproduce the results in the README from a fresh clone.

    python scripts/reproduce.py                 # every step below, in order
    python scripts/reproduce.py bench run       # only some steps

Steps:
    tests     unit tests
    download  both datasets from the Hugging Face Hub (skipped when already present)
    bench     decode and pipeline benchmarks, written to reports/bench/
    run       `robocheck run` for set A (aloha_static) and set B (droid_100)
    sample    draw the score-weighted episode sample for hand labeling
    clean     download and run set C (so100), the clean test. Run it at tag frozen-v1:
              `git checkout frozen-v1 && python scripts/reproduce.py clean`
    readme    render README.md from the report folders

Each command's output is shown and also appended to reports/logs/reproduce.log.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RC = [PY, "-m", "robocheck"]

STEPS: dict[str, list[list[str]]] = {
    "tests": [[PY, "-m", "pytest", "-q"]],
    "download": [
        [*RC, "download", "--dataset", "aloha_static"],
        [*RC, "download", "--dataset", "droid_100"],
    ],
    "bench": [
        [*RC, "bench", "--dataset", "aloha_static", "--stats-widths", "0,320"],
        [*RC, "bench", "--dataset", "droid_100"],
    ],
    "run": [
        [*RC, "run", "--dataset", "aloha_static"],
        [*RC, "run", "--dataset", "droid_100"],
    ],
    "sample": [[*RC, "sample", "--dataset", "aloha_static"]],
    "clean": [
        [*RC, "download", "--dataset", "so100"],
        [*RC, "run", "--dataset", "so100"],
    ],
    "readme": [[*RC, "readme"]],
}


def downloaded(dataset: str) -> bool:
    from robocheck.config import Config
    from robocheck.data.download import local_root

    cfg = Config.load(ROOT / "checks.yaml")
    spec = cfg.dataset(dataset)
    return all((local_root(cfg.data_root, r) / "meta" / "info.json").exists() for r in spec.repos)


def run(cmd: list[str], log: Path) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    shown = " ".join(c if c != PY else "python" for c in cmd)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n[{stamp}] $ {shown}\n")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    with log.open("a", encoding="utf-8") as f:
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
    code = proc.wait()
    with log.open("a", encoding="utf-8") as f:
        f.write(f"[exit {code} after {time.perf_counter() - t0:.0f} s]\n")
    if code != 0:
        raise SystemExit(f"step failed: {shown}")


def main(argv: list[str]) -> None:
    steps = argv or list(STEPS)
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from {list(STEPS)}")
    log = ROOT / "reports" / "logs" / "reproduce.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    for step in steps:
        for cmd in STEPS[step]:
            if cmd[len(RC)] == "download" and downloaded(cmd[-1]):
                continue
            run(cmd, log)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] done: {' '.join(steps)}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
