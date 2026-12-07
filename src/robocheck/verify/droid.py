"""Verify which droid_100 episodes are failed attempts, before using them as ground truth.

Evidence, in order:
  1. The port's `next.reward`: DROID's RLDS schema sets reward to 1 on the final step of a
     demo, so an episode whose reward never reaches 1 is a candidate failure.
  2. A blind visual check. Every candidate is mixed with the same number of randomly chosen
     reward-1 episodes, shuffled, and shown as an anonymous contact sheet (code, task text and
     frames only). A person judges each sheet success / failure / unclear and writes the calls
     to labels/droid_100/visual_judgments.csv before the key is opened.
  3. `unblind` joins the calls with the key. An episode is confirmed as a failure only when the
     reward flag and the blind visual call agree.

Commands:
  python -m robocheck.verify.droid sheets   # writes reports/droid_verify/{V01.png,...,key.csv}
  python -m robocheck.verify.droid unblind  # writes labels/droid_100/{verification,reference}.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from robocheck.config import Config
from robocheck.data.download import local_root
from robocheck.data.lerobot import load_meta
from robocheck.data.preview import decode_preview

REPO_ID = "lerobot/droid_100"
DATASET = "droid_100"
CAMERAS = ("exterior_image_1_left", "wrist_image_left")


def episode_rewards(root: Path) -> pd.Series:
    """Largest `next.reward` per episode."""
    frames = []
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        frames.append(pq.read_table(f, columns=["episode_index", "next.reward"]).to_pandas())
    d = pd.concat(frames)
    return d.groupby("episode_index")["next.reward"].max()


def blind_order(rewards: pd.Series, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fails = rewards.index[rewards < 1].to_numpy()
    succ = rewards.index[rewards >= 1].to_numpy()
    controls = rng.choice(succ, size=min(len(fails), len(succ)), replace=False)
    eps = np.concatenate([fails, controls])
    eps = eps[rng.permutation(len(eps))]
    return pd.DataFrame(
        {
            "code": [f"V{i + 1:02d}" for i in range(len(eps))],
            "episode_index": eps.astype(int),
            "reward_flag": [int(rewards.loc[e] >= 1) for e in eps],
        }
    )


def contact_sheet(root: Path, meta, episode: int, code: str, path: Path, k: int = 6) -> None:
    ref = next(e for e in meta.episodes if e.episode_index == episode)
    fig, axes = plt.subplots(len(CAMERAS), k, figsize=(2.6 * k, 1.75 * len(CAMERAS) + 0.6))
    for row, cam in enumerate(CAMERAS):
        seg = ref.videos[cam]
        frames, idx = decode_preview(seg.path, seg.from_ts, seg.to_ts, ref.fps, width=320, step=1)
        pick = np.linspace(0, len(frames) - 1, k).round().astype(int) if len(frames) else []
        for col in range(k):
            ax = axes[row, col]
            ax.axis("off")
            if len(frames):
                ax.imshow(frames[pick[col]])
                ax.set_title(f"{cam.split('_')[0]} t={idx[pick[col]] / ref.fps:.1f}s", fontsize=7)
    fig.suptitle(
        f"{code}: {ref.task}  ({ref.length / ref.fps:.1f} s)", fontsize=10, x=0.01, ha="left"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def cmd_sheets(cfg: Config, seed: int) -> None:
    root = local_root(cfg.data_root, REPO_ID)
    meta = load_meta(root, REPO_ID)
    order = blind_order(episode_rewards(root), seed)
    out = cfg.reports_root / "droid_verify"
    out.mkdir(parents=True, exist_ok=True)
    for row in order.itertuples():
        contact_sheet(root, meta, int(row.episode_index), row.code, out / f"{row.code}.png")
    order.to_csv(out / "key.csv", index=False)
    template = cfg.root / "labels" / DATASET / "visual_judgments.csv"
    if not template.exists():
        template.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"code": order["code"], "visual": "", "note": ""}).to_csv(
            template, index=False
        )
    print(f"{len(order)} sheets in {out}; judge them in {template} before opening key.csv")


def cmd_unblind(cfg: Config) -> None:
    key = pd.read_csv(cfg.reports_root / "droid_verify" / "key.csv")
    label_dir = cfg.root / "labels" / DATASET
    calls = pd.read_csv(label_dir / "visual_judgments.csv").fillna("")
    if (calls["visual"] == "").any():
        raise SystemExit("every sheet needs a visual call (success / failure / unclear) first")
    root = local_root(cfg.data_root, REPO_ID)
    meta = load_meta(root, REPO_ID)
    tasks = {e.episode_index: e.task for e in meta.episodes}
    v = key.merge(calls, on="code").sort_values("episode_index")
    v["task"] = v["episode_index"].map(tasks).fillna("").replace("", "(no task text)")
    v["raw_outcome"] = np.where(v["reward_flag"] == 1, "reward 1 (demo)", "reward never 1")
    v["confirmed"] = np.where(
        v["reward_flag"] == 0,
        np.where(
            v["visual"] == "failure",
            "failure confirmed",
            np.where(v["visual"] == "success", "disputed", "unclear"),
        ),
        np.where(
            v["visual"] == "success",
            "success confirmed",
            np.where(v["visual"] == "failure", "disputed", "unclear"),
        ),
    )
    cols = [
        "episode_index",
        "code",
        "task",
        "raw_outcome",
        "reward_flag",
        "visual",
        "confirmed",
        "note",
    ]
    v[cols].to_csv(label_dir / "verification.csv", index=False)
    # Reference labels for check 7. Positives: candidates the blind check confirmed as failures.
    # Negatives: reward-1 episodes, except controls the blind check disputed or found unclear.
    rewards = episode_rewards(root)
    excluded = set(
        v.loc[~v["confirmed"].isin(["failure confirmed", "success confirmed"]), "episode_index"]
    )
    confirmed_fail = set(v.loc[v["confirmed"] == "failure confirmed", "episode_index"])
    checked = set(v["episode_index"])
    rows = []
    for e, r in rewards.items():
        if e in excluded or (r < 1 and e not in confirmed_fail):
            continue
        rows.append(
            {
                "uid": f"{DATASET}/{int(e):06d}",
                "issue": "idle",
                "positive": e in confirmed_fail,
                "source": "reward + blind visual" if e in checked else "reward only",
                "evidence": ""
                if e not in checked
                else v.loc[v["episode_index"] == e, "note"].iloc[0],
            }
        )
    pd.DataFrame(rows).to_csv(label_dir / "reference.csv", index=False)
    counts = v.groupby(["raw_outcome", "visual"]).size()
    print(counts.to_string())
    print(f"wrote {label_dir / 'verification.csv'} and {label_dir / 'reference.csv'}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m robocheck.verify.droid")
    p.add_argument("command", choices=["sheets", "unblind"])
    p.add_argument("--config", default="checks.yaml")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    cfg = Config.load(args.config)
    if args.command == "sheets":
        cmd_sheets(cfg, args.seed)
    else:
        cmd_unblind(cfg)


if __name__ == "__main__":
    main()
