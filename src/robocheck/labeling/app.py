"""Local labeling tool. Start it with `robocheck label --dataset <name> --labeler a`.

Labeling is blind: the page never shows check scores or flags, so labels are not anchored on
what the checks think. Labeler b only sees the overlap episodes used for Cohen's kappa.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from robocheck.checks import REGISTRY
from robocheck.config import Config
from robocheck.data.download import local_root
from robocheck.data.episode import Episode, episode_dir, load_episode
from robocheck.data.preview import decode_preview
from robocheck.labeling.sample import LABEL_COLUMNS, read_labels

ISSUE_TYPES = [*REGISTRY, "other"]
ISSUE_HELP = {
    "blank": "black or blank frames",
    "frozen": "camera image stops while the robot moves",
    "blur": "out of focus or smeared frames",
    "motion_mismatch": "image motion and recorded actions disagree",
    "timing": "dropped frames, jumps, cameras out of sync",
    "camera_drift": "camera moved, swapped or set up differently from usual",
    "idle": "too short, robot barely moves, or the task never progresses",
    "sensor": "joint or effort readings look broken (flat, clipped, spiking)",
    "other": "any other problem; describe it in the notes",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="checks.yaml")
    p.add_argument("--dataset", required=True)
    p.add_argument("--labeler", default="a", choices=["a", "b"])
    return p.parse_args(sys.argv[1:])


@st.cache_resource(max_entries=8)
def get_episode(path: str) -> Episode:
    return load_episode(Path(path))


@st.cache_data(max_entries=32)
def get_preview(video: str, start: float, end: float, fps: float, step: int):
    return decode_preview(Path(video), start, end, fps, width=320, step=step)


def camera_frames(cfg: Config, ep: Episode, cam: str, step: int):
    rel = ep.meta.get("video_files", {}).get(cam)
    seg = ep.meta.get("video_segments", {}).get(cam)
    if rel and seg:
        path = local_root(cfg.data_root, ep.repo_id) / rel
        if path.exists():
            frames, idx = get_preview(str(path), seg[0], seg[1], ep.fps, step)
            if len(frames):
                return frames, idx
    fr = ep.frames[cam]
    return fr.gray, fr.frame_idx


def signal_plot(ep: Episode, t_now: float):
    t = np.arange(ep.length) / ep.fps
    panels = [("actions", ep.actions, ep.action_names), ("states", ep.states, ep.state_names)]
    if ep.effort is not None:
        panels.append(("effort", ep.effort, ep.state_names))
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.0 * len(panels)), sharex=True)
    for ax, (name, x, names) in zip(np.atleast_1d(axes), panels, strict=True):
        for j in range(x.shape[1]):
            ax.plot(t, x[:, j], linewidth=0.9, label=names[j] if j < len(names) else None)
        ax.axvline(t_now, color="#191919", linewidth=1)
        ax.set_ylabel(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color="#e6e6e6")
    np.atleast_1d(axes)[0].legend(fontsize=6, ncol=7, loc="upper left", frameon=False)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)", fontsize=8)
    fig.tight_layout()
    return fig


def save_label(path: Path, row: dict) -> None:
    labels = read_labels(path)
    labels = labels[labels["uid"] != row["uid"]]
    labels = pd.concat([labels, pd.DataFrame([row])], ignore_index=True)
    labels[LABEL_COLUMNS].to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config)
    spec = cfg.dataset(args.dataset)
    label_dir = cfg.root / "labels" / spec.name
    sample = pd.read_csv(label_dir / "sample.csv").sort_values("order")
    if args.labeler == "b":
        sample = sample[sample["overlap"]]
    labels_path = label_dir / f"labeler_{args.labeler}.csv"
    labels = read_labels(labels_path)
    done = set(labels["uid"])

    st.set_page_config(page_title="robocheck labeling", layout="wide")
    uids = sample["uid"].tolist()
    st.sidebar.markdown(f"**Labeler {args.labeler}**: {len(done & set(uids))} / {len(uids)} done")
    if "i" not in st.session_state:
        todo = [i for i, u in enumerate(uids) if u not in done]
        st.session_state.i = todo[0] if todo else 0
    c1, c2, c3 = st.sidebar.columns(3)
    if c1.button("Prev"):
        st.session_state.i = max(0, st.session_state.i - 1)
    if c2.button("Next"):
        st.session_state.i = min(len(uids) - 1, st.session_state.i + 1)
    if c3.button("Next todo"):
        todo = [i for i, u in enumerate(uids) if u not in done and i > st.session_state.i]
        if todo:
            st.session_state.i = todo[0]
    st.session_state.i = st.sidebar.selectbox(
        "Episode",
        range(len(uids)),
        index=st.session_state.i,
        format_func=lambda i: f"{'[x]' if uids[i] in done else '[ ]'} {uids[i]}",
    )
    uid = uids[st.session_state.i]
    ep = get_episode(str(episode_dir(cfg.cache_root, spec.name, uid)))
    st.markdown(f"### {uid}")
    st.caption(f"task: {ep.task} | {ep.duration_s:.1f} s | {ep.length} steps at {ep.fps:g} fps")

    step = max(1, int(round(ep.fps / 10)))
    cams = {c: camera_frames(cfg, ep, c, step) for c in ep.cameras}
    n = min(len(f) for f, _ in cams.values()) if cams else 0
    k = st.slider("frame", 0, max(n - 1, 0), 0) if n > 1 else 0
    cols = st.columns(min(len(cams), 4) or 1)
    t_now = 0.0
    for col, (cam, (frames, idx)) in zip(cols * 4, cams.items(), strict=False):
        if len(frames):
            j = min(k, len(frames) - 1)
            t_now = idx[j] / ep.fps
            col.image(frames[j], caption=f"{cam} t={t_now:.2f}s", use_container_width=True)
    with st.expander("Strips (10 evenly spaced frames per camera)", expanded=True):
        for cam, (frames, idx) in cams.items():
            pos = np.linspace(0, len(frames) - 1, 10).round().astype(int) if len(frames) else []
            st.image(
                [frames[p] for p in pos],
                width=110,
                caption=[f"{cam} {idx[p] / ep.fps:.1f}s" for p in pos],
            )
    st.pyplot(signal_plot(ep, t_now))

    prev = labels[labels["uid"] == uid]
    prev_row = prev.iloc[0] if len(prev) else None
    with st.form("label"):
        clean = st.checkbox(
            "Clean (no issue)", value=bool(prev_row["clean"]) if prev_row is not None else False
        )
        default = (
            [x for x in str(prev_row["issues"]).split(";") if x] if prev_row is not None else []
        )
        issues = st.multiselect(
            "Issue types",
            ISSUE_TYPES,
            default=default,
            format_func=lambda x: f"{x}: {ISSUE_HELP[x]}",
        )
        notes = st.text_area(
            "Notes",
            value="" if prev_row is None or pd.isna(prev_row["notes"]) else str(prev_row["notes"]),
        )
        if st.form_submit_button("Save"):
            if clean and issues:
                st.error("An episode marked clean cannot have issue types.")
            elif not clean and not issues:
                st.error("Mark the episode clean or pick at least one issue type.")
            else:
                save_label(
                    labels_path,
                    {
                        "uid": uid,
                        "clean": clean,
                        "issues": ";".join(issues),
                        "notes": notes,
                        "labeler": args.labeler,
                        "labeled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                )
                st.success("Saved.")


if __name__ == "__main__":  # streamlit runs the script as __main__
    main()
