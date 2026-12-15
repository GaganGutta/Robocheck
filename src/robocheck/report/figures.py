"""Static figures for the report and README (matplotlib, PNG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = "#257de0"
REFERENCE = "#9c9c9c"
FLAG = "#ec4647"
# ordinal ramp for mild -> severe, plus a marker per strength so color is never the only cue
STRENGTH_STYLE = {
    "mild": {"color": "#84b9f3", "marker": "o"},
    "medium": {"color": "#257de0", "marker": "s"},
    "severe": {"color": "#0f4a96", "marker": "^"},
}


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def pr_curves(
    curves: dict[str, dict[str, dict]],
    operating: dict[str, dict[str, dict]],
    path: Path,
    title: str,
    thresholds: dict[str, dict] | None = None,
    budget: float | None = None,
) -> None:
    """One panel per check; one line per strength; the tuned threshold marked on each line and
    written in the panel, with the share of clean tuning episodes it flags."""
    checks = [c for c in curves if curves[c]]
    if not checks:
        return
    cols = min(4, len(checks))
    rows = int(np.ceil(len(checks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    for ax, check in zip(axes.flat, checks, strict=False):
        _style(ax)
        for strength, style in STRENGTH_STYLE.items():
            c = curves[check].get(strength)
            if not c:
                continue
            ax.plot(
                c["recall"],
                c["precision"],
                color=style["color"],
                linewidth=2,
                label=strength,
                drawstyle="steps-post",
            )
            op = operating.get(check, {}).get(strength)
            if op:
                ax.plot(
                    [op["recall"]],
                    [op["precision"]],
                    marker=style["marker"],
                    markersize=8,
                    color=style["color"],
                    markeredgecolor="white",
                    markeredgewidth=1.5,
                    linestyle="none",
                )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0.4, 1.02)
        ax.set_title(check, fontsize=10, color=TEXT, pad=16)
        t = (thresholds or {}).get(check)
        if t:
            rate = t.get("tune_flag_rate")
            note = f"threshold {t['tuned']:.3g}"
            if isinstance(rate, float):
                note += f", flags {rate * 100:.1f}% of clean tune episodes"
            ax.text(
                0.5,
                1.02,
                note,
                transform=ax.transAxes,
                fontsize=7,
                color=TEXT_2,
                ha="center",
                va="bottom",
            )
        ax.set_xlabel("recall", fontsize=8, color=TEXT_2)
        ax.set_ylabel("precision", fontsize=8, color=TEXT_2)
    for ax in list(axes.flat)[len(checks) :]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            color=TEXT_2,
            linestyle="none",
            markersize=7,
            markeredgecolor="white",
        )
    )
    labels.append("tuned threshold" + (f"\n({budget * 100:g}% clean budget)" if budget else ""))
    fig.legend(
        handles,
        labels,
        loc="upper right",
        frameon=False,
        fontsize=9,
        title="fault strength",
        title_fontsize=9,
    )
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.text(
        0.01,
        0.005,
        "Markers: the tuned threshold on each curve. Held-out split, injected copies vs their "
        "clean originals.",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.02, 0.86, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sync_lags(state: dict[str, Any], path: Path, title: str) -> None:
    """Every clean tuning lag estimate per camera: signed lag against its correlation.

    Filled dots are the estimates the timing fit kept (correlation at least the minimum), hollow
    dots the ones it ignored. Dashed lines: the minimum correlation and the camera's fitted
    tolerance on either side of zero.
    """
    est = state.get("sync_estimates", {})
    if not est:
        return
    cams = sorted(est)
    edge, min_c = float(state["sync_search_s"]), float(state["sync_min_corr"])
    fig, axes = plt.subplots(1, len(cams), figsize=(3.2 * len(cams), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cam in zip(axes, cams, strict=True):
        _style(ax)
        lag, c = np.asarray(est[cam]["lag_s"]), np.asarray(est[cam]["corr"])
        used = c >= min_c
        ax.scatter(lag[~used], c[~used], s=16, facecolors="none", edgecolors=REFERENCE, lw=0.8)
        ax.scatter(lag[used], c[used], s=16, color=SERIES, edgecolors="white", lw=0.5)
        ax.axhline(min_c, color=REFERENCE, ls="--", lw=1)
        tol = state.get("sync_tolerance_s", {}).get(cam)
        if tol is not None:
            for x in (-tol, tol):
                ax.axvline(x, color=FLAG, ls="--", lw=1)
        ax.set_xlim(-edge * 1.08, edge * 1.08)
        at_edge = int((used & (np.abs(lag) >= edge - 1e-6)).sum())
        ax.set_title(
            f"{cam}\n{int(used.sum())} kept of {len(lag)}, {at_edge} kept at the edge",
            fontsize=8,
            color=TEXT,
            loc="left",
        )
        ax.set_xlabel("lag of image motion behind joint speed (s)", fontsize=8, color=TEXT_2)
    axes[0].set_ylabel("correlation at that lag", fontsize=8, color=TEXT_2)
    fig.suptitle(title, fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def slice_dots(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    """Dot plus 95% interval per flagged slice, against the check's overall value."""
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(rows) + 1.2))
    _style(ax)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows, strict=True):
        ax.plot([r["low"], r["high"]], [y, y], color=SERIES, linewidth=2)
        ax.plot(
            [r["value"]],
            [y],
            marker="o",
            markersize=8,
            color=SERIES,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        ax.plot([r["overall"]], [y], marker="|", markersize=14, color=REFERENCE, markeredgewidth=2)
    labels = [
        f"{r['check']} ({r['strength']}) {r['metric']}: {r['slice_kind']}={r['slice']}  n={r['n']}"
        for r in rows
    ]
    ax.set_yticks(ys, labels, fontsize=8, color=TEXT)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(
        "rate (dot: slice with 95% CI, gray tick: all episodes)", fontsize=8, color=TEXT_2
    )
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def failure_strip(
    frames: np.ndarray,
    frame_idx: np.ndarray,
    flagged: np.ndarray,
    signal_t: np.ndarray,
    signals: np.ndarray,
    signal_names: list[str],
    flag_spans: list[tuple[float, float]],
    path: Path,
    title: str,
    subtitle: str,
) -> None:
    """A row of frames (flagged ones outlined) above the robot signals, flagged time shaded."""
    k = len(frames)
    fig = plt.figure(figsize=(1.6 * max(k, 6), 4.2))
    gs = fig.add_gridspec(2, k, height_ratios=[1.0, 1.1], hspace=0.35)
    for i in range(k):
        ax = fig.add_subplot(gs[0, i])
        img = frames[i]
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        color = FLAG if flagged[i] else GRID
        for s in ax.spines.values():
            s.set_color(color)
            s.set_linewidth(3 if flagged[i] else 1)
        ax.set_title(f"frame {int(frame_idx[i])}", fontsize=7, color=TEXT_2)
    ax = fig.add_subplot(gs[1, :])
    _style(ax)
    for start, end in flag_spans:
        ax.axvspan(start, end, color=FLAG, alpha=0.15, linewidth=0)
    for j in range(signals.shape[1]):
        ax.plot(
            signal_t,
            signals[:, j],
            linewidth=1.2,
            color=SERIES if j == 0 else REFERENCE,
            alpha=1.0 if j == 0 else 0.6,
            label=signal_names[j] if j < 4 else None,
        )
    ax.set_xlabel("time (s)", fontsize=8, color=TEXT_2)
    ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=min(4, signals.shape[1]))
    fig.suptitle(title, fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.92, subtitle, fontsize=8, color=TEXT_2)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
