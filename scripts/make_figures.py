"""All README / report figures, from the saved results (docs/results/*.json, web/model.json).

Colour: one blue for the shipped model, greys for the rest; sequential blues for the confusion
matrix; text in text inks.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from yidaoshi.config import CLASSES, RESULTS, ROOT, WEB
from yidaoshi.viz import BLUE, GREY, GRID, INK, INK2, SURFACE, draw_hand, new_fig, style

FIG = ROOT / "docs" / "figures"
LIGHT_BLUE = "#8db8ea"


def fig_models(chosen: str) -> None:
    r = json.loads((RESULTS / "models_val.json").read_text())["results"]
    names = list(r)
    fig = new_fig(7.2, 3.0)
    ax = fig.add_subplot(111)
    style(ax)
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        est, lo, hi = r[n]["accuracy"]
        col = BLUE if n == chosen else (GREY if "rule" in n else LIGHT_BLUE)
        ax.barh(yi, est * 100, color=col, height=0.6, edgecolor=SURFACE, linewidth=2)
        ax.plot([lo * 100, hi * 100], [yi, yi], color=INK2, lw=1.2)
        ax.text(est * 100 + 0.8, yi, f"{100 * est:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names, fontsize=8, color=INK)
    ax.set_xlim(0, 105)
    ax.set_xlabel(
        "Accuracy on 4,142 validation people never seen in training (%)", color=INK2, fontsize=8
    )
    fig.tight_layout()
    fig.savefig(FIG / "models.png", facecolor=SURFACE)
    plt.close(fig)


def fig_confusion() -> None:
    t = json.loads((RESULTS / "test.json").read_text())
    cm = np.array(t["confusion"], dtype=float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig = new_fig(5.6, 5.0)
    ax = fig.add_subplot(111)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] > 0 and (cmn[i, j] >= 0.005 or i == j):
                ax.text(j, i, f"{100 * cmn[i, j]:.0f}" if cmn[i, j] >= 0.01 else "·", ha="center",
                        va="center", fontsize=7, color="white" if cmn[i, j] > 0.5 else INK)  # fmt: skip
    labels = ["no\nnumber"] + CLASSES[1:]
    ax.set_xticks(range(len(CLASSES)), labels, fontsize=7, color=INK)
    ax.set_yticks(range(len(CLASSES)), labels, fontsize=7, color=INK)
    ax.set_xlabel("predicted", color=INK2, fontsize=8)
    ax.set_ylabel("shown", color=INK2, fontsize=8)
    ax.set_title("Test people, % of each row (7 and 9 are synthetic)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png", facecolor=SURFACE)
    plt.close(fig)


def fig_synth_validation() -> None:
    path = RESULTS / "synth_validation.json"
    if not path.exists():
        return
    r = json.loads(path.read_text())
    ks = list(r)
    fig = new_fig(6.0, 2.8)
    ax = fig.add_subplot(111)
    style(ax)
    x = np.arange(len(ks))
    for off, key, col, lab in [(-0.18, "oracle_recall", GREY, "trained on real hands of that number"),
                               (0.18, "synthetic_recall", BLUE, "trained on edited hands only")]:  # fmt: skip
        est = np.array([r[k][key][0] for k in ks]) * 100
        lo = np.array([r[k][key][1] for k in ks]) * 100
        hi = np.array([r[k][key][2] for k in ks]) * 100
        ax.bar(x + off, est, width=0.34, color=col, label=lab, edgecolor=SURFACE, linewidth=2)
        ax.errorbar(x + off, est, yerr=[est - lo, hi - est], fmt="none", ecolor=INK2, lw=1)
        for xi, e in zip(x + off, est):
            ax.text(xi, e + 2, f"{e:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [f"number {k}" for k in ks], fontsize=8, color=INK)
    ax.set_ylim(0, 112)
    ax.set_ylabel("recall on real hands (%)", color=INK2, fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "synth_validation.png", facecolor=SURFACE)
    plt.close(fig)


def fig_slices() -> None:
    s = json.loads((RESULTS / "test.json").read_text())["slices"]
    groups = [("gender", "Gender"), ("race", "Ethnicity (automatic)"), ("age", "Age"),
              ("orientation", "Hand direction in image"), ("hand_size", "Hand size (distance)")]  # fmt: skip
    rows = []
    for key, title in groups:
        for name, d in s[key].items():
            if d:
                rows.append((title, name, *d["accuracy"], d["n_people"]))
    fig = new_fig(6.4, 0.24 * len(rows) + 0.8)
    ax = fig.add_subplot(111)
    style(ax)
    y = np.arange(len(rows))[::-1]
    for yi, (_, _name, est, lo, hi, npl) in zip(y, rows):
        ax.plot([lo * 100, hi * 100], [yi, yi], color=INK2, lw=1.2)
        ax.plot(est * 100, yi, "o", color=BLUE, ms=5)
        ax.text(101.2, yi, f"{npl} people", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(y, [f"{t} · {n}" for t, n, *_ in rows], fontsize=7, color=INK)
    lo_all = min(r[3] for r in rows) * 100
    ax.set_xlim(max(80, np.floor(lo_all) - 1), 101)
    ax.set_xlabel(
        "accuracy on real test hands, 95% interval over people (%)", color=INK2, fontsize=8
    )
    fig.tight_layout()
    fig.savefig(FIG / "slices.png", facecolor=SURFACE)
    plt.close(fig)


def fig_gestures() -> None:
    icons = json.loads((WEB / "model.json").read_text())["icons"]
    fig = new_fig(10.0, 1.6)
    for k in range(1, 11):
        ax = fig.add_subplot(1, 10, k)
        c = np.array(icons[str(k)])
        draw_hand(ax, c, f"{k}", fit=True, lw=2.6)
    fig.tight_layout()
    fig.savefig(FIG / "gestures.png", facecolor=SURFACE)
    plt.close(fig)


def main(chosen: str = "MLP, coordinates + shape features") -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_models(chosen)
    fig_confusion()
    fig_synth_validation()
    fig_slices()
    fig_gestures()
    _ = GRID
    print("figures in", FIG)


if __name__ == "__main__":
    main()
