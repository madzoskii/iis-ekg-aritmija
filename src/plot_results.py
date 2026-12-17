"""Generate publication-quality evaluation figures for Checkpoint 2 and the final paper."""
from __future__ import annotations

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    FS,
    RESULTS_DIR,
    WIN_BEFORE,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = ["#1B4965", "#2A9D8F", "#E9C46A", "#E76F51", "#6D597A"]


def plot_ecg_beats_and_distribution() -> None:
    ds1 = np.load(DATA_PROCESSED_DIR / "ds1.npz")
    ds2 = np.load(DATA_PROCESSED_DIR / "ds2.npz")
    beats = ds1["beats"]
    y1 = ds1["y"]
    y2 = ds2["y"]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Mean +/- 0.5 SD ECG waveform per AAMI class (DS1)
    t_ms = (np.arange(beats.shape[1]) - WIN_BEFORE) / FS * 1000.0
    colors = ["#1B4965", "#E76F51", "#2A9D8F", "#8E44AD"]
    labels = [
        "N — Нормален",
        "S — Суправентрикуларен",
        "V — Вентрикуларен",
        "F — Фузионен",
    ]
    ax = axes[0]
    for i, (col, lbl) in enumerate(zip(colors, labels)):
        cls_beats = beats[y1 == i]
        mean_w = cls_beats.mean(axis=0)
        std_w = cls_beats.std(axis=0)
        ax.plot(t_ms, mean_w, color=col, lw=1.8, label=lbl)
        ax.fill_between(t_ms, mean_w - 0.35 * std_w, mean_w + 0.35 * std_w, color=col, alpha=0.12)
    ax.axvline(0, color="#666666", ls="--", lw=0.9, alpha=0.7)
    ax.set_title("Средни ЕКГ морфологии по AAMI класи (DS1)")
    ax.set_xlabel("Време релативно на R-врв [ms]")
    ax.set_ylabel("Нормализирана амплитуда [z-score]")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    # Right: Class distribution DS1 vs DS2 (log scale)
    ax2 = axes[1]
    c1 = [int(np.sum(y1 == i)) for i in range(4)]
    c2 = [int(np.sum(y2 == i)) for i in range(4)]
    x = np.arange(4)
    w = 0.40
    b1 = ax2.bar(x - w / 2, c1, width=w, color="#1B4965", label="DS1 (тренинг, 22 пац.)")
    b2 = ax2.bar(x + w / 2, c2, width=w, color="#2A9D8F", label="DS2 (тест, 22 пац.)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_ylim(100, 180000)
    ax2.set_ylabel("Број на отчукувања (лог. скала)")
    ax2.set_title("Распределба по класи (DS1 vs. DS2)")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            val = int(bar.get_height())
            lbl = f"{val/1000:.1f}k" if val >= 10000 else f"{val:,}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.14,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_ecg_beats_and_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(metrics: dict) -> None:
    models = list(metrics.keys())
    short_names = [
        "Log. Reg.\n(RR+Morph)",
        "Random Forest\n(RR+Morph)",
        "HistGradBoost\n(RR+Morph)",
        "1D-CNN\n(Само ЕКГ)",
        "1D-CNN + RR\n(Фузија)",
    ]

    macro_f1 = [metrics[m]["macro_f1"] * 100 for m in models]
    bal_acc = [metrics[m]["balanced_accuracy"] * 100 for m in models]
    f1_s = [metrics[m]["per_class"]["S"]["f1"] * 100 for m in models]
    f1_v = [metrics[m]["per_class"]["V"]["f1"] * 100 for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

    # Left: Macro-F1 and Balanced Accuracy
    x = np.arange(len(models))
    w = 0.36
    ax = axes[0]
    b1 = ax.bar(x - w / 2, macro_f1, width=w, color="#1B4965", label="Macro-F1 (%)")
    b2 = ax.bar(x + w / 2, bal_acc, width=w, color="#2A9D8F", label="Balanced Acc. (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Перформанси [%]")
    ax.set_title("Севкупни перформанси на DS2 (невидени пациенти)")
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(frameon=True, facecolor="white", loc="upper right", ncol=2, fontsize=8.0)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)

    # Right: Ectopic arrhythmia F1 (Class S and Class V)
    ax2 = axes[1]
    b3 = ax2.bar(x - w / 2, f1_s, width=w, color="#E76F51", label="F1 — Класа S (суправент.)")
    b4 = ax2.bar(x + w / 2, f1_v, width=w, color="#6D597A", label="F1 — Класа V (вентрикул.)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.0)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("F1-мерка [%]")
    ax2.set_title("F1-мерка за клучните аритмични класи (S и V)")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(frameon=True, facecolor="white", loc="upper center", ncol=2, fontsize=8.0)
    for bars in (b3, b4):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(metrics: dict) -> None:
    # Compare best classical model (or 1D-CNN Morph) vs 1D-CNN + RR Fusion
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    chosen = [("Random Forest", "Random Forest (најдобар базен модел)"),
              ("1D-CNN + RR Fusion", "1D-CNN + RR фузија (длабок модел)")]
    for ax, (key, title) in zip(axes, chosen):
        cm = np.array(metrics[key]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(4):
            for j in range(4):
                annot[i, j] = f"{cm_norm[i, j]:.1f}%\n({int(cm[i, j]):,})"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            annot_kws={"size": 7.8},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Предвидена класа")
        ax.set_ylabel("Вистинска класа")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(histories: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    colors = {"1D-CNN (Morphology)": "#E76F51", "1D-CNN + RR Fusion": "#1B4965"}
    labels = {"1D-CNN (Morphology)": "1D-CNN (само ЕКГ)", "1D-CNN + RR Fusion": "1D-CNN + RR фузија"}

    for key, hist in histories.items():
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        col = colors[key]
        axes[0].plot(ep, hist["train_loss"], color=col, lw=1.6, ls="--", alpha=0.75, label=f"{labels[key]} (train)")
        axes[0].plot(ep, hist["val_loss"], color=col, lw=2.0, label=f"{labels[key]} (val)")
        axes[1].plot(ep, [v * 100 for v in hist["val_macro_f1"]], color=col, lw=2.0, marker="o", ms=3.5, label=labels[key])

    axes[0].set_title("Функција на загуба (DS1 train / val)")
    axes[0].set_xlabel("Епоха")
    axes[0].set_ylabel("Cross-Entropy загуба")
    axes[0].grid(alpha=0.25, ls=":")
    axes[0].legend(fontsize=7.5, frameon=True, facecolor="white")

    axes[1].set_title("Валидациски Macro-F1 (5 невидени DS1 пац.)")
    axes[1].set_xlabel("Епоха")
    axes[1].set_ylabel("Macro-F1 [%]")
    axes[1].grid(alpha=0.25, ls=":")
    axes[1].legend(fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RESULTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    histories = json.loads((RESULTS_DIR / "training_histories.json").read_text(encoding="utf-8"))
    plot_ecg_beats_and_distribution()
    plot_model_comparison(metrics)
    plot_confusion_matrices(metrics)
    plot_training_curves(histories)
    print(f"Saved all 4 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
