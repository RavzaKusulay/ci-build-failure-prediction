"""Rapordaki grafikleri matplotlib ile PNG olarak üretir.

Her model bütün grafiklerde aynı renkle çizilir: LR mavi, RF turuncu, XGB turkuaz.
"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODEL_STYLE = {"LR": (BLUE, "-"), "RF": (ORANGE, "--"), "XGB": (AQUA, ":")}  # farklı çizgi tipleri, renkleri ayırt edemeyenler için


def _style(ax, title):
    """Bütün grafiklere ortak sade görünümü uygular: başlık, ince ızgara, üst ve sağ çerçeve olmadan."""
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def roc_pr_figure(y, probas, path, title_suffix=""):
    """Modellerin ROC eğrisini (solda) ve kesinlik-duyarlılık eğrisini (sağda) yan yana çizer.

    probas, model adından test olasılıklarına giden bir sözlüktür.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, p in probas.items():
        c, ls = MODEL_STYLE[name]
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, ls=ls, lw=2, label=name)
        axes[1].plot(rc, pr, color=c, ls=ls, lw=2, label=name)
    axes[0].plot([0, 1], [0, 1], color=GRID, lw=1)
    axes[1].axhline(y.mean(), color=GRID, lw=1)
    _style(axes[0], f"ROC eğrisi{title_suffix}")
    _style(axes[1], f"Kesinlik-duyarlılık eğrisi{title_suffix}")
    axes[0].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı")
    axes[1].set(xlabel="Duyarlılık", ylabel="Kesinlik")
    for ax in axes:
        ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def bar_figure(labels, values, path, title, xlabel, color=BLUE, top=None):
    """Özellik önemi ve ablasyon için yatay çubuk grafik çizer; her değer çubuğun ucuna yazılır."""
    pairs = sorted(zip(values, labels))[-top:] if top else sorted(zip(values, labels))
    vals, labs = zip(*pairs)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(labs) + 1.2))
    bars = ax.barh(labs, vals, color=color, height=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:.3f}", va="center",
                color=INK, fontsize=8)
    _style(ax, title)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel(xlabel, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tradeoff_figure(curves, points, path):
    """Atlanan başarısız build oranı ile kazanılan süre arasındaki ödünleşimi çizer.

    Çizgiler test kümesindeki bütün eşikleri gösterir. Noktalar doğrulamada seçilen eşiklerdir
    (maksimum F1 ve hedef duyarlılıklar), yani gerçekte kullanılabilecek çalışma noktalarıdır.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, (fail, saved) in curves.items():
        c, ls = MODEL_STYLE[name]
        ax.plot(fail, saved, color=c, ls=ls, lw=2, label=name)
        px, py = zip(*points[name])
        ax.scatter(px, py, color=c, s=22, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_xlabel("Atlanan başarısız build oranı", color=MUTED)
    ax.set_ylabel("Kazanılan süre payı", color=MUTED)
    _style(ax, "Atlama maliyeti ödünleşimi (test kümesi)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def split_comparison_figure(groups, chrono, rand_mean, rand_std, path):
    """Aynı modelin kronolojik ve rastgele bölmedeki test AUC'sini iki özellik kümesi için karşılaştırır."""
    x, w = np.arange(len(groups)), 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4))
    b1 = ax.bar(x - w / 2, chrono, w, color=BLUE, label="Kronolojik bölme")
    b2 = ax.bar(x + w / 2, rand_mean, w, yerr=rand_std, color=ORANGE, label="Rastgele bölme",
                error_kw={"ecolor": INK, "capsize": 3, "lw": 1})
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, 0.51, f"{b.get_height():.3f}", ha="center",
                color="#ffffff" if b in b1 else INK, fontsize=9)
    ax.set_xticks(x, groups)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Test AUC", color=MUTED)
    _style(ax, "Rastgele bölme performansı olduğundan iyi gösterir")
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
