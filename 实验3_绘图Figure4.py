# -*- coding: utf-8 -*-
"""
Figure 4 绘图脚本（期刊级，300 dpi，Nature 风格）
数据来源：results/exp3_real/exp3_real_results.csv + exp3_real_weights.npz
用法：python 实验3_绘图Figure4.py；输出 results/exp3_real/figures/

输出：
  Figure4.png/.pdf          —— 合并版主图（a-f 六面板，2×3 等宽网格，投稿用）
  Figure4a_bar / 4bcd / 4ef —— 三个单面子图（仓库归档用，数据与合并版一致）

面板规划（双栏宽度 183mm ≈ 7.2 in）：
  (a) 分组柱状图：2 目标域 × 3 配置的 |W| 秩相关
  (b) 热图 GSE288733：目标域直接学习的 W（体内参照）
  (c) 热图 GSE288733：源域直接迁移（no_adapt）
  (d) 热图 GSE288733：源域 CORAL 对齐后迁移
  (e) 秩-秩散点：直接迁移  (f) 秩-秩散点：CORAL 对齐
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr, rankdata

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results", "exp3_real")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- 全局样式（Nature 风格，全部图统一 7.2 in 双栏宽）----------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df = pd.read_csv(os.path.join(RES, "exp3_real_results.csv"))
npz = np.load(os.path.join(RES, "exp3_real_weights.npz"), allow_pickle=True)

COLORS = {"no_adapt": "#B9B9B9", "naive_std": "#7A7A7A", "CORAL": "#0072B2"}
C_ACC = "#C4524F"


def npt(ax, letter, dx=-0.16, dy=1.04):
    """Nature 风格面板字母：小写粗体"""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")


# ---------- 数据准备 ----------
targets = ["GSE144993", "GSE288733"]
tlabels = ["GSE144993\n(chem. reprog.\N{RIGHTWARDS ARROW}neuron)",
           "GSE288733\n(AAV transdiff.)"]
configs = ["no_adapt", "naive_std", "CORAL"]

tgt = "GSE288733"
genes = npz[f"genes_{tgt}"]
_seed_keys = [k for k in npz.files if k.startswith(f"Wt_{tgt}_seed")]
seed_tag = sorted(_seed_keys, key=lambda k: int(k.rsplit("seed", 1)[1]))[-1].rsplit("seed", 1)[1]
Wt = npz[f"Wt_{tgt}_seed{seed_tag}"]
Wsrc = npz[f"Wsrc_{tgt}_seed{seed_tag}"]
Wcoral = npz[f"WsrcCORAL_{tgt}_seed{seed_tag}"]
print(f"[Figure4] using seed {seed_tag} weights")

out_deg = np.abs(Wt).sum(0)
order = np.argsort(out_deg)[::-1][:60]
genes_o = genes[order]
vmax = np.percentile(np.abs(np.vstack([Wt, Wsrc, Wcoral]))[np.abs(
    np.vstack([Wt, Wsrc, Wcoral])) > 0], 99)
cmap = LinearSegmentedColormap.from_list("rw", ["#2166ac", "#f7f7f7", "#b2182b"])

n = Wt.shape[0]
mask = ~np.eye(n, dtype=bool)


def pct_rank(x):
    return rankdata(x) / len(x)


tgt_r = pct_rank(np.abs(Wt[mask]))


# ---------- 面板绘制函数（单面图与合并图共用同一代码）----------
def draw_a(ax):
    x = np.arange(len(targets)); w = 0.26
    for k, cfg in enumerate(configs):
        sub = df[df.config == cfg].set_index("target").loc[targets]
        ax.bar(x + (k - 1) * w, sub.spearman_nodiag_mean, w,
               yerr=sub.spearman_std, capsize=2,
               color=COLORS[cfg], label=cfg, error_kw=dict(lw=0.6, ecolor="#555555"))
        for xi, v in zip(x + (k - 1) * w, sub.spearman_nodiag_mean):
            ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=6.2, color="#444444")
    sub0 = df[df.config == "no_adapt"].set_index("target").loc[targets]
    sub2 = df[df.config == "CORAL"].set_index("target").loc[targets]
    for ti, tname in enumerate(targets):
        v0 = float(sub0.loc[tname, "spearman_nodiag_mean"])
        v2 = float(sub2.loc[tname, "spearman_nodiag_mean"])
        x0, x2 = ti - w, ti + w
        top = max(v0, v2) + 0.030
        ax.annotate("", xy=(x2, v2 + 0.014), xytext=(x0, v0 + 0.014),
                    arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ACC))
        ax.text((x0 + x2) / 2, top, f"+{v2 - v0:.3f}", ha="center", fontsize=7,
                color=C_ACC, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["GSE144993", "GSE288733"], fontsize=7)
    ax.set_ylabel("Spearman |W| rank corr. (no diag)", fontsize=8)
    ax.set_ylim(0, 0.30)
    ax.text(-0.12, 1.16, "a", transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)


def draw_heat(ax, W, lab, title):
    im = ax.imshow(W[order][:, order], cmap=cmap, vmin=-vmax, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    ax.text(-0.12, 1.16, lab, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")
    ax.text(0.55, 1.16, title, transform=ax.transAxes, fontsize=7.5,
            ha="center", va="bottom", color="#333333")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("target genes (ranked)", fontsize=7)
    ax.set_ylabel("source TFs (ranked)", fontsize=7)
    return im


def draw_scatter(ax, Wm, lab, title):
    src_r = pct_rank(np.abs(Wm[mask]))
    rho = spearmanr(src_r, tgt_r).statistic          # 全量边上计算，与表一致
    rng = np.random.default_rng(0)
    idx = rng.choice(len(src_r), size=min(1200, len(src_r)), replace=False)
    ax.scatter(src_r[idx], tgt_r[idx], s=4, alpha=0.35,
               color="#0072B2" if lab == "f" else "#777777",
               edgecolors="none")
    lim = (0, 1)
    ax.plot(lim, lim, ls="--", lw=0.7, color="#9a9a9a")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("|W| percentile rank, source", fontsize=7.5)
    ax.set_ylabel("|W| percentile rank, in vivo", fontsize=7.5)
    ax.text(-0.12, 1.16, lab, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")
    ax.text(0.55, 1.16, title, transform=ax.transAxes, fontsize=7.5,
            ha="center", va="bottom", color="#333333")
    ax.text(0.05, 0.93, f"Spearman \u03c1 = {rho:.3f}", transform=ax.transAxes,
            fontsize=7.5, color="#333333", ha="left", va="top")
    return rho


# ================= 合并版主图（a-f，2×3 等宽网格）=================
fig, axs = plt.subplots(2, 3, figsize=(7.2, 6.4), dpi=300)
plt.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.16,
                    wspace=0.42, hspace=0.80)

draw_a(axs[0, 0])
im = draw_heat(axs[0, 1], Wt, "b", "Target learned in vivo (ref.)")
draw_heat(axs[0, 2], Wsrc, "c", "Source direct transfer")
draw_heat(axs[1, 0], Wcoral, "d", "Source + CORAL transfer")
r_e = draw_scatter(axs[1, 1], Wsrc, "e", "Direct transfer")
r_f = draw_scatter(axs[1, 2], Wcoral, "f", "CORAL transfer")

# 共享色标（b-d 三张热图同色标）
cax = fig.add_axes([0.355, 0.035, 0.29, 0.012])   # 底部横向色标
cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
cbar.set_label("W (linear SEM edge weight)", fontsize=7)
cbar.outline.set_linewidth(0.5)
cbar.ax.tick_params(labelsize=6)

fig.savefig(os.path.join(FIG, "Figure4.png"), dpi=300)
fig.savefig(os.path.join(FIG, "Figure4.pdf"))
print(f"Figure4 combined saved (rho e={r_e:.3f}, f={r_f:.3f})")

# ================= 三个单面子图（归档用，与合并版同一绘制代码）=================
fig_a, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
draw_a(ax)
fig_a.tight_layout()
fig_a.savefig(os.path.join(FIG, "Figure4a_bar.png"))
fig_a.savefig(os.path.join(FIG, "Figure4a_bar.pdf"))

fig_bcd, axes = plt.subplots(1, 3, figsize=(7.5, 3.4), dpi=300)
for ax_, (W, lab, title) in zip(axes, [(Wt, "b", "Target learned in vivo (ref.)"),
                                       (Wsrc, "c", "Source direct transfer"),
                                       (Wcoral, "d", "Source + CORAL transfer")]):
    im = draw_heat(ax_, W, lab, title)
cbar = fig_bcd.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
cbar.set_label("W (linear SEM edge weight)", fontsize=7)
cbar.outline.set_linewidth(0.5)
fig_bcd.savefig(os.path.join(FIG, "Figure4bcd_heatmap.png"), bbox_inches="tight")
fig_bcd.savefig(os.path.join(FIG, "Figure4bcd_heatmap.pdf"), bbox_inches="tight")

fig_ef, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), dpi=300)
draw_scatter(axes[0], Wsrc, "e", "Direct transfer")
draw_scatter(axes[1], Wcoral, "f", "CORAL transfer")
fig_ef.tight_layout()
fig_ef.savefig(os.path.join(FIG, "Figure4ef_rankscatter.png"), bbox_inches="tight")
fig_ef.savefig(os.path.join(FIG, "Figure4ef_rankscatter.pdf"), bbox_inches="tight")

core_pos = [(g, int(np.where(genes_o == g)[0][0]))
            for g in ["Pou5f1", "Sox2", "Nanog", "Klf4"] if g in genes_o]
print("核心 TF 在热图中的位置(0-based):", core_pos)
print("ALL FIGURES OK ->", FIG)
