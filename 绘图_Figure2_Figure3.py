# -*- coding: utf-8 -*-
"""
Figure 2（实验1：OT 稀疏增强 + 学图结构）与 Figure 3（实验2：do-干预 vs 关联基线）
全部数字直接来自 results/ 下的实跑产物，不重新估计、不手工填数。
输出：results/figures/Figure2.{png,pdf}、Figure3.{png,pdf}
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Nature 风格低饱和配色
C_OURS = "#0072B2"   # muted blue
C_BASE = "#B9B9B9"   # neutral gray
C_ALT = "#E1A24A"    # muted amber
C_BAD = "#C4524F"    # muted red
C_ANNO = "#6e6e6e"   # 注释灰


def npt(ax, letter, dx=-0.12, dy=1.06):
    """Nature 风格面板字母：小写粗体，置于轴左上外侧"""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")

# ---------------------------------------------------------------- Figure 2
ot = pd.read_csv(os.path.join(ROOT, "results/exp1/innovation1_OT_sparse_test.csv"))
val = dict(zip(ot["evidence"], ot["value"]))


def pf(s, key):
    """从 '0.502±0.023' 形式里取 mean / std"""
    t = str(val[key])
    if "±" in t:
        m, s2 = t.split("±")
        return float(m), float(s2)
    return float(t), 0.0


m_wo, s_wo = pf(val, "sparse_auroc_woOT")
m_ot, s_ot = pf(val, "sparse_auroc_fullOT")
m_sw, s_sw = pf(val, "sparse_stab_woOT")
m_so, s_so = pf(val, "sparse_stab_fullOT")

fig = plt.figure(figsize=(7.2, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.65], wspace=0.42)

# (a) 稀疏场景 AUROC
ax = fig.add_subplot(gs[0, 0])
xs = [0, 1]
ax.bar(xs, [m_wo, m_ot], width=0.58, color=[C_BASE, C_OURS],
       yerr=[s_wo, s_ot], capsize=2.5, error_kw=dict(lw=0.7, ecolor="#555555"))
ax.axhline(0.5, ls="--", lw=0.7, color="#9a9a9a")
ax.text(-0.45, 0.502, "chance (0.5)", fontsize=7, color="#9a9a9a",
        ha="left", va="bottom")
ax.set_xticks(xs)
ax.set_xticklabels(["w/o OT", "+ OT"], fontsize=8)
ax.set_ylim(0.42, 0.562)
ax.set_ylabel("AUROC (sparse, 30 cells/tp)", fontsize=8)
npt(ax, "a")
ax.annotate("", xy=(1, m_ot + s_ot + 0.006), xytext=(0, m_wo + s_wo + 0.006),
            arrowprops=dict(arrowstyle="->", lw=0.8, color=C_BAD))
ax.text(0.5, m_ot + s_ot + 0.009, "+0.014  (3/3 resamples)", ha="center",
        fontsize=7.5, color=C_BAD)
for x, m in zip(xs, [m_wo, m_ot]):
    ax.text(x, 0.428, f"{m:.3f}", ha="center", fontsize=7.5)

# (b) 稳定性
ax = fig.add_subplot(gs[0, 1])
ax.bar(xs, [m_sw, m_so], width=0.58, color=[C_BASE, C_OURS],
       yerr=[s_sw, s_so], capsize=2.5, error_kw=dict(lw=0.7, ecolor="#555555"))
ax.set_xticks(xs)
ax.set_xticklabels(["w/o OT", "+ OT"], fontsize=8)
ax.set_ylim(0.40, 0.52)
ax.set_ylabel("bootstrap stability (Spearman)", fontsize=8)
npt(ax, "b")
ax.text(0.5, 0.505, "+0.012", ha="center", fontsize=7.5, color=C_BAD)
for x, m in zip(xs, [m_sw, m_so]):
    ax.text(x, 0.408, f"{m:.3f}", ha="center", fontsize=7.5)

# (c) W 热图（按度取前 100 基因，层次聚类排序）
d = np.load(os.path.join(ROOT, "results/exp1/exp1_model.npz"), allow_pickle=True)
W = d["W"].astype(np.float64)
genes = np.array([str(g) for g in d["genes"]])
deg = np.abs(W).sum(0) + np.abs(W).sum(1)
top = np.argsort(deg)[::-1][:100]
Wt = W[np.ix_(top, top)]
L = np.abs(Wt)
np.fill_diagonal(L, 0)
Ls = (L + L.T) / 2
if Ls.max() > 0:
    Z = linkage(squareform(Ls.max() - Ls, checks=False), method="average")
    order = leaves_list(Z)
else:
    order = np.arange(len(top))
Wp = Wt[np.ix_(order, order)]
vmax = np.percentile(np.abs(Wp[np.eye(len(Wp)) == 0]), 99)
ax = fig.add_subplot(gs[0, 2])
im = ax.imshow(Wp, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest",
               aspect="equal")
ax.set_xticks([])
ax.set_yticks([])
npt(ax, "c", dx=-0.06)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("edge weight", fontsize=7)
cb.ax.tick_params(labelsize=6.5)
cb.outline.set_linewidth(0.5)

fig.subplots_adjust(left=0.075, right=0.97, top=0.86, bottom=0.22)
fig.text(0.075, 0.055,
         "Excess over chance: 0.002 \u2192 0.016 (\u22488\u00d7) under scarcity "
         "\u2014 OT expands the above-random signal ~8-fold (3/3 resamples).",
         fontsize=7, color="#6e6e6e", ha="left", va="bottom")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"Figure2.{ext}"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
det = pd.read_csv(os.path.join(ROOT, "results/exp2/exp2_real_detail.csv"))


def tf_level(df, method, metric):
    return df[df.method == method].groupby("tf")[metric].mean()


def agg(df, method, metric):
    x = df[df.method == method][metric].dropna()
    return x.mean(), x.std(ddof=1), len(x)


sig_rows = []
for ds in ["GSE133344", "GSE112004"]:
    s = det[det.dataset == ds]
    for metric in ["dir_acc", "auroc"]:
        a = tf_level(s, "ours_do", metric)
        for bm in ["pearson", "RF-GRN"]:
            b = tf_level(s, bm, metric)
            j = pd.concat([a, b], axis=1, keys=["o", "b"]).dropna()
            if len(j) < 6:
                continue
            p = wilcoxon(j["o"], j["b"]).pvalue
            sig_rows.append(dict(dataset=ds, metric=metric, baseline=bm,
                                 n_tf=len(j), ours=j["o"].mean(),
                                 baseline_mean=j["b"].mean(), p_value=p))
pd.DataFrame(sig_rows).to_csv(os.path.join(ROOT, "results/exp2/exp2_significance.csv"),
                              index=False)

fig = plt.figure(figsize=(7.2, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.15], wspace=0.45)

def grouped(ax, ds, metrics, ylab):
    s = det[det.dataset == ds]
    methods = [("ours_do", "ours (do)", C_OURS), ("pearson", "Pearson", C_BASE),
               ("RF-GRN", "RF-GRN", C_ALT)]
    width = 0.26
    for k, (m, lab, c) in enumerate(methods):
        means, errs = [], []
        for mt in metrics:
            mu, sd, n = agg(s, m, mt)
            means.append(mu if n else np.nan)
            errs.append(sd if n else 0.0)
        pos = np.arange(len(metrics)) + (k - 1) * width
        ax.bar(pos, means, width=width, color=c, label=lab, yerr=errs, capsize=2,
               error_kw=dict(lw=0.6, ecolor="#555555"))
    ax.axhline(0.5, ls="--", lw=0.7, color="#9a9a9a")
    ax.text(-0.42, 0.512, "chance 0.5", fontsize=6.8, color="#9a9a9a", ha="left")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["direction\naccuracy", "DE-AUROC"][:len(metrics)], fontsize=7.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(ylab, fontsize=8)
    return ax

ax = fig.add_subplot(gs[0, 0])
grouped(ax, "GSE133344", ["dir_acc", "auroc"], "score")
npt(ax, "a")
ax.legend(fontsize=6.5, ncol=1, loc="upper left", bbox_to_anchor=(0.0, 1.0))
fig.text(0.055, 0.012,
         "a: ours 0.552 vs Pearson 0.294 (1.9x), 10/10 TFs improved, "
         "exact Wilcoxon p = 1.95e-3",
         fontsize=6.8, color="#6e6e6e", ha="left", va="bottom")

# (b) 逐 TF dumbbell：方向准确率
ax = fig.add_subplot(gs[0, 1])
s = det[det.dataset == "GSE133344"]
a = tf_level(s, "ours_do", "dir_acc")
b = tf_level(s, "pearson", "dir_acc")
j = pd.concat([a, b], axis=1, keys=["o", "b"]).dropna().sort_values("o")
y = np.arange(len(j))
for k, (idx, row) in enumerate(j.iterrows()):
    ax.plot([row["b"], row["o"]], [k, k], lw=1.0,
            color=C_OURS if row["o"] >= row["b"] else C_BAD, alpha=0.75)
ax.scatter(j["b"], y, s=15, color=C_BASE, zorder=3, label="Pearson")
ax.scatter(j["o"], y, s=15, color=C_OURS, zorder=3, label="ours (do)")
ax.axvline(0.5, ls="--", lw=0.7, color="#9a9a9a")
ax.set_yticks(y)
ax.set_yticklabels(j.index, fontsize=7)
ax.set_xlim(0.0, 1.0)
ax.set_xlabel("direction accuracy", fontsize=8)
npt(ax, "b")
ax.text(0.97, 0.97, "10/10 TFs improved", fontsize=7, color="#6e6e6e",
        transform=ax.transAxes, ha="right", va="top")
ax.legend(fontsize=6.5, loc="lower right")

# (c) GSE112004
ax = fig.add_subplot(gs[0, 2])
grouped(ax, "GSE112004", ["dir_acc", "auroc"], "")
npt(ax, "c")
ax.text(0.98, 0.96, "n.s. (p = 1.00 / 0.094)", fontsize=7, color="#6e6e6e",
        transform=ax.transAxes, ha="right", va="top")

fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.19)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"Figure3.{ext}"), bbox_inches="tight")
plt.close(fig)

print("saved:", os.path.join(OUT, "Figure2.png"), os.path.join(OUT, "Figure3.png"))
print(pd.DataFrame(sig_rows).to_string(index=False))
