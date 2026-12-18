# -*- coding: utf-8 -*-
"""Figure 1: CARROT 方法总览（论文方法总览图，英文标签，投稿用）
三个阶段：输入(源域数据+先验) -> CARROT 图学习(OT增强+软先验NOTEARS) -> 两大应用分支(do干预/CORAL迁移)
输出: results/figures/Figure1.png (300dpi) + Figure1.pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "Arial",
    "axes.linewidth": 0.6,
})

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results", "figures")
os.makedirs(OUT, exist_ok=True)

# Nature 风格：低饱和底色 + 深灰描边，整体收敛
C_IN = "#eef3f8"; C_IN_E = "#5b7d99"      # input 蓝灰
C_FW = "#faf3ea"; C_FW_E = "#a8814f"      # framework 暖灰
C_UP = "#edf4ed"; C_UP_E = "#6f8f70"      # 上分支 灰绿
C_DN = "#f1eef5"; C_DN_E = "#7f6d99"      # 下分支 灰紫
INK = "#222222"
GRAY = "#8a8a8a"

fig, ax = plt.subplots(figsize=(13.2, 5.8), dpi=300)
ax.set_xlim(0, 132); ax.set_ylim(0, 58); ax.axis("off")


def box(x, y, w, h, fc, ec, title, lines, tfs=9.5, lfs=8.0, lw=0.9, tag=None, tagc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.6,rounding_size=1.0",
                 fc=fc, ec=ec, lw=lw, zorder=2))
    ty = y + h - 3.4
    if tag:
        ax.text(x + 1.8, y + h - 0.4, tag, fontsize=7.6, weight="bold",
                color=tagc or ec, va="top", ha="left", zorder=3)
        ty = y + h - 4.6
    ax.text(x + w / 2, ty, title, fontsize=tfs, weight="bold",
            color=INK, ha="center", va="top", zorder=3)
    body = "\n".join(lines)
    ax.text(x + w / 2, ty - 3.6, body, fontsize=lfs, color="#444444",
            ha="center", va="top", zorder=3, linespacing=1.45)


def arrow(x1, y1, x2, y2, color, lw=1.3, style="-|>", ms=13):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                 mutation_scale=ms, color=color, lw=lw, zorder=1))


# ---------- 阶段1: 输入 ----------
box(2, 14, 30, 34, C_IN, C_IN_E, "Input · source domain",
    ["Reprogramming time course", "GSE106340 (mESC 2i)", "11 time points, 8,100 cells",
     "567-gene panel (TRRUST-guided)", "", "Prior: 5-edge core loop",
     "(Pou5f1-Sox2-Nanog-Klf4)", "TRRUST v2: 1,425 edges", "(independent evaluation only)"],
    tag="STEP 1", tagc=C_IN_E)

# ---------- 阶段2: 框架 ----------
box(40, 14, 34, 34, C_FW, C_FW_E, "CARROT graph learning",
    ["OT virtual cells", "sparse-timepoint augmentation", "",
     "Soft prior + NOTEARS-ALM", "acyclicity  h(W) → 0", "",
     "W  (567 × 567 signed DAG)", "edge sign = activation / repression"],
    tag="STEP 2", tagc=C_FW_E)

# ---------- 阶段3上: 干预 ----------
box(84, 32, 46, 16, C_UP, C_UP_E, "In-silico do-intervention (Innovation 2)",
    ["do(TF) propagate through W → predicted Δexpr", "validated on real perturbations:",
     "GSE133344 K562 CRISPRa (10 TFs, p=0.002)", "GSE112004 bipotency (Cebpa / OSKM)"],
    tfs=9.0, lfs=7.6, tag="STEP 3a · Innovation 2", tagc=C_UP_E)

# ---------- 阶段3下: 迁移 ----------
box(84, 10, 46, 16, C_DN, C_DN_E, "Cross-domain transfer (Innovation 3)",
    ["CORAL covariance alignment (in vitro → in vivo)", "direct transfer fails: ρ = 0.004 / 0.072",
     "CORAL recovers: ρ = 0.140 / 0.237", "GSE144993 · GSE288733 (4 seeds)"],
    tfs=9.0, lfs=7.6, tag="STEP 3b · Innovation 3", tagc=C_DN_E)

# ---------- 箭头 ----------
arrow(32.6, 31, 39.4, 31, GRAY)                      # 输入 -> 框架
arrow(74.6, 31, 83.4, 40.5, C_UP_E)                  # 框架 -> 上分支
arrow(74.6, 31, 83.4, 18.5, C_DN_E)                  # 框架 -> 下分支

# 评估旁注
ax.text(55, 8.5, "Innovation 1: OT augmentation helps under sparse sampling\n(+0.014 AUROC, 3/3 resamples; graph quality honestly reported)",
        fontsize=7.6, color="#6e6e6e", ha="center", va="center", style="italic")

# 底部图例说明
handles = [
    Line2D([0], [0], marker="s", ls="", ms=9, mfc=C_IN, mec=C_IN_E, label="input data"),
    Line2D([0], [0], marker="s", ls="", ms=9, mfc=C_FW, mec=C_FW_E, label="model learning"),
    Line2D([0], [0], marker="s", ls="", ms=9, mfc=C_UP, mec=C_UP_E, label="intervention branch"),
    Line2D([0], [0], marker="s", ls="", ms=9, mfc=C_DN, mec=C_DN_E, label="transfer branch"),
]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.005, 0.0),
          ncol=4, frameon=False, fontsize=7.6, handletextpad=0.4, columnspacing=1.2)

plt.tight_layout()
png = os.path.join(OUT, "Figure1.png")
pdf = os.path.join(OUT, "Figure1.pdf")
fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
print("saved:", png)
print("saved:", pdf)
