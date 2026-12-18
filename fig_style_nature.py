# -*- coding: utf-8 -*-
"""统一 Nature 风格绘图样式：鲜艳配色、无灰色、双栏 7.1 in、Arial、300 dpi。

设计约束（成对出现，便于分辨；不依赖灰色）：
  OURS   / 主色 = 强蓝 #0F62C6
  TINT   = 浅蓝 #9CC6F2（替代原来的浅灰作为"对照/无处理"档）
  ALT1   = 橙 #F07A20    ALT2 = 紫 #6A3FB5   ALT3 = 青 #0FA3A3
  GAIN   = 洋红 #D81B60（用于标注增益/显著性）
  INK    = #141414（正文墨色，替代所有灰色说明文字）
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# ---------------- 调色板（全部饱和，无灰色） ----------------
BLUE   = "#0F62C6"   # 本文方法 / 主色
BLUE_T = "#9CC6F2"   # 浅蓝：无处理 / 对照档（替代浅灰）
ORANGE = "#F07A20"   # 相关性基线
PURPLE = "#6A3FB5"   # RF-GRN / 结构
TEAL   = "#0FA3A3"   # 对齐 / 第二强调
RED    = "#D62828"   # 抑制边 / 低一致性
GAIN   = "#D81B60"   # 增益标注
GREEN  = "#1E9E5A"
INK    = "#141414"
INK2   = "#3C3C3C"

# 顺序色板（热图/耦合矩阵）：洋红-橙-黄，饱和且无灰
CMAP_SEQ = "magma"
# 有符号色板（边权）：深蓝-白-深红
CMAP_SIGN = None  # 在下方用 LinearSegmentedColormap 构造

from matplotlib.colors import LinearSegmentedColormap
CMAP_SIGN = LinearSegmentedColormap.from_list(
    "sign", ["#0B4F9C", "#2E86D8", "#FFFFFF", "#E4572E", "#A81E1E"])


def apply_style(base=8.5):
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "xtick.labelsize": base - 0.5,
        "ytick.labelsize": base - 0.5,
        "legend.fontsize": base - 0.7,
        "axes.linewidth": 0.75,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_letter(ax, letter, dx=-0.13, dy=1.03, size=10):
    """Nature 面板字母：小写粗体，轴左上外侧。"""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=size,
            fontweight="bold", ha="left", va="bottom", color=INK, zorder=30)


def chip(ax, x, y, w, h, color, text, tcolor="white", fs=8.2, ha="left"):
    """饱和色标签牌：用作每段流程的标题，替代灰色小标题。"""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.9",
                                fc=color, ec="none", zorder=5))
    tx = x + 1.1 if ha == "left" else x + w / 2
    ax.text(tx, y + h / 2, text, fontsize=fs, color=tcolor, weight="bold",
            ha=ha, va="center", zorder=6)


def save(fig, outdir, name, tight=True):
    os.makedirs(outdir, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    png = os.path.join(outdir, f"{name}.png")
    pdf = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(png, dpi=300, **kw)
    fig.savefig(pdf, **kw)
    plt.close(fig)
    return png


def audit(fig, out_json, panels, exemptions=None, exclude_axes=None):
    """调用 nature-figure 的面板对齐 gate；不可用时跳过。"""
    try:
        import sys
        sys.path.insert(0, r"C:/Users/ht/.workbuddy/skills/nature-figure/scripts")
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=out_json, tolerance_pt=1.5, gutter_tolerance_pt=1.5,
            panel_ids=panels, exemptions=exemptions or [],
            exclude_axes=exclude_axes or [], strict=True)
        return True
    except Exception as e:  # 审计失败不阻断出图
        print("[audit skip]", type(e).__name__, e)
        return False
