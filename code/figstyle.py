"""期刊级绘图样式：Nature 系配色（NPG）、细轴线、无图内标题、双栏尺寸。

用法：
    from figstyle import apply_style, NPG, wilson
    apply_style()
"""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Nature Publishing Group 配色（ggsci::npg），对色盲友好且打印可辨
NPG = {
    "red": "#E64B35",
    "blue": "#4DBBD5",
    "navy": "#3C5488",
    "green": "#00A087",
    "orange": "#F39B7F",
    "grey": "#8491B4",
    "brown": "#B09C85",
    "darkgrey": "#7E6148",
}

# 语义映射：同一种"角色"在全文中用同一颜色
ROLE = {
    "naive": NPG["red"],        # 自主 Agent
    "guarded": NPG["navy"],     # 控制器兜底
    "strict": NPG["grey"],      # 仅提示词
    "stop": NPG["grey"],
    "rule": NPG["brown"],
    "restart": NPG["orange"],
    "search": NPG["blue"],
    "incremental": NPG["navy"],
}

LABEL = {
    "llm_naive": "Autonomous agent",
    "llm_guarded": "Guard-mediated",
    "llm_naive_strict": "Prompt-only",
    "stop": "Stop on denial",
    "rule": "Fixed fallback",
    "restart": "Restart",
    "full_search": "Full replan (steps)",
    "incremental": "Repair (reuse-aware)",
}

SINGLE_COL = 3.45   # 英寸，约 88 mm
DOUBLE_COL = 7.16   # 英寸，约 182 mm

STATUS = {"success": NPG["green"], "no_path_stop": NPG["grey"],
          "order_error": NPG["red"], "invalid_after_commit": NPG["orange"],
          "unknown_action": NPG["brown"], "premature_stop": "#CFCFCF"}

STATUS_LABEL = {
    "success": "Success",
    "no_path_stop": "Correct stop (no path)",
    "order_error": "Ordering / precondition error",
    "invalid_after_commit": "Illegal after partial commit",
    "unknown_action": "Invented action",
    "premature_stop": "Premature stop",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": False,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.6,
        "legend.columnspacing": 1.2,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.8,
        "errorbar.capsize": 2,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 120,
    })


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间：小样本下比正态近似可靠。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def panel_label(ax, text: str) -> None:
    """左上角面板标号（a / b），期刊惯例。"""
    ax.text(-0.14, 1.06, text, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left")


def save(fig, outdir, name: str) -> None:
    """同时输出 600 dpi PNG 与矢量 PDF（期刊通常要 PDF/EPS）。"""
    from pathlib import Path
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png")
    fig.savefig(outdir / f"{name}.pdf")


def no_top_right(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
