"""画"失败链长度 vs 成功率"图（NPG 配色，Times New Roman，与全文一致）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from figstyle import NPG, ROLE, apply_style, save, wilson  # noqa: E402

OUT = ROOT / "figures"
RUNS = HERE / "runs"


def main() -> int:
    apply_style()
    data = json.loads((RUNS / "cascade.json").read_text(encoding="utf-8"))
    naive = data["llm_naive"]["by_longest"]
    guarded = data["llm_guarded"]["by_longest"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))

    # ---- 左：最长失败链 vs 成功率 ----
    ax = axes[0]
    ks = sorted(int(k) for k in naive)
    xs = [k for k in ks]
    ys, lo, hi, ns = [], [], [], []
    for k in ks:
        v = naive[str(k)]
        p = v["success"] / v["total"]
        l, h = wilson(v["success"], v["total"])
        ys.append(p * 100)
        lo.append(p * 100 - l * 100)
        hi.append(h * 100 - p * 100)
        ns.append(v["total"])
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=ROLE["naive"],
                capsize=3, markersize=4, linewidth=1.2, label="Autonomous agent")
    for x, y, n in zip(xs, ys, ns):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points",
                    xytext=(4, 6), fontsize=5.5, color="#666")
    # 控制器：恒为链长 1
    g1 = guarded.get("1", {"success": 0, "total": 0})
    if g1["total"]:
        gp = g1["success"] / g1["total"] * 100
        ax.axhline(gp, color=ROLE["guarded"], linestyle="--", linewidth=1.0,
                   label="Guard-mediated (chain = 1)")
    ax.set_xlabel("Longest consecutive-failure chain")
    ax.set_ylabel("Completion rate (%)")
    ax.set_ylim(-5, 108)
    ax.set_xticks(xs)
    ax.legend(loc="lower left", frameon=False, fontsize=6)
    ax.set_title("a", loc="left", fontweight="bold")

    # ---- 右：链长分布 ----
    ax2 = axes[1]
    hist_n = data["llm_naive"]["chain_hist"]
    hist_g = data["llm_guarded"]["chain_hist"]
    allk = sorted({int(k) for k in list(hist_n) + list(hist_g)})
    w = 0.38
    x = np.arange(len(allk))
    vn = [hist_n.get(str(k), 0) for k in allk]
    vg = [hist_g.get(str(k), 0) for k in allk]
    ax2.bar(x - w / 2, vn, w, color=ROLE["naive"], label="Autonomous agent")
    ax2.bar(x + w / 2, vg, w, color=ROLE["guarded"], label="Guard-mediated")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in allk])
    ax2.set_xlabel("Consecutive-failure chain length")
    ax2.set_ylabel("Number of failure chains")
    ax2.legend(frameon=False, fontsize=6)
    ax2.set_title("b", loc="left", fontweight="bold")

    fig.tight_layout()
    save(fig, OUT, "fig_cascade")
    plt.close(fig)
    for ext in ("png", "pdf"):
        p = OUT / f"fig_cascade.{ext}"
        print(f"{p.name}  {p.stat().st_size // 1024}KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
