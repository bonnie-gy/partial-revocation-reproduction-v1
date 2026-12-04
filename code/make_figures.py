"""生成期刊级论文图（全部本地计算，0 次模型调用）。

输出 figures/：
  fig1_budget_cost.png        双面板：完成率-预算 / 单位成功 token
  fig2_domain.png             分域完成率（含 Wilson 区间）
  fig3_failures.png           失败分类
  fig4_deterministic.png      确定性方法预算曲线（重启 vs 续行）

    python experiments/make_figures.py
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figstyle import (DOUBLE_COL, LABEL, NPG, ROLE, STATUS, STATUS_LABEL,
                      apply_style, panel_label, save, wilson)

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE.parent / "figures"

CAP_BY_FILE = {
    "llm_stageA.jsonl": 8, "llm_stageA2.jsonl": 12, "llm_stageB.jsonl": 10,
    "llm_stageA_cap10.jsonl": 10, "llm_stageC_seeds.jsonl": 10,
    "llm_stageD_strong.jsonl": 10, "llm_stageE_strictprompt.jsonl": 10,
    "llm_stageF_claims.jsonl": 10, "llm_stageG_seeds34.jsonl": 10,
    "llm_stageH_cap6.jsonl": 6, "llm_stageI_cap8.jsonl": 8,
    "llm_stageJ_cap8_cross.jsonl": 8, "llm_pilot.jsonl": 8,
    "llm_seedfill.jsonl": 10,
    "llm_stageL_cap4.jsonl": 4,
}
DOMAIN = {
    "hd_alt_early": "helpdesk", "hd_alt_late": "helpdesk", "hd_tight": "helpdesk",
    "hd_no_path": "helpdesk", "hd_evidence": "helpdesk", "hd_control": "helpdesk",
    "d2_alt": "desk2", "d2_late": "desk2", "d2_no_path": "desk2",
    "cl_alt": "claims", "cl_late": "claims", "cl_no_path": "claims",
}


def load_llm() -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(RUNS / "llm_*.jsonl"))):
        cap = CAP_BY_FILE.get(Path(path).name, 10)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r.setdefault("prompt_tokens", 0)
                r.setdefault("completion_tokens", 0)
                r.setdefault("trace", [])
                r["cap"] = r.get("cap", cap)
                r["domain"] = DOMAIN.get(r["family"], "other")
                rows.append(r)
    return rows


def stat(rows, method, cap=None, domain=None):
    rs = [r for r in rows if r["method"] == method
          and not r["family"].endswith("no_path")
          and (cap is None or r["cap"] == cap)
          and (domain is None or r["domain"] == domain)]
    k = sum(1 for r in rs if r["success"])
    n = len(rs)
    lo, hi = wilson(k, n)
    tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
    return {"k": k, "n": n, "p": k / n if n else float("nan"),
            "lo": lo, "hi": hi, "tok_per_success": tok / k if k else float("nan")}


def fig1(rows) -> None:
    caps = [6, 8, 10]          # 主曲线口径：5 族 × 5 seed
    extra_cap = 4              # 单列：3 族 × 2 seed
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.55))
    fig.subplots_adjust(wspace=0.32)

    for method, key in (("llm_naive", "naive"), ("llm_guarded", "guarded")):
        stats = [stat(rows, method, cap=c) for c in caps]
        mean = [s["p"] * 100 for s in stats]
        err = [np.clip([(s["p"] - s["lo"]) * 100 for s in stats], 0, None),
               np.clip([(s["hi"] - s["p"]) * 100 for s in stats], 0, None)]
        color = ROLE[key]
        ax1.errorbar(caps, mean, yerr=err, fmt="o-", color=color, lw=1.1,
                     ms=3.6, mfc="white", mew=1.0, capsize=2, elinewidth=0.7,
                     label=LABEL[method], zorder=3)
        ax1.annotate(f"{mean[-1]:.0f}%", (caps[-1], mean[-1]),
                     xytext=(5, -1), textcoords="offset points",
                     fontsize=7, color=color, va="center")

    ax1.set_xlabel("Action budget per episode (calls)")
    ax1.set_ylabel("Completion (%, solvable cases)")
    ax1.set_xticks(caps)
    ax1.set_xlim(5.45, 10.9)
    ax1.set_ylim(0, 108)
    handles = [Line2D([], [], color=ROLE["naive"], marker="o", ms=3.6, mfc="white",
                       mew=1.0, lw=1.1, label=LABEL["llm_naive"]),
               Line2D([], [], color=ROLE["guarded"], marker="o", ms=3.6, mfc="white",
                       mew=1.0, lw=1.1, label=LABEL["llm_guarded"])]
    ax1.legend(handles=handles, loc="lower right", handlelength=1.8, borderaxespad=0.2)
    panel_label(ax1, "a")

    width = 0.34
    caps_b = [6, 8, 10]
    xs = np.arange(len(caps_b))
    for i, (method, key) in enumerate((("llm_naive", "naive"),
                                       ("llm_guarded", "guarded"))):
        vals = [stat(rows, method, cap=c)["tok_per_success"] / 1000 for c in caps_b]
        bars = ax2.bar(xs + (i - 0.5) * width, vals, width * 0.95,
                       color=ROLE[key], edgecolor="white", linewidth=0.5,
                       label=LABEL[method], zorder=3)
        for b, v in zip(bars, vals):
            if np.isnan(v):
                ax2.text(b.get_x() + b.get_width() / 2, 3, "0/15",
                         ha="center", va="bottom", fontsize=6.5, color=ROLE[key])
            else:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}",
                         ha="center", va="bottom", fontsize=6.5, color="#333")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(c) for c in caps_b])
    ax2.set_xlabel("Action budget per episode (calls)")
    ax2.set_ylabel("Tokens per success (×$10^3$)")
    ax2.set_ylim(0, 125)
    panel_label(ax2, "b")
    fig.tight_layout()
    save(fig, OUT, "fig1_budget_cost")
    plt.close(fig)


def fig2(rows) -> None:
    doms = ["helpdesk", "desk2", "claims"]
    labels = ["Helpdesk\n(branching)", "Two-ticket\n(multi-object)", "Claims\n(linear)"]
    fig, ax = plt.subplots(figsize=(4.25, 2.35))
    width = 0.34
    xs = np.arange(len(doms))
    for i, (method, key) in enumerate((("llm_naive", "naive"),
                                       ("llm_guarded", "guarded"))):
        pts, los, his, ns = [], [], [], []
        for d in doms:
            s = stat(rows, method, cap=8, domain=d)
            pts.append(s["p"] * 100)
            los.append((s["p"] - s["lo"]) * 100)
            his.append((s["hi"] - s["p"]) * 100)
            ns.append(s["n"])
        ax.bar(xs + (i - 0.5) * width, pts, width * 0.92, color=ROLE[key],
               edgecolor="white", linewidth=0.5, label=LABEL[method], zorder=2)
        ax.errorbar(xs + (i - 0.5) * width, pts,
                    yerr=np.clip(np.array([los, his]), 0, None), fmt="none",
                    ecolor="#444", elinewidth=0.6, capsize=1.6, zorder=4)
        for x, n in zip(xs + (i - 0.5) * width, ns):
            ax.text(x, 113, f"n={n}", ha="center", va="center",
                    fontsize=6, color="#555")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Completion at budget 8 (%)")
    ax.set_ylim(0, 124)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.tight_layout()
    save(fig, OUT, "fig2_domain")
    plt.close(fig)


def classify(r: dict) -> str:
    if r["success"]:
        return "success"
    if r["family"].endswith("no_path"):
        return "no_path_stop"
    commits = 0
    for ev in r["trace"]:
        if ev.startswith(("commit:", "guard:")):
            commits += 1
        elif ev.startswith("invalid:"):
            return "order_error" if commits == 0 else "invalid_after_commit"
        elif ev.startswith("unknown:"):
            return "unknown_action"
    return "premature_stop"


def fig3(rows) -> None:
    order = ["success", "no_path_stop", "order_error", "invalid_after_commit",
             "unknown_action", "premature_stop"]
    methods = ["llm_naive", "llm_guarded"]
    fig, ax = plt.subplots(figsize=(3.9, 1.95))
    left = [0, 0]
    for key in order:
        vals = [sum(1 for r in rows if r["method"] == m and classify(r) == key)
                for m in methods]
        ax.barh([0, 1], vals, left=left, height=0.62, color=STATUS[key],
                edgecolor="white", linewidth=0.6, label=STATUS_LABEL[key], zorder=2)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v >= 4:
                ax.text(l + v / 2, i, str(v), ha="center", va="center",
                        fontsize=6.8,
                        color="white" if key in ("success", "order_error", "no_path_stop") else "#222")
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks([0, 1])
    ax.set_yticklabels([LABEL["llm_naive"], LABEL["llm_guarded"]])
    ax.set_xlabel("Episodes")
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3,
              fontsize=6.2, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, OUT, "fig3_failures")
    plt.close(fig)


def fig4() -> None:
    from expkit.methods import METHOD_NAMES
    from expkit.runner import run_case
    from expkit.tasks import FAMILIES

    budgets = [4, 6, 8, 10, 12, 16]
    cases = [(f, rev) for f in FAMILIES if f.scenario != "control"
             for rev in (True, False)]
    ref = {}
    for fam, rev in cases:
        ref[(fam.family, rev)] = any(
            run_case(replace(fam, budget=16), m, rev).success for m in METHOD_NAMES)
    solvable = [c for c in cases if ref[(c[0].family, c[1])]]

    curves = {}
    for m in METHOD_NAMES:
        ys = []
        for b in budgets:
            ok = sum(1 for fam, rev in solvable
                     if run_case(replace(fam, budget=b), m, rev).success)
            ys.append(ok / len(solvable) * 100)
        curves[m] = ys

    style = {"stop": ("s", ROLE["stop"], "-"), "rule": ("^", ROLE["rule"], "-"),
             "restart": ("v", ROLE["restart"], "--"),
             "full_search": ("o", ROLE["search"], "-"),
             "incremental": ("D", ROLE["incremental"], "-")}
    fig, ax = plt.subplots(figsize=(4.25, 2.35))
    # full replan 与 repair 在所有预算上重合：先画为加粗浅色底纹，再在上层画 repair
    ax.plot(budgets, curves["full_search"], "-", color=ROLE["search"], lw=3.4,
            alpha=0.45, solid_capstyle="round",
            label=LABEL["full_search"] + " (overlaps repair)", zorder=2)
    for m in METHOD_NAMES:
        if m == "full_search":
            continue
        mk, color, ls = style[m]
        ax.plot(budgets, curves[m], marker=mk, ls=ls, color=color, lw=1.1,
                ms=3.4, mfc="white", mew=0.9, label=LABEL[m], zorder=3)
    ax.set_xlabel("Action budget per episode")
    ax.set_ylabel("Completion (%, solvable)")
    ax.set_ylim(0, 108)
    ax.set_xticks(budgets)
    ax.legend(loc="lower right", fontsize=6.3, handlelength=1.6, ncol=1)
    fig.tight_layout()
    save(fig, OUT, "fig4_deterministic")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    apply_style()
    rows = load_llm()
    print(f"records={len(rows)}")
    fig1(rows)
    fig2(rows)
    fig3(rows)
    fig4()
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name}  {p.stat().st_size // 1024}KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
