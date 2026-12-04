"""失败级联分析：从既有 trace 中提取"连续失败链"并检验其与成功率的关系。

不调用任何模型，只读 runs/llm_*.jsonl。

    python experiments/analyze_cascade.py            # 打印统计
    python experiments/analyze_cascade.py --json     # 同时输出 JSON 供作图
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
FAIL = ("invalid", "denied", "unknown")


def load() -> list[dict]:
    rows = []
    for p in glob.glob(str(RUNS / "llm_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse(trace: list[str]) -> list[tuple[str, str]]:
    out = []
    for t in trace:
        k, _, v = t.partition(":")
        out.append((k, v))
    return out


def chains(trace: list[tuple[str, str]]) -> list[int]:
    """返回每个失败的连续链长度列表。"""
    res, run = [], 0
    for k, _v in trace:
        if k in FAIL:
            run += 1
        else:
            if run:
                res.append(run)
                run = 0
    if run:
        res.append(run)
    return res


def next_after_failure(trace: list[tuple[str, str]]) -> dict[str, int]:
    """每个失败之后紧跟的事件类型计数。"""
    out = defaultdict(int)
    for i, (k, _v) in enumerate(trace):
        if k in FAIL:
            nxt = trace[i + 1][0] if i + 1 < len(trace) else "end"
            out[nxt] += 1
    return out


def analyze(rows: list[dict]) -> dict:
    methods = sorted({r.get("method") for r in rows if r.get("method")})
    summary: dict[str, dict] = {}
    for m in methods:
        sel = [r for r in rows if r["method"] == m]
        all_chains, longest, succ_by_longest = [], [], defaultdict(lambda: [0, 0])
        after = defaultdict(int)
        for r in sel:
            tr = parse(r.get("trace") or [])
            cs = chains(tr)
            all_chains.extend(cs)
            mx = max(cs) if cs else 0
            longest.append(mx)
            succ_by_longest[mx][1] += 1
            succ_by_longest[mx][0] += int(bool(r.get("success")))
            for k, v in next_after_failure(tr).items():
                after[k] += v
        n = len(sel)
        mean_chain = (sum(all_chains) / len(all_chains)) if all_chains else 0.0
        summary[m] = {
            "episodes": n,
            "failures_total": len(all_chains),
            "mean_chain_len": round(mean_chain, 2),
            "chain_hist": {int(k): int(v) for k, v in
                           sorted(((k, all_chains.count(k)) for k in set(all_chains)))},
            "never_failed": sum(1 for x in longest if x == 0),
            "by_longest": {int(k): {"success": v[0], "total": v[1]}
                           for k, v in sorted(succ_by_longest.items())},
            "next_after_failure": dict(after),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = load()
    summary = analyze(rows)

    for m, s in summary.items():
        if s["episodes"] == 0:
            continue
        print(f"\n=== {m}  ({s['episodes']} episodes, {s['failures_total']} failures)")
        print(f"  平均失败链长: {s['mean_chain_len']}")
        print(f"  链长分布: {s['chain_hist']}")
        print(f"  从未失败: {s['never_failed']}/{s['episodes']}")
        print("  按最长链的成功率:")
        for k, v in s["by_longest"].items():
            tag = "从未失败" if k == 0 else f"最长链={k}"
            print(f"    {tag:12s} {v['success']}/{v['total']}"
                  f"  ({v['success'] / v['total']:.0%})")
        print(f"  失败后的下一步: {s['next_after_failure']}")

    if args.json:
        out = RUNS / "cascade.json"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
