"""把两批本地实验合并成"同等完成率下的调用成本"对照表，供正文与图表使用。

    python experiments/cost_analysis.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def load(name: str) -> list[dict]:
    path = RUNS / name
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def summarize(rows: list[dict], label: str) -> dict:
    out: dict[str, dict] = {}
    for arm in ("replan", "repair"):
        sel = [r for r in rows if r["arm"] == arm]
        done = [r for r in sel if r["outcome"] == "complete"]
        out[arm] = {
            "episodes": len(sel),
            "complete": len(done),
            "requests_total": sum(r["api_requests"] for r in sel),
            "requests_per_episode": statistics.mean(r["api_requests"] for r in sel),
            "requests_per_success": (sum(r["api_requests"] for r in done) / len(done)) if done else 0.0,
            "tokens_total": sum(r["returned_tokens"] for r in sel),
            "tokens_per_success": (sum(r["returned_tokens"] for r in done) / len(done)) if done else 0.0,
        }
    return {"label": label, "arms": out}


def main() -> int:
    batches = [
        summarize(load("local_io_pairs_v1.jsonl"), "matched, one helpdesk snapshot"),
        summarize(load("local_io_branch_v1.jsonl"), "matched, helpdesk + two-object"),
    ]
    total = {"replan": [0, 0, 0, 0], "repair": [0, 0, 0, 0]}
    for b in batches:
        print(f"\n== {b['label']} ==")
        for arm, s in b["arms"].items():
            print(f"  {arm:7s} complete {s['complete']}/{s['episodes']}  "
                  f"req/ep {s['requests_per_episode']:.2f}  "
                  f"req/success {s['requests_per_success']:.2f}  "
                  f"tokens/success {s['tokens_per_success']:.0f}")
            total[arm][0] += s["complete"]
            total[arm][1] += s["episodes"]
            total[arm][2] += s["requests_total"]
            total[arm][3] += s["tokens_total"]

    print("\n== pooled ==")
    for arm, (c, n, req, tok) in total.items():
        print(f"  {arm:7s} complete {c}/{n}  requests {req}  tokens {tok}")
    (RUNS / "cost_analysis.json").write_text(json.dumps(
        {"batches": batches,
         "pooled": {a: {"complete": v[0], "episodes": v[1],
                        "requests": v[2], "tokens": v[3]} for a, v in total.items()}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
