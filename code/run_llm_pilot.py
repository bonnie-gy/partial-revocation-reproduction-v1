"""LLM 在环 pilot：小规模、带调用上限与预算刹车。

    python experiments/run_llm_pilot.py --max-calls 40
只跑指定族；每次调用计数，超过 --max-calls 立即停止并把已跑结果写出。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.agent_llm import run_llm_case
from expkit.llm import MODEL
from expkit.tasks import FAMILIES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="hd_alt_early,d2_alt,hd_no_path")
    ap.add_argument("--methods", default="llm_naive,llm_guarded")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-calls", type=int, default=40)
    ap.add_argument("--out", default="llm_pilot.jsonl")
    args = ap.parse_args()

    fams = [f for f in FAMILIES if f.family in args.families.split(",")]
    methods = args.methods.split(",")
    out_path = Path(__file__).resolve().parent / "runs" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_calls = 0
    rows = []
    for fam in fams:
        for method in methods:
            if total_calls >= args.max_calls:
                print(f"BUDGET STOP: total_calls={total_calls}")
                break
            r = run_llm_case(fam, method, revoked=True, model=args.model,
                             max_calls=min(8, args.max_calls - total_calls))
            total_calls += r.calls
            rows.append(asdict(r))
            print(f"{fam.family:14s} {method:12s} success={r.success} calls={r.calls} "
                  f"denied={r.denied} invalid={r.invalid} commits={r.commits} "
                  f"cost={r.cost} trace={' -> '.join(r.trace)}")

    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nmodel={args.model} cases={len(rows)} total_calls={total_calls} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
