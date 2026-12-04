"""补齐 seed 网格：只跑缺失的 (cap, family, method, seed) 单元，不重复买数据。

目标网格（论文主表口径）：
  cap=6  : hd_alt_early, hd_alt_late, hd_tight            × 2 方法 × seed 0..4
  cap=8  : hd_alt_early, hd_alt_late, hd_tight, d2_alt, cl_alt × 2 方法 × seed 0..4
  cap=10 : 同上 5 族 × 2 方法 × seed 0..2

    python experiments/seed_fill.py --dry-run     # 只打印计划
    python experiments/seed_fill.py --max-calls 600
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.agent_llm import run_llm_case
from expkit.tasks import FAMILIES

RUNS = Path(__file__).resolve().parent / "runs"
MODEL = "qoder/fast"

# 旧文件没有 cap 字段，用文件名兜底
CAP_BY_FILE = {
    "llm_stageA.jsonl": 8, "llm_stageA2.jsonl": 12, "llm_stageB.jsonl": 10,
    "llm_stageA_cap10.jsonl": 10, "llm_stageC_seeds.jsonl": 10,
    "llm_stageD_strong.jsonl": 10, "llm_stageE_strictprompt.jsonl": 10,
    "llm_stageF_claims.jsonl": 10, "llm_stageG_seeds34.jsonl": 10,
    "llm_stageH_cap6.jsonl": 6, "llm_stageI_cap8.jsonl": 8,
    "llm_stageJ_cap8_cross.jsonl": 8, "llm_pilot.jsonl": 8,
}

TARGET = {
    6: (["hd_alt_early", "hd_alt_late", "hd_tight"], (0, 1, 2, 3, 4)),
    8: (["hd_alt_early", "hd_alt_late", "hd_tight", "d2_alt", "cl_alt"], (0, 1, 2, 3, 4)),
    10: (["hd_alt_early", "hd_alt_late", "hd_tight", "d2_alt", "cl_alt"], (0, 1, 2)),
}
METHODS = ("llm_naive", "llm_guarded")


def existing() -> set[tuple]:
    seen = set()
    for path in glob.glob(str(RUNS / "llm_*.jsonl")):
        name = Path(path).name
        default_cap = CAP_BY_FILE.get(name, 10)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("method") not in METHODS:
                    continue
                cap = r.get("cap", default_cap)
                seen.add((cap, r["family"], r["method"], r.get("seed", 0)))
    return seen


def plan() -> list[tuple]:
    have = existing()
    todo = []
    for cap, (fams, seeds) in TARGET.items():
        for fam in fams:
            for m in METHODS:
                for s in seeds:
                    if (cap, fam, m, s) not in have:
                        todo.append((cap, fam, m, s))
    return todo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-calls", type=int, default=600)
    ap.add_argument("--out", default="llm_seedfill.jsonl")
    args = ap.parse_args()

    todo = plan()
    by_cap: dict[int, int] = {}
    for cap, *_ in todo:
        by_cap[cap] = by_cap.get(cap, 0) + 1
    print(f"已有单元格 {len(existing())} 个；待补 {len(todo)} 个 episode")
    for cap in sorted(by_cap):
        print(f"  cap={cap}: {by_cap[cap]} 个")
    print(f"预估调用 ≈ {len(todo) * 6} 次（实际受每 episode 上限约束）")
    if args.dry_run or not todo:
        return 0

    fam_by_name = {f.family: f for f in FAMILIES}
    out_path = RUNS / args.out
    used = done = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for cap, fam_name, method, seed in todo:
            if used >= args.max_calls:
                print(f"BUDGET STOP used={used}")
                break
            r = run_llm_case(fam_by_name[fam_name], method, revoked=True,
                             model=MODEL, max_calls=min(cap, args.max_calls - used))
            used += r.calls
            done += 1
            rec = {
                "family": r.family, "method": r.method, "revoked": r.revoked,
                "model": r.model, "success": r.success, "calls": r.calls,
                "denied": r.denied, "invalid": r.invalid, "commits": r.commits,
                "cost": r.cost, "steps": r.steps, "outcome": r.outcome,
                "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "latency_ms": r.latency_ms, "errors": r.errors, "trace": r.trace,
                "final_state": r.final_state, "seed": seed, "cap": cap,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"cap={cap:>2} {fam_name:14s} {method:12s} seed={seed} "
                  f"success={r.success} calls={r.calls} used={used}", flush=True)

    print(f"\n完成 episodes={done} calls_used={used} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
