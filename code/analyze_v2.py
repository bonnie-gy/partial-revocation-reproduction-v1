"""按"调用上限（cap）"分层重算 LLM 结果，避免把 cap=8 与 cap=10 混在一起。

cap 从文件名推断（历史批次没有记录该字段），新批次由 run_llm_matrix 写入。
    python experiments/analyze_v2.py
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"

CAP_BY_FILE = {
    "llm_stageA.jsonl": 8,
    "llm_stageA2.jsonl": 12,
    "llm_stageB.jsonl": 10,
    "llm_stageA_cap10.jsonl": 10,
    "llm_stageC_seeds.jsonl": 10,
    "llm_stageD_strong.jsonl": 10,
    "llm_stageE_strictprompt.jsonl": 10,
    "llm_stageF_claims.jsonl": 10,
    "llm_stageG_seeds34.jsonl": 10,
    "llm_stageJ_cap8_cross.jsonl": 8,
    "llm_seedfill.jsonl": 10,
    "llm_stageH_cap6.jsonl": 6,
    "llm_stageI_cap8.jsonl": 8,
    "llm_pilot.jsonl": 8,
}

DOMAIN_BY_FAMILY = {
    "hd_alt_early": "helpdesk", "hd_alt_late": "helpdesk", "hd_tight": "helpdesk",
    "hd_no_path": "helpdesk", "hd_evidence": "helpdesk", "hd_control": "helpdesk",
    "d2_alt": "desk2", "d2_late": "desk2", "d2_no_path": "desk2",
    "cl_alt": "claims", "cl_late": "claims", "cl_no_path": "claims",
}


def load() -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(RUNS / "llm_*.jsonl"))):
        name = Path(path).name
        cap = CAP_BY_FILE.get(name, 10)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r.setdefault("prompt_tokens", 0)
                r.setdefault("completion_tokens", 0)
                r["cap"] = r.get("cap", cap)
                r["domain"] = DOMAIN_BY_FAMILY.get(r["family"], "other")
                rows.append(r)
    return rows


def summarize(rows, label: str) -> None:
    solvable = [r for r in rows if not r["family"].endswith("no_path")]
    print(f"\n== {label}（可解族，n={len(solvable)}）==")
    for method in ("llm_naive", "llm_guarded", "llm_naive_strict"):
        rs = [r for r in solvable if r["method"] == method]
        if not rs:
            continue
        succ = sum(1 for r in rs if r["success"])
        tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
        calls = sum(r["calls"] for r in rs)
        per_succ = tok / succ if succ else float("nan")
        print(f"  {method:18s} {succ:>2}/{len(rs):<2} = {succ/len(rs)*100:5.1f}%  "
              f"calls={calls:>4}  tokens={tok:>9,}  token/成功={per_succ:>8,.0f}")

    print("  分域成功率：")
    for dom in ("helpdesk", "desk2", "claims"):
        line = f"    {dom:9s}"
        for method in ("llm_naive", "llm_guarded"):
            rs = [r for r in solvable if r["method"] == method and r["domain"] == dom]
            if rs:
                succ = sum(1 for r in rs if r["success"])
                line += f" | {method.replace('llm_', '')} {succ}/{len(rs)}"
        print(line)


def main() -> int:
    rows = [r for r in load() if r["method"] in
            ("llm_naive", "llm_guarded", "llm_naive_strict")]
    if not rows:
        print("no records")
        return 1

    summarize([r for r in rows if r["cap"] == 10], "cap=10 匹配口径（主分析）")
    summarize([r for r in rows if r["cap"] == 8], "cap=8")
    summarize([r for r in rows if r["cap"] == 6], "cap=6（最紧预算）")

    total_calls = sum(r["calls"] for r in rows)
    total_tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    print(f"\n累计：episodes={len(rows)} calls={total_calls} tokens={total_tok:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
