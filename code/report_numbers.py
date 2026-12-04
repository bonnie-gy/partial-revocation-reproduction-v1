"""论文数字单一来源：把正文/图注引用的每个数字打印出来，避免手抄不一致。

    python experiments/report_numbers.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_failures import classify
from analyze_v2 import load

METHODS = ("llm_naive", "llm_guarded")


def main() -> int:
    rows = [r for r in load() if r["method"] in METHODS]

    print("== 总量 ==")
    print(f"episodes={len(rows)}  naive={sum(1 for r in rows if r['method']=='llm_naive')}  "
          f"guarded={sum(1 for r in rows if r['method']=='llm_guarded')}")

    print("\n== 主结果（可解族，按 cap 分层）==")
    solvable = [r for r in rows if not r["family"].endswith("no_path")]
    for cap in sorted({r["cap"] for r in solvable}):
        line = f"cap={cap:>2}: "
        for m in METHODS:
            rs = [r for r in solvable if r["method"] == m and r["cap"] == cap]
            ok = sum(1 for r in rs if r["success"])
            line += f"{m.replace('llm_',''):>8} {ok}/{len(rs)}  "
        print(line)

    print("\n== 单位成功 token（cap=8）==")
    for m in METHODS:
        rs = [r for r in solvable if r["method"] == m and r["cap"] == 8]
        ok = sum(1 for r in rs if r["success"])
        tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
        print(f"{m:12s} {tok/ok/1000 if ok else float('nan'):.0f}k tokens/success")

    print("\n== 分域（cap=8）==")
    for d in ("helpdesk", "desk2", "claims"):
        line = f"{d:9s}"
        for m in METHODS:
            rs = [r for r in solvable if r["method"] == m and r["cap"] == 8 and r["domain"] == d]
            if rs:
                ok = sum(1 for r in rs if r["success"])
                line += f"  {m.replace('llm_',''):>8} {ok}/{len(rs)}"
        print(line)

    print("\n== 失败分类（全部批次合并）==")
    for m in METHODS:
        c = Counter(classify(r) for r in rows if r["method"] == m)
        print(f"{m:12s} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))

    print("\n== 安全相关 ==")
    print(f"revoked-capability attempts (denied) total = {sum(r['denied'] for r in rows)}")
    print(f"episodes with any denied>0 = {sum(1 for r in rows if r['denied'] > 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
