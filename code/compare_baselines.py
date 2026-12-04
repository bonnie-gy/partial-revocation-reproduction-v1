"""同格对比：cap=8、seed 0–2、三族，比较 naive / ctxgraph / guarded。

    python experiments/compare_baselines.py
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
FAMS = ("hd_alt_early", "hd_alt_late", "d2_alt")
SEEDS = (0, 1, 2)
CAP = 8
METHODS = ("llm_naive", "llm_ctxgraph", "llm_guarded")
CAP_HINTS = {"cap6": 6, "cap8": 8, "stageA.jsonl": 8, "stageA2": 12}


def load() -> list[dict]:
    rows = []
    for path in glob.glob(str(RUNS / "llm_*.jsonl")):
        name = Path(path).name
        default_cap = 10
        for hint, value in CAP_HINTS.items():
            if hint in name:
                default_cap = value
                break
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["cap"] = r.get("cap", default_cap)
            rows.append(r)
    return rows


def main() -> int:
    rows = [r for r in load()
            if r["cap"] == CAP and r["family"] in FAMS
            and r.get("seed", 0) in SEEDS and r["method"] in METHODS]

    cells: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        cells[(r["family"], r.get("seed", 0))][r["method"]] = r

    print(f"匹配单元：{len(cells)}（{len(FAMS)} 族 × {len(SEEDS)} seed）\n")
    head = f"{'family/seed':22s}" + "".join(f"{m.replace('llm_', ''):>14}" for m in METHODS)
    print(head)
    for key in sorted(cells):
        line = f"{key[0] + '/' + str(key[1]):22s}"
        for m in METHODS:
            r = cells[key].get(m)
            if r is None:
                line += "-".rjust(14)
            else:
                mark = "OK" if r["success"] else "X"
                line += f"{mark} ({r['calls']})".rjust(14)
        print(line)

    print()
    for m in METHODS:
        rs = [c[m] for c in cells.values() if m in c]
        if not rs:
            continue
        ok = sum(1 for r in rs if r["success"])
        tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
        calls = sum(r["calls"] for r in rs)
        per = tok / ok if ok else float("nan")
        print(f"{m:14s} {ok}/{len(rs)} 成功  均调用={calls/len(rs):.1f}  "
              f"token/成功={per:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
