"""跑 pilot：确定性方法 × 全部任务族 × 有/无撤权，输出 JSONL 与汇总表。

用法：
    python experiments/run_pilot.py --out runs/pilot.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit import metrics
from expkit.runner import manifest, run_case, write_runs
from expkit.tasks import FAMILIES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pilot.jsonl")
    args = ap.parse_args()

    man = manifest()
    fam_by_name = {f.family: f for f in FAMILIES}
    results = [run_case(fam_by_name[c["family"]], c["method"], c["revoked"], c["seed"])
               for c in man["cases"]]

    out = Path(args.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parent / "runs" / out.name
    write_runs(out, results, man)

    rows = [asdict(r) for r in results]
    table = metrics.summarize(rows)
    print(f"config_hash={man['config_hash']}  cases={len(results)}  runs={out}")
    print()
    print(metrics.render(table))
    print()
    for metric in ("success", "cost", "redo"):
        d = metrics.paired_diff(rows, "incremental", "full_search", metric)
        print(f"paired incremental - full_search ({metric}): {json.dumps(d, ensure_ascii=False)}")
    for metric in ("success", "cost"):
        d = metrics.paired_diff(rows, "incremental", "restart", metric)
        print(f"paired incremental - restart ({metric}): {json.dumps(d, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
