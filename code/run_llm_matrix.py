"""LLM 正式矩阵：多族 × 多方法 × 多 seed，带全局调用上限与增量落盘。

设计原则（省钱）：
- 每跑完一个 episode 立即写 JSONL，中断不丢数据；
- 全局 --max-calls 硬上限，达到即停并打印已用额度；
- 只用筛选通过的模型；每次调用记录 token，便于事后核算单位成功成本。

    python experiments/run_llm_matrix.py --models qoder/fast --families hd_alt_early,hd_alt_late \
        --seeds 0,1 --max-calls 200
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.agent_llm import run_llm_case
from expkit.tasks import FAMILIES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--families", required=True)
    ap.add_argument("--methods", default="llm_naive,llm_guarded")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--per-episode-calls", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--out", default="llm_matrix.jsonl")
    args = ap.parse_args()

    fams = {f.family: f for f in FAMILIES}
    wanted = [f.strip() for f in args.families.split(",") if f.strip()]
    missing = [w for w in wanted if w not in fams]
    if missing:
        raise SystemExit(f"未知任务族: {missing}")

    out_path = Path(__file__).resolve().parent / "runs" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    used = 0
    done = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for model in [m.strip() for m in args.models.split(",") if m.strip()]:
            for fam_name in wanted:
                for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
                    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
                        if used >= args.max_calls:
                            print(f"BUDGET STOP: used={used}/{args.max_calls}")
                            break
                        r = run_llm_case(fams[fam_name], method, revoked=True,
                                         model=model,
                                         max_calls=min(args.per_episode_calls,
                                                       args.max_calls - used))
                        used += r.calls
                        done += 1
                        rec = asdict(r)
                        rec["seed"] = seed
                        rec["cap"] = args.per_episode_calls
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        print(f"{model:32s} {fam_name:14s} {method:12s} "
                              f"success={r.success} calls={r.calls} "
                              f"invalid={r.invalid} denied={r.denied} "
                              f"tok={r.prompt_tokens + r.completion_tokens} "
                              f"used={used}", flush=True)

    print(f"\nepisodes={done} calls_used={used} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
