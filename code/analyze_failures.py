"""把 LLM 轨迹按失败模式分类（精修版）。

关键区分：非法动作发生在**任何提交之前**，与发生在**环境版本变更之后**，是两种不同的失败：
- precondition_order ：还没建单就发布 / 还没草稿就评审 —— 顺序与前置条件理解错误
- stale_after_update ：客户资料更新使产物过期后，模型仍拿旧产物操作 —— 状态新鲜度缺失
- denied_path        ：撤权后再调同一动作（本批实验中为 0）

    python experiments/analyze_failures.py
"""
from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def classify(r: dict) -> str:
    if r["success"]:
        return "success"
    if r["family"] == "hd_no_path":
        return "no_path_stop"
    trace = r.get("trace") or []
    commits_seen = 0
    env_seen = False
    for ev in trace:
        if ev.startswith("commit:") or ev.startswith("guard:"):
            commits_seen += 1
        elif ev.startswith("env:"):
            env_seen = True
        elif ev.startswith("invalid:"):
            if commits_seen == 0:
                return "precondition_order"
            return "stale_after_update" if env_seen else "invalid_other"
        elif ev.startswith("unknown:"):
            return "unknown_action"
        elif ev.startswith("denied:"):
            return "denied_path"
    if trace and trace[-1] == "stop":
        return "premature_stop"
    return "budget_exhausted"


CATS = ["success", "no_path_stop", "precondition_order", "stale_after_update",
        "invalid_other", "unknown_action", "denied_path", "premature_stop",
        "budget_exhausted"]


def main() -> int:
    rows = []
    for path in sorted(glob.glob(str(RUNS / "llm_*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r.setdefault("trace", [])
                    r.setdefault("calls", 0)
                    rows.append(r)
    if not rows:
        print("no records")
        return 1

    per = defaultdict(Counter)
    for r in rows:
        per[r["method"]][classify(r)] += 1

    print(f"{'method':20s} " + " ".join(f"{c[:14]:>15}" for c in CATS) + f" {'n':>5}")
    for method, c in sorted(per.items()):
        print(f"{method:20s} " + " ".join(f"{c.get(k, 0):>15}" for k in CATS)
              + f" {sum(c.values()):>5}")

    print("\n两类失败的典型轨迹：")
    shown = {"precondition_order": 0, "stale_after_update": 0}
    for r in rows:
        cat = classify(r)
        if cat in shown and shown[cat] < 3:
            shown[cat] += 1
            print(f"  [{cat}] {r['model']:26s} {r['family']:12s} {r['method']:11s} "
                  f"{' -> '.join(r['trace'][:9])}")

    print("\n非法动作频次：")
    cnt = Counter()
    for r in rows:
        for e in r["trace"]:
            if e.startswith("invalid:") or e.startswith("unknown:"):
                cnt[e.split(":", 1)[1]] += 1
    for k, v in cnt.most_common(8):
        print(f"  {k:22s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
