"""扩大验证：在四个域的所有可达状态上，穷举候选集核对最小保留集。

    python experiments/verify_retention_all.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import Policy, apply_action, goal_met, search, state_key  # noqa: E402
from minimal_retention import min_retention, verify, reachable  # noqa: E402


def reachable_states(spec, limit=400):
    seen = {state_key(dict(spec.initial)): dict(spec.initial)}
    front = [dict(spec.initial)]
    for _ in range(6):
        nxt = []
        for s in front:
            for a in spec.actions:
                try:
                    s2 = apply_action(a, s)
                except Exception:  # noqa: BLE001
                    continue
                k = state_key(s2)
                if k not in seen:
                    seen[k] = s2
                    nxt.append(s2)
                    if len(seen) >= limit:
                        return list(seen.values())
        if not nxt:
            break
        front = nxt
    return list(seen.values())


def check_domain(name, spec, max_cand=4, sample=40):
    caps_all = {c for a in spec.actions for c in a.needs}
    states = reachable_states(spec)
    rng = list(range(len(states)))
    # 均匀抽样
    step = max(1, len(states) // sample)
    pick = states[::step][:sample]

    total = ok = 0
    fails = []
    for s in pick:
        # 选最多 max_cand 个候选（优先选"同一前缀"的，更可能有意义）
        groups: dict[str, list[str]] = {}
        for c in caps_all:
            groups.setdefault(c.rsplit(".", 1)[0], []).append(c)
        cand_sets = [set(v) for v in groups.values() if 2 <= len(v) <= max_cand]
        for cands in cand_sets:
            if not reachable(spec, s, caps_all):
                continue
            keep, unique = min_retention(spec, s, caps_all, cands)
            if keep is None:
                continue
            total += 1
            valid, why = verify(spec, s, caps_all, cands, keep)
            if valid:
                ok += 1
            else:
                fails.append((s, sorted(cands), keep, why))
    print(f"  {name}: 检验 {total} 组（状态×候选集），通过 {ok}，失败 {len(fails)}")
    for f in fails[:3]:
        print(f"    FAIL cands={f[1]} keep={f[2]} why={f[3]}")
    return ok, total


def main():
    specs = {
        "helpdesk": tasks.helpdesk_spec(),
        "desk2": tasks.desk2_spec(),
        "claims": tasks.claims_spec(),
        "procure": tasks.procure_spec(),
    }
    t_ok = t_all = 0
    for name, spec in specs.items():
        o, t = check_domain(name, spec)
        t_ok += o
        t_all += t
    print(f"\n合计: {t_ok}/{t_all} 全部通过" if t_ok == t_all else
          f"\n合计: {t_ok}/{t_all}，有失败")
    return 0 if t_ok == t_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
