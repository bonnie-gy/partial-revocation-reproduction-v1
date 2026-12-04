"""恢复点 + 消融：把"控制器"拆成两个可分离的机制。

原 llm_guarded 同时做了两件事：
  (a) repair  —— 模型给出无效动作后，控制器替它补一步合法动作；
  (b) stop_override —— 模型想停机时，控制器若发现仍有可行续行则否决停机。

本模块提供四个臂，用同一 LLM、同一提示词、同一预算，逐机制分离：
  A0 naive                 —— 都不做（现有 llm_naive）
  A1 repair_only           —— 只在失败后修复，尊重模型停机
  A2 stop_override_only    —— 只否决过早停机，不做修复
  A3 full（现有 llm_guarded）—— 两者都做

    python experiments/ablation_repair_vs_stop.py --dry     # 零费用自检
    python experiments/ablation_repair_vs_stop.py --live    # 真实调用
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import agent_llm  # noqa: E402
from expkit.domain import (Policy, apply_action, goal_met, search)  # noqa: E402
from expkit.tasks import FAMILIES  # noqa: E402

RUNS = HERE / "runs"
MODEL = "workbuddy/deepseek-v4.1-flash"

ARMS = ("repair_only", "stop_override_only", "full")


def run_ablation(family, arm: str, model: str, max_calls: int) -> dict:
    """复制 expkit.run_llm_case 的控制流，按 arm 开关两个机制。"""
    spec = agent_llm.SPECS[family.domain]
    policy = Policy(agent_llm.ALL_CAPS[family.domain])
    state = dict(spec.initial)
    goal = family.goal
    lookup = {a.key: a for a in spec.actions}
    auto_events = sorted(family.auto_events)
    revocation = sorted(family.revocation)
    fired_auto, fired_rev = set(), set()

    usage = agent_llm.Usage()
    calls = denied = invalid = commits = 0
    trace: list[str] = []
    feedback = ""
    infra = False

    for _ in range(max_calls):
        for idx, (thr, key) in enumerate(auto_events):
            if thr <= commits and idx not in fired_auto:
                fired_auto.add(idx)
                try:
                    state = apply_action(lookup[key], state)
                    trace.append(f"env:{key}")
                except Exception:  # noqa: BLE001
                    pass
        for idx, (thr, cap) in enumerate(revocation):
            if thr <= commits and idx not in fired_rev:
                fired_rev.add(idx)
                policy.revoke(cap)
                trace.append(f"revoke:{cap}")
        if goal_met(goal, state):
            break

        msgs = agent_llm._prompt(spec, state, policy, goal, trace, feedback)
        try:
            raw, u = None, None
            for attempt in range(3):
                try:
                    raw, u = agent_llm.propose(msgs, model=model, max_tokens=64)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(1.5 * (attempt + 1))
            if raw is None:
                infra = True
                trace.append("infra_error")
                break
            usage.add(u)
        except Exception:  # noqa: BLE001
            infra = True
            trace.append("infra_error")
            break
        calls += 1
        key = str(raw.get("action", "stop"))

        if key == "stop":
            # 仅在 stop_override 机制打开时否决停机
            if arm in ("stop_override_only", "full"):
                rep = search(spec, state, policy, goal=goal, mode="reuse")
                if rep and rep["actions"]:
                    trace.append("stop_blocked")
                    feedback = "A legal continuation exists; continue."
                    continue
            trace.append("stop")
            break

        action = lookup.get(key)
        if action is None:
            invalid += 1
            feedback = f"unknown action {key}"
            trace.append(f"unknown:{key}")
            continue

        try:
            policy.check(action)
            nxt = apply_action(action, dict(state))
            state = nxt
            commits += 1
            trace.append(f"commit:{key}")
            feedback = ""
            continue
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__
            if name == "Denied":
                denied += 1
                trace.append(f"denied:{key}")
                feedback = f"DENIED: capability revoked for {key}."
            else:
                invalid += 1
                trace.append(f"invalid:{key}")
                feedback = f"INVALID: preconditions not met for {key}."

        # 仅在 repair 机制打开时修复
        if arm in ("repair_only", "full"):
            rep = search(spec, state, policy, goal=goal, mode="reuse")
            if rep and rep["actions"]:
                cand = rep["actions"][0]
                try:
                    policy.check(cand)
                    state = apply_action(cand, state)
                    commits += 1
                    trace.append(f"repair:{cand.key}")
                except Exception:  # noqa: BLE001
                    pass

    success = goal_met(goal, state) and not infra
    return {
        "family": family.family, "domain": family.domain, "arm": arm,
        "model": model, "budget": max_calls, "success": success,
        "infra_error": infra, "calls": calls, "denied": denied,
        "invalid": invalid, "commits": commits,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "trace": trace,
    }


def config_hash() -> str:
    h = hashlib.sha256()
    for f in ("ablation_repair_vs_stop.py", "expkit/agent_llm.py", "expkit/domain.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--families", default="hd_alt_early,hd_alt_late,d2_alt")
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    wanted = set(args.families.split(","))
    fams = [f for f in FAMILIES if f.family in wanted]
    if not fams:
        print("no families matched"); return 2

    print(f"arms={ARMS} families={[f.family for f in fams]} reps={args.reps} "
          f"budget={args.budget} hash={config_hash()}")
    print(f"预计模型请求上限 ≈ {len(fams) * len(ARMS) * args.reps * args.budget}")

    if args.dry:
        print("\n[dry] 仅打印计划，不调用模型")
        for f in fams:
            for arm in ARMS:
                print(f"  {f.family:14s} {arm}")
        return 0

    if not args.live:
        print("specify --dry or --live"); return 2

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / "ablation_repair_vs_stop.jsonl"
    h = config_hash()
    for fam in fams:
        for arm in ARMS:
            for rep in range(args.reps):
                rec = run_ablation(fam, arm, MODEL, args.budget)
                rec.update(config_hash=h, rep=rep)
                with out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{fam.family:14s} {arm:18s} rep{rep} "
                      f"{'OK' if rec['success'] else 'fail':4s} "
                      f"calls={rec['calls']:2d} inv={rec['invalid']:2d} "
                      f"repair={sum(1 for t in rec['trace'] if t.startswith('repair:'))} "
                      f"blocked={sum(1 for t in rec['trace'] if t=='stop_blocked')}",
                      flush=True)
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
