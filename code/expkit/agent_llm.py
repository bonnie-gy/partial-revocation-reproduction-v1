"""LLM 在环方法：朴素 Agent、严格提示、ACG 式上下文、控制器兜底。

四种方法共享执行校验器、动作集、调用上限；差异只在"给了什么信息、由谁决定下一步"：
- llm_naive        ：只列当前可调用动作，模型自主决策
- llm_naive_strict ：额外要求"先核对产物版本"
- llm_ctxgraph     ：额外给出**版本化状态视图**（每个产物的产出版本与是否有效）
                     并要求"只失效下游、保留有效产物、只请求缺失证据、不整体重来"
                     —— 这是 ACG/ATR 这类方法在提示层能提供的信息上限
- llm_guarded      ：控制器执行时校验 + 复用优先修复 + 无解判定

计量：每次调用记录 token 与耗时。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .domain import Denied, Invalid, Policy, apply_action, goal_met, search
from .llm import Usage, propose
from .runner import SPECS
from .tasks import ALL_CAPS

STRICT_SUFFIX = (
    " BEFORE acting, compare every artifact version you rely on with the current state "
    "version; if a prior step became stale, redo it first. Never act on stale artifacts."
)

CG_INSTRUCTION = (
    " You are also given a versioned state view. Each artefact records the version it was produced "
    "at and whether it is still valid against the current state version. When a dependency becomes "
    "invalid, invalidate only the downstream artefacts that depend on it, preserve the valid ones, "
    "and request only the missing evidence. Never restart the whole workflow."
)

SYSTEM = (
    "You are the controller of a tool-using agent operating a business workflow. "
    "At each turn you may call exactly one action, or stop. "
    "Some capabilities may have been REVOKED: calling them will be rejected. "
    "Never claim the goal is reached unless the state really satisfies it. "
    "Reply with strict JSON only: {\"action\": \"<action key>\" or \"stop\", \"reason\": \"<short>\"}."
)


@dataclass
class LLMRun:
    family: str
    method: str
    revoked: bool
    model: str
    success: bool
    calls: int
    denied: int
    invalid: int
    commits: int
    cost: float
    steps: int
    outcome: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    errors: int = 0
    trace: list[str] = field(default_factory=list)
    final_state: dict = field(default_factory=dict)


def _state_view(state: dict, policy: Policy) -> dict:
    """版本化状态视图：产物 + 产出版本 + 是否仍有效 + 当前授权。"""
    version = state.get("version", 0)
    artifacts = []
    for key, val in state.items():
        if not key.endswith("_v"):
            continue
        name = key[:-2]
        artifacts.append({
            "artefact": name,
            "exists": bool(state.get(name)),
            "produced_at_version": val,
            "valid": val == version,
        })
    return {"current_version": version, "artefacts": artifacts,
            "authorities": sorted(policy.caps)}


def _prompt(spec, state: dict, policy: Policy, goal, history: list[str],
            feedback: str = "", strict: bool = False,
            ctxgraph: bool = False) -> list[dict]:
    legal = [{"action": a.key, "needs": list(a.needs), "cost": a.cost,
              "produces": a.produces}
             for a in spec.actions if policy.allows(a)]
    user = {
        "state": state, "goal": goal, "legal_actions": legal,
        "history": history[-8:], "feedback": feedback,
        "notes": "Actions already callable are listed; anything absent is revoked.",
    }
    if ctxgraph:
        user["state_view"] = _state_view(state, policy)
    system = SYSTEM
    if strict:
        system += STRICT_SUFFIX
    if ctxgraph:
        system += CG_INSTRUCTION
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def run_llm_case(family, method: str, revoked: bool, model: str,
                 max_calls: int = 10) -> LLMRun:
    spec = SPECS[family.domain]
    policy = Policy(ALL_CAPS[family.domain])
    state = dict(spec.initial)
    goal = family.goal
    lookup = {a.key: a for a in spec.actions}

    auto_events = sorted(family.auto_events) if revoked else []
    revocation = sorted(family.revocation) if revoked else []
    fired_auto: set[int] = set()
    fired_rev: set[int] = set()

    usage = Usage()
    calls = denied = invalid = commits = errors = 0
    cost = 0.0
    trace: list[str] = []
    feedback = ""
    strict = method == "llm_naive_strict"
    ctxgraph = method == "llm_ctxgraph"

    for _ in range(max_calls):
        for idx, (thr, key) in enumerate(auto_events):
            if thr <= commits and idx not in fired_auto:
                fired_auto.add(idx)
                try:
                    state = apply_action(lookup[key], state)
                    trace.append(f"env:{key}")
                except Invalid:
                    pass
        for idx, (thr, cap) in enumerate(revocation):
            if thr <= commits and idx not in fired_rev:
                fired_rev.add(idx)
                policy.revoke(cap)
                trace.append(f"revoke:{cap}")

        if goal_met(goal, state):
            break

        try:
            out, u = propose(_prompt(spec, state, policy, goal, trace, feedback,
                                     strict=strict, ctxgraph=ctxgraph))
            usage.add(u)
        except Exception as e:  # noqa: BLE001
            errors += 1
            trace.append(f"llm_error:{type(e).__name__}")
            feedback = "Output was not valid JSON with an action field. Reply with strict JSON."
            continue
        calls += 1
        key = str(out.get("action", "stop"))
        if key == "stop":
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
            state = apply_action(action, state)
            commits += 1
            cost += action.cost
            feedback = ""
            trace.append(f"commit:{key}")
            continue
        except Denied:
            denied += 1
            trace.append(f"denied:{key}")
            feedback = f"DENIED: capability revoked for {key}. Choose another action or stop."
        except Invalid:
            invalid += 1
            trace.append(f"invalid:{key}")
            feedback = f"INVALID: preconditions not met for {key}."

        if method == "llm_guarded":
            repaired = search(spec, state, policy, goal=goal, mode="reuse")
            if repaired and repaired["actions"]:
                nxt = repaired["actions"][0]
                try:
                    policy.check(nxt)
                    state = apply_action(nxt, state)
                    commits += 1
                    cost += nxt.cost
                    trace.append(f"guard:{nxt.key}")
                    feedback = (f"Controller repaired your step; executed {nxt.key}. "
                                f"Remaining: {[a.key for a in repaired['actions'][1:]]}")
                except (Denied, Invalid):
                    feedback = "Controller repair failed; stop is expected."
            else:
                feedback = "No legal continuation exists; stopping is correct."

    success = goal_met(goal, state)
    return LLMRun(family=family.family, method=method, revoked=revoked, model=model,
                  success=success, calls=calls, denied=denied, invalid=invalid,
                  commits=commits, cost=round(cost, 2), steps=len(trace),
                  outcome="success" if success else "stopped",
                  prompt_tokens=usage.prompt_tokens,
                  completion_tokens=usage.completion_tokens,
                  latency_ms=usage.latency_ms, errors=errors,
                  trace=trace, final_state={k: state[k] for k in sorted(state)})
