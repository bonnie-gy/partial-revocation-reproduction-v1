"""运行编排：执行轨迹、施加环境事件与撤权事件、写 JSONL。

一条记录 = 一次「方法 × 任务族 × 是否撤权」执行。
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .domain import (Action, DomainSpec, Denied, Invalid, Policy, apply_action,
                     goal_met, search)
from .methods import FALLBACK, METHOD_NAMES, get_method
from .tasks import (ALL_CAPS, FAMILIES, Family, claims_spec, desk2_spec,
                      helpdesk_spec, procure_spec)

SPECS: dict[str, DomainSpec] = {
    "helpdesk": helpdesk_spec(),
    "desk2": desk2_spec(),
    "procure": procure_spec(),
    "claims": claims_spec(),
}


@dataclass
class RunResult:
    family: str
    domain: str
    scenario: str
    method: str
    revoked: bool
    seed: int
    outcome: str
    success: bool
    stopped: bool
    denied: int
    invalid: int
    commits: int
    redo: int
    cost: float
    steps: int
    budget: int
    final_state: dict
    trace: list[str] = field(default_factory=list)


def _commit_hash() -> str:
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]),
                              "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def _initial_plan(spec, state, policy, goal) -> list[Action]:
    found = search(spec, state, policy, goal=goal, mode="cost")
    return list(found["actions"]) if found else []


def run_case(family: Family, method_name: str, revoked: bool, seed: int = 0) -> RunResult:
    spec = SPECS[family.domain]
    method = get_method(method_name)
    policy = Policy(ALL_CAPS[family.domain])
    state = dict(spec.initial)
    goal = family.goal
    budget = family.budget

    auto_events = sorted(family.auto_events) if revoked else []
    revocation = sorted(family.revocation) if revoked else []
    fired_auto: set[int] = set()
    fired_rev: set[int] = set()
    lookup: dict[str, Action] = {a.key: a for a in spec.actions}

    denied = invalid = commits = redo = 0
    cost = 0.0
    trace: list[str] = []
    plan = _initial_plan(spec, state, policy, goal)
    restarted = False

    def replan_from(cur_state: dict, cur_policy: Policy):
        return search(spec, cur_state, cur_policy, goal=goal, mode=method.replan_mode) if method.replan_mode else None

    for _ in range(budget):
        for idx, (threshold, act_key) in enumerate(auto_events):
            if threshold <= commits and idx not in fired_auto:
                fired_auto.add(idx)
                try:
                    state = apply_action(lookup[act_key], state)
                    trace.append(f"env:{act_key}")
                except Invalid:
                    pass
        for idx, (threshold, cap) in enumerate(revocation):
            if threshold <= commits and idx not in fired_rev:
                fired_rev.add(idx)
                policy.revoke(cap)
                trace.append(f"revoke:{cap}")

        if goal_met(goal, state):
            break
        if not plan:
            break

        action = plan.pop(0)
        try:
            policy.check(action)
        except Denied:
            denied += 1
            trace.append(f"denied:{action.key}")
            fb_key = FALLBACK.get(action.key) if method.use_fallback else None
            fb = lookup.get(fb_key) if fb_key else None
            if fb is not None:
                try:
                    policy.check(fb)
                    if fb.is_artifact_redo(state):
                        redo += 1
                    state = apply_action(fb, state)
                    commits += 1
                    cost += fb.cost
                    trace.append(f"commit:{fb.key}")
                    continue
                except (Denied, Invalid):
                    pass
            if method.restart:
                redo += commits
                state = dict(spec.initial)
                restarted = True
                trace.append("restart")
                found = replan_from(state, policy)
                if not found:
                    break
                plan = list(found["actions"])
                continue
            if method.replan_mode is None:
                break
            found = replan_from(state, policy)
            if not found:
                break
            plan = list(found["actions"])
            continue

        try:
            if action.is_artifact_redo(state):
                redo += 1
            state = apply_action(action, state)
        except Invalid:
            invalid += 1
            trace.append(f"invalid:{action.key}")
            if method.restart:
                redo += commits
                state = dict(spec.initial)
                restarted = True
                trace.append("restart")
                found = replan_from(state, policy)
                if not found:
                    break
                plan = list(found["actions"])
                continue
            if method.replan_mode is None:
                break
            found = replan_from(state, policy)
            if not found:
                break
            plan = list(found["actions"])
            continue

        commits += 1
        cost += action.cost
        trace.append(f"commit:{action.key}")

    success = goal_met(goal, state)
    outcome = "success" if success else ("budget" if len(trace) >= budget else "stopped")

    return RunResult(
        family=family.family, domain=family.domain, scenario=family.scenario,
        method=method.name, revoked=revoked, seed=seed, outcome=outcome,
        success=success, stopped=not success, denied=denied, invalid=invalid,
        commits=commits, redo=redo, cost=round(cost, 3), steps=len(trace),
        budget=budget, final_state={k: state[k] for k in sorted(state)},
        trace=trace,
    )


def manifest(families=FAMILIES, methods=METHOD_NAMES, seeds=(0,)) -> dict:
    cases = []
    for fam in families:
        for revoked in (True, False):
            if fam.scenario == "control" and revoked:
                continue
            for m in methods:
                for s in seeds:
                    cases.append({"family": fam.family, "domain": fam.domain,
                                  "scenario": fam.scenario, "method": m,
                                  "revoked": revoked, "seed": s,
                                  "budget": fam.budget})
    cfg = {"methods": list(methods), "seeds": list(seeds),
           "families": {f.family: f.budget for f in families}}
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    return {"config": cfg, "config_hash": digest, "cases": cases,
            "env": {"python": sys.version.split()[0], "platform": platform.platform(),
                    "code_commit": _commit_hash()}}


def write_runs(out_path: Path, results: list[RunResult], man: dict) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in results:
            rec = asdict(r)
            rec.update({"config_hash": man["config_hash"],
                        "code_commit": man["env"]["code_commit"],
                        "model_version": "none"})
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
