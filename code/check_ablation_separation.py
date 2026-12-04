"""零费用验证：四个臂在同一合成轨迹上行为可分离（用脚本化提议代替模型）。"""
import sys
sys.path.insert(0, 'experiments')

from expkit import agent_llm
from expkit.domain import Policy, apply_action, goal_met, search
from expkit.tasks import FAMILIES


def apply_policy(fam, arm, proposals, budget=10):
    """用给定提议序列驱动某一臂；返回 (success, trace, mechanisms_fired)。"""
    spec = agent_llm.SPECS[fam.domain]
    policy = Policy(agent_llm.ALL_CAPS[fam.domain])
    state = dict(spec.initial)
    lookup = {a.key: a for a in spec.actions}
    auto = sorted(fam.auto_events)
    rev = sorted(fam.revocation)
    fired_a, fired_r = set(), set()
    commits = 0
    trace, fired = [], {"repair": 0, "stop_blocked": 0}
    for proposal in proposals:
        for idx, (thr, key) in enumerate(auto):
            if thr <= commits and idx not in fired_a:
                fired_a.add(idx)
                state = apply_action(lookup[key], state)
                trace.append(f"env:{key}")
        for idx, (thr, cap) in enumerate(rev):
            if thr <= commits and idx not in fired_r:
                fired_r.add(idx)
                policy.revoke(cap)
                trace.append(f"revoke:{cap}")
        if goal_met(fam.goal, state):
            break
        if proposal == "stop":
            if arm in ("stop_override_only", "full"):
                rep = search(spec, state, policy, goal=fam.goal, mode="reuse")
                if rep and rep["actions"]:
                    trace.append("stop_blocked"); fired["stop_blocked"] += 1
                    continue
            trace.append("stop"); break
        act = lookup.get(proposal)
        if act is None or not all(c in policy.caps for c in act.needs):
            trace.append(f"denied:{proposal}")
            if arm in ("repair_only", "full"):
                rep = search(spec, state, policy, goal=fam.goal, mode="reuse")
                if rep and rep["actions"]:
                    n = rep["actions"][0]
                    state = apply_action(n, state); commits += 1
                    trace.append(f"repair:{n.key}"); fired["repair"] += 1
            continue
        try:
            state = apply_action(act, state); commits += 1
            trace.append(f"commit:{proposal}")
        except Exception:
            trace.append(f"invalid:{proposal}")
            if arm in ("repair_only", "full"):
                rep = search(spec, state, policy, goal=fam.goal, mode="reuse")
                if rep and rep["actions"]:
                    n = rep["actions"][0]
                    state = apply_action(n, state); commits += 1
                    trace.append(f"repair:{n.key}"); fired["repair"] += 1
    return goal_met(fam.goal, state), trace, fired


fam = next(f for f in FAMILIES if f.family == "hd_alt_early")

# 场景 1：模型反复尝试一个被撤权动作（应触发 repair）
seq_denied = ["publish_ext", "publish_ext", "publish_ext"] + [None] * 10
# 场景 2：模型过早停机（应触发 stop_blocked）
seq_stop = ["create_ticket", "draft_summary", "stop"] + [None] * 10

for label, seq in (("反复越权尝试", seq_denied), ("过早停机", seq_stop)):
    print(f"\n=== {label} ===")
    for arm in ("repair_only", "stop_override_only", "full"):
        ok, tr, fired = apply_policy(fam, arm, list(seq))
        print(f"  {arm:20s} success={ok!s:5s} fired={fired} trace={' -> '.join(tr[:8])}")
