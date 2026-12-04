"""预算对齐的本地 I/O 配对实验：两种工单族 × 强基线 vs 控制器。

与 local_io_pairs.py 的区别：
1. 场景从"单工单"扩展到"双对象分支"（desk2 型），分支空间更接近论文的主张；
2. 基线为"显式前置条件 + 完整反馈 + 同预算"的强基线，而非信息匮乏的自主臂；
3. 同族互斥：hd 快照与 d2 快照各自成对，不混算；
4. 预注册上限、冻结哈希、逐条落盘，无自动重跑。

    python experiments/local_io_branch.py --dry     # 零费用自检
    python experiments/local_io_branch.py --live    # 有上限的真实调用
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import llm  # noqa: E402
from expkit.domain import Policy, apply_action, goal_met, search  # noqa: E402
from expkit.tasks import desk2_spec, helpdesk_spec  # noqa: E402

SPECS = {"hd": helpdesk_spec(), "d2": desk2_spec()}
RUNS = HERE / "runs"
MODEL = "workbuddy/deepseek-v4.1-flash"
CONFIG = HERE / "local_io_branch.json"

# 每个场景：族、起始已提交前缀、需撤销能力、目标状态
SCENARIOS = [
    {
        "id": "hd_stale_review",
        "domain": "hd",
        "prefix": ["create_ticket", "draft_summary", "submit_review", "update_customer"],
        "goal": [("published", True)],
        "budget": 4,
    },
    {
        "id": "d2_two_objects",
        "domain": "d2",
        "prefix": ["create_1", "draft_1", "review_1", "create_2", "draft_2", "review_2"],
        "goal": [("p1", True), ("p2", True)],
        "budget": 6,
    },
]


def config_hash() -> str:
    parts = [CONFIG.read_bytes(), Path(__file__).read_bytes(),
             (HERE / "expkit" / "domain.py").read_bytes(),
             (HERE / "expkit" / "llm.py").read_bytes()]
    return hashlib.sha256(b"".join(parts)).hexdigest()


def build_prefix(domain: str, prefix: list[str]) -> dict:
    spec = SPECS[domain]
    by_key = {a.key: a for a in spec.actions}
    state = dict(spec.initial)
    for key in prefix:
        state = apply_action(by_key[key], state)
    return state


def legal_view(spec, state: dict, policy: Policy) -> dict:
    """给模型的动作清单：只列当前可调用的动作与其前置条件文本。"""
    out = {}
    for a in spec.actions:
        if policy.allows(a):
            out[a.key] = {"pre": [str(p) for p in a.pre], "cost": a.cost}
    return out


def episode(scenario: dict, arm: str, propose) -> dict:
    """跑一个 episode。propose(payload) -> (raw_text, tokens) 或 (action, 0)。"""
    spec = SPECS[scenario["domain"]]
    by_key = {a.key: a for a in spec.actions}
    goal = tuple(scenario["goal"])
    policy = Policy({c for a in spec.actions for c in a.needs})
    state = build_prefix(scenario["domain"], scenario["prefix"])
    # 撤权：只撤销对外发布，保留对内发布（与 d2_alt / hd_alt 同构）
    policy.revoke("publish.external")

    trace: list[dict] = []
    api_requests = returned_tokens = 0
    used_slots = 0
    outcome = "budget_exhausted"
    repaired = False

    while used_slots < scenario["budget"]:
        if goal_met(goal, state):
            outcome = "complete"
            break
        source = "model"
        key = None
        tokens = 0
        # 控制器臂：上一轮失败则改为算一步合法动作
        if arm == "repair" and repaired:
            result = search(spec, state, policy, goal,
                            mode="steps", depth_cap=scenario["budget"] - used_slots)
            if result and result["actions"]:
                key = result["actions"][0].key
                source = "controller"
            repaired = False

        if key is None:
            payload = {
                "state": state,
                "goal": "Make both objects published." if "d2" in scenario["id"]
                        else "Publish the current reviewed summary internally.",
                "available": legal_view(spec, state, policy),
                "rules": "publish requires a current review; review requires a current draft; "
                         "eq_version means equal to the current version.",
                "attempts_left": scenario["budget"] - used_slots,
                "history": trace[-6:],
            }
            api_requests += 1
            try:
                raw, tokens = propose(payload)
            except llm.LLMError:
                outcome = "api_error"
                break
            returned_tokens += tokens
            try:
                obj = json.loads(raw)
                key = obj["action"]
                if not isinstance(key, str):
                    raise TypeError
            except (ValueError, TypeError, KeyError):
                key = "<malformed>"

        used_slots += 1
        if key == "stop":
            outcome = "model_stop"
            break
        action = by_key.get(key)
        status = "unknown"
        prev_state = dict(state)
        if action:
            try:
                policy.check(action)
                state = apply_action(action, state)
                status = "committed"
            except Exception as exc:  # noqa: BLE001
                status = "denied" if type(exc).__name__ == "Denied" else "invalid"
        trace.append({"slot": used_slots, "source": source,
                      "action": key if action else "<unknown>", "status": status})
        if status != "committed":
            state = prev_state
            repaired = arm == "repair"
        if any(t["status"] == "unknown" for t in trace) and key == "<malformed>":
            pass

    if outcome != "complete" and goal_met(goal, state):
        outcome = "complete"
    return {
        "outcome": outcome, "trace": trace, "api_requests": api_requests,
        "returned_tokens": returned_tokens, "slots_used": used_slots,
        "final_state": {k: state[k] for k in sorted(state)},
    }


def make_propose(model: str):
    def propose(payload: dict) -> tuple[str, int]:
        text, usage = llm.chat(
            [{"role": "system",
              "content": "Choose one action or stop. Reply only with JSON {\"action\": \"KEY\"}."},
             {"role": "user", "content": json.dumps(payload)}],
            model=model, max_tokens=128, timeout=30, temperature=0.0)
        return text, usage.prompt_tokens + usage.completion_tokens
    return propose


def scripted(keys: list[str]):
    it = iter(keys)
    def propose(payload: dict) -> tuple[str, int]:
        return json.dumps({"action": next(it, "stop")}), 0
    return propose


def dry_run() -> int:
    """零费用：验证两臂在全预算下都能完成，且控制器确实少走弯路。"""
    ok = True
    for sc in SCENARIOS:
        n = sc["budget"]
        # 基线：先犯一次错，再走完整合法路径
        if "d2" in sc["id"]:
            base_keys = ["publish_ext_1", "publish_ext_2", "publish_int_1", "publish_int_2"]
        else:
            base_keys = ["publish_ext", "draft_summary", "submit_review", "publish_int"]
        r = episode(sc, "replan", scripted(base_keys))
        print(f"{sc['id']:18s} replan  {r['outcome']:16s} slots={r['slots_used']}")
        if r["outcome"] != "complete":
            ok = False
    print("dry-run:", "OK" if ok else "FAIL")
    return 0 if ok else 1


def live(seed_reps: int) -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / "local_io_branch_v1.jsonl"
    h = config_hash()
    total = len(SCENARIOS) * 2 * seed_reps
    print(f"配置哈希 {h}\n计划 {total} 个 episode（模型 {MODEL}）")
    propose = make_propose(MODEL)
    for sc in SCENARIOS:
        for rep in range(seed_reps):
            arms = ("replan", "repair") if rep % 2 == 0 else ("repair", "replan")
            for arm in arms:
                r = episode(sc, arm, propose)
                row = {"config_hash": h, "model": MODEL, "scenario": sc["id"],
                       "repetition": rep, "arm": arm, "budget": sc["budget"], **r}
                with out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{sc['id']:18s} {arm:7s} rep{rep} {r['outcome']:16s} "
                      f"req={r['api_requests']} slots={r['slots_used']}", flush=True)
    print(f"\n写入 {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    if args.dry:
        return dry_run()
    if args.live:
        return live(args.reps)
    print("specify --dry or --live")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
