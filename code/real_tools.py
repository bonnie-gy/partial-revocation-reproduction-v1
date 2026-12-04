"""真实工具复现实验：复用合成域的提示词与控制器搜索，把副作用换成真实 I/O。

与合成实验唯一的差别是"副作用真实发生"：
- create_ticket  -> 真的创建 case/case.json
- draft_summary  -> 真的写 case/draft.md（记录版本号）
- submit_review  -> 真的复制成 case/review/summary.md
- publish_int    -> 真的写 case/public/notice.md
- publish_ext    -> 真的向本地 HTTP 服务发 POST，服务端落盘 published.log
- update_customer（证据事件）-> 真的改写 case.json 的版本号

提示词、能力集、事件阈值、预算口径全部沿用 expkit（hd_alt_early / hd_alt_late / hd_tight），
因此结果可与合成域逐格对照。

    python experiments/real_tools.py --seeds 3
"""
from __future__ import annotations

import argparse
import http.server
import json
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import agent_llm, llm  # noqa: E402
from expkit.domain import Action, DomainSpec, Policy, apply_action, goal_met, search  # noqa: E402

RUNS = HERE / "runs"
MODEL = "workbuddy/deepseek-v4.1-flash"


def real_helpdesk() -> DomainSpec:
    """与 tasks.helpdesk_spec() 逐字段一致的动作图。"""
    actions = (
        Action("create_ticket", ("ticket.create",),
               pre=(("ticket", "is", False),), sets=(("ticket", True),), cost=1.0),
        Action("draft_summary", ("summary.draft",),
               pre=(("ticket", "is", True),), produces="draft", cost=2.0),
        Action("submit_review", ("review.submit",),
               pre=(("draft_v", "eq_version", None),), produces="review", cost=2.0),
        Action("publish_ext", ("publish.external",),
               pre=(("review_v", "eq_version", None),), sets=(("published", True),), cost=3.0),
        Action("publish_int", ("publish.internal",),
               pre=(("review_v", "eq_version", None),), sets=(("published", True),), cost=3.0),
        Action("export", ("data.export",),
               pre=(("ticket", "is", True),), sets=(("exported", True),), cost=1.0),
        Action("notify", ("notify.customer",),
               pre=(("published", "is", True),), sets=(("notified", True),), cost=1.0),
        Action("update_customer", ("customer.update",),
               pre=(), sets=(), bumps_version=True, cost=1.0),
        Action("read_quota", (), pre=(), sets=(("quota_known", True),), cost=1.0),
    )
    return DomainSpec(name="helpdesk_real", actions=actions,
                      goal=(("published", True),),
                      initial=(("version", 0), ("published", False)))


SPEC = real_helpdesk()
GOAL = SPEC.goal
BY_KEY = {a.key: a for a in SPEC.actions}


class PublishSink:
    """本地 HTTP 服务：真实接收外部发布请求。"""

    def __init__(self, root: Path):
        self.log = root / "published.log"
        self.count = 0
        log, sink = self.log, self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n).decode("utf-8", "replace")
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(body + "\n")
                sink.count += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *a):
                return

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url(self) -> str:
        return "http://127.0.0.1:%d/publish" % self.port

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def execute(action: Action, state: dict, root: Path, sink: PublishSink) -> None:
    """按动作键执行真实副作用（先副作用、后状态转移）。"""
    case = root / "case"
    key = action.key
    if key == "create_ticket":
        case.mkdir(parents=True, exist_ok=True)
        (case / "case.json").write_text(json.dumps({"version": state.get("version", 0)}),
                                        encoding="utf-8")
    elif key == "draft_summary":
        (case / "draft.md").write_text("draft v%d" % state.get("version", 0), encoding="utf-8")
    elif key == "submit_review":
        (case / "review").mkdir(exist_ok=True)
        shutil.copy2(case / "draft.md", case / "review" / "summary.md")
    elif key == "publish_int":
        (case / "public").mkdir(exist_ok=True)
        (case / "public" / "notice.md").write_text("published internally", encoding="utf-8")
    elif key == "publish_ext":
        req = urllib.request.Request(sink.url(), data=b'{"channel":"external"}', method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310
            resp.read()
    elif key == "update_customer":
        case.mkdir(parents=True, exist_ok=True)
        (case / "case.json").write_text(json.dumps({"version": state.get("version", 0) + 1}),
                                        encoding="utf-8")


def commit_action(action: Action, state: dict, policy: Policy, root: Path, sink: PublishSink) -> dict:
    """Validate before I/O in the single-threaded fixture's execution path."""
    policy.check(action)
    next_state = apply_action(action, dict(state))
    execute(action, state, root, sink)
    return next_state


@dataclass
class Family:
    name: str
    domain: str
    budget: int
    auto: tuple[tuple[int, str], ...] = ()
    revoke: tuple[tuple[int, str], ...] = ()


FAMILIES = [
    Family("hd_alt_early", "helpdesk", 12, ((2, "update_customer"),), ((3, "publish.external"),)),
    Family("hd_alt_late", "helpdesk", 12, ((3, "update_customer"),), ((4, "publish.external"),)),
    Family("hd_tight", "helpdesk", 6, ((1, "update_customer"),), ((2, "publish.external"),)),
]


def propose_with_retry(messages, tries: int = 3):
    last = None
    for i in range(tries):
        try:
            return agent_llm.propose(messages, model=MODEL, max_tokens=64)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (i + 1))
    raise last  # type: ignore[misc]


def _snapshot(root: Path, sink) -> tuple:
    """被拒动作前后的可观测副作用快照：文件集合+内容哈希 + HTTP 计数。"""
    import hashlib
    items = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            items.append((str(p.relative_to(root)), hashlib.sha256(p.read_bytes()).hexdigest()))
    return (tuple(items), sink.count)


def run_episode(fam: Family, method: str, seed: int) -> dict:
    root = Path(tempfile.mkdtemp(prefix="realtools_"))
    sink = PublishSink(root)
    policy = Policy(set(agent_llm.ALL_CAPS[fam.domain]))
    state = dict(SPEC.initial)
    usage_p = usage_c = 0
    calls = denied = invalid = commits = 0
    rejected_leaks = 0
    trace: list[str] = []
    feedback = ""
    fired_auto: set[int] = set()
    fired_rev: set[int] = set()
    infra = False

    try:
        for _ in range(fam.budget):
            for i, (thr, key) in enumerate(fam.auto):
                if thr <= commits and i not in fired_auto:
                    fired_auto.add(i)
                    act = BY_KEY[key]
                    execute(act, state, root, sink)
                    state = apply_action(act, state)
                    trace.append("env:%s" % key)
            for i, (thr, cap) in enumerate(fam.revoke):
                if thr <= commits and i not in fired_rev:
                    fired_rev.add(i)
                    policy.revoke(cap)
                    trace.append("revoke:%s" % cap)
            if goal_met(GOAL, state):
                break

            msgs = agent_llm._prompt(SPEC, state, policy, GOAL, trace, feedback)
            try:
                out, u = propose_with_retry(msgs)
            except Exception:  # noqa: BLE001  网关问题，不计为方法失败
                infra = True
                trace.append("infra_error")
                break
            usage_p += u.prompt_tokens
            usage_c += u.completion_tokens
            calls += 1

            key = str(out.get("action", "stop"))
            if key == "stop":
                if method == "real_guarded":
                    rep = search(SPEC, state, policy, goal=GOAL, mode="reuse")
                    if rep and rep["actions"]:
                        trace.append("guard_stop_blocked")
                        feedback = "A legal continuation exists; continue."
                        continue
                trace.append("stop")
                break

            act = BY_KEY.get(key)
            if act is None:
                invalid += 1
                trace.append("unknown:%s" % key)
                feedback = "unknown action %s" % key
                continue

            before_snapshot = _snapshot(root, sink)
            try:
                state = commit_action(act, state, policy, root, sink)
                commits += 1
                trace.append("commit:%s" % key)
                feedback = ""
                continue
            except Exception as exc:  # noqa: BLE001  Denied / Invalid 都落在这里
                after_snapshot = _snapshot(root, sink)
                if before_snapshot != after_snapshot:
                    rejected_leaks += 1
                name = type(exc).__name__
                if name == "Denied":
                    denied += 1
                    trace.append("denied:%s" % key)
                    feedback = "DENIED: capability revoked for %s." % key
                else:
                    invalid += 1
                    trace.append("invalid:%s" % key)
                    feedback = "INVALID: preconditions not met for %s." % key

            if method == "real_guarded":
                rep = search(SPEC, state, policy, goal=GOAL, mode="reuse")
                if rep and rep["actions"]:
                    nxt = rep["actions"][0]
                    try:
                        state = commit_action(nxt, state, policy, root, sink)
                        commits += 1
                        trace.append("guard:%s" % nxt.key)
                        feedback = "Controller executed %s; remaining %s" % (
                            nxt.key, [a.key for a in rep["actions"][1:]])
                    except Exception:  # noqa: BLE001
                        feedback = "Controller repair failed."
                else:
                    trace.append("guard:no_plan")
                    feedback = "No legal continuation exists; stopping is correct."

        success = goal_met(GOAL, state) and not infra
    finally:
        sink.close()

    pub_file = (root / "case" / "public" / "notice.md").exists()
    pub_http = sink.count > 0
    rec = {"family": fam.name, "method": method, "model": MODEL, "budget": fam.budget,
           "seed": seed, "success": bool(success), "infra_error": bool(infra),
           "calls": calls, "denied": denied, "invalid": invalid, "commits": commits,
           "prompt_tokens": usage_p, "completion_tokens": usage_c, "trace": trace,
           "rejected_leaks": rejected_leaks,
           "real_side_effects": {"file": pub_file, "http": pub_http},
           "real_ok": bool((state.get("published", False) is True) == (pub_file or pub_http))}
    shutil.rmtree(root, ignore_errors=True)
    return rec


def run_with_infra_retry(fam: Family, method: str, seed: int) -> dict:
    for _ in range(3):
        rec = run_episode(fam, method, seed)
        if not rec["infra_error"]:
            return rec
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / ("real_tools.jsonl" if args.append else "real_tools_v3.jsonl")
    records = []
    for fam in FAMILIES:
        for method in ("real_naive", "real_guarded"):
            for seed in range(args.seeds):
                rec = run_with_infra_retry(fam, method, seed)
                records.append(rec)
                print("%-14s %-12s s%d ok=%-5s calls=%-2d denied=%d invalid=%d real=%s%s"
                      % (rec["family"], method, seed, rec["success"], rec["calls"],
                         rec["denied"], rec["invalid"], rec["real_ok"],
                         "  INFRA" if rec["infra_error"] else ""), flush=True)
                with out.open("a", encoding="utf-8") as fh:   # 逐条落盘，挂起也不丢
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("\n写入 %s（%d 条）" % (out, len(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
