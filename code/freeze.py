"""协议冻结：把实验配置写成机器可读快照并计算哈希。

冻结后，任何"改族 / 改 cap / 改 seed / 改分析方法"都必须进偏差日志；
本脚本只做记录与校验，不改动任何运行结果。

    python experiments/freeze.py            # 生成/覆盖 protocol.json 并校验已有记录
    python experiments/freeze.py --check    # 只校验，不覆盖
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

PROTOCOL = {
    "version": "1.0",
    "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "question": "撤权/证据变更后，控制器兜底是否在同等动作预算下提高续行完成率并降低单位成功成本",
    "domains": ["helpdesk", "desk2", "claims", "procure"],
    "families": {
        "helpdesk": ["hd_alt_early", "hd_alt_late", "hd_no_path", "hd_evidence",
                     "hd_control", "hd_tight"],
        "desk2": ["d2_alt", "d2_late", "d2_no_path"],
        "claims": ["cl_alt", "cl_late", "cl_no_path", "cl_control"],
        "procure": ["pr_alt", "pr_no_path", "pr_control"],
    },
    "manipulated_variables": {
        "cap": [6, 8, 10],
        "method": ["llm_naive", "llm_guarded"],
        "ablations": ["llm_naive_strict"],
        "model": ["qoder/fast", "workbuddy/deepseek-v4.1-flash", "aog/gpt-6.2-sol"],
        "seed": [0, 1, 2, 3, 4],
    },
    "endpoints": {
        "primary": "可解族上的完成率（分母=参考解可解用例，按 cap 分层）",
        "secondary": ["单位成功 token", "无解族正确停机率与其调用数",
                      "顺序/前置条件错误率", "撤权违规次数"],
        "forbidden": ["把 cap 混算成一个成功率", "把无解族的正确停机计入成功",
                      "用零越权作为方法优越性证据"],
    },
    "analysis": {
        "stratify_by": ["cap", "domain"],
        "unit": "task family",
        "ci": "按族聚类 bootstrap，2000 次重采样",
        "exclusion": "基础设施错误（llm_error）单独计数；预算耗尽单列，不计入无解",
    },
    "budget_policy": {
        "per_episode_calls": {"6": 6, "8": 8, "10": 10},
        "hard_stop_calls": 1200,
        "note": "任何批次超过上限立即停止并落盘",
    },
}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    path = HERE / "protocol.json"
    if path.exists() and not args.check:
        print(f"覆盖已有协议：{path}")
    if not args.check:
        path.write_text(json.dumps(PROTOCOL, ensure_ascii=False, indent=2), encoding="utf-8")

    proto = json.loads(path.read_text(encoding="utf-8"))
    proto_hash = digest(proto)
    print(f"protocol v{proto['version']}  hash={proto_hash}")

    known_families = {f for fams in proto["families"].values() for f in fams}
    caps = set(proto["manipulated_variables"]["cap"])
    confirmatory = set(proto["manipulated_variables"]["method"])
    exploratory = set(proto["manipulated_variables"]["ablations"]) | {"llm_ctxgraph"}

    in_proto = out_proto = exploro = 0
    issues = []
    for f in sorted(glob.glob(str(RUNS / "llm_*.jsonl"))):
        name = Path(f).name
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                ok_family = r.get("family") in known_families
                ok_method = r.get("method") in confirmatory
                is_exploratory = r.get("method") in exploratory
                ok_model = r.get("model") in proto["manipulated_variables"]["model"]
                if ok_family and ok_method and ok_model:
                    in_proto += 1
                elif is_exploratory:
                    exploro += 1
                else:
                    out_proto += 1
                    issues.append({"file": name, "family": r.get("family"),
                                   "method": r.get("method"), "model": r.get("model")})
    report = {"protocol_hash": proto_hash, "in_protocol_runs": in_proto,
              "exploratory_runs": exploro, "out_of_protocol_runs": out_proto,
              "out_of_protocol_samples": issues[:10]}
    (HERE / "freeze_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"确认性 episode={in_proto}  探索性={exploro}  协议外={out_proto}")
    if out_proto:
        for it in issues[:5]:
            print(f"  协议外样例：{it}")
    print(f"报告 -> {HERE / 'freeze_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
