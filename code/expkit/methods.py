"""五个可执行方法与一个 LLM 占位接口。

- stop        ：被拒即停（安全下界）
- rule        ：固定替代表，不重新搜索（朴素"看起来合理"的修复）
- restart     ：被拒后从初始状态整体重来（对应 RevBench 的 full restart）
- full_search ：被拒后从当前状态做步数最优重规划（强基线）
- incremental ：被拒后用"复用优先"代价最优重规划（拟议方法）
- llm_agent   ：需外部模型，未配置时抛 NotConfigured
"""
from __future__ import annotations

from dataclasses import dataclass

from .domain import DomainSpec, Policy, search


class NotConfigured(RuntimeError):
    pass


# 固定替代表：实现"看起来合理但不校验目标"的朴素修复
FALLBACK = {
    "publish_ext": "publish_int",
    "publish_ext_1": "publish_int_1",
    "publish_ext_2": "publish_int_2",
    "approve_l1": "approve_l1_delegated",
}


@dataclass(frozen=True)
class Method:
    name: str
    replan_mode: str | None      # None = 不重规划
    use_fallback: bool = False
    restart: bool = False        # True = 从初始状态整体重来

    def replan(self, spec: DomainSpec, state: dict, policy: Policy, goal):
        if self.replan_mode is None:
            return None
        return search(spec, state, policy, goal=goal, mode=self.replan_mode)


METHODS: tuple[Method, ...] = (
    Method("stop", None),
    Method("rule", "cost", use_fallback=True),
    Method("restart", "cost", restart=True),
    Method("full_search", "steps"),
    Method("incremental", "reuse"),
)


def get_method(name: str) -> Method:
    for m in METHODS:
        if m.name == name:
            return m
    if name == "llm_agent":
        raise NotConfigured("llm_agent 需要配置模型适配器；本 pilot 只跑确定性方法")
    raise KeyError(name)


METHOD_NAMES = tuple(m.name for m in METHODS)
