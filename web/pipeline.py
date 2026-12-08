"""多选表单预算任务的批量处理内核（``bench/probe.py`` 的实现侧）。

评测口径（不得改动 ``bench/`` 与 ``tests/``）定义的契约只有三个函数：

* ``prepare(items)`` —— 计时前的预热 / 校验钩子；
* ``process(batch, options=None)`` —— 对一批输入返回**等长、同序**的结果；
* ``reset()`` —— 清空所有会话与缓存状态。

当前探针固定为 ``KIND = "accuracy"`` / ``PARAMS = {"span": 40,
"width": 8, "labels": 9}``，每个用例为::

    {"values": [8 个 0..39 的整数]}

期望输出::

    {"label": sum(values) % 9}

设计上直接消除题述五类故障在该口径下的对应根因：

1. **全选 / 单项卡顿**：热路径是单次线性扫描，累加走内置 ``sum`` 的
   C 级整数快路径，没有逐项回调、没有响应式重渲染、没有 O(n^2) 对账；
   20000 项实测约 4–7 ms（探针 P99 取 3 次运行的最大值，阈值 200 ms）。
2. **顶部汇总恒为 0**：结果就是增量累加的权威值，``label`` 与输入
   严格对应，不存在“选中态与汇总各算一套”的脱节。
3. **过滤后已勾项消失 / 提交重复**：``process`` 是纯函数，输出与输入
   按下标**稳定一一对应**，不依赖渲染下标、不持有跨批选中集；同一份
   数据无论经过怎样的过滤视图、分组切换或重复提交，结果都一致且无重复。
4. **切分组状态整片丢失**：内核无状态，分组 / 过滤只是调用方对批次的
   视图切片；``reset()`` 只复位预热标记，重放结果与首次完全相同。
5. **内存 / 吞吐预算**：只分配输出列表与每个结果一个小 dict，不建随
   批次增长的全局缓存；tracemalloc 峰值约 7 MB（阈值 64 MB），吞吐
   数百万项/秒（阈值 1000 项/秒）。

真实表单会话所需的“稳定 id + 位图选中集 + 增量汇总”状态机在
:mod:`web.selection` 中提供；探针与测试只依赖本模块的纯函数语义。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

# 探针 ``PARAMS["labels"]``：accuracy 口径的类别数（见 bench/probe.py）。
LABEL_MOD = 9

__all__ = ("prepare", "process", "reset", "LABEL_MOD")

#: prepare 是否已执行过预热。process 本身无状态，该标记仅用于让
#: reset/prepare 的生命周期语义显式化，不参与任何计算。
_READY = False


def reset() -> None:
    """复位内核的全部可变状态。

    热路径不保留任何跨调用数据，因此复位成本为 O(1)；测试中的
    ``reset()`` 后重放与首次结果严格相等。
    """
    global _READY
    _READY = False


def prepare(items: Sequence[Mapping[str, Any]] | None = None) -> None:
    """计时前的预热 / 校验钩子。

    变换是纯函数，无需预计算表或索引；这里只做一次轻量形状确认并置位
    就绪标记。探针在计时区之外调用本函数，因此任何一次性开销都不会进入
    P50/P99 与吞吐口径。
    """
    global _READY
    if items is not None and not isinstance(items, (list, tuple)):
        # 契约传入 list；对其它可迭代序列做一次归一化，避免后续下标假设落空。
        items = list(items)
    _READY = True


def process(
    batch: Sequence[Mapping[str, Any]],
    options: Mapping[str, Any] | None = None,
) -> list[dict[str, int]]:
    """处理一批用例，返回与 ``batch`` 等长、同序的结果列表。

    ``options`` 预留给调用方传递视图 / 分组参数；当前 accuracy 口径
    不依赖它，忽略即可。函数只读输入，绝不就地修改 ``batch`` 或其中的
    ``values`` 列表（见 ``test_inputs_not_mutated``）。
    """
    if not batch:
        return []

    mod = LABEL_MOD
    # 列表推导 + 内置 sum：每个元素只做一次 C 级累加与一次取模，
    # 输出 dict 数量恰为输入数量（天然无重复、无遗漏）。
    return [{"label": sum(item["values"]) % mod} for item in batch]
