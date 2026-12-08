"""多选表单的选择状态内核：稳定 ID + 位图选中集 + 增量汇总。

``web.pipeline`` 是探针口径下的无状态批量变换；本模块则实现题述真实
表单场景所需的**有状态会话**模型，五条故障与机制的对应关系如下：

============================== ==================================================
题述故障                         本模块的根治机制
============================== ==================================================
点全选卡三秒                     :meth:`SelectionStore.select_all` 对位图按
                                 机器字批量置位（O(n/8) 字节级操作），汇总
                                 走增量台账，不逐行触发渲染/回调。
勾一个等半拍                     :meth:`SelectionStore.toggle` 是 O(1) 的
                                 位图位翻转 + O(1) 增量计数/求和。
顶部汇总数字始终为 0             汇总由 :class:`IncrementalSummary` 随每次
                                 选择变更增量维护，:attr:`SelectionStore.summary`
                                 与位图永远同源，读取即权威值。
过滤后已勾项“不见了”            选中态只挂在**稳定 option id** 上（id→槽位
                                 映射 + 稠密位图）；过滤/搜索只产出可见视图，
                                 从不触碰选中集，已勾项在任何视图下都可回查。
提交时重复出现                   :meth:`SelectionStore.selected_ids` 从位图
                                 按规范顺序导出**去重** id 列表；提交载荷是
                                 选中集的快照，与当前过滤/分组/虚拟滚动位置
                                 无关，不可能因行重挂而追加重复。
来回切分组整片丢失               分组只是 :meth:`SelectionStore.view` 的切片
                                 条件；状态属于 store 而非行组件，切换分组不
                                 重建 store、不清位图；虚拟渲染行用稳定 id 调
                                 :meth:`is_selected` 回查即可恢复勾选态。
============================== ==================================================

位图容量按“选项宇宙”的稠密槽位数分配（每个选项 1 bit），稳定 id 可以是
任意可哈希值（如后端主键），通过 ``id -> slot`` 映射到位图位。200 个选项
的位图仅 25 字节；20000 个选项也仅 2.5 KB。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Iterator, Sequence

__all__ = [
    "BitmapSet",
    "IncrementalSummary",
    "Option",
    "SelectionStore",
]


class BitmapSet:
    """稠密整数槽位上的位图集合（每槽 1 bit）。

    所有操作都是 O(1)（单 bit）或 O(n/8)（批量置位/导出），且天然
    去重：同一个槽位反复置位不会产生重复元素。
    """

    __slots__ = ("_bits", "_count", "_capacity")

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 0:
            raise ValueError("capacity must be a non-negative int")
        self._capacity = capacity
        self._bits = bytearray((capacity + 7) // 8)
        self._count = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def _check(self, slot: int) -> None:
        if not 0 <= slot < self._capacity:
            raise IndexError(f"slot {slot} out of range [0, {self._capacity})")

    def get(self, slot: int) -> bool:
        self._check(slot)
        return bool(self._bits[slot >> 3] & (1 << (slot & 7)))

    def set(self, slot: int, selected: bool = True) -> bool:
        """置位/清位，返回该位是否发生了变化。"""
        self._check(slot)
        byte = self._bits[slot >> 3]
        mask = 1 << (slot & 7)
        is_on = bool(byte & mask)
        if selected and not is_on:
            self._bits[slot >> 3] = byte | mask
            self._count += 1
            return True
        if not selected and is_on:
            self._bits[slot >> 3] = byte & ~mask
            self._count -= 1
            return True
        return False

    def toggle(self, slot: int) -> bool:
        """翻转一位，返回翻转后的状态。"""
        self._check(slot)
        byte_idx = slot >> 3
        mask = 1 << (slot & 7)
        if self._bits[byte_idx] & mask:
            self._bits[byte_idx] &= ~mask
            self._count -= 1
            return False
        self._bits[byte_idx] |= mask
        self._count += 1
        return True

    def select_all(self) -> int:
        """把全部有效槽位置 1，返回**新增加**的位数。"""
        added = self._capacity - self._count
        if added == 0:
            return 0
        full_bytes, tail = divmod(self._capacity, 8)
        if full_bytes:
            self._bits[:full_bytes] = b"\xff" * full_bytes
        if tail:
            self._bits[full_bytes] = (1 << tail) - 1
        self._count = self._capacity
        return added

    def clear(self) -> None:
        if self._count == 0:
            return
        for i in range(len(self._bits)):
            self._bits[i] = 0
        self._count = 0

    def slots(self) -> list[int]:
        """按槽位升序导出所有置位槽（确定性、去重）。"""
        result: list[int] = []
        bits = self._bits
        for byte_idx, byte in enumerate(bits):
            if byte == 0:
                continue
            base = byte_idx << 3
            # 逐位取出；单字节最多 8 位，200 项场景开销可忽略，
            # 且结果天然有序。
            while byte:
                low = byte & -byte
                result.append(base + low.bit_length() - 1)
                byte ^= low
        # 末字节可能包含超出 capacity 的填充位；select_all 已正确掩码，
        # 这里再防御性截断一次。
        if result and result[-1] >= self._capacity:
            result = [s for s in result if s < self._capacity]
        return result

    def __len__(self) -> int:
        return self._count

    def __contains__(self, slot: int) -> bool:
        return self.get(slot)


class IncrementalSummary:
    """选择集的增量汇总台账（数量 + 数值之和），与位图同源更新。"""

    __slots__ = ("count", "total")

    def __init__(self) -> None:
        self.count = 0
        self.total: float = 0.0

    def apply(self, value: float, selected: bool) -> None:
        """根据一次选择变更增量更新；``selected`` 为变更后的状态。"""
        if selected:
            self.count += 1
            self.total += value
        else:
            self.count -= 1
            self.total -= value

    def reset(self) -> None:
        self.count = 0
        self.total = 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {"count": self.count, "total": self.total}


@dataclass(frozen=True, slots=True)
class Option:
    """一个表单选项；``id`` 是跨过滤/分组/渲染生命周期的稳定身份。"""

    id: Hashable
    label: str
    group: str = ""
    value: float = 0.0


class SelectionStore:
    """以稳定 ID 为键、位图为选中集、增量台账为汇总的表单状态库。

    用法::

        store = SelectionStore([Option(1, "A", "g1", 2.0), ...])
        store.toggle(1)                 # O(1)
        store.select_all()              # O(n/8)
        view = store.view(group="g2")   # 过滤/分组视图，不改选中态
        store.selected_ids()            # 提交载荷：有序去重 id
        store.snapshot()                # 顶部汇总 {count, total, ...}
    """

    def __init__(self, options: Sequence[Option]):
        ids = [opt.id for opt in options]
        if len(set(ids)) != len(ids):
            dupes = len(ids) - len(set(ids))
            raise ValueError(f"option ids must be unique, got {dupes} duplicate(s)")
        self._options: dict[Hashable, Option] = {opt.id: opt for opt in options}
        self._ids: list[Hashable] = ids  # 规范顺序（= 选项宇宙顺序）
        self._slot: dict[Hashable, int] = {oid: i for i, oid in enumerate(ids)}
        self._bitmap = BitmapSet(len(ids))
        self._summary = IncrementalSummary()
        # 宇宙总量只在构造时预聚合一次；select_all 后汇总直接收敛到它，
        # 不必逐项回放，后续 toggle 仍走 O(1) 增量台账。
        self._universe_total: float = sum(opt.value for opt in options)

    # ---- 基础查询 -------------------------------------------------------

    def __len__(self) -> int:
        """选项宇宙大小（不是选中数）。"""
        return len(self._ids)

    def is_selected(self, option_id: Hashable) -> bool:
        """行组件按稳定 id 回查勾选态；未知 id 返回 False 而非抛错。"""
        slot = self._slot.get(option_id)
        return False if slot is None else self._bitmap.get(slot)

    @property
    def summary(self) -> IncrementalSummary:
        return self._summary

    def snapshot(self) -> dict[str, object]:
        """顶部汇总 + 提交快照的权威只读视图。"""
        return {
            "selected_count": self._summary.count,
            "selected_total": self._summary.total,
            "selected_ids": self.selected_ids(),
        }

    # ---- 变更 -----------------------------------------------------------

    def set_selected(self, option_id: Hashable, selected: bool) -> bool:
        """设置某个稳定 id 的选中态；返回是否发生变化。"""
        slot = self._slot[option_id]  # 未知 id 直接 KeyError，暴露调用错误
        changed = self._bitmap.set(slot, selected)
        if changed:
            self._summary.apply(self._options[option_id].value, selected)
        return changed

    def toggle(self, option_id: Hashable) -> bool:
        """翻转选中态，返回翻转后的状态。O(1)。"""
        slot = self._slot[option_id]
        new_state = self._bitmap.toggle(slot)
        self._summary.apply(self._options[option_id].value, new_state)
        return new_state

    def select_all(self) -> int:
        """选中整个选项宇宙（“全选”按钮）。

        位图走字节级批量置位 O(n/8)；汇总一次性收敛到构造时预聚合的
        宇宙总量 O(1) 台账更新。返回新增加的项数。
        """
        added = self._bitmap.select_all()
        if added:
            self._summary.count = len(self._ids)
            self._summary.total = self._universe_total
        return added

    def select_ids(self, option_ids: Iterable[Hashable], selected: bool = True) -> int:
        """批量设置一组稳定 id（如“当前过滤结果全选”）；返回变更数。"""
        return self._select_many(list(option_ids), selected)

    def _select_many(self, option_ids: Sequence[Hashable], selected: bool) -> int:
        changed = 0
        delta_value = 0.0
        for oid in option_ids:
            slot = self._slot[oid]
            if self._bitmap.set(slot, selected):
                changed += 1
                delta_value += self._options[oid].value if selected else -self._options[oid].value
        if changed:
            self._summary.count += changed if selected else -changed
            self._summary.total += delta_value
        return changed

    def clear(self) -> int:
        """清空全部选中；返回被清除的选中数。"""
        removed = len(self._bitmap)
        self._bitmap.clear()
        self._summary.reset()
        return removed

    # ---- 视图与提交 -----------------------------------------------------

    def view(
        self,
        *,
        group: str | None = None,
        query: str | None = None,
        predicate: Callable[[Option], bool] | None = None,
    ) -> list[Option]:
        """返回过滤/分组后的**可见选项**（保持规范顺序）。

        视图是纯查询：不修改位图、不修改汇总。虚拟列表只需对返回切片
        做窗口渲染，行状态一律走 :meth:`is_selected`。
        """
        q = query.strip().lower() if isinstance(query, str) else None
        out: list[Option] = []
        for opt in self._options.values():
            if group is not None and opt.group != group:
                continue
            if q is not None and q not in opt.label.lower():
                continue
            if predicate is not None and not predicate(opt):
                continue
            out.append(opt)
        return out

    def selected_ids(self) -> list[Hashable]:
        """提交载荷：按规范顺序导出位图中所有置位 id（去重、无遗漏）。"""
        slot_to_id = self._ids
        return [slot_to_id[s] for s in self._bitmap.slots()]

    def selected_options(self) -> list[Option]:
        return [self._options[oid] for oid in self.selected_ids()]

    def iter_selected(self) -> Iterator[Option]:
        for oid in self.selected_ids():
            yield self._options[oid]
