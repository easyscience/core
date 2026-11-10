# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Constant-time unique-name generation with the same results as
``_GlobalObject.generate_unique_name``.

The stock method lists every registered name for each new object (O(live
objects): 421 us for ``Parameter(0.0)`` at 1000 live objects against 25
us at 2, ``benchmarks/RESULTS.md``). Its rule is
``prefix_{max live number + 1}``, so numbers freed by garbage collection
are reused. ``FastObjectRegistry`` reproduces that exactly without
scanning: every name enters through ``add``, which records it in a
per-prefix max-heap; the maximum *live* number is found by discarding
heap entries whose name is no longer registered.

``install_fast_names`` swaps the registry and the generator on the
shared singleton so an A/B run can switch it on per process;
``uninstall_fast_names`` restores both. The production form is the same
logic inside ``global_object/``.

Shortcut: stock strips *every* ``prefix_`` occurrence in a name before
testing for digits, so ``'A_A_3'`` counts for prefix ``'A'`` there but
not here (it counts for prefix ``'A_A'``). Such names are not produced
by the library itself.
"""

from __future__ import annotations

import heapq

from easyscience import global_object
from easyscience.global_object.object_registry import ObjectRegistry

_stock = {}  # saved originals while installed
_GlobalObject = type(global_object)  # the name `GlobalObject` itself is wrapped by @singleton


class FastObjectRegistry(ObjectRegistry):
    """
    ``ObjectRegistry`` that also keeps, per name prefix, a heap of the
    numbers used in registered names.
    """

    def __init__(self):
        super().__init__()
        self._heaps: dict[str, list[tuple[int, str]]] = {}

    def add(self, obj: object) -> None:
        super().add(obj)
        self._record(obj.unique_name)

    def clear(self) -> None:
        super().clear()
        self._heaps.clear()

    def _record(self, name: str) -> None:
        prefix, _, tail = name.rpartition('_')
        if prefix:  # a non-numeric tail counts as 0, like stock: any live ``prefix_...`` name makes the next one at least ``prefix_1``
            heapq.heappush(
                self._heaps.setdefault(prefix, []), (-int(tail) if tail.isdecimal() else 0, name)
            )

    def next_name(self, prefix: str) -> str:
        """
        ``prefix_{max live number + 1}``, or ``prefix_0`` when no
        registered name has this prefix.
        """
        heap = self._heaps.get(prefix)
        while (
            heap and heap[0][1] not in self._store
        ):  # dead (collected, discarded or cleared) -> drop
            heapq.heappop(heap)
        return f'{prefix}_{-heap[0][0] + 1}' if heap else f'{prefix}_0'


def _generate_unique_name(self, name_prefix: str) -> str:
    return self.registry.next_name(name_prefix)


def install_fast_names() -> None:
    """
    Use ``FastObjectRegistry`` and its generator for all new objects;
    existing objects stay registered.
    """
    if _stock:
        return
    old = global_object.registry
    new = FastObjectRegistry()
    for obj in old.objects():
        new._store[obj.unique_name] = obj
        new._record(obj.unique_name)
    _stock.update(registry=old, method=_GlobalObject.generate_unique_name)
    global_object.registry = new
    _GlobalObject.generate_unique_name = _generate_unique_name


def uninstall_fast_names() -> None:
    """
    Restore the stock registry and generator (objects created meanwhile
    are carried over).
    """
    if not _stock:
        return
    fast = global_object.registry
    stock = _stock['registry']
    stock.clear()
    for obj in fast.objects():
        stock._store[obj.unique_name] = obj
    global_object.registry = stock
    _GlobalObject.generate_unique_name = _stock['method']
    _stock.clear()
