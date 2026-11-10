# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import gc

import pytest

from easyscience import global_object
from easyscience._fast.fast_names import install_fast_names
from easyscience._fast.fast_names import uninstall_fast_names
from easyscience.base_classes.easy_base import EasyBase


@pytest.fixture(autouse=True)
def _clean():
    uninstall_fast_names()
    global_object.registry.clear()
    yield
    uninstall_fast_names()
    global_object.registry.clear()


def _scenario():
    """Names produced by a script that exercises freeing, explicit names, renames and clear()."""
    names = []
    keep = [EasyBase() for _ in range(6)]
    names += [o.unique_name for o in keep]
    del keep[4:]  # frees EasyBase_4 and _5
    gc.collect()
    keep.append(EasyBase())
    names.append(keep[-1].unique_name)  # stock: EasyBase_4 (max live is 3)
    keep.append(EasyBase(unique_name='EasyBase_20'))
    keep.append(EasyBase())
    names.append(keep[-1].unique_name)  # stock: EasyBase_21
    keep[0].unique_name = 'EasyBase_40'  # rename
    keep.append(EasyBase())
    names.append(keep[-1].unique_name)  # stock: EasyBase_41
    keep.append(EasyBase(unique_name='other'))
    keep.append(EasyBase(unique_name='EasyBase_x'))  # not numeric: ignored
    keep.append(EasyBase())
    names.append(keep[-1].unique_name)
    global_object.registry.clear()
    names.append(EasyBase().unique_name)  # stock: EasyBase_0 again
    return names


def test_names_equal_stock_for_creation_gc_explicit_names_rename_and_clear():
    stock = _scenario()
    global_object.registry.clear()
    install_fast_names()
    assert _scenario() == stock


def test_generation_does_not_iterate_the_registry():
    install_fast_names()
    keep = [EasyBase() for _ in range(200)]
    registry_class = type(global_object.registry)
    original = registry_class.__iter__
    registry_class.__iter__ = lambda self: (_ for _ in ()).throw(
        AssertionError('registry scanned')
    )
    try:
        keep.append(EasyBase())
    finally:
        registry_class.__iter__ = original
    assert keep[-1].unique_name == 'EasyBase_200'


def test_install_keeps_existing_objects_and_uninstall_restores_the_stock_registry():
    before = EasyBase()
    stock_registry = global_object.registry
    install_fast_names()
    assert global_object.registry[before.unique_name] is before
    assert EasyBase().unique_name == 'EasyBase_1'
    uninstall_fast_names()
    assert global_object.registry is stock_registry
    assert EasyBase().unique_name.startswith('EasyBase_')


def test_install_twice_is_harmless():
    install_fast_names()
    install_fast_names()
    keep = [EasyBase() for _ in range(2)]  # alive, otherwise the number is reused (as in stock)
    assert [o.unique_name for o in keep] == ['EasyBase_0', 'EasyBase_1']


def _same_names_as_stock(script):
    global_object.registry.clear()
    stock = script()
    global_object.registry.clear()
    install_fast_names()
    assert script() == stock


def test_names_equal_stock_when_a_prefix_has_only_non_numeric_names():
    def script():
        keep = [EasyBase(unique_name='EasyBase_x')]
        keep.append(
            EasyBase()
        )  # stock: EasyBase_1, a live 'prefix_' name makes the count start at 0
        keep.append(EasyBase(unique_name='EasyBase_abc'))
        keep.append(EasyBase())
        return [o.unique_name for o in keep]

    _same_names_as_stock(script)


def test_names_equal_stock_after_rename_down_and_discard():
    def script():
        keep = [EasyBase() for _ in range(4)]
        keep[3].unique_name = 'other'  # the highest number leaves: it is reused
        names = [EasyBase().unique_name]
        keep.append(EasyBase())
        global_object.registry.discard(keep[-1].unique_name)  # unregistered while alive
        names.append(EasyBase().unique_name)
        return names

    _same_names_as_stock(script)


def test_install_twice_keeps_the_first_fast_registry():
    install_fast_names()
    first = global_object.registry
    install_fast_names()
    assert global_object.registry is first
