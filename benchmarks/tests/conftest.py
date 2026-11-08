import pytest


def pytest_configure(config):
    config.addinivalue_line('markers', 'benchmark: timing assertions; run with -m benchmark')


def pytest_collection_modifyitems(config, items):
    """Timing assertions flake on a loaded machine, so they only run when asked for with ``-m``."""
    if config.getoption('-m'):
        return
    skip = pytest.mark.skip(reason='timing test: run with -m benchmark')
    for item in items:
        if 'benchmark' in item.keywords:
            item.add_marker(skip)
