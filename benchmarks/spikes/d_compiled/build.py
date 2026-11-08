"""
Build the Cython kernel twice from ``gauss_cy.pyx`` (no setuptools):
``pixi run -e fast-spike-env python -m benchmarks.spikes.d_compiled.build``.

* ``gauss_cy_exact``: ``-O3``, no fast-math, so ``exp`` is the exact libm one.
* ``gauss_cy_fast``: ``-O3 -march=native -ffast-math``, which lets GCC use its vectorised ``exp``. Not portable
  (``-march=native``) and relaxes IEEE rules, so it is reported separately (``PLAN-test-d.md``).

A variant is rebuilt only when its source is newer than the extension.
"""

import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'gauss_cy.pyx'
SUFFIX = sysconfig.get_config_var('EXT_SUFFIX')
INCLUDE = f"-I{sysconfig.get_paths()['include']}"
COMMON = ['-O3', '-fopenmp', '-fPIC', '-shared']
VARIANTS = {'gauss_cy_exact': [], 'gauss_cy_fast': ['-march=native', '-ffast-math']}


def build(name: str, extra: list[str]) -> bool:
    """Compile one variant; ``False`` if it was up to date."""
    target = HERE / f'{name}{SUFFIX}'
    if target.exists() and target.stat().st_mtime > max(SOURCE.stat().st_mtime, Path(__file__).stat().st_mtime):
        return False
    copy = HERE / f'{name}.pyx'  # Cython names the module init after the file, so each variant needs its own file
    copy.write_text(SOURCE.read_text())
    subprocess.run([sys.executable, '-m', 'cython', '-3', str(copy), '-o', str(HERE / f'{name}.c')], check=True)
    # -lm after the sources: with -ffast-math GCC emits calls to glibc's vectorised exp (libmvec), which lives behind libm
    subprocess.run(['gcc', *COMMON, *extra, INCLUDE, str(HERE / f'{name}.c'), '-o', str(target), '-lm'], check=True)
    return True


if __name__ == '__main__':
    for variant, flags in VARIANTS.items():
        print(variant, 'built' if build(variant, flags) else 'up to date')
