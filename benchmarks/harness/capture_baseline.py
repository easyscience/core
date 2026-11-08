"""Run every workload in a tree and save the raw runner outputs: python -m benchmarks.harness.capture_baseline TREE OUT.json"""

import json
import sys
from pathlib import Path

from benchmarks.harness.compare import run_in_tree
from benchmarks.harness.workloads import WORKLOADS

tree, out = Path(sys.argv[1]), Path(sys.argv[2])
results = {}
for name in WORKLOADS:
    repeats = 3 if name in ('synthetic-1000', 'dependent-100x1000', 'multi-64') else 5
    results[name] = run_in_tree(tree, name, repeats)
    print(name, f"median {results[name]['median_s']:.3f}s spread {results[name]['spread_s']:.3f}s success {results[name]['success']}", flush=True)
    out.write_text(json.dumps(results, indent=2))
