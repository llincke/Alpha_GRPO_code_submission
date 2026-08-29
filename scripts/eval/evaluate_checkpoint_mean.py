#!/usr/bin/env python3
"""Compatibility wrapper for direct-checkpoint mean evaluation.

Use ``evaluate_checkpoints.py --checkpoint`` for the merged implementation.
"""

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from evaluate_checkpoints import main


if __name__ == "__main__":
    value_rewrites = {
        "identity": "raw",
        "arcsin": "grpo",
        "arcsin-normalized": "grpo",
        "bernstein": "grpo_G",
        "bernstein-normalized": "grpo_G",
        "alpha025": "alpha0.25",
        "alpha025_G": "alpha0.25_G",
        "alpha0_25": "alpha0.25",
        "alpha0_25_G": "alpha0.25_G",
        "logit": "alpha0",
        "logit_G": "alpha0_G",
    }
    saw_log_raw_mean = False
    saw_mean_metrics = False
    requested_metrics = set()
    argv = [sys.argv[0]]
    for arg in sys.argv[1:]:
        if arg == "--reward-transforms":
            argv.append("--mean-metrics")
            saw_mean_metrics = True
        elif arg == "--mean-metrics":
            argv.append(arg)
            saw_mean_metrics = True
        elif arg == "--log-raw-mean":
            saw_log_raw_mean = True
        else:
            rewritten = value_rewrites.get(arg, arg)
            if saw_mean_metrics and not rewritten.startswith("--"):
                requested_metrics.add(rewritten)
            argv.append(rewritten)
    if saw_log_raw_mean and "raw" not in requested_metrics:
        if not saw_mean_metrics:
            argv.extend(["--mean-metrics", "raw"])
        else:
            argv.append("raw")
    sys.argv = argv
    main()
