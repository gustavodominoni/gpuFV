#!/usr/bin/env python3
"""Prefix each line of stdin with a monotonic wall-clock time in seconds.

    solver ... | benchmarks/stamp.py > log

Used to time solver steps from the "Time = " lines of a log.
"""

import sys
import time

for line in sys.stdin:
    sys.stdout.write(f"{time.monotonic():.6f} {line}")
    sys.stdout.flush()
