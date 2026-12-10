#!/usr/bin/env python3
"""Append one snapshot of Hibana prefix-cache / SSD-tier counters to a JSONL.

Read-only: GET /cache_stats on the local engine. Never raises; a failed probe
writes a row with "error" so a gap in the series is visible rather than silent.

Usage:  python3 hibana_cache_stats_snapshot.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_OUT = os.path.expanduser("~/AI/candidates/hibana-20261114/results/cache_stats.jsonl")
URL = "http://127.0.0.1:30004/cache_stats"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--timeout", type=float, default=8.0)
    args = ap.parse_args()

    row: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": round(time.time(), 3)}
    try:
        with urllib.request.urlopen(args.url, timeout=args.timeout) as r:
            row["stats"] = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        row["error"] = f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

