#!/usr/bin/env python3
"""Record the stack of a blocked runtime wake without touching the GPU again."""
import os
from pathlib import Path
import subprocess
import sys
import time


def wake(control, log):
    start = time.monotonic()

    def record(message):
        print(f"{time.monotonic() - start:.6f}s {message}", file=log, flush=True)
        os.fsync(log.fileno())

    record(f"request on for {control}")
    # Keep the observer outside the potentially blocked write. A slow wake must
    # never time out into a rebind while the PM callback is still running.
    with subprocess.Popen(["/bin/sh", "-c", 'echo on > "$1"', "wake", control], stderr=log) as writer:
        delay = 2
        while True:
            try:
                status = writer.wait(timeout=delay)
                break
            except subprocess.TimeoutExpired:
                record(f"wake still pending, pid {writer.pid}")
                for name in ("wchan", "stack"):
                    try:
                        value = Path(f"/proc/{writer.pid}/{name}").read_text().strip()
                    except OSError as error:
                        value = str(error)
                    record(f"{name} {value}")
                delay = min(30, delay * 2)
        record(f"wake write returned {status}")
        return status


if __name__ == "__main__":
    with open(sys.argv[2], "a", encoding="utf-8") as output:
        sys.exit(wake(sys.argv[1], output))
