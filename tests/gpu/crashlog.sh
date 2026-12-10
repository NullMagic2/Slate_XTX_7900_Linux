#!/usr/bin/env bash
# Module: tests.gpu.crashlog
# Purpose: Copy the kernel log of every kdump crash not copied yet into the test-log
# folder, readable by the user who ran the tests, so a crash during a hardware test can
# be read without root.
# Created: 2026-12-10
# Architecture: test.sh gpu:crashlog runs this through the test-only sudo rule. It only
# reads /var/crash/<stamp>/dmesg.<stamp> files and writes copies under
# /var/log/slate-xtx-tests/crash-<stamp>.txt; nothing else is touched.

set -euo pipefail

[[ "$(id -u)" -eq 0 && -n "${SUDO_UID:-}" ]] || { echo 'gpu:crashlog: run through sudo' >&2; exit 2; }
out=/var/log/slate-xtx-tests
mkdir -p "$out"
copied=0
for log in /var/crash/[0-9]*/dmesg.[0-9]*; do
    [[ -f "$log" ]] || continue
    stamp=${log##*.}
    target=$out/crash-$stamp.txt
    [[ -e "$target" ]] && continue
    install -m 0640 -o "$SUDO_UID" -g "$SUDO_GID" "$log" "$target"
    echo "copied $log to $target"
    copied=$((copied + 1))
done
echo "gpu:crashlog: $copied new crash log(s)"
