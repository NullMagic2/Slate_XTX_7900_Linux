#!/usr/bin/env bash
# Mock systemd and power/control. No privileged operations or hardware access.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/../.." && pwd)
device=$(mktemp -d)
trap 'rm -rf -- "$device"' EXIT
mkdir "$device/power"
source <(sed -n '/^rule_name=30-discrete-gpu.rules$/,/^trap /{ /^trap /!p; }' "$(dirname "$0")/bringup.sh")
note() { :; }
driver_of() { echo amdgpu; }
address=0000:03:00.0
rule_vendor="$device/vendor.rules"
rule_runtime="$device/test.rules"
log_dir=$device
marker=run_test
fail() { :; }
udevadm() { :; }
echo '# vendor' > "$rule_vendor"
systemctl() {
    case "$1" in
        show) case "$3" in
            LoadState) echo loaded ;;
            ActiveState) echo "$mock_active" ;;
            FreezerState) cat "$device/state" ;;
        esac ;;
        freeze) [[ "$freeze_ok" == yes ]] || return 1; echo frozen > "$device/state" ;;
        thaw) echo running > "$device/state" ;;
        *) return 1 ;;
    esac
}
mock_active=active
freeze_ok=yes
echo running > "$device/state"
guard_handoff
guard_handoff
[[ "$switcheroo_owned" == yes && $(cat "$device/state") == frozen ]]
saved_control=auto
release_handoff
release_handoff
[[ $(cat "$device/power/control") == auto && $(cat "$device/state") == running ]]
echo frozen > "$device/state"
guard_handoff
release_handoff
[[ $(cat "$device/state") == frozen ]]
echo running > "$device/state"
freeze_ok=no
if guard_handoff; then exit 1; fi
release_handoff
mock_active=inactive
guard_handoff
[[ "$switcheroo_owned" == no ]]
mock_active=activating
if guard_handoff; then exit 1; fi
echo "PASS handoff, cleanup, pre-frozen, failed freeze, inactive and transitional service"
release_handoff
[[ ! -e "$rule_runtime" ]]
echo existing > "$rule_runtime"
if guard_discovery 2>/dev/null; then exit 1; fi
release_discovery
[[ $(cat "$rule_runtime") == existing ]]
echo run_test > "$device/dmesg.log"
echo active > "$device/power/runtime_status"
check_runtime
for state in error suspended resuming suspending; do
    echo "$state" > "$device/power/runtime_status"
    if check_runtime; then exit 1; fi
done
echo active > "$device/power/runtime_status"
echo 'slate_xtx_7900: resume failed: TimedOut' >> "$device/dmesg.log"
if check_runtime; then exit 1; fi
echo 'PASS runtime failure blocks restore and pre-existing rules survive'

MODULE=slate_xtx_7900
driver_of() { echo "$MODULE"; }
step() { :; }
pass() { :; }
echo run_test > "$device/dmesg.log"
echo error > "$device/power/runtime_status"
echo auto > "$device/power/control"
if stage_runtime_pm; then exit 1; fi
[[ $(cat "$device/power/control") == auto ]]
echo suspended > "$device/power/runtime_status"
# A failed wake stays suspended and must never permit a handoff.
if stage_runtime_pm; then exit 1; fi
[[ $(cat "$device/power/control") == on ]]
echo auto > "$device/power/control"
pass() { if [[ "$1" == "runtime suspend observed" ]]; then echo active > "$device/power/runtime_status"; fi; }
stage_runtime_pm
[[ $(cat "$device/power/control") == on ]]
grep -q 'wake write returned 0' "$log_dir/wake.log"
echo 'PASS explicit runtime cycle, failed wake and poisoned state'

# A blocked sysfs write must leave evidence before it returns. A FIFO allows
# the test to inspect the log while the writer is still asleep in open().
mkfifo "$device/slow-control"
python3 "$here/tests/gpu/pm_wake.py" "$device/slow-control" "$device/slow.log" &
observer=$!
for ((i=0; i<60; i++)); do
    if grep -qs 's stack ' "$device/slow.log"; then break; fi
    sleep 0.1
done
timeout 5 cat "$device/slow-control" > "$device/request"
wait "$observer"
grep -qx on "$device/request"
grep -q 's stack ' "$device/slow.log"
grep -q 'wake write returned 0' "$device/slow.log"
if python3 "$here/tests/gpu/pm_wake.py" "$device" "$device/error.log"; then exit 1; fi
grep -q 'wake write returned [1-9]' "$device/error.log"
echo 'PASS delayed wake stack capture and failed write propagation'

# Re-running bringup while Slate is poisoned must stop before connector reads.
source <(sed -n '/^stage_preflight() {/,/^}/p; /^stage_bind() {/,/^}/p' "$(dirname "$0")/bringup.sh")
echo error > "$device/power/runtime_status"
if stage_preflight || stage_bind; then exit 1; fi
echo 'PASS previously failed resume blocks new preflight and bind'
