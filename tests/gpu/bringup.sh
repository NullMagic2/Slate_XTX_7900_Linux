#!/usr/bin/env bash
# Module: tests.gpu.bringup
# Purpose: First hardware bring-up of one Navi 31 card on slate_xtx_7900, one stage at a
# time, with every step and the kernel log written to disk so a hang leaves evidence.
# Created: 2026-12-10
# Architecture: test.sh gpu:bringup runs this as root. Stages: preflight (read-only),
# bind (modprobe + slate-xtx-bind), checks (sysfs, debugfs, reserve, DRM nodes), rocm
# (rocminfo and an optional HIP program through slate-xtx-rocm; a failing program runs
# again with HSAKMT/HIP logs and an ioctl trace), restore (unbind,
# rmmod, amdgpu takes the card back). It refuses a card that drives a connected display
# unless --allow-display is given, and never touches any other GPU.

set -uo pipefail

readonly MODULE=slate_xtx_7900
readonly DEBUGFS=/sys/kernel/debug/$MODULE
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

usage() {
    cat <<'USAGE'
Usage: test.sh gpu:bringup PCI_ADDRESS STAGE... [--allow-display] [--hip PROGRAM] [--ko FILE] --yes

--no-retry skips the automatic strace rerun of a failed HIP program.
--module-args "a=1 b=2" passes module parameters. Bringup defaults to runpm=0 to avoid BACO resume failures.
--ko loads that slate_xtx_7900.ko (a tree build) instead of the installed module,
unloading an idle loaded copy first.

STAGE is one or more of: preflight bind runtime_pm checks rocm restore all
Use runtime_pm after bind with --module-args runpm=-1 for a suspend/wake test.
This logs transition steps to dmesg.log and a slow wake's kernel stack to wake.log.
("all" = preflight bind checks rocm restore). Logs go to
/var/log/slate-xtx-tests/<time>/; the kernel log is streamed there while it runs.
USAGE
}

[[ "$#" -ge 2 ]] || { usage >&2; exit 2; }
address=$1
shift
stages=()
allow_display=no
apply=no
hip_program=
module_file=
module_args=
retry=yes
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        preflight|bind|runtime_pm|checks|rocm|restore) stages+=("$1"); shift ;;
        all) stages+=(preflight bind checks rocm restore); shift ;;
        --allow-display) allow_display=yes; shift ;;
        --no-retry) retry=no; shift ;;
        --hip) hip_program=$2; shift 2 ;;
        --ko) module_file=$(realpath -- "$2"); shift 2 ;;
        --module-args) module_args=$2; shift 2 ;;
        --yes) apply=yes; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ "${#stages[@]}" -gt 0 ]] || { usage >&2; exit 2; }
if [[ "$apply" != yes ]]; then
    echo "gpu:bringup: would run ${stages[*]} on $address; add --yes (as root)"
    exit 0
fi
[[ "$(id -u)" -eq 0 ]] || { echo 'gpu:bringup: run as root (sudo)' >&2; exit 2; }

device=/sys/bus/pci/devices/$address
[[ -d "$device" ]] || { echo "gpu:bringup: no PCI device at $address" >&2; exit 2; }
if [[ "$(cat "$device/vendor"):$(cat "$device/device")" != 0x1002:0x744c ]]; then
    echo "gpu:bringup: $address is not a Navi 31 card (1002:744c)" >&2
    exit 2
fi

# The tree's own tools first, so fixes made during testing apply before a new package.
bind_tool=$here/packaging/slate-xtx-bind.sh
rocm_tool=$here/tools/slate-xtx-rocm/slate-xtx-rocm
ctl_tool=$here/tools/slate-xtx-ctl/slate_xtx_ctl.py

log_dir=/var/log/slate-xtx-tests/$(date +%Y%m%d-%H%M%S)
mkdir -p "$log_dir"
summary=$log_dir/summary.txt
# The kernel log goes straight to disk; journald keeps it across a reboot as well.
# Every line is flushed to disk as it arrives: a hang mid-step still leaves its log.
dmesg --follow --time-format iso 2>&1 | python3 -u -c '
import os, sys
with open(sys.argv[1], "ab", buffering=0) as out:
    for line in sys.stdin.buffer:
        out.write(line)
        os.fsync(out.fileno())
' "$log_dir/dmesg.log" &
dmesg_pid=$!
# Preserve the host watchdog policy throughout the test, even if cleanup blocks.
# Only what the kernel logs after this marker counts (dmesg replays the boot).
marker="slate-xtx-bringup: run $(date +%s%N)"
echo "$marker" > /dev/kmsg
# switcheroo-control reacts to hotplug by opening DRM nodes. An open racing
# amdgpu removal crashed amdgpu_vm_init on 7.0.0-48 (kdump 202612101543).
# Keep it frozen across both switches. Never thaw a unit frozen by someone else.
# The udev PROGRAM runs outside the service cgroup. A temporary same-name
# rule in /run skips just this PCI function, leaving all other devices alone.
rule_name=30-discrete-gpu.rules
rule_vendor=/usr/lib/udev/rules.d/$rule_name
rule_runtime=/run/udev/rules.d/$rule_name
rule_tmp=
guard_discovery() {
    [[ -f "$rule_vendor" ]] || return 0
    [[ -z "$rule_tmp" ]] || { [[ "$rule_runtime" -ef "$rule_tmp" ]]; return; }
    [[ "$address" =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]] || return 1
    [[ ! -e "/etc/udev/rules.d/$rule_name" && ! -L "/etc/udev/rules.d/$rule_name" ]] || return 1
    mkdir -p -- "$(dirname "$rule_runtime")" || return 1
    rule_tmp=$(mktemp "${rule_runtime}.XXXXXX") || return 1
    {
        printf 'KERNELS=="%s", GOTO="slate_skip_discrete_probe"\n' "$address" &&
        cat "$rule_vendor" &&
        printf '\nLABEL="slate_skip_discrete_probe"\n'
    } > "$rule_tmp" || return 1
    chmod 0644 "$rule_tmp" || return 1
    ln -T -- "$rule_tmp" "$rule_runtime" || return 1
    udevadm control --reload && udevadm settle --timeout=5 || return 1
    note "deferred udev discrete GPU probe for $address"
}

release_discovery() {
    [[ -n "$rule_tmp" ]] || return 0
    if [[ "$rule_runtime" -ef "$rule_tmp" ]]; then
        udevadm settle --timeout=5 || note 'udev settle timed out'
        unlink "$rule_runtime" || return 1
        udevadm control --reload || return 1
    fi
    unlink "$rule_tmp" || return 1
    rule_tmp=
}

# A failed resume leaves runtime PM in error. A subsequent amdgpu probe
# can fail during DRM client creation and crash during connector cleanup.
check_runtime() {
    local status
    status=$(cat "$device/power/runtime_status") || return 1
    case "$status" in
        active|unsupported) ;;
        *) fail "runtime PM state $status; stopping before GPU access or rebind. Save work and reboot"; return 1 ;;
    esac
    if sed -n "/$marker/,\$p" "$log_dir/dmesg.log" | grep -E 'slate_xtx_7900: (resume|suspend) failed' >/dev/null; then
        fail 'power transition failed; skip live rebind. Save work and reboot'
        return 1
    fi
}

# Explicit only. Keep the card awake after the cycle through checks and restore.
stage_runtime_pm() {
    step runtime_pm
    [[ "$(driver_of)" == "$MODULE" ]] || { fail 'runtime test requires Slate'; return 1; }
    local status n
    for ((n=0; n<100; n++)); do
        status=$(cat "$device/power/runtime_status") || { fail 'cannot read PM status'; return 1; }
        case "$status" in
            suspended) break ;;
            active|suspending|resuming) sleep 0.1 ;;
            *) fail "unexpected runtime state $status; refusing GPU access"; return 1 ;;
        esac
    done
    if [[ "$status" == suspended ]]; then
        pass 'runtime suspend observed'
    else
        fail 'did not observe runtime suspend'
    fi
    python3 "$here/tests/gpu/pm_wake.py" "$device/power/control" "$log_dir/wake.log" ||
        { fail 'runtime wake failed; skip rebind'; return 1; }
    check_runtime || return 1
    [[ "$(cat "$device/power/runtime_status")" == active ]] || { fail 'wake did not reach active'; return 1; }
    pass 'runtime wake reached active'
}

switcheroo_owned=no
switcheroo_unit=switcheroo-control.service
guard_handoff() {
    local load active state
    guard_discovery || return 1
    load=$(systemctl show -p LoadState --value "$switcheroo_unit") || return 1
    if [[ "$load" == not-found ]]; then
        ! pgrep -x switcheroo-cont >/dev/null
        return
    fi
    active=$(systemctl show -p ActiveState --value "$switcheroo_unit") || return 1
    case "$active" in
        inactive|failed) return 0 ;;
        active) ;;
        *) return 1 ;;
    esac
    state=$(systemctl show -p FreezerState --value "$switcheroo_unit") || return 1
    if [[ "$state" == running ]]; then
        switcheroo_owned=yes
        systemctl freeze "$switcheroo_unit" || return 1
    fi
    [[ "$(systemctl show -p FreezerState --value "$switcheroo_unit")" == frozen ]] || return 1
    note 'switcheroo-control frozen for GPU handoff'
}

saved_control=
release_handoff() {
    local rc=0
    if [[ -n "$saved_control" && "$(driver_of)" == amdgpu ]]; then
        echo "$saved_control" > "$device/power/control" || rc=1
        saved_control=
    fi
    release_discovery || rc=1
    if [[ "$switcheroo_owned" == yes ]]; then
        systemctl thaw "$switcheroo_unit" || return 1
        switcheroo_owned=no
        note 'switcheroo-control resumed'
    fi
    return "$rc"
}

trap 'release_handoff || echo "ERROR: could not restore handoff state" >&2; kill "$dmesg_pid" 2>/dev/null; sync' EXIT

failures=0
note() { printf '%s %s\n' "$(date +%T)" "$*" | tee -a "$summary"; sync; }
pass() { note "PASS $*"; }
fail() { note "FAIL $*"; failures=$((failures + 1)); }
step() { note "---- $*"; sleep 1; }
driver_of() { if [[ -e "$device/driver" ]]; then basename -- "$(readlink -f "$device/driver")"; else echo none; fi; }
slab_kib() { awk '/^Slab:/ { print $2 }' /proc/meminfo; }
drm_cards() {
    local card
    for card in /sys/class/drm/card[0-9]*; do
        [[ "$card" == *-* ]] && continue
        [[ "$(readlink -f "$card/device")" == "$(readlink -f "$device")" ]] && basename -- "$card"
    done
}
kernel_errors() {
    sed -n "/$marker/,\$p" "$log_dir/dmesg.log" |
        grep -E 'slate_xtx|BUG|WARNING|Oops|general protection|refcount_t|kmemleak' |
        grep -Ei 'error|fail|bug|warning|oops|timeout|hang|leak' || true
}

note "gpu:bringup on $address, stages: ${stages[*]}; logs in $log_dir"
uname -r > "$log_dir/kernel.txt"
lspci -nnk -s "${address#0000:}" > "$log_dir/lspci.txt"

check_users() {
    command -v fuser >/dev/null || { fail 'fuser missing'; return 1; }
    local node users
    for node in /dev/dri/by-path/pci-$address-card /dev/dri/by-path/pci-$address-render; do
        [[ -e "$node" ]] || continue
        users=$(for pid in $(fuser "$(readlink -f "$node")" 2>/dev/null); do
            echo "$(ps -o comm= -p "${pid//[!0-9]/}")(${pid//[!0-9]/})"
        done | sort -u | tr '\n' ' ')
        if [[ -n "$users" ]]; then
            fail "$(readlink -f "$node") is open by: $users(close them, or install the mutter-ignore rule and reboot)"
            return 1
        fi
    done
    pass 'nothing has the card open'
}

stage_preflight() {
    step preflight
    # Connector status may touch hardware. Refuse a previous failed wake first.
    if [[ "$(driver_of)" == "$MODULE" ]]; then check_runtime || return 1; fi
    note "driver now: $(driver_of); boot_vga=$(cat "$device/boot_vga" 2>/dev/null || echo ?)"
    local status
    status=$(grep -lx connected /sys/class/drm/card*-*/status 2>/dev/null |
        while read -r file; do
            [[ "$(readlink -f "$(dirname "$file")/device")" == "$(readlink -f "$device")" ]] && echo "$file"
        done)
    if [[ -n "$status" ]]; then
        note "connected displays on this card: $status"
        [[ "$allow_display" == yes ]] || { fail 'the card drives a display; move the monitor to the iGPU or pass --allow-display'; return 1; }
    else
        pass 'no display is connected to this card'
    fi
    check_users || return 1
    if modinfo "$MODULE" > "$log_dir/modinfo.txt" 2>&1; then
        pass "module $(modinfo -F filename "$MODULE") ($(modinfo -F vermagic "$MODULE" | cut -d' ' -f1))"
    else
        fail "modinfo $MODULE failed; install the package or insmod a build"
        return 1
    fi
    local missing
    missing=$(for blob in psp_13_0_0_sos psp_13_0_0_ta smu_13_0_0 dcn_3_2_0_dmcub gc_11_0_0_pfp gc_11_0_0_me \
            gc_11_0_0_mec gc_11_0_0_rlc gc_11_0_0_mes_2 gc_11_0_0_mes1 sdma_6_0_0 vcn_4_0_0; do
        ls /lib/firmware/amdgpu/$blob.bin* >/dev/null 2>&1 || echo "$blob"
    done)
    [[ -z "$missing" ]] && pass 'Navi 31 firmware present' || fail "firmware missing: $missing"
    [[ -n "$(command -v rocminfo)" ]] && pass 'rocminfo installed' || note 'rocminfo not installed; the rocm stage will be skipped'
}

stage_bind() {
    step bind
    if [[ "$(driver_of)" == "$MODULE" ]]; then
        check_runtime || return 1
        pass "already bound to $MODULE"
        return 0
    fi
    guard_handoff || { fail 'could not quiesce switcheroo-control'; return 1; }
    # Wake the device while amdgpu is still fully attached. Wait out hotplug
    # notifications before checking for other DRM users again.
    if [[ "$(driver_of)" == amdgpu ]]; then
        saved_control=$(cat "$device/power/control") || { fail 'cannot read runtime PM policy'; return 1; }
        echo on > "$device/power/control" || { fail 'cannot wake card'; return 1; }
        [[ "$(cat "$device/power/runtime_status")" == active ]] || { fail 'card did not wake'; return 1; }
        udevadm settle --timeout=5 || { fail 'udev still busy'; return 1; }
        check_users || return 1
    fi
    # Runtime PM re-enables autosuspend at probe even if amdgpu was kept
    # awake. Keep this test module out of BACO unless explicitly testing PM.
    if [[ " $module_args " != *" runpm="* ]]; then
        module_args="runpm=0${module_args:+ $module_args}"
    fi
    if [[ " ${stages[*]} " == *" runtime_pm "* && " $module_args " != *" trace_runpm="* ]]; then
        module_args+=" trace_runpm=1"
    fi
    note "test module parameters: $module_args"
    echo "$(slab_kib)" > "$log_dir/slab-before-bind.txt"
    if [[ -n "$module_file" ]]; then
        # srcversion misses Rust-only changes, so an idle loaded copy is always replaced.
        if [[ -d /sys/module/$MODULE ]]; then
            rmmod "$MODULE" || { fail "rmmod the loaded $MODULE (is a card still bound?)"; return 1; }
        fi
        modprobe -q drm_display_helper drm_ttm_helper cec 2>/dev/null || true
        # shellcheck disable=SC2086 # module_args is a list of name=value words
        insmod "$module_file" $module_args || { fail "insmod $module_file $module_args"; return 1; }
        note "loaded $module_file (core $(modinfo -F slate_xtx_core "$module_file" | cut -c1-12))"
    else
        # shellcheck disable=SC2086
        modprobe "$MODULE" $module_args || { fail "modprobe $MODULE $module_args"; return 1; }
    fi
    local flags=(--yes)
    # A card with no driver drives nothing (amdgpu already took over the boot console),
    # though boot_vga still says 1; only a bound card's connectors tell.
    [[ "$allow_display" == yes || "$(driver_of)" == none ]] && flags+=(--allow-display)
    note 'binding now; if the machine stops answering, the log so far is in this folder'
    "$bind_tool" bind "$address" "${flags[@]}" >> "$log_dir/bind.txt" 2>&1
    sleep 5
    if [[ "$(driver_of)" == "$MODULE" ]]; then
        pass "bound to $MODULE"
    else
        fail "probe did not bind (driver: $(driver_of)); see dmesg.log"
        return 1
    fi
}

stage_checks() {
    step checks
    check_runtime || return 1
    [[ "$(driver_of)" == "$MODULE" ]] || { fail 'not bound; run the bind stage first'; return 1; }
    local cards
    cards=$(drm_cards)
    [[ -n "$cards" ]] && pass "DRM devices: $cards $(ls /sys/class/drm/$cards/device/drm 2>/dev/null | tr '\n' ' ')" ||
        fail 'no DRM device for the card'
    for file in owners power recovery; do
        if [[ -r "$DEBUGFS/$file" ]]; then
            cp "$DEBUGFS/$file" "$log_dir/debugfs-$file.txt" && pass "debugfs $file readable"
        else
            fail "debugfs $file missing"
        fi
    done
    # The upstream debugfs files of the card (dri/<pci address>/amdgpu_*).
    local dri file
    dri=/sys/kernel/debug/dri/$address
    ls -l /sys/kernel/debug/dri "$dri" > "$log_dir/debugfs-dri.txt" 2>&1
    for file in amdgpu_fence_info amdgpu_firmware_info; do
        [[ -r "$dri/$file" ]] && cp "$dri/$file" "$log_dir/debugfs-$file.txt"
    done
    "$ctl_tool" show > "$log_dir/reserve.txt" 2>&1 && pass 'reserve sysfs readable' || fail 'slate-xtx-ctl show'
    for file in mem_info_vram_total mem_info_vram_used gpu_busy_percent current_link_speed current_link_width; do
        [[ -r "$device/$file" ]] && echo "$file: $(cat "$device/$file")" >> "$log_dir/sysfs.txt"
    done
    ls /dev/kfd /dev/slate_kfd > "$log_dir/kfd-nodes.txt" 2>&1
    # PCIe AtomicOp capability and enables on the card and its upstream ports.
    lspci -vvv -s "${address#0000:}" 2>/dev/null | grep -iE 'atomic|DevCtl2' > "$log_dir/pcie-atomics.txt"
    local port
    for port in $(readlink -f "$device" | tr '/' '\n' | grep -E '^[0-9a-f]{4}:' | head -n -1); do
        echo "== $port" >> "$log_dir/pcie-atomics.txt"
        lspci -vvv -s "${port#0000:}" 2>/dev/null | grep -iE 'atomic|DevCtl2' >> "$log_dir/pcie-atomics.txt"
    done
    local errors
    errors=$(kernel_errors)
    if [[ -n "$errors" ]]; then
        printf '%s\n' "$errors" > "$log_dir/kernel-errors.txt"
        fail "kernel log has $(wc -l <<<"$errors") error lines (kernel-errors.txt)"
    else
        pass 'no driver errors in the kernel log'
    fi
}

# A failing ROCm program runs once more with the thunk's and HIP's own logs and its
# ioctls traced; strace writes as the user, so through a temporary file.
debug_trace() {
    local prefix=$1 trace
    shift
    trace=$(mktemp /tmp/slate-xtx-strace.XXXXXX)
    chmod 0666 "$trace"
    HSAKMT_DEBUG_LEVEL=7 AMD_LOG_LEVEL=4 timeout 60 "$rocm_tool" -- \
        strace -f -e trace=ioctl,openat,mmap -o "$trace" "$@" > "$prefix-debug.txt" 2>&1
    mv "$trace" "$prefix-strace.txt"
}

stage_rocm() {
    step rocm
    check_runtime || return 1
    if [[ -z "$(command -v rocminfo)" ]]; then
        note 'rocminfo not installed; skipped'
        return 0
    fi
    [[ -n "${SUDO_UID:-}" ]] || { note 'run through sudo so ROCm programs run as you; skipped'; return 0; }
    if timeout 60 "$rocm_tool" -- rocminfo > "$log_dir/rocminfo.txt" 2>&1 &&
       grep -q 'gfx1100' "$log_dir/rocminfo.txt"; then
        pass 'rocminfo lists gfx1100'
    else
        fail 'rocminfo did not list gfx1100 (rocminfo.txt)'
        if [[ "$retry" == yes ]] && check_runtime; then debug_trace "$log_dir/rocminfo" rocminfo; fi
        return 0
    fi
    if [[ -n "$hip_program" ]]; then
        # A program still running after 10 s is probably stuck: snapshot the driver's
        # queue state while its queues still exist.
        ( sleep 10; [[ -r "$DEBUGFS/recovery" ]] && cp "$DEBUGFS/recovery" "$log_dir/recovery-while-running.txt" ) &
        local snapshot=$!
        if timeout 120 "$rocm_tool" -- "$hip_program" > "$log_dir/hip.txt" 2>&1; then
            kill "$snapshot" 2> /dev/null
            pass "HIP program $hip_program"
        else
            wait "$snapshot" 2> /dev/null
            fail "HIP program $hip_program (hip.txt)"
            # Once more with the thunk's and HIP's own logs and every ioctl traced.
            if [[ "$retry" == yes ]]; then debug_trace "$log_dir/hip" "$hip_program"; fi
        fi
    fi
}

stage_restore() {
    step restore
    if [[ "$(driver_of)" == "$MODULE" ]]; then check_runtime || return 1; fi
    guard_handoff || { fail 'could not quiesce switcheroo-control'; return 1; }
    if [[ "$(driver_of)" == "$MODULE" ]]; then
        [[ -r "$DEBUGFS/owners" ]] && cp "$DEBUGFS/owners" "$log_dir/owners-before-unbind.txt"
        "$bind_tool" restore "$address" --yes >> "$log_dir/bind.txt" 2>&1
        sleep 5
    else
        echo > "$device/driver_override"
    fi
    if [[ -r "$DEBUGFS/owners" ]]; then
        cp "$DEBUGFS/owners" "$log_dir/owners-after-unbind.txt"
        if awk 'NR > 1 && $2 != 0 { bad = 1 } END { exit !bad }' "$DEBUGFS/owners"; then
            fail 'owners still live after unbind (owners-after-unbind.txt)'
        else
            pass 'every owner counter is zero after unbind'
        fi
    fi
    rmmod "$MODULE" && pass "$MODULE unloaded" || fail "rmmod $MODULE"
    # Do not retry a failed probe. Its teardown may still be in progress.
    [[ "$(driver_of)" == amdgpu ]] && pass 'amdgpu has the card again' || fail "card driver is $(driver_of), not amdgpu"
    if [[ -s "$log_dir/slab-before-bind.txt" ]]; then
        echo 3 > /proc/sys/vm/drop_caches
        note "slab before bind $(cat "$log_dir/slab-before-bind.txt") KiB, after restore $(slab_kib) KiB"
    fi
}

for stage in "${stages[@]}"; do
    "stage_$stage" || { note "stopping after $stage"; break; }
done
release_handoff || fail 'could not restore handoff state'
note "done: $failures failure(s); logs in $log_dir"
[[ -n "${SUDO_UID:-}" ]] && chown -R "$SUDO_UID:$SUDO_GID" "$log_dir"
exit $(( failures > 0 ))
