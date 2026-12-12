#!/usr/bin/env bash
# Module: tests.gpu.profile
# Purpose: Read-only profile of the running system while a graphics workload runs: where
# kernel and user CPU time goes, how long each DRM ioctl takes per process, and how often
# buffers fault, so Slate can be compared with amdgpu on the same workload.
# Created: 2026-12-11
# Architecture: test.sh gpu:profile SECONDS [LABEL] runs this through sudo. perf samples
# every CPU with call graphs; bpftrace times drm_ioctl by command number. Nothing is
# written to the device. Results go to /var/log/slate-xtx-tests/profile-<time>-<label>/,
# owned by the invoking user.

set -uo pipefail

[[ "$(id -u)" -eq 0 && -n "${SUDO_UID:-}" ]] || { echo 'gpu:profile: run through sudo' >&2; exit 2; }
seconds=${1:-10}
label=${2:-run}
[[ "$seconds" =~ ^[0-9]+$ && "$label" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'usage: gpu:profile SECONDS [LABEL]' >&2; exit 2; }
address=0000:03:00.0
driver=$(basename -- "$(readlink -f "/sys/bus/pci/devices/$address/driver" 2>/dev/null || echo none)")
out=/var/log/slate-xtx-tests/profile-$(date +%Y%m%d-%H%M%S)-$driver-$label
mkdir -p "$out"

snapshot() {
    local dri
    for dri in /sys/kernel/debug/dri/*; do
        [[ "$(cat "$dri/name" 2>/dev/null)" == *"$address"* ]] || continue
        # Named files only: reading amdgpu_gpu_recover resets the GPU (on amdgpu too).
        for file in amdgpu_fence_info clients state; do
            [[ -f "$dri/$file" ]] && timeout 5 cat "$dri/$file" > "$out/$1-$file.txt" 2> /dev/null
        done
    done
    grep -E 'slate|amdgpu' /proc/interrupts > "$out/$1-interrupts.txt"
    cat /proc/softirqs > "$out/$1-softirqs.txt"
}

snapshot before
bpftrace -e '
kprobe:drm_ioctl { @start[tid] = nsecs; @nr[tid] = arg1 & 0xff; }
kretprobe:drm_ioctl /@start[tid]/ {
    $us = (nsecs - @start[tid]) / 1000;
    @calls[comm, @nr[tid]] = count();
    @total_us[comm, @nr[tid]] = sum($us);
    @latency_us[@nr[tid]] = hist($us);
    delete(@start[tid]); delete(@nr[tid]);
}
software:page-faults:1 { @faults[comm] = count(); }
kprobe:slate_xtx_ugem_fault { @gem_faults[comm] = count(); }
interval:s:'"$seconds"' { exit(); }
END { clear(@start); clear(@nr); }' > "$out/ioctl.txt" 2> "$out/bpftrace.err" &
tracer=$!
# Frame pacing: fence latency per timeline, vblank spacing, flip request to flip event.
bpftrace -e '
tracepoint:dma_fence:dma_fence_init { @init[args->context, args->seqno] = nsecs; }
tracepoint:dma_fence:dma_fence_signaled /@init[args->context, args->seqno]/ {
    @fence_us[str(args->driver), str(args->timeline)] =
        hist((nsecs - @init[args->context, args->seqno]) / 1000);
    delete(@init[args->context, args->seqno]);
}
tracepoint:drm:drm_vblank_event { $now = nsecs; $prev = @vbl; if ($prev > 0) { @vblank_gap_us = hist(($now - $prev) / 1000); } @vbl = $now; }
tracepoint:drm:drm_vblank_event_queued { $now = nsecs; @queued = $now; $v = @vbl; @queue_after_vblank_us = hist(($now - $v) / 1000); }
tracepoint:drm:drm_vblank_event_delivered { $now = nsecs; $q = @queued; $v = @vbl;
    if ($q > 0) { @flip_us = hist(($now - $q) / 1000); }
    @delivered_after_vblank_us = hist(($now - $v) / 1000); @queued = 0;
    $l = @last_flip; if ($l > 0) { @flip_gap_us = lhist(($now - $l) / 1000, 0, 40000, 2000); } @last_flip = $now;
    $c = @commit; if ($c > 0) { @commit_to_flip_us = lhist(($now - $c) / 1000, 0, 40000, 2000); @commit = 0; } }
kprobe:drm_mode_atomic_ioctl { @commit = nsecs; $v = @vbl; @commit_after_vblank_us = lhist((nsecs - $v) / 1000, 0, 20000, 1000); @commits[comm] = count(); }
interval:s:'"$seconds"' { exit(); }
END { clear(@init); }' > "$out/pacing.txt" 2> "$out/pacing.err" &
pacer=$!
# Raw event order for pacing questions: every vblank interrupt, flip event and commit with
# its sequence number, so a flip event stamped with a stale vblank count shows up.
bpftrace -e '
tracepoint:drm:drm_vblank_event { printf("%llu vblank crtc %d seq %u time %lld hp %d\n", nsecs / 1000, args->crtc, args->seq, args->time, args->high_prec); }
tracepoint:drm:drm_vblank_event_queued { printf("%llu queued crtc %d seq %u %s\n", nsecs / 1000, args->crtc, args->seq, comm); }
tracepoint:drm:drm_vblank_event_delivered { printf("%llu delivered crtc %d seq %u %s\n", nsecs / 1000, args->crtc, args->seq, comm); }
kprobe:drm_mode_atomic_ioctl { printf("%llu commit %s\n", nsecs / 1000, comm); }
kprobe:drm_wait_vblank_ioctl { printf("%llu wait_vblank %s\n", nsecs / 1000, comm); }
kretprobe:drm_wait_vblank_ioctl { printf("%llu wait_vblank_done %s\n", nsecs / 1000, comm); }
tracepoint:syscalls:sys_enter_ioctl /((args->cmd >> 8) & 0xff) == 0x64/ { @io[tid] = nsecs; @nr[tid] = args->cmd & 0xff; }
tracepoint:syscalls:sys_exit_ioctl /@io[tid]/ { printf("%llu drm_ioctl 0x%x %s/%d took %llu\n", @io[tid] / 1000, @nr[tid], comm, tid, (nsecs - @io[tid]) / 1000); delete(@io[tid]); delete(@nr[tid]); }
tracepoint:syscalls:sys_enter_sendmsg { printf("%llu sendmsg fd %d %s/%d\n", nsecs / 1000, args->fd, comm, tid); }
tracepoint:syscalls:sys_exit_recvmsg /args->ret > 0/ { printf("%llu recvmsg %d bytes %s/%d\n", nsecs / 1000, args->ret, comm, tid); }
interval:s:'"$seconds"' { exit(); }' > "$out/events.txt" 2> "$out/events.err" &
# Slate only: C bridge calls that returned an errno, by function, value and thread name, so
# a failed ioctl can be traced to the kernel service that refused.
[[ "$driver" == slate_xtx_7900 ]] && bpftrace -e '
kretprobe:slate_xtx_bridge_*, kretprobe:slate_xtx_rust_* /(int32)retval < 0 && (int32)retval > -200/ { @bridge_errors[func, (int32)retval, comm] = count(); }
tracepoint:syscalls:sys_exit_ioctl /args->ret < 0 && args->ret != -4 && args->ret != -11 && args->ret != -62 && args->ret != -25/ { @ioctl_errors[comm, args->ret] = count(); }
interval:s:'"$seconds"' { exit(); }' > "$out/errors.txt" 2> "$out/errors.err" &
# Builds before the interrupt thread had a hard handler of another name.
irq_entry=slate_xtx_irq_thread
grep -q ' slate_xtx_irq_thread\b' /proc/kallsyms || irq_entry=slate_xtx_irq_handler
# Slate only: time spent waiting for and holding each of its two big locks, per thread
# name, and how long the interrupt thread runs per interrupt.
[[ "$driver" == slate_xtx_7900 ]] && bpftrace -e '
kprobe:'"$irq_entry"' { @it[tid] = nsecs; @irq_threads = count(); }
kretprobe:'"$irq_entry"' /@it[tid]/ { @irq_thread_us = hist((nsecs - @it[tid]) / 1000); delete(@it[tid]); }
kprobe:slate_xtx_work_run { @works = count(); }
kprobe:slate_xtx_bridge_mmio_copy_from { @io[tid] = nsecs; @iolen[tid] = arg3; }
kprobe:slate_xtx_bridge_mmio_read32 { @io[tid] = nsecs; @iolen[tid] = 0; }
kretprobe:slate_xtx_bridge_mmio_copy_from,kretprobe:slate_xtx_bridge_mmio_read32 /@io[tid]/ { $d = nsecs - @io[tid]; @bar_read_ns[func, @iolen[tid]] = hist($d); @bar_read_total_us[comm] = sum($d / 1000); @bar_reads[comm] = count(); delete(@io[tid]); delete(@iolen[tid]); }
kprobe:slate_xtx_bridge_memory_lock { @mw[tid] = nsecs; }
kretprobe:slate_xtx_bridge_memory_lock /@mw[tid]/ { $n = nsecs; @memory_wait_us[comm] = hist(($n - @mw[tid]) / 1000); @memory_wait_total_us[comm] = sum(($n - @mw[tid]) / 1000); delete(@mw[tid]); @mh[tid] = $n; }
kprobe:slate_xtx_bridge_memory_unlock /@mh[tid]/ { @memory_hold_us[comm] = hist((nsecs - @mh[tid]) / 1000); @memory_hold_total_us[comm] = sum((nsecs - @mh[tid]) / 1000); delete(@mh[tid]); }
kprobe:slate_xtx_bridge_device_lock { @dw[tid] = nsecs; }
kretprobe:slate_xtx_bridge_device_lock /@dw[tid]/ { $n = nsecs; @device_wait_us[comm] = hist(($n - @dw[tid]) / 1000); @device_wait_total_us[comm] = sum(($n - @dw[tid]) / 1000); delete(@dw[tid]); @dh[tid] = $n; }
kretprobe:slate_xtx_bridge_device_trylock { if (retval == 0) { @dh[tid] = nsecs; @trylock_ok[comm] = count(); } else { @trylock_busy[comm] = count(); } }
kprobe:slate_xtx_bridge_device_unlock /@dh[tid]/ { @device_hold_us[comm] = hist((nsecs - @dh[tid]) / 1000); @device_hold_total_us[comm] = sum((nsecs - @dh[tid]) / 1000); delete(@dh[tid]); }
interval:s:'"$seconds"' { exit(); }
END { clear(@mw); clear(@mh); clear(@dw); clear(@dh); clear(@it); clear(@io); clear(@iolen); }' > "$out/locks.txt" 2> "$out/locks.err" &
locker=$!
perf record -a -g -F 1999 -o "$out/perf.data" -- sleep "$seconds" > "$out/perf.err" 2>&1
wait
snapshot after

# perf.data stays for `perf report -i` as the invoking user; kallsyms is saved beside it
# because an unprivileged reader sees zeroed kernel addresses.
perf report -i "$out/perf.data" --stdio --no-children -g none --sort comm 2> /dev/null | grep -E '^ +[0-9]' | head -40 > "$out/by-process.txt"
perf report -i "$out/perf.data" --stdio --no-children -g none --sort comm,dso,symbol 2> /dev/null | grep -E '^ +[0-9]' | cut -c1-150 | head -200 > "$out/by-symbol.txt"
cp /proc/kallsyms "$out/kallsyms"
chown -R "$SUDO_UID:$SUDO_GID" "$out"
echo "$out"
