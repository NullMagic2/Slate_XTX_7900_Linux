#!/usr/bin/env bash
# Module: packaging.build_deb
# Purpose: Build the slate-xtx-7900 distribution-specific .deb (DKMS source, Slate Display, tools, udev and modprobe files).
# Created: 2026-12-10
# Architecture: Stages a package root with dpkg-deb only (no debhelper): the module
# source goes to /usr/src/slate-xtx-7900-VERSION for DKMS, built objects excluded.
# Usage: packaging/build-deb.sh [OUTPUT_DIR] [ubuntu26.04|mint|debian13]

set -euo pipefail
umask 022

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
# Cargo requires three components. Omit a zero patch in the public release and DKMS version.
version=${version%.0}
target=${2:-ubuntu26.04}
headers=linux-headers-generic
firmware=linux-firmware
case "$target" in
    ubuntu26.04) label='Ubuntu 26.04 LTS'; suite=resolute ;;
    mint) label='Linux Mint (Ubuntu 26.04 base)'; suite=resolute ;;
    debian13)
        label='Debian 13 with trixie-backports'
        suite=trixie-backports
        headers='linux-headers-amd64 (>= 7.0)'
        firmware=firmware-amd-graphics
        ;;
    *) echo "Unknown target: $target" >&2; exit 2 ;;
esac
deb_version="$version~$target-47"
out=$(realpath -m -- "${1:-build/deb}")
mkdir -p "$out"
root=$(mktemp -d "$out/.stage.XXXXXX")
trap 'rm -rf -- "$root"' EXIT
name=slate-xtx-7900
source_dir="$root/usr/src/$name-$version"

mkdir -p "$source_dir" "$root/DEBIAN"
# Stage the actual panel files alongside DKMS. Never install a nested .deb.
bash tools/slate-display/build-deb.sh --stage "$root"

# Module source: everything Kbuild and cargo need, nothing they produced.
cp -p Cargo.toml Cargo.lock "$source_dir/"
cp -a src "$source_dir/src"
tar -C . -cf - \
    --exclude='kernel/rust/target' --exclude='*.o' --exclude='*.ko' --exclude='*.mod' \
    --exclude='*.mod.c' --exclude='.*.cmd' --exclude='modules.order' --exclude='Module.symvers' \
    --exclude='kernel_api.h' --exclude='core_fingerprint.h' --exclude='__pycache__' kernel |
    tar -C "$source_dir" -xf -
install -m 0755 packaging/dkms-build.sh "$source_dir/dkms-build.sh"
sed "s/@VERSION@/$version/" packaging/dkms.conf > "$source_dir/dkms.conf"

install -D -m 0755 packaging/slate-xtx-bind.sh "$root/usr/sbin/slate-xtx-bind"
install -D -m 0755 tools/slate-xtx-rocm/slate-xtx-rocm "$root/usr/bin/slate-xtx-rocm"
install -D -m 0755 tools/slate-xtx-ctl/slate_xtx_ctl.py "$root/usr/bin/slate-xtx-ctl"
install -D -m 0644 packaging/70-slate-xtx-kfd.rules "$root/usr/lib/udev/rules.d/70-slate-xtx-kfd.rules"
install -D -m 0644 packaging/slate-xtx-7900.modprobe.conf "$root/etc/modprobe.d/slate-xtx-7900.conf"
install -D -m 0644 kernel/uapi/drm/slate_xtx_drm.h "$root/usr/include/slate-xtx-7900/slate_xtx_drm.h"
install -D -m 0755 packaging/boot/00-slate-xtx "$root/usr/share/initramfs-tools/scripts/init-top/00-slate-xtx"
install -D -m 0755 packaging/boot/09_slate_xtx "$root/etc/grub.d/09_slate_xtx"
install -D -m 0755 packaging/boot/activate "$root/usr/lib/$name/activate"
install -D -m 0755 packaging/boot/detect "$root/usr/lib/$name/detect"
install -D -m 0755 packaging/boot/kfd-view "$root/usr/lib/$name/kfd-view"
install -D -m 0644 packaging/boot/72-slate-xtx-desktop.rules "$root/usr/lib/udev/rules.d/72-slate-xtx-desktop.rules"
bash tools/slate-routing/build.sh "$root"
mkdir -p "$root/usr/share/drirc.d"
ln -s /run/slate-xtx-route/99-slate.conf "$root/usr/share/drirc.d/99-slate.conf"
units="$root/usr/lib/systemd/system"
install -D -m 0644 packaging/boot/slate-xtx-route.service "$units/slate-xtx-route.service"
install -D -m 0755 packaging/boot/save-gpu-dump "$root/usr/lib/$name/save-gpu-dump"
install -D -m 0644 packaging/boot/73-slate-xtx-dump.rules "$root/usr/lib/udev/rules.d/73-slate-xtx-dump.rules"
install -D -m 0644 packaging/boot/slate-xtx-dump@.service "$units/slate-xtx-dump@.service"
install -D -m 0644 packaging/boot/slate-xtx.service "$units/slate-xtx.service"
install -D -m 0644 packaging/boot/slate-xtx-kfd.service "$units/slate-xtx-kfd.service"
mkdir -p "$units/multi-user.target.wants"
ln -s ../slate-xtx.service "$units/multi-user.target.wants/slate-xtx.service"
ln -s ../slate-xtx-route.service "$units/multi-user.target.wants/slate-xtx-route.service"
doc="$root/usr/share/doc/$name"
mkdir -p "$doc"
sed "s/@TARGET@/$label/g" packaging/debian/README.Debian > "$doc/README.Debian"
install -D -m 0644 packaging/debian/copyright "$doc/copyright"
{
    printf '%s (%s) %s; urgency=medium\n\n' "$name" "$deb_version" "$suite"
    printf '  * Release Slate XTX 7900 and Slate Display %s for %s.\n' "$version" "$label"
    printf '  * %s\n' \
        'Fix frozen-phase suspend hazard in freeze_pinned(): add userq::prepare_suspend_frozen() so late queue eviction inside pm_suspend skips blocking fence waits on frozen processes, skips queueing async recovery resets, and keeps SUSPENDING set on error until pm_complete() unwinds sleep cleanly.' \
        'Fix post-S3 graphics hang and desktop crash after suspend/resume: record VM eviction counters (including always_valid_evicted) during evict_for_suspend so validate_vm promotes unlisted VM_ALWAYS_VALID buffers back out of Domain::Cpu on the first post-resume CS, and re-evict late unpinned VRAM buffers and user/KFD queues inside freeze_pinned after freeze_processes() so S3 VRAM power loss never wipes buffers allocated or promoted between pm_prepare and pm_suspend.' \
        'Fix KFD/SVM/userptr stale-TLB and memory corruption bugs: always flush all user VMIDs (8..15) across MES with a GFXOFF-safe direct MMHUB+GFXHUB register fallback even when active_count == 0, flush user TLBs inside restore_locked before restoring queues and inside map_memory before releasing the KFD lock on unmap, propagate restore_process errors, unmap old SVM GPU PTEs on EFAULT/ENOENT and retry on concurrent invalidation, validate HMM_PFN_VALID/ERROR/WRITE in HMM faults, defer userptr SystemPages DMA-unmap until after TLB invalidation and unbind GART on replace, rewrite/clear GPU PTEs before freeing backing in BO move_with/discard, and retire MMU interval notifiers asynchronously to prevent mmap_lock/slate_kfd_mutex inversion.' \
        'Add Wayland wlroots display backend (zwlr_gamma_control_manager_v1 and zwlr_output_manager_v1 with a lightweight session gamma keeper) to Slate Display so color adjustments and layout projection work seamlessly on Hexface and other non-GNOME Wayland compositors while preserving full GNOME Mutter support.' \
        'Fix KFD HMM/userptr/SVM use-after-free DMA memory corruption: handle MMU_NOTIFY_RELEASE by synchronously evicting and permanently blocking queue remap before exit_mm frees unpinned user pages, serialize mmu_interval_notifier invalidations against HMM DMA-map, PTE install, and user-queue map/restore with a per-device rwsem and mmu_interval_read_retry, wait for queue release instead of ignoring eviction errors, flush GPU TLBs before releasing SVM backings, and destroy KFD queues before tearing down SVM ranges.' \
        'Fix system suspend and resume hangs: synchronously evict user/KFD queues during pm_prepare (and restore on pm_complete) so S3 deep sleep is never refused with EBUSY, and perform an SMU Mode1 reset with PCI config save/restore plus VBIOS POST when waking from s2idle or an aborted S3 instead of failing resume with ENODEV.' \
        'Replace submit-count-only game boost with a hardware-measured SMU workload classifier (GPU/memory utilization and clock-normalized busy MHz with 2-sample confirmation and 1 s recheck) so simple desktop apps never spin up clocks or wake GFXOFF while heavy 3D workflows boost cleanly.' \
        'Fix idle power and GFXOFF entry: stop 60 Hz vblank polling from re-arming pending GFXOFF timers, stop no-op per-client power clears on DRM file close from waking GFXOFF, lower DCN clocks and re-enable P-state switching immediately after flip completion via dc_post_update_surfaces_to_stream, and add a sub-30 FPS game-boost sustain threshold.' \
        'Install the Slate XTX GRUB script as 09_slate_xtx so Linux — Slate XTX 7900 is the first (default) GRUB boot entry while keeping the stock Linux entry below it.' \
        'Eliminate redundant per-submission GFX pipeline drains and cache wipes from completed SDMA clear fences and stub/own sync fences, raise hardware ring submission depth from 2 to 8, and make deferred BO reclamation O(k) without sleeping under the memory lock.' \
        'Auto-detect CPU cores and allow dedicating 1 to N-1 cores per application in Slate Display, and remove the cleared-assignment status message.' \
        'Refresh GB_ADDR_CONFIG on DCN hw_init, isolate cursor-only commits from primary plane flips, and match upstream GFX11 DCC retile, capability validation, and flip pacing.' \
        'Restore Memory and Shared system memory controls in Slate Display (including offline amdgpu boot persistence).' \
        'Restore the revision 31 kernel after two failed revision 32 boots.' \
        'Keep the standard Linux entry first and make Slate boot optional.' \
        'Route new Mesa and Vulkan applications to integrated graphics under VRAM pressure.' \
        'Use native HexTk GPU slider drawing and refresh the preview once per frame.' \
        'Restore application GPU assignments, search and combined GPU and power changes.' \
        'Adapt Slate Display pages to the window and round unmaximized corners.' \
        'Recover the GFX11 scanout layout from GEM metadata for legacy Xorg framebuffers.' \
        'Use board-specific GFX clock floors during sustained frame-paced play.' \
        'Use the Slate Display launcher icon for X11 and Wayland windows.' \
        'Route games using available VRAM and their measured or specified memory needs.' \
        'Fill the Slate Display Memory page with compact rows and use the caption-free HexTk switch.' \
        'Roll back failed GPU page-table updates and retain the backing if rollback fails.' \
        'Defer graphics file cleanup until its GPU fences have completed.' \
        'Retain VRAM until a queued clear finishes if GEM creation fails.' \
        'Honor the RLC safe-mode acknowledgment before resetting a queue and log where a graphics restart fails.' \
        'Keep GEM handling out of the shared ioctl stack frame to meet the kernel stack budget.' \
        'Defer queue suspension until all eviction passes have found no movable buffer.' \
        'Evict over-reservation buffers last and fail impossible requests without displacing protected ones.' \
        'Skip redundant VRAM clears when moving buffers under memory pressure.' \
        'Wait for GPU memory users before replacing or freeing mapped pages.' \
        'Align the 24-bit display counter with blanking.' \
        'Try a GFX 11 engine restart after a confirmed graphics queue stall while preserving display and VRAM.' \
        'Keep the display owner registered when unrelated graphics clients close.' \
        'Accept fresh graphics work after repeated successful queue resets.' \
        'Keep pooled command buffers allocated until replay finishes after a queue reset.' \
        'Skip stale watchdog checks and extend graphics deadlines on command buffer or VM flush progress.' \
        'Preempt supported user queues before reset and keep memory pinned until release.' \
        'Remove adapter resets from startup, fault handling and debugfs.' \
        'Keep failed queues isolated and protect outstanding buffers.' \
        'Limit pressure handling to severe VRAM shortages and keep graphics packet inspection diagnostic.' \
        'Reserve buffer and VM fences before dispatch and preserve cross-engine dependencies.' \
        'Restore VM bindings on resume and reject premature fence completion.' \
        'Keep the previous graphics context and fence sequence if command staging fails.' \
        'Defer optional VRAM moves while mapped address spaces are busy.' \
        'Capture pending graphics commands when the hardware read pointer lags.' \
        'Keep non-CPU-accessible desktop VRAM surfaces out of forced shared GTT placement and clear small visible VRAM buffers synchronously.' \
        'Invalidate VM TLBs on new VA mappings, use 32-bit SDMA constant fills, and guard active user queues during buffer reap.' \
        'Prevent KFD MES TLB flushes from starving the desktop lock and skip a compute ring own doorbell during MES reset.' \
        'Add last-resort termination for runaway or unrecoverable non-desktop GPU processes while protecting desktop compositors.' \
        'Require physical page alignment on GFX11 VM PTE fragments (capped at 2 MiB) and synchronously clear visible VRAM slabs up to 2 MiB to prevent buffer aliasing.' \
        'Activate VRAM memory pressure proactively at the low watermark on real GPUs, spill ordinary allocations to GTT early, and preserve a VRAM safety headroom floor.' \
        'Unmap a stalled graphics queue from MES before escalating to a CP restart, ignore unscoped CP faults, and allow brief kernel compute drain before restarting GFX.' \
        'Reset VMID 0 with SE broadcast during GFX11 queue release and CP restart, fix MEC dequeue selection, and log corrupted nested-IB leading words.' \
        'Add dynamic coordinated GPU offload routing (DRI_PRIME and MESA_VK_DEVICE_SELECT) to slate-xtx-ctl run.' \
        'Reject imported cross-GPU framebuffers during plane atomic_check so direct-scanout tests fall back cleanly to compositing.' \
        'Remove redundant pipeline stalls on GFX context switches and signaled dependencies, reclaim completed ring credits before queueing, pool per-CS scratch buffers, keep runtime PM active while displays are lit, and skip per-flip display power/VRR churn.' \
        'Enable SMU13 dynamic power save (GFXOFF re-arming, boot GPO and Auto DPM ranges) and add Power & Cooling plans and wattage limits to Slate Display and slate-xtx-ctl.' \
        'Render full rounded hover highlights across Slate Display controls and build strictly against system libhextk-dev.' \
        'Allow pinning applications to the external RX 7900 XTX or integrated GPU across OpenGL and Vulkan, with last-resort RAM OOM termination across both cards.' \
        'Wipe VRAM_WIPE_ON_RELEASE allocations asynchronously on the SDMA copy engine while retaining ownership until completion, hold GFXOFF disallowed across mapped user/KFD queues and SMU workload switches, flush HDP before publishing new/split page tables and invalidate MMHUB private L2 + KFD map TLBs, and emit CLEAR_STATE and invalidate CP preambles on GFX per-queue resets.' \
        'Halt PFP/ME/MEC and hold GRBM_SOFT_RESET for 50 us with retry during GFX11 CP restart so a wedged graphics queue recovers instead of quarantining RING_GFX0, prioritize kernel graphics over background KFD compute, retain MES MQD/gang/process context pages when queue unmap fails, guard buddy double-frees and KFD mmap-offset error cleanup, engage coordinated VRAM pressure early on large GPUs (>= 8 GiB) to spill ordinary allocations to GTT, and add Coordinated (Auto-offload) dynamic iGPU/eGPU routing in slate-xtx-ctl and Slate Display.' \
        'Flush MES shader-debugger process contexts on teardown and isolate MES proc_ctx, gang_ctx, and MQD pages in dedicated device-owned FIFO pools so retired MES pointers can never overwrite live user command buffers in VRAM; fix GFX11 CP soft reset to clear bit 0 in CP_VMID_RESET (0xffff_fffe), reload RS64 PFP/ME/MEC program counters via config_gfx_rs64, activate MEC pipes, and restore GFX VMID/doorbell state after GRBM_SOFT_RESET.' \
        'Emit 2 MiB PDE_PTE huge entries and 64 KiB / 256 KiB / 2 MiB PTE_FRAG fragments for contiguous GTT mappings, allocate aligned high-order (2 MiB / 256 KiB / 64 KiB) contiguous system pages for big-aligned GTT buffers without mixing scattered 4 KiB pooled pages, and keep DISCARDABLE GFX11 hardware rings (such as Mesa BIG_PAGE attribute rings) out of proactive GTT spilling under VRAM pressure.' \
        'Fix partial-load and crowded-scene 3D performance: hold GFXOFF disallowed, disable GPO throttling, and engage responsive 30% GFXCLK / 20% FCLK activity-monitor tuning during active 3D gaming (with automatic 5 s idle return to quiet GFXOFF + BOOTUP_DEFAULT); replace the O(16,384) per-CS reserve_vm scan with O(1) owner tracking; recognize same-device Vulkan timeline/binary syncobjs to pipeline same-ring work and elide redundant same-queue pipeline stalls and L2 cache wipes; raise CS_INLINE_BOS to 512 and skip dma_resv locking/sorting on private non-shared BOs; accept FileId(0) in per-app power plan voting.'
    printf '\n -- Slate XTX 7900 contributors <slate-xtx-7900@example.invalid>  %s\n' \
        "$(LC_ALL=C date -Ru -d "@${SOURCE_DATE_EPOCH:-$(date +%s)}")"
} | gzip -9n > "$doc/changelog.Debian.gz"

for script in postinst prerm postrm; do
    sed "s/@VERSION@/$version/g" "packaging/debian/$script" > "$root/DEBIAN/$script"
    chmod 0755 "$root/DEBIAN/$script"
done
install -m 0644 packaging/debian/conffiles "$root/DEBIAN/conffiles"
size=$(du -sk --exclude=DEBIAN "$root" | cut -f1)
sed -e "s/@HEADERS@/$headers/" -e "s/@FIRMWARE@/$firmware/" -e "s/@TARGET@/$label/" \
    -e "s/@DEBVERSION@/$deb_version/" -e "s/@SIZE@/$size/" packaging/debian/control.in > "$root/DEBIAN/control"
# dpkg tracks the two files under /etc as conffiles.
(cd "$root" && find usr -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$root/DEBIAN/md5sums"

find "$root" -type f -exec chmod go-w {} +
find "$root" -type d -exec chmod 0755 {} +
deb="$out/${name}_${deb_version/\~/.}_amd64.deb"
dpkg-deb --root-owner-group -Zxz --build "$root" "$deb"
echo "Built $deb"
(cd "$out" && sha256sum "${name}"_*_amd64.deb > SHA256SUMS)
