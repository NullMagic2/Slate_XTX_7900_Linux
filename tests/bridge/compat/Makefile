# Module: tests.bridge.compat_kbuild
# Purpose: Build the compat.h compile check as a throwaway module for one kernel tree.
# Created: 2026-12-09
# Architecture: run_compat.sh copies compat.h and probe_api.sh beside this file;
# the probe header is generated exactly as kernel/Makefile does for the real module.

obj-m := slate-xtx-compat-check.o
slate-xtx-compat-check-y := compat_check.o

ccflags-y += -I$(obj)
targets += kernel_api.h

quiet_cmd_slate_probe = APIPROBE $@
      cmd_slate_probe = sh "$(src)/probe_api.sh" "$(srctree)" > "$@"

$(obj)/kernel_api.h: $(src)/probe_api.sh FORCE
	$(call cmd,slate_probe)

$(obj)/compat_check.o: $(obj)/kernel_api.h
