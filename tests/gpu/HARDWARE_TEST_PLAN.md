# Slate XTX 7900: first hardware test plan

Card: Sapphire PULSE RX 7900 XTX at `0000:03:00.0`. iGPU: Phoenix at `0000:11:00.0` (stock amdgpu).
Board: MSI PRO B650M-P (rear HDMI and DisplayPort come from the iGPU).

## Why the setup steps matter

Today the 7900 XTX drives the only monitor, it is the boot GPU (`boot_vga=1`), and GNOME,
Xwayland, Firefox and others hold it open. Taking it from amdgpu now would blank the
desktop, and Claude runs inside that desktop. So the desktop moves to the iGPU first, and
the 7900 is tested while nothing uses it.

## Step 0: preparation (you, about 15 minutes, nothing risky)

1. Install the package (builds the module for 7.0.0-44 and 7.0.0-48, loads nothing):
   `sudo apt install ./build/deb/slate-xtx-7900_0.0.1~ubuntu26.04_amd64.deb`
2. Install ROCm user tools from the Ubuntu archive: `sudo apt install rocminfo hipcc libdrm-tests`
3. Optional but recommended, for recovery from a phone or another computer:
   `sudo apt install openssh-server` (this machine is at 192.168.0.62).
4. Keep GNOME off the 7900:
   `sudo cp tests/gpu/71-slate-xtx-test-mutter-ignore.rules /etc/udev/rules.d/`
5. Shut down, move the monitor cable to the motherboard HDMI (or DP) port, and in the BIOS
   (Del at boot, Advanced > Integrated Graphics Configuration) set the initiate/primary
   graphics adapter to IGD. Boot. The desktop now runs on the iGPU.

## Step 1: bind and checks (Claude runs it, you type the sudo password)

`sudo bash test.sh gpu:bringup 0000:03:00.0 preflight bind checks --yes`

Preflight refuses if a monitor is on the card or any program has it open. Then the module
loads, the card moves to Slate, and firmware, PSP, rings, DRM nodes, debugfs owners and the
VRAM reserve are checked. Everything is logged to `/var/log/slate-xtx-tests/<time>/`,
including a live copy of the kernel log, so a hang still leaves evidence.

## Step 2: ROCm

`hipcc --offload-arch=gfx1100 -o build/vector_add tests/gpu/hip/vector_add.hip`, then
`sudo bash test.sh gpu:bringup 0000:03:00.0 rocm --hip build/vector_add --yes`
rocminfo must list gfx1100 through `/dev/slate_kfd` (amdgpu keeps `/dev/kfd` for the iGPU).

## Step 3: display

With Slate bound, the monitor cable (or a second input of the monitor) goes to the 7900,
and `modetest -M amdgpu -D pci:0000:03:00.0` shows a test pattern and switches modes.
While the cable is on the 7900 you will not see the desktop; it comes back when the cable
goes back to the motherboard. If your monitor has two inputs and you have a second cable
(DP from the 7900, HDMI from the board), you only switch the monitor's input instead.

## Step 4: soak (leaks and recovery)

`sudo bash test.sh gpu:soak 0000:03:00.0 --reloads 10 --resets 100 --modes 1000 --yes`
Reloads, forced GPU resets and mode changes; owner counters must return to zero and slab
memory to within 1 MiB. Counts go up only after a short run passes.

## Step 5: hand the card back

`sudo bash test.sh gpu:bringup 0000:03:00.0 restore --yes`
(unbind, unload, amdgpu takes the card again; owner counters checked at zero).

## If something goes wrong

* Screen fine but the 7900 misbehaves: run the restore step above.
* Desktop frozen: Ctrl+Alt+F3 for a text console, log in, run
  `sudo slate-xtx-bind restore 0000:03:00.0 --yes`.
* Machine not answering: SSH in (if installed) and reboot, or hold Alt+SysRq and press
  S, U, B a second apart (sync, read-only, reboot). Last resort: hold the power button.
* After any reboot the 7900 is back on amdgpu: nothing loads Slate at boot.
* Logs survive: `/var/log/slate-xtx-tests/` and `journalctl -k -b -1`.

## Undo the setup afterwards

`sudo rm /etc/udev/rules.d/71-slate-xtx-test-mutter-ignore.rules`, set the BIOS primary
adapter back to PEG, move the cable back to the 7900, reboot.
`sudo apt remove slate-xtx-7900` removes the package (it refuses while a card is bound).
