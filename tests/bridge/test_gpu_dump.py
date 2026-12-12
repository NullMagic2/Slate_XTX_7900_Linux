"""Exercise dump ownership, durability and acknowledgement without live sysfs."""
from pathlib import Path
import os
import runpy
import tempfile
from unittest.mock import patch

save = runpy.run_path(str(Path(__file__).resolve().parents[2] / "packaging/boot/save-gpu-dump"))["save"]
payload = b"**** SLATE XTX 7900 Device Coredump ****\n" + b"A" * 6827
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    logs = root / "logs"
    logs.mkdir()
    dev = root / "devcd1"
    driver = dev / "failing_device/driver"
    driver.parent.mkdir(parents=True)
    (root / "slate_xtx_7900").mkdir()
    data = dev / "data"
    data.write_bytes(payload)
    driver.symlink_to(root)
    save(dev, logs)
    assert data.read_bytes() == payload and not list(logs.iterdir())
    driver.unlink()
    driver.symlink_to(root / "slate_xtx_7900")
    with patch("os.fsync", side_effect=OSError("full")):
        try:
            save(dev, logs)
        except OSError:
            pass
        else:
            raise AssertionError("fsync failure ignored")
    assert data.read_bytes() == payload and not list(logs.iterdir())
    for i in range(8):
        data.write_bytes(payload + bytes([i]))
        save(dev, logs)
        assert data.read_bytes().startswith(b"1")
    files = sorted(logs.iterdir())
    assert len(files) == 6 and files[-1].read_bytes() == payload + bytes([7])
    assert all(f.stat().st_mode & 0o077 == 0 for f in files)
    data.write_bytes(payload)
    fsync = os.fsync

    def swap(fd):
        fsync(fd)
        if os.path.isdir(f"/proc/self/fd/{fd}"):
            data.rename(dev / "expired")
            data.write_bytes(b"replacement")

    with patch("os.fsync", side_effect=swap):
        save(dev, logs)
    assert data.read_bytes() == b"replacement"
    print("GPU dump archival and acknowledgement passed")
