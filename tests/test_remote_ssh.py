from pathlib import Path
import runpy
import subprocess
import sys

import pytest


@pytest.mark.parametrize("runner", ["gp104_uefi", "sm61_dit", "sm61_train", "sm61_vae"])
@pytest.mark.parametrize("override", [False, True])
def test_remote_transport(monkeypatch, tmp_path, runner, override):
    env_bin = tmp_path / "Git SSH" / "ssh.exe"
    chosen = tmp_path / "alternate" / "ssh.exe" if override else env_bin
    scp = chosen.with_name("scp.exe")
    calls = []

    def which(name):
        assert name in (str(chosen), str(scp))
        return name

    def capture(argv, *, timeout, **kwargs):
        calls.append((argv, timeout))
        return subprocess.CompletedProcess(argv, 0, stdout=b"")

    monkeypatch.setattr("shutil.which", which)
    monkeypatch.setattr(subprocess, "run", capture)
    monkeypatch.setenv("WAN_SSH_BIN", str(env_bin))
    monkeypatch.setenv("WAN_SSH_KEY", "test-key")
    monkeypatch.setenv("WAN_REMOTE_HOST", "test.invalid")
    monkeypatch.setenv("WAN_REMOTE_DIR", "D:/gpu")
    monkeypatch.setenv("WAN_REMOTE_PYTHON", "python")
    argv = [runner]
    if override:
        argv += ["--ssh-bin", str(chosen)]
    if runner == "gp104_uefi":
        efi = tmp_path / "probe.efi"
        efi.write_bytes(b"MZ")
        argv += ["--stage-only", "--efi", str(efi), "--usb-drive", "X", "--usb-label", "Test"]
        ssh_timeout = 40
    else:
        argv += ["--remote"]
        if override:
            argv += ["--ssh-timeout", "123"]
        ssh_timeout = 123 if override else 600
    monkeypatch.setattr(sys, "argv", argv)
    script = Path(__file__).resolve().parents[1] / "tools" / f"run_{runner}_remote.py"
    runpy.run_path(str(script), run_name="__main__")
    assert {cmd[0] for cmd, _ in calls} == {str(chosen), str(scp)}
    for cmd, timeout in calls:
        if cmd[0] == str(scp):
            assert cmd[1:3] == ["-S", str(chosen)]
            assert timeout == 60
        else:
            assert timeout == ssh_timeout
        assert cmd[cmd.index("-i") + 1] == "test-key"
        assert {cmd[i + 1] for i, flag in enumerate(cmd) if flag == "-o"} == {
            "BatchMode=yes", "IdentitiesOnly=yes", "ConnectTimeout=10",
            "ServerAliveInterval=15", "ServerAliveCountMax=3",
        }
