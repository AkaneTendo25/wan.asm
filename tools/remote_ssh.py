"""Local OpenSSH selection for the Windows GPU runners."""
import base64
import re
import shutil
import subprocess
from pathlib import Path


def configure_ssh(parser, args):
    args.ssh_bin = shutil.which(args.ssh_bin or "ssh")
    if not args.ssh_bin:
        parser.error("ssh not found, set WAN_SSH_BIN")
    ssh = Path(args.ssh_bin).absolute()
    scp = ssh.with_name("scp.exe" if ssh.suffix.lower() == ".exe" else "scp")
    args.scp = shutil.which(str(scp))
    if not args.scp:
        parser.error("scp not found next to ssh")
    args.options = [
        "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3", "-i", args.ssh_key,
    ]


def run_cuda(parser, args, files, command):
    for name in ("remote_host", "ssh_key", "remote_dir", "remote_python"):
        if not getattr(args, name):
            parser.error(f"provide --{name.replace('_', '-')} or WAN_{name.upper()}")
    host = args.remote_host
    if host.startswith("-") or any(c.isspace() for c in host):
        parser.error("invalid remote host")
    directory = args.remote_dir.replace("\\", "/").rstrip("/")
    if not re.fullmatch(r"[A-Za-z]:/[\w ./-]+", directory):
        parser.error("expected an absolute Windows --remote-dir")
    configure_ssh(parser, args)
    if args.ssh_timeout <= 0:
        parser.error("expected a positive --ssh-timeout")
    subprocess.run([args.scp, "-S", args.ssh_bin, *args.options, *files, f"{host}:{directory}/"],
                   check=True, timeout=60)
    quoted = " ".join("'" + part.replace("'", "''") + "'" for part in command)
    script = (f"$ErrorActionPreference='Stop'\nSet-Location -LiteralPath '{directory}'\n"
              f"& {quoted}\nexit $LASTEXITCODE")
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    subprocess.run([args.ssh_bin, *args.options, host, "powershell.exe -NoProfile -NonInteractive -EncodedCommand " + encoded],
                   check=True, timeout=args.ssh_timeout)
