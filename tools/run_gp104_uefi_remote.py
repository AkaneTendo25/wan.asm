"""Stage the GP104 EFI probe on a remote Windows FAT32 volume. Only --reboot restarts Windows."""
import argparse
import base64
import hashlib
import os
import shutil
from pathlib import Path
import re
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
EFI = ROOT / "build" / "BOOTX64_GP104.EFI"
CHECK = r"""
$ErrorActionPreference='Stop'
$v=Get-Volume -DriveLetter @DRIVE@
if ($v.FileSystemLabel -ne '@LABEL@' -or $v.FileSystem -ne 'FAT32' -or
    $v.DriveType -ne 'Removable') {throw 'Unexpected USB volume'}
Set-Location -LiteralPath '@DRIVE@:\EFI\boot'
"""


def configure(parser, args):
    for name in ("remote_host", "ssh_key", "usb_drive", "usb_label"):
        if not getattr(args, name):
            parser.error(f"provide --{name.replace('_', '-')} or WAN_{name.upper()}")
    if args.remote_host.startswith("-") or any(c.isspace() for c in args.remote_host):
        parser.error("invalid remote host")
    if not re.fullmatch("[A-Za-z]:?", args.usb_drive):
        parser.error("--usb-drive must be a drive letter")
    args.drive = args.usb_drive[0].upper()
    args.check = CHECK.replace("@DRIVE@", args.drive).replace("@LABEL@", args.usb_label.replace("'", "''"))
    args.ssh_bin = args.ssh_bin or shutil.which("ssh")
    if not args.ssh_bin:
        parser.error("ssh not found, set WAN_SSH_BIN")
    args.scp = shutil.which("scp", path=str(Path(args.ssh_bin).parent)) or shutil.which("scp")
    if not args.scp:
        parser.error("scp not found")
    args.options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "IdentitiesOnly=yes",
                    "-i", args.ssh_key]
    args.volume = f"{args.remote_host}:{args.drive}:/"


def remote(args, script):
    encoded = base64.b64encode(("$ProgressPreference='SilentlyContinue'\n"+script)
                               .encode("utf-16le")).decode("ascii")
    cmd = [args.ssh_bin, *args.options, args.remote_host,
           "powershell.exe -NoProfile -NonInteractive -EncodedCommand " + encoded]
    result = subprocess.run(cmd, capture_output=True, timeout=40)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[:600])
    return result.stdout.decode(errors="replace").strip()


def transfer(args, source, destination, timeout=60):
    subprocess.run([args.scp, "-S", args.ssh_bin, *args.options,
                    source, destination], check=True, timeout=timeout)


def stage_train_inputs(args):
    """Disarm stale ARM, stage TRAIN.DAT / TRAIN.CFG onto USB root, and remove stale LORA_OUT.ST."""
    disarm = (
        f"if (Test-Path -LiteralPath '{args.drive}:\\GP104.ARM' -PathType Leaf) "
        f"{{ Remove-Item -LiteralPath '{args.drive}:\\GP104.ARM' }}"
    )
    remote(args, args.check + disarm)
    if args.train_dat:
        transfer(args, args.train_dat, args.volume + "TRAIN.DAT", timeout=300)
    if args.train_cfg:
        transfer(args, args.train_cfg, args.volume + "TRAIN.CFG", timeout=60)
    lines = [
        f"if (Test-Path -LiteralPath '{args.drive}:\\LORA_OUT.ST' -PathType Leaf) "
        f"{{ Remove-Item -LiteralPath '{args.drive}:\\LORA_OUT.ST' }}"
    ]
    if args.remote_train_dat:
        src = args.remote_train_dat.replace("'", "''")
        lines.append(f"Copy-Item -LiteralPath '{src}' -Destination '{args.drive}:\\TRAIN.DAT' -Force")
    if args.train_cfg_text is not None:
        b64 = base64.b64encode(args.train_cfg_text.encode("ascii")).decode("ascii")
        lines.append(
            f"[IO.File]::WriteAllBytes('{args.drive}:\\TRAIN.CFG', [Convert]::FromBase64String('{b64}'))"
        )
    elif not args.train_cfg:
        lines.append(
            f"if (Test-Path -LiteralPath '{args.drive}:\\TRAIN.CFG' -PathType Leaf) "
            f"{{ Remove-Item -LiteralPath '{args.drive}:\\TRAIN.CFG' }}"
        )
    lines.append(
        f"$dat = Get-Item -LiteralPath '{args.drive}:\\TRAIN.DAT'; "
        f"$wbin = Get-Item -LiteralPath '{args.drive}:\\WAN.WBIN'; "
        f"Write-Output \"TRAIN_STAGE_OK DAT=$($dat.Length) WBIN=$($wbin.Length)\""
    )
    print(remote(args, args.check + "\n".join(lines)))


def clean_dit_inputs(args):
    """Remove stale TRAIN.DAT / TRAIN.CFG / GPU_LAT.F32 so gp_load_auto selects DiT mode."""
    lines = [
        f"foreach ($f in '{args.drive}:\\GP104.ARM','{args.drive}:\\TRAIN.DAT','{args.drive}:\\TRAIN.CFG','{args.drive}:\\GPU_LAT.F32') {{",
        "    if (Test-Path -LiteralPath $f -PathType Leaf) { Remove-Item -LiteralPath $f }",
        "}",
    ]
    remote(args, args.check + "\n".join(lines))


def stage(args, arm, efi=EFI):
    data = efi.read_bytes()
    if data[:2] != b"MZ":
        raise ValueError("Invalid EFI image")
    digest = hashlib.sha256(data).hexdigest().upper()
    remote(args, args.check)
    transfer(args, efi, args.volume + "EFI/boot/GP104.NEW")
    script = r"""
function Test-ProbeFile($name) {
    $item=Get-Item -LiteralPath $name
    $hash=(Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash
    if ($item.Length -ne @SIZE@ -or $hash -ne '@HASH@') {throw "Mismatch $name"}
    Write-Output "$name $($item.Length) SHA256=$hash"
}
Test-ProbeFile 'GP104.NEW'
foreach ($file in '@DRIVE@:\GP104.ARM','@DRIVE@:\GP104.LOG') {
    if (Test-Path -LiteralPath $file -PathType Leaf) {Remove-Item -LiteralPath $file}
}
Move-Item -LiteralPath 'GP104.NEW' -Destination 'BOOTX64_GP104.EFI' -Force
Test-ProbeFile 'BOOTX64_GP104.EFI'
Copy-Item -LiteralPath 'BOOTX64_GP104.EFI' -Destination 'bootx64.efi' -Force
Test-ProbeFile 'bootx64.efi'
if (@ARM@) {Set-Content -LiteralPath '@DRIVE@:\GP104.ARM' -Value '1' -Encoding ASCII}
$armed=Test-Path -LiteralPath '@DRIVE@:\GP104.ARM'
if ($armed -ne @ARM@) {throw 'Unexpected ARM state'}
Write-Output "USB FAT32 ARM=$armed"
"""
    if efi != EFI:
        script = script.replace("BOOTX64_GP104.EFI", "BOOTX64_DIT.EFI")
    script = script.replace("@DRIVE@", args.drive).replace("@SIZE@", str(len(data)))
    script = script.replace("@HASH@", digest).replace("@ARM@", "$true" if arm else "$false")
    print(remote(args, args.check + script))


def validate(text, expect="dma"):
    markers = ("stage=PRE_GPU", "VRAM_MIB=8192", "VRAM_8192_OK", "PRAMIN_RW_OK",
               "BAR1_RW_OK", "BAR2_MMU_OK", "DMA_CE_CRC_OK",
               "Firmware BARs restored", "firmware restored")
    if expect in ("acr", "compute", "dit", "train"):
        markers += ("GP104_FW_CRC_OK", "ACR_PASS", "PGRAPH_0xC1C0_BOUND", "Cold reset")
    if expect in ("compute", "dit", "train"):
        markers += ("VEC_ADD_CHECKED=4096 MISMATCH=0", "SM61_COMPUTE_VEC_ADD_OK")
    if expect == "dit":
        markers += ("Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI",
                    "DIT_INPUT_OK", "DIT_WEIGHTS_OK", "DIT_ORDERED", "DIT_OK", "GPU_LAT.F32_OK")
    if expect == "train":
        markers += ("Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI",
                    "TRAIN_INPUT_OK", "TRAIN_WEIGHTS_OK", "TRAIN_INIT_OK",
                    "TRAIN_START", "TRAIN_OK", "LORA_OUT.ST_OK")
    missing = [m for m in markers if m not in text.splitlines() and "[gp104] "+m not in text.splitlines()]
    crc = re.search(r"^CRC32_SRC=([0-9A-F]{8}) CRC32_DST=([0-9A-F]{8})$", text, re.M)
    if not crc or crc[1] != crc[2] or crc[1] != "40FC470B":
        missing.append("matching CRC32")
    if expect in ("compute", "dit", "train"):
        sequence = ("GRCTX_SIZE=000B8B00", "FECS_BIND_OK", "FECS_GOLDEN_OK",
                    "PGRAPH_0xC1C0_BOUND", "VEC_ADD_CHECKED=4096 MISMATCH=0",
                    "SM61_COMPUTE_VEC_ADD_OK", "GR_CHANNEL_STOPPED", "ACR_UNLOAD_OK",
                    "Firmware BARs restored", "firmware restored", "Cold reset")
        if expect == "dit":
            sequence = (*sequence[:6], "DIT_WEIGHTS_OK", "DIT_ORDERED", "DIT_OK",
                        *sequence[6:-1], "GPU_LAT.F32_OK", "Cold reset")
            times = [int(x) for x in re.findall(r"^DIT_STEP_MS=(\d+)$", text, re.M)]
            total = re.findall(r"^DIT_TOTAL_MS=([1-9]\d*)$", text, re.M)
            if (len(times) != 4 or len(total) != 1 or times[-1] > int(total[0])
                    or any(a >= b for a, b in zip([0, *times], times))):
                missing.append("four timed steps")
        elif expect == "train":
            sequence = (*sequence[:6], "TRAIN_WEIGHTS_OK", "TRAIN_INIT_OK", "TRAIN_START", "TRAIN_OK",
                        *sequence[6:-1], "LORA_OUT.ST_OK", "Cold reset")
            steps = re.findall(
                r"^TRAIN_STEP=(\d+) LOSS_E6=(\d+) GNORM_E6=(\d+) TRAIN_STEP_MS=(\d+)$", text, re.M
            )
            total = re.findall(r"^TRAIN_TOTAL_MS=([1-9]\d*)$", text, re.M)
            step_ms = [int(s[3]) for s in steps]
            if (not steps or [int(s[0]) for s in steps] != list(range(1, len(steps) + 1))
                    or len(total) != 1 or any(ms <= 0 for ms in step_ms)
                    or sum(step_ms) > int(total[0])):
                missing.append("sequential timed train steps")
            mem_crc = re.search(r"^LORA_CRC32_MEM=([0-9A-F]{8})$", text, re.M)
            disk_crc = re.search(r"^LORA_OUT_BYTES=([1-9]\d*) LORA_CRC32_DISK=([0-9A-F]{8})$", text, re.M)
            if not mem_crc or not disk_crc or mem_crc[1] != disk_crc[2]:
                missing.append("matching LORA_OUT.ST CRC32")
        lines = [line.removeprefix("[gp104] ") for line in text.splitlines()]
        if [line for line in lines if line in sequence] != list(sequence):
            missing.append("ordered GR dispatch and teardown")
    if expect in ("acr", "compute", "dit", "train"):
        faults = ("GR_INCOMPLETE", "ACR_INCOMPLETE", "Runlist drain timeout", "SEC2 unload timeout")
        if expect == "train":
            faults += ("TRAIN_INPUT_ERROR", "TRAIN_WEIGHTS_ERROR", "TRAIN_ARENA_OVERFLOW",
                       "TRAIN_NONFINITE", "LORA_OUT.ST_WRITE_ERROR", "LORA_OUT.ST_CRC_MISMATCH")
        if any(fault in text for fault in faults):
            missing.append("clean shutdown")
    if "VECTOR " in text or missing:
        raise SystemExit(f"Probe incomplete or faulted. Missing {missing}")


def fetch(args):
    expect = args.expect
    log = args.log_out
    remote(args, args.check + rf"Get-Item -LiteralPath '{args.drive}:\GP104.LOG' | Out-Null")
    log.parent.mkdir(parents=True, exist_ok=True)
    transfer(args, args.volume + "GP104.LOG", log)
    text = log.read_text(encoding="ascii", errors="replace")
    print(log, text, sep="\n")
    validate(text, expect)
    if expect == "dit":
        latent = log.with_name("gp104_dit_lat.f32")
        transfer(args, args.volume + "GPU_LAT.F32", latent)
        if latent.stat().st_size != 1996800:
            raise ValueError("Invalid DiT latent length")
    elif expect == "train":
        disk_m = re.search(r"^LORA_OUT_BYTES=([1-9]\d*) LORA_CRC32_DISK=([0-9A-F]{8})$", text, re.M)
        expected_bytes, expected_crc = int(disk_m[1]), int(disk_m[2], 16)
        lora = args.lora_out or log.with_name("gp104_lora_out.safetensors")
        lora.parent.mkdir(parents=True, exist_ok=True)
        transfer(args, args.volume + "LORA_OUT.ST", lora, timeout=300)
        blob = lora.read_bytes()
        if len(blob) != expected_bytes:
            raise ValueError(f"LORA_OUT.ST length mismatch: got {len(blob)}, expected {expected_bytes}")
        actual_crc = zlib.crc32(blob) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"LORA_OUT.ST CRC32 mismatch: got {actual_crc:08X}, expected {expected_crc:08X}")
        print(f"LORA_OUT_VERIFIED path={lora} bytes={len(blob)} crc32={actual_crc:08X}")
        verify_script = Path(__file__).with_name("verify_lora_comfy.py")
        if verify_script.is_file():
            rank = _resolve_lora_rank(args, blob)
            subprocess.run([sys.executable, str(verify_script), str(lora), "--rank", str(rank)], check=True)


def _resolve_lora_rank(args, blob: bytes) -> int:
    """Resolve expected LoRA rank from --rank, TRAIN.CFG, or safetensors JSON header."""
    if getattr(args, "rank", None) is not None:
        return args.rank
    cfg_text = getattr(args, "train_cfg_text", None)
    if cfg_text is None and getattr(args, "train_cfg", None) is not None:
        cfg_text = args.train_cfg.read_text(encoding="ascii", errors="replace")
    if cfg_text is not None:
        m = re.search(r"(?m)^\s*rank\s*=\s*(\d+)\s*$", cfg_text)
        if m:
            return int(m.group(1))
    if len(blob) >= 8:
        import json, struct
        hlen, = struct.unpack_from("<Q", blob, 0)
        if 8 + hlen <= len(blob):
            hdr = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
            meta = hdr.get("diffusion_model.blocks.0.self_attn.q.lora_A.weight")
            if isinstance(meta, dict) and meta.get("shape"):
                return int(meta["shape"][0])
    return 16


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage-only", action="store_true")
    mode.add_argument("--fetch-log", action="store_true")
    mode.add_argument("--reboot", action="store_true",
                      help="Stage, arm and restart Windows after verifying BIOS boot order")
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument("--arm", action="store_true")
    arm.add_argument("--no-arm", action="store_true")
    parser.add_argument("--efi", type=Path)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--expect", choices=("dma", "acr", "compute", "dit", "train"), default="compute")
    parser.add_argument("--train-dat", type=Path, help="Local WANDAT01 file to upload as USB:\\TRAIN.DAT")
    parser.add_argument("--remote-train-dat", help="Remote Windows path on target host to copy as USB:\\TRAIN.DAT")
    parser.add_argument("--train-cfg", type=Path, help="Local ASCII TRAIN.CFG to upload as USB:\\TRAIN.CFG")
    parser.add_argument("--train-cfg-text", help="Inline ASCII TRAIN.CFG content to write as USB:\\TRAIN.CFG")
    parser.add_argument("--rank", type=int, help="Expected LoRA rank for verify_lora_comfy.py")
    parser.add_argument("--lora-out", type=Path, help="Local output path for fetched USB:\\LORA_OUT.ST")
    parser.add_argument("--remote-host", default=os.getenv("WAN_REMOTE_HOST"))
    parser.add_argument("--ssh-key", default=os.getenv("WAN_SSH_KEY"))
    parser.add_argument("--ssh-bin", default=os.getenv("WAN_SSH_BIN"))
    parser.add_argument("--usb-drive", default=os.getenv("WAN_USB_DRIVE"))
    parser.add_argument("--usb-label", default=os.getenv("WAN_USB_LABEL"))
    parser.add_argument("--log-out", type=Path, default=os.getenv("WAN_LOG_OUT") or ROOT / "build/gp104.log")
    args = parser.parse_args()
    configure(parser, args)
    if (args.arm or args.no_arm) and not args.stage_only:
        parser.error("Use --arm/--no-arm only with --stage-only")
    if args.train_dat and args.remote_train_dat:
        parser.error("Pass at most one of --train-dat or --remote-train-dat")
    if args.train_cfg and args.train_cfg_text is not None:
        parser.error("Pass at most one of --train-cfg or --train-cfg-text")
    if args.expect != "train" and any(
        v is not None for v in (args.train_dat, args.remote_train_dat, args.train_cfg, args.train_cfg_text)
    ):
        parser.error("Training input flags require --expect train")
    if args.rank is not None and not (1 <= args.rank <= 16):
        parser.error("Expected --rank in 1..16")
    if args.timeout is None:
        args.timeout = 2400 if args.expect == "train" else (2100 if args.expect == "dit" else 360)
    if args.timeout <= 0:
        parser.error("Expected positive timeout")
    if args.fetch_log:
        return fetch(args)
    default_efi = EFI.with_name("BOOTX64.EFI") if args.expect in ("dit", "train") else EFI
    if args.expect == "train":
        stage_train_inputs(args)
    elif args.expect == "dit":
        clean_dit_inputs(args)
    stage(args, args.reboot or args.arm, args.efi or default_efi)
    if not args.reboot:
        print("Stage only. No reboot.")
        return
    boot_time = "$ErrorActionPreference='Stop'; (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.Ticks"
    old = remote(args, boot_time)
    if not old.isdigit():
        raise RuntimeError("Cannot identify Windows boot time")
    remote(args, "shutdown.exe /r /f /t 2; exit $LASTEXITCODE")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        time.sleep(5)
        try:
            new = remote(args, boot_time)
            if new.isdigit() and new != old:
                remote(args, args.check)
                break
        except (RuntimeError, subprocess.TimeoutExpired):
            continue
    else:
        raise SystemExit("Timeout waiting for a new Windows session and USB volume")
    fetch(args)


if __name__ == "__main__":
    main()
