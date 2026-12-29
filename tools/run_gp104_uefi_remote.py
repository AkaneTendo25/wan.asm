"""Stage the GP104 EFI probe on a remote Windows FAT32 volume. Only --reboot restarts Windows."""
import argparse
import base64
import hashlib
import os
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
    if __package__:
        from .remote_ssh import configure_ssh
    else:
        from remote_ssh import configure_ssh

    configure_ssh(parser, args)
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


def _remove_usb_files(args, *names):
    return [
        f"if (Test-Path -LiteralPath '{args.drive}:\\{name}' -PathType Leaf) "
        f"{{Remove-Item -LiteralPath '{args.drive}:\\{name}'}}" for name in names
    ]


def stage_live_inputs(args):
    """Reuse USB inputs unless local replacements were specified."""
    cfg = (args.live_cfg.read_bytes() if args.live_cfg is not None else
           args.live_cfg_text.encode("ascii") if args.live_cfg_text is not None else b"")
    if not cfg:
        cfg = b"\n"  # Nonempty marker, firmware defaults.
    cfg.decode("ascii")
    if len(cfg) > 4095 or b"\0" in cfg:
        raise ValueError("Invalid LIVE_TRAIN.CFG length or NUL")
    inputs = {"WAN.WBIN": (args.wan_wbin, (1487859648,)),
              "TAEHV_ENC.WBIN": (args.taehv_enc, (2949824,)),
              "TAEHV.WBIN": (args.taehv, (19717056, 10056128)),
              "PROMPT.F32": (args.prompt, range(16384, 8388609, 16384))}
    prepare = _remove_usb_files(args, "GP104.ARM", "LIVE_TRAIN.CFG", "VAE_RUN.ARM")
    checks = []
    for name, (path, sizes) in inputs.items():
        if path and path.stat().st_size not in sizes:
            raise ValueError(f"Invalid size of {path}")
        condition = ("$n -lt 16384 -or $n -gt 8388608 -or ($n % 16384)" if name == "PROMPT.F32"
                     else "$n -notin @(" + ",".join(map(str, sizes)) + ")")
        check = (f"$n=(Get-Item -LiteralPath '{args.drive}:\\{name}').Length\n"
                 f"if ({condition}) {{throw 'Invalid {name}'}}")
        if path is None:
            prepare.append(check)
        checks.append(check)
    prepare.extend(_remove_usb_files(args, "LIVE_CAP.BIN", "LIVE_AUD.PCM", "LORA_OUT.ST", "PREVIEW.F32"))
    remote(args, args.check + "\n".join(prepare))
    for name, (path, _) in inputs.items():
        if path:
            transfer(args, path, args.volume + name, timeout=1800)
    encoded = base64.b64encode(cfg).decode("ascii")
    checks.append(f"[IO.File]::WriteAllBytes('{args.drive}:\\LIVE_TRAIN.CFG', "
                  f"[Convert]::FromBase64String('{encoded}'))")
    remote(args, args.check + "\n".join(checks))


def live_artifacts(text):
    flags = re.findall(r"^LIVE_RECORD=([01]) LIVE_SAVE_LORA=([01]) LIVE_SAVE_PREVIEWS=([01])$", text, re.M)
    if len(flags) != 1:
        raise ValueError("Missing or repeated live export flags")
    record, lora, preview = map(int, flags[0])
    files = {}
    if preview:
        files["PREVIEW.F32"] = preview_metadata(text)
        if files["PREVIEW.F32"][0] != 61440:
            raise ValueError("Invalid live latent size")
    for name, size, crc, enabled in (
            ("LORA_OUT.ST", "LORA_OUT", "LORA", lora),
            ("LIVE_CAP.BIN", "LIVE_CAP", "LIVE_CAP", record),
            ("LIVE_AUD.PCM", "LIVE_AUD", "LIVE_AUD", record)):
        if not enabled:
            continue
        match = re.search(rf"^{size}_BYTES=([1-9]\d*) {crc}_CRC32_DISK=([0-9A-F]{{8}})$", text, re.M)
        if not match or name + "_OK" not in text.splitlines():
            raise ValueError(f"Missing checked {name}")
        if lora and crc == "LORA" and f"LORA_CRC32_MEM={match[2]}" not in text.splitlines():
            raise ValueError("Inconsistent LoRA CRC32")
        files[name] = int(match[1]), int(match[2], 16)
    return files


def stage_train_inputs(args):
    """Disarm stale ARM, stage TRAIN.DAT / TRAIN.CFG onto USB root, and remove stale outputs."""
    disarm = (
        f"foreach ($f in '{args.drive}:\\GP104.ARM','{args.drive}:\\VAE_RUN.ARM') {{ "
        f"if (Test-Path -LiteralPath $f -PathType Leaf) {{ Remove-Item -LiteralPath $f }} }}"
    )
    remote(args, args.check + disarm)
    if args.train_dat:
        transfer(args, args.train_dat, args.volume + "TRAIN.DAT", timeout=300)
    if args.train_cfg:
        transfer(args, args.train_cfg, args.volume + "TRAIN.CFG", timeout=60)
    lines = _remove_usb_files(args, "LORA_OUT.ST", "PREVIEW.F32")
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
    """Remove stale TRAIN.DAT / TRAIN.CFG / VAE_RUN.ARM / GPU_LAT.F32 so gp_load_auto selects DiT mode."""
    lines = [
        f"foreach ($f in '{args.drive}:\\GP104.ARM','{args.drive}:\\TRAIN.DAT','{args.drive}:\\TRAIN.CFG','{args.drive}:\\VAE_RUN.ARM','{args.drive}:\\GPU_LAT.F32') {{",
        "    if (Test-Path -LiteralPath $f -PathType Leaf) { Remove-Item -LiteralPath $f }",
        "}",
    ]
    remote(args, args.check + "\n".join(lines))


def stage_vae_inputs(args):
    r"""Stage \VAE_RUN.ARM and verify \WAN_VAE.WBIN + \GPU_LAT.F32 on USB root."""
    t_dim, h_dim, w_dim = (int(x) for x in args.vae_dims.lower().split("x"))
    lines = [
        f"foreach ($f in '{args.drive}:\\GP104.ARM','{args.drive}:\\TRAIN.DAT','{args.drive}:\\TRAIN.CFG','{args.drive}:\\GPU_RGB.F32') {{",
        "    if (Test-Path -LiteralPath $f -PathType Leaf) { Remove-Item -LiteralPath $f }",
        "}",
    ]
    if args.remote_vae_wbin:
        src = args.remote_vae_wbin.replace("'", "''")
        lines.append(f"Copy-Item -LiteralPath '{src}' -Destination '{args.drive}:\\WAN_VAE.WBIN' -Force")
    if args.remote_latent:
        src = args.remote_latent.replace("'", "''")
        lines.append(f"Copy-Item -LiteralPath '{src}' -Destination '{args.drive}:\\GPU_LAT.F32' -Force")
    b64 = base64.b64encode(f"{t_dim} {h_dim} {w_dim}\n".encode("ascii")).decode("ascii")
    lines.append(
        f"[IO.File]::WriteAllBytes('{args.drive}:\\VAE_RUN.ARM', [Convert]::FromBase64String('{b64}'))"
    )
    lines.append(
        f"$wbin = Get-Item -LiteralPath '{args.drive}:\\WAN_VAE.WBIN'; "
        f"$lat = Get-Item -LiteralPath '{args.drive}:\\GPU_LAT.F32'; "
        f"Write-Output \"VAE_STAGE_OK DIMS={t_dim}x{h_dim}x{w_dim} WBIN=$($wbin.Length) LAT=$($lat.Length)\""
    )
    print(remote(args, args.check + "\n".join(lines)))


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


def preview_metadata(text):
    previews = re.findall(r"^PREVIEW_STEP=(\d+) PREVIEW_MS=\d+ PREVIEW_CRC32=([0-9A-F]{8})$", text, re.M)
    disk = re.search(r"^PREVIEW_BYTES=([1-9]\d*) PREVIEW_CRC32_DISK=([0-9A-F]{8})$", text, re.M)
    if (not previews or previews[0][0] != "0" or not disk or disk[2] != previews[-1][1]
            or "PREVIEW.F32_OK" not in text.splitlines()):
        raise ValueError("Missing or inconsistent PREVIEW.F32, check preview_every in TRAIN.CFG")
    return int(disk[1]), int(disk[2], 16)


def validate(text, expect="dma"):
    markers = ("stage=PRE_GPU", "VRAM_MIB=8192", "VRAM_8192_OK", "PRAMIN_RW_OK",
               "BAR1_RW_OK", "BAR2_MMU_OK", "DMA_CE_CRC_OK",
               "Firmware BARs restored", "firmware restored")
    if expect in ("acr", "compute", "dit", "train", "vae", "live"):
        markers += ("GP104_FW_CRC_OK", "ACR_PASS", "PGRAPH_0xC1C0_BOUND", "Cold reset")
    if expect in ("compute", "dit", "train", "vae", "live"):
        markers += ("VEC_ADD_CHECKED=4096 MISMATCH=0", "SM61_COMPUTE_VEC_ADD_OK")
    if expect == "dit":
        markers += ("Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI",
                    "DIT_INPUT_OK", "DIT_WEIGHTS_OK", "DIT_ORDERED", "DIT_OK", "GPU_LAT.F32_OK")
    if expect == "train":
        markers += ("Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI",
                    "TRAIN_INPUT_OK", "TRAIN_WEIGHTS_OK", "TRAIN_INIT_OK",
                    "TRAIN_START", "TRAIN_OK", "LORA_OUT.ST_OK")
    if expect == "live":
        markers += ("Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI",
                    "LIVE_INPUT_OK", "LIVE_TRAIN_OK")
    if expect == "vae":
        markers += ("Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI",
                    "VA64_PROBE_OK", "VAE_INPUT_OK", "VAE_WEIGHTS_OK",
                    "VAE_START", "VAE_OK", "GPU_RGB.F32_OK")
    missing = [m for m in markers if m not in text.splitlines() and "[gp104] "+m not in text.splitlines()]
    crc = re.search(r"^CRC32_SRC=([0-9A-F]{8}) CRC32_DST=([0-9A-F]{8})$", text, re.M)
    if not crc or crc[1] != crc[2] or crc[1] != "40FC470B":
        missing.append("matching CRC32")
    if expect in ("compute", "dit", "train", "vae", "live"):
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
        elif expect in ("train", "live"):
            sequence = (*sequence[:6], "TRAIN_WEIGHTS_OK", "TRAIN_INIT_OK", "TRAIN_START", "TRAIN_OK",
                        *sequence[6:-1], "LORA_OUT.ST_OK", "Cold reset")
            steps = re.findall(
                r"^TRAIN_STEP=(\d+) LOSS_E6=(\d+) GNORM_E6=(\d+) TRAIN_STEP_MS=(\d+)(?: TEMP_C=(\d+))?$", text, re.M
            )
            total = re.findall(r"^TRAIN_TOTAL_MS=([1-9]\d*)$", text, re.M)
            step_ms = [int(s[3]) for s in steps]
            early = expect == "live" and "LIVE_EARLY_EXIT" in text.splitlines()
            if ((not steps and not early) or len(steps) != len(re.findall(r"^TRAIN_STEP=", text, re.M))
                    or any(s[4] and int(s[4]) > 80 for s in steps)
                    or [int(s[0]) for s in steps] != list(range(1, len(steps) + 1))
                    or len(total) != 1 or any(ms <= 0 for ms in step_ms)
                    or sum(step_ms) > int(total[0])):
                missing.append("sequential timed train steps")
            if expect == "live":
                sequence = (*sequence[:-2], "LIVE_TRAIN_OK", "Cold reset")
                previews = [int(x) for x in re.findall(
                    r"^PREVIEW_STEP=(\d+) PREVIEW_MS=\d+ PREVIEW_CRC32=[0-9A-F]{8}$", text, re.M)]
                completed = 0
                for line in text.splitlines():
                    if line.startswith("TRAIN_STEP="):
                        completed += 1
                    elif line.startswith("PREVIEW_STEP=") and not line.startswith(f"PREVIEW_STEP={completed} "):
                        missing.append("preview after matching train step")
                        break
                if (not previews or previews[0] != 0 or previews[-1] != len(steps)
                        or previews != sorted(set(previews)) or len(steps) > 200
                        or any(not s[4] for s in steps)
                        or not re.search(r"^LIVE_ENC_MS=\d+ LIVE_TARGET_CRC32=[0-9A-F]{8}$", text, re.M)):
                    missing.append("live encoder, temperature and ordered previews")
                schedule = re.findall(r"^LIVE_STEPS=(\d+) LIVE_PREVIEW_EVERY=(\d+)$", text, re.M)
                if len(schedule) != 1:
                    missing.append("configured live schedule")
                else:
                    planned, every = map(int, schedule[0])
                    expected = {0, len(steps)}
                    if every:
                        expected.update(range(every, len(steps), every))
                    if (not 1 <= planned <= 200 or len(steps) > planned
                            or (not early and len(steps) != planned) or previews != sorted(expected)):
                        missing.append("configured live schedule")
                live_artifacts(text)
            elif "PREVIEW_STEP=" in text:
                preview_metadata(text)
            mem_crc = re.search(r"^LORA_CRC32_MEM=([0-9A-F]{8})$", text, re.M)
            disk_crc = re.search(r"^LORA_OUT_BYTES=([1-9]\d*) LORA_CRC32_DISK=([0-9A-F]{8})$", text, re.M)
            if expect == "train" and (not mem_crc or not disk_crc or mem_crc[1] != disk_crc[2]):
                missing.append("matching LORA_OUT.ST CRC32")
        elif expect == "vae":
            sequence = (*sequence[:6], "VA64_PROBE_OK", "VAE_WEIGHTS_OK", "VAE_START", "VAE_OK",
                        *sequence[6:-1], "GPU_RGB.F32_OK", "Cold reset")
            chunks = re.findall(r"^VAE_CHUNK=(\d+) VAE_CHUNK_MS=(\d+)$", text, re.M)
            total = re.findall(r"^VAE_TOTAL_MS=([1-9]\d*)$", text, re.M)
            if not chunks or [int(c[0]) for c in chunks] != list(range(1, len(chunks) + 1)) or len(total) != 1:
                missing.append("sequential timed vae chunks")
            mem_crc = re.search(r"^VAE_RGB_CRC32_MEM=([0-9A-F]{8})$", text, re.M)
            disk_crc = re.search(r"^VAE_RGB_BYTES=([1-9]\d*) VAE_RGB_CRC32_DISK=([0-9A-F]{8})$", text, re.M)
            if not mem_crc or not disk_crc or mem_crc[1] != disk_crc[2]:
                missing.append("matching GPU_RGB.F32 CRC32")
        lines = [line.removeprefix("[gp104] ") for line in text.splitlines()]
        if [line for line in lines if line in sequence] != list(sequence):
            missing.append("ordered GR dispatch and teardown")
    if expect in ("acr", "compute", "dit", "train", "vae", "live"):
        faults = ("GR_INCOMPLETE", "ACR_INCOMPLETE", "Runlist drain timeout", "SEC2 unload timeout")
        if expect in ("train", "live"):
            faults += ("LIVE_INPUT_ERROR", "PREVIEW_NONFINITE", "LIVE_ENCODER_ERROR", "THERM_TRIP_C=", "THERM_SENSOR_INVALID",
                       "LIVE_CAP.BIN_WRITE_ERROR", "LIVE_AUD.PCM_WRITE_ERROR",
                       "TRAIN_INPUT_ERROR", "TRAIN_WEIGHTS_ERROR", "TRAIN_ARENA_OVERFLOW",
                       "TRAIN_NONFINITE", "LORA_OUT.ST_WRITE_ERROR", "LORA_OUT.ST_CRC_MISMATCH")
        elif expect == "vae":
            faults += ("VAE_INPUT_ERROR", "VAE_WEIGHTS_ERROR", "VAE_ARENA_OVERFLOW",
                       "VAE_NONFINITE", "GPU_RGB.F32_WRITE_ERROR", "GPU_RGB.F32_CRC_MISMATCH")
        if any(fault in text for fault in faults):
            missing.append("clean shutdown")
    if "VECTOR " in text or missing:
        raise SystemExit(f"Probe incomplete or faulted. Missing {missing}")


def _verify_lora(args, lora, blob):
    verify_script = Path(__file__).with_name("verify_lora_comfy.py")
    if verify_script.is_file():
        rank = _resolve_lora_rank(args, blob)
        subprocess.run([sys.executable, str(verify_script), str(lora), "--rank", str(rank)], check=True)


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
    elif expect == "live":
        for name, (size, crc) in live_artifacts(text).items():
            dest = {"LORA_OUT.ST": args.lora_out, "PREVIEW.F32": args.preview_out}.get(name) or log.with_name(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            transfer(args, args.volume + name, dest, timeout=600)
            blob = dest.read_bytes()
            if len(blob) != size or zlib.crc32(blob) != crc:
                raise ValueError(f"{name} length or CRC32 mismatch")
            if name == "LORA_OUT.ST":
                _verify_lora(args, dest, blob)
            print(f"Verified {dest} bytes={size} crc32={crc:08X}")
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
        if args.preview_out:
            size, crc = preview_metadata(text)
            args.preview_out.parent.mkdir(parents=True, exist_ok=True)
            transfer(args, args.volume + "PREVIEW.F32", args.preview_out)
            preview = args.preview_out.read_bytes()
            if len(preview) != size or zlib.crc32(preview) != crc:
                raise ValueError("PREVIEW.F32 length or CRC32 mismatch")
            print(f"PREVIEW_VERIFIED path={args.preview_out} bytes={size} crc32={crc:08X}")
        _verify_lora(args, lora, blob)
    elif expect == "vae":
        disk_m = re.search(r"^VAE_RGB_BYTES=([1-9]\d*) VAE_RGB_CRC32_DISK=([0-9A-F]{8})$", text, re.M)
        expected_bytes, expected_crc = int(disk_m[1]), int(disk_m[2], 16)
        if args.compare_rgb:
            ref_p = args.compare_rgb.replace("'", "''")
            cmp_py = (
                "import math, zlib, numpy as np; "
                f"a = np.fromfile(r'{args.drive}:\\GPU_RGB.F32', dtype=np.float32); "
                f"b = np.fromfile(r'{ref_p}', dtype=np.float32); "
                "assert a.size == b.size, f'size {a.size} != {b.size}'; "
                "ca = zlib.crc32(a.tobytes()) & 0xFFFFFFFF; "
                "cb = zlib.crc32(b.tobytes()) & 0xFFFFFFFF; "
                "exact = bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))); "
                "diff = a.astype(np.float64) - b.astype(np.float64); "
                "mse = float(np.mean(diff * diff)); "
                "psnr = float('inf') if mse == 0.0 else 10.0 * math.log10(1.0 / mse); "
                "max_abs = float(np.max(np.abs(diff))); "
                "print(f'VAE_RGB_COMPARE bytes={a.nbytes} crc_uefi={ca:08X} crc_ref={cb:08X} exact_bitwise={exact} psnr={psnr:.2f} max_abs={max_abs:.4e}')"
            )
            py_exe = (args.remote_python or "python").replace("'", "''")
            print(remote(args, f"& '{py_exe}' -c \"{cmp_py}\""))
        if args.rgb_out:
            args.rgb_out.parent.mkdir(parents=True, exist_ok=True)
            transfer(args, args.volume + "GPU_RGB.F32", args.rgb_out, timeout=300)
            blob = args.rgb_out.read_bytes()
            if len(blob) != expected_bytes:
                raise ValueError(f"GPU_RGB.F32 length mismatch: got {len(blob)}, expected {expected_bytes}")
            actual_crc = zlib.crc32(blob) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise ValueError(f"GPU_RGB.F32 CRC32 mismatch: got {actual_crc:08X}, expected {expected_crc:08X}")
            print(f"GPU_RGB_VERIFIED path={args.rgb_out} bytes={len(blob)} crc32={actual_crc:08X}")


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
    parser.add_argument("--expect", choices=("dma", "acr", "compute", "dit", "train", "vae", "live"), default="compute")
    parser.add_argument("--vae-dims", default="5x60x104", help="Latent TxHxW written to USB:\\VAE_RUN.ARM")
    parser.add_argument("--remote-vae-wbin", help="Remote Windows path to copy as USB:\\WAN_VAE.WBIN")
    parser.add_argument("--remote-latent", help="Remote Windows path to copy as USB:\\GPU_LAT.F32")
    parser.add_argument("--compare-rgb", help="Remote reference RGB FP32 path on target host to compare against USB:\\GPU_RGB.F32")
    parser.add_argument("--rgb-out", type=Path, help="Optional local output path for fetched USB:\\GPU_RGB.F32")
    parser.add_argument("--train-dat", type=Path, help="Local WANDAT01 file to upload as USB:\\TRAIN.DAT")
    parser.add_argument("--remote-train-dat", help="Remote Windows path on target host to copy as USB:\\TRAIN.DAT")
    parser.add_argument("--train-cfg", type=Path, help="Local ASCII TRAIN.CFG to upload as USB:\\TRAIN.CFG")
    parser.add_argument("--train-cfg-text", help="Inline ASCII TRAIN.CFG content to write as USB:\\TRAIN.CFG")
    parser.add_argument("--live-train", action="store_true", help="Select unified live trainer")
    live = parser.add_mutually_exclusive_group()
    live.add_argument("--live-cfg", type=Path)
    live.add_argument("--live-cfg-text")
    for flag in ("wan-wbin", "taehv-enc", "taehv", "prompt"):
        parser.add_argument("--" + flag, type=Path, help="Local live input, otherwise reuse USB copy")
    parser.add_argument("--rank", type=int, help="Expected LoRA rank for verify_lora_comfy.py")
    parser.add_argument("--preview-out", type=Path, help="Download and verify the last TRAIN.CFG preview")
    parser.add_argument("--lora-out", type=Path, help="Local output path for fetched USB:\\LORA_OUT.ST")
    parser.add_argument("--remote-host", default=os.getenv("WAN_REMOTE_HOST"))
    parser.add_argument("--remote-python", default=os.getenv("WAN_REMOTE_PYTHON", "python"))
    parser.add_argument("--ssh-key", default=os.getenv("WAN_SSH_KEY"))
    parser.add_argument("--ssh-bin", default=os.getenv("WAN_SSH_BIN"))
    parser.add_argument("--usb-drive", default=os.getenv("WAN_USB_DRIVE"))
    parser.add_argument("--usb-label", default=os.getenv("WAN_USB_LABEL"))
    parser.add_argument("--log-out", type=Path, default=os.getenv("WAN_LOG_OUT") or ROOT / "build/gp104.log")
    args = parser.parse_args()
    if args.live_train:
        if args.expect not in ("compute", "live"):
            parser.error("--live-train conflicts with --expect")
        args.expect = "live"
    if args.expect != "live" and any((args.live_cfg, args.live_cfg_text is not None, args.wan_wbin,
                                      args.taehv_enc, args.taehv, args.prompt)):
        parser.error("Live input flags require --live-train")
    configure(parser, args)
    if (args.arm or args.no_arm) and not args.stage_only:
        parser.error("Use --arm/--no-arm only with --stage-only")
    if args.train_dat and args.remote_train_dat:
        parser.error("Pass at most one of --train-dat or --remote-train-dat")
    if args.train_cfg and args.train_cfg_text is not None:
        parser.error("Pass at most one of --train-cfg or --train-cfg-text")
    if args.expect != "train" and any(
        v is not None for v in (args.train_dat, args.remote_train_dat, args.train_cfg, args.train_cfg_text, args.preview_out if args.expect != "live" else None)
    ):
        parser.error("Training input flags require --expect train")
    if args.rank is not None and not (1 <= args.rank <= 16):
        parser.error("Expected --rank in 1..16")
    if args.timeout is None:
        args.timeout = 2400 if args.expect in ("live", "train") else (2100 if args.expect == "dit" else (600 if args.expect == "vae" else 360))
    if args.timeout <= 0:
        parser.error("Expected positive timeout")
    if args.fetch_log:
        return fetch(args)
    default_efi = EFI.with_name("BOOTX64.EFI") if args.expect in ("dit", "train", "vae", "live") else EFI
    if args.expect == "live":
        stage_live_inputs(args)
    elif args.expect in ("train", "vae", "dit"):
        remote(args, args.check + rf"if (Test-Path -LiteralPath '{args.drive}:\LIVE_TRAIN.CFG') "
               rf"{{Remove-Item -LiteralPath '{args.drive}:\LIVE_TRAIN.CFG'}}")
    if args.expect == "train":
        stage_train_inputs(args)
    elif args.expect == "vae":
        stage_vae_inputs(args)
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
