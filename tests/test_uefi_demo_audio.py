"""Offline OVMF acceptance tests. Set WAN_EFI_FIXTURES to the tiny WBIN directory."""
from array import array
import io
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import wave

import pytest

from tools.make_uefi_img import build_image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ["BOOTX64.EFI", "BOOTX64_UEFI_BS.EFI"]


@pytest.mark.parametrize("name", IMAGES)
def test_application(name):
    data = (ROOT / "build" / name).read_bytes()
    assert len(data) < (160000 if name == "BOOTX64.EFI" else 120000) and data[:2] == b"MZ"
    offset, = struct.unpack_from("<I", data, 60)
    assert data[offset:offset+6] == b"PE\0\0\x64\x86"
    opt = offset + 24
    assert struct.unpack_from("<H", data, opt)[0] == 0x20b
    assert struct.unpack_from("<H", data, opt+68)[0] == 10


def diagnostic_module(channels=4):
    # Opposite polarity impulses in a loop, no melody or score.
    data = bytearray(1084 + 256 * channels + 128)
    data[1080:1084] = b"M.K." if channels == 4 else b"5CHN"
    data[950] = 4 if channels == 5 else 1
    struct.pack_into(">HBBHH", data, 42, 64, 0, 48, 0, 64)
    start = 1084 if channels == 4 else 1100
    data[start:start+4] = bytes.fromhex("01ac1000")
    if channels == 5:
        data[start+20:start+24] = bytes.fromhex("00000c00")
    data[-128] = 100
    data[-64] = 156
    return data


def wait_log(log, marker, proc):
    end = time.monotonic() + 90
    while time.monotonic() < end and proc.poll() is None:
        if log.exists() and marker in log.read_text(errors="replace"):
            return
        time.sleep(.1)
    pytest.fail(f"{marker} missing, exit={proc.poll()} " +
                (log.read_text(errors="replace")[-600:] if log.exists() else ""))


def wav_stats(path):
    data = bytearray(path.read_bytes())
    # Windows QEMU sometimes leaves both streaming length fields at zero.
    # Preserve the raw capture, finalise only the two lengths in a copy.
    if data[4:8] == data[40:44] == bytes(4):
        assert data[:4] == b"RIFF" and data[8:16] == b"WAVEfmt "
        assert data[36:40] == b"data" and len(data) % 4 == 0
        struct.pack_into("<I", data, 4, len(data)-8)
        struct.pack_into("<I", data, 40, len(data)-44)
        path.with_name("finalized.wav").write_bytes(data)
    with wave.open(io.BytesIO(data)) as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (44100, 2, 2)
        samples = array("h", stream.readframes(stream.getnframes()))
    assert samples
    rms = math.sqrt(sum(x*x for x in samples) / len(samples))
    peak = max(map(abs, samples))
    dc = sum(samples)/len(samples)
    print(f"{path} rms={rms:.2f} peak={peak} dc={dc:.3f}")
    assert 20 < rms and peak < 32767 and abs(dc) < rms / 10


def test_usb_fallback(tmp_path):
    test_guest(tmp_path, "BOOTX64.EFI", "auto", usb=True)


@pytest.mark.parametrize("name", IMAGES)
@pytest.mark.parametrize("mode", ["auto", "menu", "tiny", "vae", "five"])
def test_guest(tmp_path, name, mode, usb=False):
    if not os.getenv("WAN_EFI_FIXTURES"):
        pytest.skip("Set WAN_EFI_FIXTURES to the output of test_wan_vae_cli_autodetect")
    fixtures = Path(os.environ["WAN_EFI_FIXTURES"])
    qemu = Path(shutil.which("qemu-system-x86_64") or
                r"C:\Program Files\qemu\qemu-system-x86_64.exe")
    firmware = Path(os.getenv("OVMF_CODE", qemu.parent / "share/edk2-x86_64-code.fd"))
    cfg = tmp_path / "WAN.CFG"
    files = {"WAN.CFG": cfg, "WAN.WBIN": fixtures / "WanTiny.wbin",
             "PROMPT.F32": fixtures / "prompt.bin"}
    if mode not in ("vae", "five"):
        files["TAEHV.WBIN"] = fixtures / "TAEHVTiny.wbin"
    if mode != "tiny":
        files["WAN_VAE.WBIN"] = fixtures / "WanVAETiny.wbin"
    flags = {"auto": "autotest=1", "menu": "intro=1", "tiny": "autostart=1\nmusic=0",
             "vae": "intro=0", "five": "intro=1"}[mode]
    cfg.write_text(f"frames=1\nheight=4\nwidth=4\nthreads=1\ndmd=1\n{flags}\n", encoding="ascii")
    cmd = [str(qemu), "-machine", "q35", "-cpu", "max", "-m", "1024",
           "-drive", f"if=pflash,format=raw,readonly=on,file={firmware}",
           "-drive", "if=virtio,format=raw,file=disk.img",
           "-vga", "std", "-display", "none", "-monitor", "stdio", "-nic", "none",
           "-no-reboot", "-serial", "file:serial.log"]
    if usb:
        cmd[cmd.index("if=virtio,format=raw,file=disk.img")] = "if=none,id=stick,format=raw,file=disk.img"
        cmd += ["-device", "qemu-xhci", "-device", "usb-storage,drive=stick"]
    if mode in ("vae", "five"):
        cmd += ["-global", "VGA.vgamem_mb=2"]
    mod = tmp_path / "MUSIC.MOD"
    mod.write_bytes(diagnostic_module(5 if mode == "five" else 4))
    if mode != "five":
        files[mod.name] = mod
    if mode != "vae":
        cmd += ["-audiodev", "wav,id=snd0,path=out.wav", "-device", "intel-hda",
                "-device", "hda-duplex,audiodev=snd0"]
    build_image(tmp_path / "disk.img", ROOT / "build" / name, files, extra_mb=1,
                embedded_music=mod if mode == "five" else None)
    log = tmp_path / "serial.log"
    print(tmp_path, flush=True)
    with (tmp_path / "qemu.log").open("wb") as out, subprocess.Popen(
            cmd, cwd=tmp_path, stdin=subprocess.PIPE, stdout=out, stderr=out) as proc:
        def monitor(command):
            proc.stdin.write((command + "\n").encode())
            proc.stdin.flush()
            time.sleep(.35)

        try:
            if mode in ("menu", "vae", "five"):
                wait_log(log, "GOP menu ready", proc)
                time.sleep(.6)
                monitor("screendump first.ppm")
                monitor("screendump second.ppm")
                if mode in ("menu", "five"):
                    monitor("sendkey m")
                    monitor("sendkey m")
                monitor("sendkey spc" if mode == "five" else "sendkey ret")
            if mode != "auto":
                wait_log(log, "Playing 16fps", proc)
                monitor("screendump hud.ppm")
                if mode in ("menu", "five"):
                    monitor("sendkey m")
                monitor("sendkey q")
            assert proc.wait(timeout=90) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    serial = log.read_text(errors="replace")
    assert "FATAL" not in serial and "VECTOR " not in serial and "DONE frames=" in serial
    assert serial.count("LIVE PREVIEW") == (3 if mode in ("menu", "tiny") else 0)
    assert ("Decoding Wan2.1_VAE" if mode != "tiny" else "Decoding TAEHV") in serial
    assert ("GOP menu ready" in serial) == (mode in ("menu", "vae", "five"))
    assert ("HDA RUN" in serial) == (mode in ("menu", "five"))
    if mode in ("menu", "five"):
        assert ("stereo embedded" if mode == "five" else "stereo MUSIC.MOD") in serial
    if mode == "auto":
        assert "Playing 16fps" not in serial
        assert "TAEHV.WBIN" in serial and "WAN_VAE.WBIN" in serial
        return
    from PIL import Image, ImageChops
    for shot in tmp_path.glob("*.ppm"):
        Image.open(shot).save(shot.with_suffix(".png"))
    if mode in ("menu", "vae", "five"):
        first, second = [Image.open(tmp_path / f"{n}.ppm") for n in ("first", "second")]
        assert bool(ImageChops.difference(first, second).getbbox()) == (mode in ("menu", "five"))
        if mode in ("menu", "five"):
            assert len(first.getcolors(65536)) > 12
            assert "GOP frames=" in serial
            wav_stats(tmp_path / "out.wav")
            assert serial.count("HDA toggle") == 3
    hud = Image.open(tmp_path / "hud.ppm")
    assert hud.size == ((800, 600) if mode in ("vae", "five") else (1024, 768))

    def bright(a, b):
        return hud.crop((24, a, hud.width, b)).convert("L").getextrema()[1] > 100
    assert bright(7, 14) and not bright(15, 27) and bright(28, 42)
