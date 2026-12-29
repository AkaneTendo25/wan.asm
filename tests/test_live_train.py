"""Exercise the same scene and codec entry points as the unified EFI."""
import ctypes as C
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("WAN_DATA_DIR", ROOT / "build"))


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    base = tmp_path_factory.mktemp("live")
    obj = base / "live.o"
    subprocess.run(["nasm", "-f", "elf64", "-Werror", "-Iasm/",
                    "asm/uefi/gp104_scene.inc", "-o", obj], cwd=ROOT, check=True)
    subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", base / "live.so", obj], check=True)
    lib = C.CDLL(str(base / "live.so"))
    lib.live_scene.argtypes = [C.c_void_p, C.c_void_p, C.c_uint]
    return lib


def render(scene, angle):
    bgr = np.empty((192, 320, 4), np.uint8)
    rgb = np.empty((192, 320, 3), np.float32)
    scene.live_scene(bgr.ctypes.data, rgb.ctypes.data, angle)
    np.testing.assert_array_equal(bgr[:, :, 2::-1], np.rint(rgb * 255))
    assert rgb.min() >= 0 and rgb.max() <= 1
    return rgb


def test_scene(scene):
    assert np.abs(render(scene, 0) - render(scene, 30)).mean() > 0.02


@pytest.mark.parametrize("decoder", ["taew2_1.wbin", "taew2_1_int8.wbin"])
def test_roundtrip(scene, decoder, tmp_path):
    if not (DATA / "TAEHV_ENC.WBIN").exists() or not (DATA / decoder).exists():
        pytest.skip("local TAEHV weights required")
    subprocess.run(["make", "build/libwan_kernels.so"], cwd=ROOT, check=True)
    lib = C.CDLL(str(ROOT / "build/libwan_kernels.so"))
    p, u = C.c_void_p, C.c_uint
    lib.taehv_enc_scratch.restype = C.c_size_t
    lib.taehv_enc.argtypes = [p, p, p, p, u, u, u]
    lib.decode_rect.argtypes = [p, C.c_size_t, p, u, p, u, u]
    x = render(scene, 0)
    z = np.full((16, 24, 40), np.nan, np.float32)
    y = np.full((3, 192, 320), np.nan, np.float32)
    buf = np.empty(lib.taehv_enc_scratch(192, 320, 1), np.uint8)
    enc = (DATA / "TAEHV_ENC.WBIN").read_bytes()
    dec = (DATA / decoder).read_bytes()
    assert lib.taehv_enc(enc, x.ctypes.data, z.ctypes.data, buf.ctypes.data, 192, 320, 1) == 0
    assert np.isfinite(z).all()
    lib.decode_rect(dec, len(dec), z.ctypes.data, 24, y.ctypes.data, 40, 1)
    assert np.isfinite(y).all()
    psnr = -10 * np.log10(np.mean((x - y.transpose(1, 2, 0)) ** 2))
    print(decoder, psnr, "dB")
    assert psnr >= 18


def test_auto_open_status(tmp_path):
    """Run the firmware selector with one EFI status per attempted open."""
    boot = (ROOT / "asm/uefi/gp104_boot.inc").read_text()
    selector = boot[boot.index("gp_load_auto:"):boot.index("gp_load_model_prompt:")]
    asm = """
default rel
global gp_load_auto
%macro line 1
    jmp %%emit
%%msg: db %1,0
%%emit:
    lea rax,[%%msg]
    mov [rsi],rax
%endmacro
open_file:
    mov rax,[rdi]
    add rdi,8
    ret
live_cfg_path:
gt_dat_name:
gv_arm_name:
file:
""" + selector + """
    mov eax,2
    ret
live_load:
gp_load_train:
gp_load_vae:
    xor eax,eax
    ret
"""
    (tmp_path / "selector.asm").write_text(asm)
    subprocess.run(["nasm", "-f", "elf64", "-Werror", "selector.asm", "-o", "selector.o"],
                   cwd=tmp_path, check=True)
    subprocess.run(["ld", "-shared", "-z", "noexecstack", "selector.o", "-o", "selector.so"],
                   cwd=tmp_path, check=True)
    select = C.CDLL(str(tmp_path / "selector.so")).gp_load_auto
    select.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_char_p)]
    absent = 0x800000000000000E
    statuses = (C.c_uint64 * 3)
    msg = C.c_char_p()
    assert select(statuses(absent, absent, absent), C.byref(msg)) == 2
    assert select(statuses(0, 14, 14), C.byref(msg)) == 0
    for i, mode in enumerate((b"LIVE", b"TRAIN", b"VAE")):
        for error in (14, 0x8000000000000007):
            codes = statuses(absent, absent, absent)
            codes[i] = error
            msg.value = None
            assert select(codes, C.byref(msg)) == 1
            assert msg.value == mode + b"_INPUT_ERROR"


def test_live_window_lifetime():
    live = (ROOT / "asm/uefi/gp104_live.inc").read_text()
    hud = (ROOT / "asm/uefi/gp104_live_hud.inc").read_text()
    clear = "mov byte [live_fw_window],0"
    assert clear in live.split("live_stop:")[1].split(".done:")[0]
    assert clear in live.split("live_menu:")[1].split(".release:")[1].split(".free_all:")[0]
    present = hud.split("lh_present:")[1].split("mov byte [live_fw_window],1")[1].split("    ret")[0]
    assert present.count(clear) == 1
    assert present.rindex("jc .out") < present.index(clear) < present.index(".out:")


def test_efi_images():
    names = ["BOOTX64.EFI", "BOOTX64_UEFI_BS.EFI", "BOOTX64_GP104.EFI"]
    subprocess.run(["make", *["build/" + n for n in names]], cwd=ROOT, check=True)
    for name in names:
        data = (ROOT / "build" / name).read_bytes()
        pe = int.from_bytes(data[60:64], "little")
        assert data[:2] == b"MZ" and data[pe:pe+6] == b"PE\0\0\x64\x86"
        assert int.from_bytes(data[pe+92:pe+94], "little") == 10
        for marker in (b"L:LIVE", b"WLIV0001", b"LIVE_CAP.BIN_WRITE_ERROR",
                       b"LIVE_AUD.PCM_WRITE_ERROR", b"LIVE_TRAIN_OK", "\\LIVE_TRAIN.CFG".encode("utf-16le")):
            assert (marker in data) == (name == names[0])


@pytest.fixture(scope="module")
def hud(tmp_path_factory):
    """Run the firmware renderer, tracker and record writer with RAM in place of GOP."""
    tmp = tmp_path_factory.mktemp("hud")
    src = ROOT / "asm/uefi"
    system = (src / "uefi_sys.asm").read_text()
    live = (src / "gp104_live.inc").read_text()
    capture = (src / "gp104_live_capture.inc").read_text()
    asm = system[system.index("default rel"):system.index("%macro restore")]
    asm += system[system.index("%macro restore"):system.index("%endmacro", system.index("%macro restore"))+9]
    asm += "\n" + (src / "uefi_demo.asm").read_text().split("demo_logo:")[0]
    asm += """
%define UEFI
%include "ui_draw.inc"
%include "uefi/uefi_tracker.asm"
section .bss
num_buf: resb 32
fb_base: resq 1
menu_fb equ fb_base
fb_width: resd 1
fb_height: resd 1
fb_stride: resd 1
fb_format: resd 1
gt_step_idx: resd 1
gt_steps: resd 1
gt_stats_host: resq 1
gt_preview_ptr: resq 1
gt_dat_alloc: resq 1
gp_gop_base: resq 1
bar1: resq 1
bar2: resq 1
saved_bar1: resd 1
saved_bar2: resd 1
hda_stream: resq 1
tsc_ms: resq 1
gp_idle_hook: resq 1
GT_OUT_BYTES equ 48*1024*1024
section .text
global render_hud, mix
mix:
    call tracker_render
    mov eax,[pcm_bytes]
    ret
gp_dispatch_error:
gp104_abort_run:
wait_bars:
    ud2
gp104_therm_guard:
    mov eax,55
    clc
    ret
ticks:
    mov eax,150
    ret
render_hud:
    save
    mov [fb_width],edi
    add edi,7
    mov [live_pitch],edi
    mov [fb_height],esi
    mov [live_phys],rdx
    mov [gp_gop_base],rdx
    ; Keep both mock GPU apertures outside userspace, even for low GOP buffers.
    mov rax,0xffff800000000000
    mov [bar1],rax
    mov [bar2],rax
    mov [live_buf],rcx
    mov [live_cap],r8
    mov [live_fmt],r9d
    mov dword [lv_record],1
    mov dword [lv_limit],40
    mov dword [lv_steps],28
    mov dword [lv_every],4
    mov dword [gt_steps],28
    mov qword [tsc_ms],1
    lea rax,[live_z]
    mov [gt_preview_ptr],rax
    call live_size
    jc gp104_abort_run
    lea rdi,[live_left]
    lea rsi,[live_rgb]
    xor edx,edx
    call live_scene
    call live_capture_init
    mov dword [gt_step_idx],0
    call live_draw
    mov qword [gp_idle_hook],1
    call live_draw
    call live_capture
    mov dword [gt_step_idx],1
    mov dword [live_loss+4],0x3f800000
    call live_draw
    mov rax,[live_tail]
    sub rax,[live_cap]
    restore
"""
    asm += system[system.index("append_uint:"):system.index("uefi_progress_tick:")]
    asm += live[:live.index("live_read:")] + live[live.index("live_size:"):live.index("live_setup:")]
    asm += capture[:capture.index("live_save:")] + '\n%include "uefi/gp104_live_hud.inc"\n'
    (tmp / "hud.asm").write_text(asm)
    subprocess.run(["nasm", "-f", "elf64", "-Iasm/", "-Werror", tmp / "hud.asm",
                    "-o", tmp / "hud.o"], cwd=ROOT, check=True)
    subprocess.run(["ld", "-shared", "-z", "noexecstack", "-Bsymbolic",
                    tmp / "hud.o", "-o", tmp / "hud.so"], check=True)
    lib = C.CDLL(str(tmp / "hud.so"))
    lib.render_hud.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
    return lib


def test_config(hud):
    values = (C.c_uint32 * 12)()
    def parse(data):
        return hud.live_parse_cfg(data, len(data), values)
    assert parse(b"") == 0
    assert parse(b"\n") == 0
    assert list(values) == [28, 4, 0x399d4952, 1337, 0, 0, 0, 1, 1, 1, 40, 0]
    assert parse(b" #test\r\nsteps = 200 # last\r\npreview_every=0\nfuture=on\nseed=4294967295\n"
                 b"lr=5e-4\nangle=20\ntimesteps=uniform\nrecord=1\nsave_lora=0\nsave_previews=0\n"
                 b"audio=0\nmax_record_frames=2\nrotate_at=28") == 0
    assert list(values) == [200, 0, 0x3a03126f, 4294967295, 20, 1, 1, 0, 0, 0, 2, 28]
    assert parse(b"timesteps=dmd4\nlr=0.0005") == 0
    for bad in (b"steps=201", b"steps=0", b"audio=2", b"lr=nan", b"timesteps=x", b"seed=4294967296"):
        assert parse(bad) != 0


@pytest.mark.parametrize("w,h", [(800, 600), (1024, 768), (1280, 720), (1280, 1024), (1920, 1080)])
def test_hud(hud, w, h):
    import zlib
    from tools.pack_live_capture import parse
    for mod_name in ("examples/hypernova.mod", "examples/neon_highway.mod"):
        mod = (ROOT / mod_name).read_bytes()
        assert len(mod) <= 6144
        pcm = C.create_string_buffer(44100 * 30 * 4)
        nbytes = hud.mix(pcm, mod, len(mod))
        assert 0 < nbytes <= len(pcm)
        assert any(pcm.raw[:nbytes])
    screen = np.full((h+2, w+7), 0xdeadbeef, np.uint32)
    buf = np.full((h+2, w), 0xdeadbeef, np.uint32)
    cap = bytearray(5_000_000)
    fmt = int(w > 800)
    n = hud.render_hud(w, h, screen[1:].ctypes.data, buf[1:].ctypes.data, C.addressof(C.c_char.from_buffer(cap)), fmt)
    assert np.all(screen[:, w:] == 0xdeadbeef)
    assert np.all(screen[[0, -1]] == 0xdeadbeef) and np.all(buf[[0, -1]] == 0xdeadbeef)
    pixels = buf[1:-1] if fmt else (buf[1:-1].byteswap() >> 8)
    np.testing.assert_array_equal(screen[1:-1, :w], pixels)
    cap[60:64] = zlib.crc32(cap[64:n]).to_bytes(4, "little")
    target, rows = parse(cap[:n])
    scale = 2 if w > 1280 or w*h > 960000 else 1
    assert rows[0]["hud"].shape == (h//scale, w//scale, 3)
    assert rows[0]["temp"] == 55 and rows[0]["ms"] == 150
    assert target.std() > 30 and rows[0]["hud"].std() > 15


def test_pack(tmp_path):
    import contextlib
    import io
    import shutil
    import wave
    import zlib
    from PIL import Image
    from tools import pack_live_capture as pack

    body = bytes(pack.RGB)
    for kind, payload in enumerate((b"\x03\x02\x01\0"*48, b"\1"*pack.RGB, bytes(pack.LATENT)), 1):
        body += pack.RECORD.pack(kind, 0, 100, .25, .5, 65, 17, len(payload)) + payload

    def wrap(data):
        return pack.HEADER.pack(b"WLIV0001", 1, 1, 800, 600, 8, 6, 320, 192, 1, 1,
                                44100, 2, 16, zlib.crc32(data)) + data

    cap, pcm = tmp_path / "LIVE_CAP.BIN", tmp_path / "LIVE_AUD.PCM"
    cap.write_bytes(wrap(body))
    pcm.write_bytes(bytes(44100 * 4))
    out = tmp_path / "out"
    movie = bool(shutil.which("ffmpeg"))
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        pack.extract(cap, out, pcm, mp4=movie)
    assert "PSNR=48.131dB MAE=1.0000" in log.getvalue()
    assert Image.open(out / "target.png").size == (320, 192)
    assert Image.open(out / "preview_step_00.png").getpixel((0, 0)) == (1, 1, 1)
    assert Image.open(out / "hud_step_00.png").getpixel((0, 0)) == (1, 2, 3)
    assert np.load(out / "latent_step_00.npy").shape == (16, 1, 24, 40)
    with wave.open(str(out / "audio.wav")) as audio:
        assert audio.getparams()[:4] == (2, 2, 44100, 44100)
    if movie:
        assert (out / "live.mp4").stat().st_size
        if shutil.which("ffprobe"):
            durations = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "stream=duration",
                 "-of", "csv=p=0", "live.mp4"], cwd=out, text=True).split()
            assert len(durations) == 2
            assert all(abs(float(d) - 1.1) <= .04 for d in durations)
    for bad in (b"!" + wrap(body)[1:], wrap(body)[:-1], wrap(body[:-1]),
                wrap(body[:pack.RGB] + b"\4" + body[pack.RGB+1:])):
        with pytest.raises(ValueError):
            pack.parse(bad)


@pytest.mark.parametrize("text", [None, ""])
def test_live_defaults(monkeypatch, text):
    from types import SimpleNamespace
    from tools import run_gp104_uefi_remote as remote

    args = SimpleNamespace(live_cfg=None, live_cfg_text=text, wan_wbin=None, taehv_enc=None,
                           taehv=None, prompt=None, check="", drive="E")
    calls = []
    monkeypatch.setattr(remote, "remote", lambda _, cmd: calls.append(cmd))
    remote.stage_live_inputs(args)
    assert "FromBase64String('Cg==')" in calls[-1]  # One newline.
    assert "TRAIN.DAT" not in "".join(calls)
    for name in ("WAN.WBIN", "TAEHV_ENC.WBIN", "TAEHV.WBIN", "PROMPT.F32"):
        assert calls[0].index(name) < calls[0].index("LIVE_CAP.BIN")


def test_train_cleanup(monkeypatch):
    from types import SimpleNamespace
    from tools import run_gp104_uefi_remote as remote

    args = SimpleNamespace(train_dat=None, remote_train_dat=None, train_cfg=None,
                           train_cfg_text=None, check="", drive="E")
    calls = []
    monkeypatch.setattr(remote, "remote", lambda _, cmd: calls.append(cmd))
    remote.stage_train_inputs(args)
    assert r"Remove-Item -LiteralPath 'E:\PREVIEW.F32'" in calls[-1]


def test_live_remote(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import zlib
    from tools import run_gp104_uefi_remote as remote

    args = SimpleNamespace(live_cfg=None, live_cfg_text="record=1", wan_wbin=None,
                           taehv_enc=tmp_path / "enc", taehv=None, prompt=None, check="",
                           drive="E", volume="host:E:/", expect="live", log_out=tmp_path / "GP104.LOG",
                           lora_out=None, preview_out=None)
    calls = []
    monkeypatch.setattr(remote, "remote", lambda _, cmd: calls.append(cmd))
    monkeypatch.setattr(remote, "transfer", lambda _, src, dst, timeout: calls.append(dst))
    args.taehv_enc.write_bytes(bytes(2949824))
    remote.stage_live_inputs(args)
    assert "TRAIN.DAT" not in "".join(calls)
    assert "TAEHV_ENC.WBIN" not in calls[0]
    assert all(name in calls[0] for name in ("GP104.ARM", "LIVE_TRAIN.CFG", "VAE_RUN.ARM", "LIVE_CAP.BIN", "LIVE_AUD.PCM",
                                             "LORA_OUT.ST", "PREVIEW.F32"))
    assert calls[1] == "host:E:/TAEHV_ENC.WBIN"
    assert calls[2].index("PROMPT.F32") < calls[2].index("LIVE_TRAIN.CFG")
    def interrupt(*args, **kwargs):
        raise OSError("interrupted")

    calls.clear()
    monkeypatch.setattr(remote, "transfer", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        remote.stage_live_inputs(args)
    assert len(calls) == 1 and "WriteAllBytes" not in calls[0] and "TRAIN.DAT" not in calls[0]
    files = {"LORA_OUT.ST": b"lora", "PREVIEW.F32": bytes(61440), "LIVE_CAP.BIN": b"data", "LIVE_AUD.PCM": bytes(4)}
    crc = {name: f"{zlib.crc32(data):08X}" for name, data in files.items()}
    log = f"""[gp104] Auto-mode armed: self-disarmed \\EFI\\BOOT\\BOOTX64.EFI
stage=PRE_GPU
VRAM_MIB=8192
VRAM_8192_OK
PRAMIN_RW_OK
BAR1_RW_OK
BAR2_MMU_OK
CRC32_SRC=40FC470B CRC32_DST=40FC470B
DMA_CE_CRC_OK
GP104_FW_CRC_OK
LIVE_STEPS=1 LIVE_PREVIEW_EVERY=5
LIVE_INPUT_OK
LIVE_ENC_MS=10 LIVE_TARGET_CRC32=12345678
ACR_PASS
GRCTX_SIZE=000B8B00
FECS_BIND_OK
FECS_GOLDEN_OK
PGRAPH_0xC1C0_BOUND
VEC_ADD_CHECKED=4096 MISMATCH=0
SM61_COMPUTE_VEC_ADD_OK
TRAIN_WEIGHTS_OK
TRAIN_INIT_OK
TRAIN_START
PREVIEW_STEP=0 PREVIEW_MS=20 PREVIEW_CRC32=00000000
TRAIN_STEP=1 LOSS_E6=12 GNORM_E6=345 TRAIN_STEP_MS=123 TEMP_C=50
PREVIEW_STEP=1 PREVIEW_MS=20 PREVIEW_CRC32={crc['PREVIEW.F32']}
LORA_CRC32_MEM={crc['LORA_OUT.ST']}
TRAIN_TOTAL_MS=200
TRAIN_OK
GR_CHANNEL_STOPPED
ACR_UNLOAD_OK
Firmware BARs restored
[gp104] firmware restored
LIVE_RECORD=1 LIVE_SAVE_LORA=1 LIVE_SAVE_PREVIEWS=1
"""
    for name, data in files.items():
        key = name.split(".")[0]
        log += f"{key}_BYTES={len(data)} {key.removesuffix('_OUT')}_CRC32_DISK={crc[name]}\n{name}_OK\n"
    log += "LIVE_TRAIN_OK\n[gp104] Cold reset\n"
    remote.validate(log, "live")
    for marker in ("LIVE_TRAIN_OK", "TEMP_C=50", "PREVIEW_STEP=1", "LIVE_CAP.BIN_OK"):
        with pytest.raises((ValueError, SystemExit)):
            remote.validate(log.replace(marker, ""), "live")
    with pytest.raises(SystemExit):
        remote.validate(log.replace("LIVE_STEPS=1", "LIVE_STEPS=2"), "live")
    schedule = "LIVE_STEPS=1 LIVE_PREVIEW_EVERY=5\n"
    for replacement in ("", schedule * 2):
        with pytest.raises(SystemExit, match="configured live schedule"):
            remote.validate(log.replace(schedule, replacement), "live")
    for fault in ("LIVE_CAP.BIN_WRITE_ERROR", "LIVE_AUD.PCM_WRITE_ERROR"):
        with pytest.raises(SystemExit, match="clean shutdown"):
            remote.validate(log + fault, "live")
    for offset in (-1, 1):
        lines = log.splitlines()
        i = next(i for i, line in enumerate(lines) if line.startswith("TRAIN_STEP="))
        lines[i], lines[i + offset] = lines[i + offset], lines[i]
        with pytest.raises(SystemExit, match="preview after matching train step"):
            remote.validate("\n".join(lines), "live")
    verified = []
    args.rank = 4
    monkeypatch.setattr(remote.subprocess, "run", lambda cmd, check: verified.append(cmd))
    files["GP104.LOG"] = log.encode()
    monkeypatch.setattr(remote, "transfer", lambda _, src, dst, **kw: dst.write_bytes(files[Path(src).name]))
    remote.fetch(args)
    assert len(verified) == 1 and Path(verified[0][1]).name == "verify_lora_comfy.py"
    assert verified[0][2:] == [str(tmp_path / "LORA_OUT.ST"), "--rank", "4"]
    assert all((tmp_path / name).read_bytes() == data for name, data in files.items())
    files["LIVE_AUD.PCM"] = b"oops"
    with pytest.raises(ValueError, match="CRC32"):
        remote.fetch(args)
    verified.clear()
    disabled = log.split("LIVE_RECORD=")[0] + (
        "LIVE_RECORD=0 LIVE_SAVE_LORA=0 LIVE_SAVE_PREVIEWS=0\nLIVE_TRAIN_OK\n[gp104] Cold reset\n")
    files.clear()
    files["GP104.LOG"] = disabled.encode()
    remote.fetch(args)
    assert not verified
