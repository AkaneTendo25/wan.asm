"""Boot the standalone PCI display probe without GPU passthrough."""
import os
import zlib
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from tools.make_uefi_img import build_image

EFI = Path(__file__).resolve().parents[1] / "build/BOOTX64_GP104.EFI"


def test_gp104_efi_pe32_header():
    data = EFI.read_bytes()
    assert len(data) < 32768
    assert data[:2] == b"MZ"
    pe, = struct.unpack_from("<I", data, 60)
    assert data[pe:pe+4] == b"PE\0\0"
    assert struct.unpack_from("<H", data, pe+4)[0] == 0x8664
    opt = pe + 24
    assert struct.unpack_from("<H", data, opt)[0] == 0x20B
    assert struct.unpack_from("<H", data, opt+68)[0] == 10


def qemu_pair():
    linux = shutil.which("qemu-system-x86_64")
    if linux:
        for fd in ("OVMF/OVMF_CODE.fd", "OVMF/OVMF_CODE_4M.fd",
                   "edk2/x64/OVMF_CODE.fd", "qemu/edk2-x86_64-code.fd"):
            firmware = Path("/usr/share") / fd
            if firmware.is_file():
                return linux, firmware, str
    exe = "qemu-system-x86_64.exe"
    found = shutil.which(exe)
    if os.name == "nt" and not found:
        found = Path(os.environ["ProgramFiles"]) / "qemu" / exe
    if not found and shutil.which("cmd.exe") and shutil.which("wslpath"):
        folder = subprocess.check_output(
            ["cmd.exe", "/d", "/c", "echo", "%ProgramFiles%"], text=True).strip()
        root = subprocess.check_output(["wslpath", "-u", folder], text=True).strip()
        found = Path(root) / "qemu" / exe
    if not found:
        pytest.skip("QEMU x86-64 with OVMF required")
    windows = Path(found)
    firmware = windows.parent / "share/edk2-x86_64-code.fd"
    if windows.is_file() and firmware.is_file():
        if os.name == "nt":
            return windows, firmware, str

        def winpath(path):
            return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
        return windows, firmware, winpath
    pytest.skip("QEMU x86-64 with OVMF required")


ROOT = EFI.parents[1]


def local_tool(*args):
    prefix = ["wsl", "--exec"] if os.name == "nt" else []
    return subprocess.check_output(prefix + list(args), cwd=ROOT, timeout=30)


def relative(path):
    if os.name == "nt" and path.drive.lower() != ROOT.drive.lower():
        return local_tool("wslpath", "-u", str(path)).decode().strip()
    return Path(os.path.relpath(path, ROOT)).as_posix()


def fat_read(disk, *names):
    """Follow FAT32 chains, including multi-cluster files and directories."""
    with disk.open("rb") as f:
        def read(off, size):
            f.seek(off)
            return f.read(size)

        base = struct.unpack_from("<I", read(446, 16), 8)[0] * 512
        bpb = read(base, 512)
        sector, spc, reserved, fats = struct.unpack_from("<HBHB", bpb, 11)
        fat = base + reserved * sector
        data = fat + fats * sector * struct.unpack_from("<I", bpb, 36)[0]
        cluster = struct.unpack_from("<I", bpb, 44)[0]

        def chain(n):
            seen = set()
            while n < 0xffffff8:
                assert n >= 2 and n not in seen
                seen.add(n)
                yield read(data + (n-2)*sector*spc, sector*spc)
                n = struct.unpack("<I", read(fat+n*4, 4))[0] & 0xfffffff

        for name in names:
            directory = b"".join(chain(cluster))
            for i in range(0, len(directory), 32):
                entry = directory[i:i+32]
                if not entry[0]:
                    return None
                if entry[:11] == name:
                    cluster = (int.from_bytes(entry[20:22], "little") << 16 |
                               int.from_bytes(entry[26:28], "little"))
                    size = int.from_bytes(entry[28:32], "little")
                    break
            else:
                return None
        return b"".join(chain(cluster))[:size] if size else b""


@pytest.mark.parametrize("mode", ["manual", "armed", "fault", "alloc", "unified"])
def test_gp104_qemu_boot(tmp_path, mode):
    qemu, firmware, path = qemu_pair()
    disk = tmp_path / "probe.img"
    log = tmp_path / "serial.log"
    files = {}
    boot = EFI.with_name("BOOTX64.EFI") if mode == "unified" else EFI
    if mode in ("armed", "unified"):
        arm = tmp_path / "GP104.ARM"
        arm.write_bytes(b"1")
        files[arm.name] = arm
    if mode in ("fault", "alloc"):
        boot = tmp_path / f"{mode}.efi"
        local_tool("nasm", "-f", "bin", "-Iasm/", "-Werror", f"-DGP104_{mode.upper()}_TEST",
                   "asm/uefi/uefi_gp104_probe.asm", "-o", relative(boot))
    build_image(disk, boot, files, extra_mb=1)
    boot_path = (b"EFI        ", b"BOOT       ", b"BOOTX64 EFI")
    assert fat_read(disk, *boot_path) == boot.read_bytes()
    assert fat_read(disk, b"GP104   ARM") == (b"1" if files else None)
    assert fat_read(disk, b"GP104   LOG") is None
    result = subprocess.run([
        qemu, "-machine", "q35", "-cpu", "max", "-m", "512",
        "-drive", f"if=pflash,format=raw,readonly=on,file={path(firmware)}",
        "-drive", f"if=virtio,format=raw,file={path(disk)}",
        "-device", "pci-bridge,id=bridge,chassis_nr=1",
        "-device", "secondary-vga,bus=bridge",
        "-vga", "std", "-display", "none", "-monitor", "none", "-nic", "none",
        "-no-reboot", "-serial", f"file:{path(log)}",
    ], timeout=30, capture_output=True)
    assert result.returncode == 0, result.stderr
    serial = log.read_text(errors="replace")
    raw = fat_read(disk, b"GP104   LOG")
    assert raw, serial
    saved = raw.decode("ascii").replace("\r\n", "\n")
    assert saved in serial, serial
    assert "stage=PRE_GPU" in saved
    if mode == "alloc":
        assert "AllocatePages failed 8000000000000009" in saved
        assert "VECTOR " not in serial and "Poweroff" in saved
        assert fat_read(disk, *boot_path) == boot.read_bytes()
        return
    assert "CRC32_SRC=40FC470B" in saved
    if mode == "unified":
        assert "GP104_FW_MISSING_OR_INVALID" in saved
        assert "self-disarmed" in saved and "Cold reset" in saved
        assert "VECTOR " not in serial and "ACR_PASS" not in saved
        assert fat_read(disk, *boot_path) is None
        assert fat_read(disk, b"GP104   ARM") is None
        return
    assert "2MiB paging + PAT OK" in saved
    assert "GP104_FW_MISSING_OR_INVALID slot=00080000" in saved
    assert "firmware restored" in saved
    assert fat_read(disk, b"GP104   ARM") is None
    if mode in ("armed", "unified"):
        assert "self-disarmed" in saved and "Cold reset" in saved
        assert fat_read(disk, *boot_path) is None
    else:
        assert "self-disarmed" not in saved and "Poweroff" in saved
        assert fat_read(disk, *boot_path) == boot.read_bytes()
    if mode == "fault":
        assert "VECTOR 06 RIP " in saved and " CR2 " in saved
        return
    assert "VECTOR " not in serial, serial
    displays = [line for line in saved.splitlines() if "1234:1111 CLASS=03" in line]
    assert len(displays) == 2 and sum("BDF 00:" in line for line in displays) == 1
    assert "[gp104] NVIDIA GP104 (10DE:1B81) not found" in saved


@pytest.fixture(scope="module", params=["probe", "unified"])
def descriptors(tmp_path_factory, request):
    # Execute the production builder without any PCI access.
    folder = tmp_path_factory.mktemp("pascal")
    src = folder / "builder.asm"
    obj = relative(folder / "builder.o")
    exe = relative(folder / "builder")
    src.write_text("""
bits 64
default rel
global _start
section .bss
alignb 2097152
mem: resb 34*1024*1024
screen_off: resb 1
fb_base: resq 1
gp_gop_base: resq 1
d_ok: resb 1
gt_ok: resb 1
gv_ok: resb 1
fb_end: resq 1
log_buf: resq 1
log_len: resq 1
section .data
arena: dq mem
section .text
%macro say 1
%endmacro
%macro line 1
%endmacro
pci: dd 0xfc000000,0xe000000c,0,0xf000000c,1,0
config:
    lea rdx,[pci-0x10]
    mov eax,[rdx+rax]
    ret
map_range:
    mov [mem+108],ecx
hex16:
    ret
hex2:
hex4:
    ud2
hex8:
newline:
    ret
putc:
.screen:
    ud2
%include "uefi/gp104_pascal.inc"
section .bss
mmio: resb 0x520000
section .text
gr_sw_nonctx equ 0
gr_sw_ctx equ 0
gr_sw_bundle_init equ 0
gr_sw_method_init equ 0
dispatch_vec:
    ud2
%include "uefi/gp104_gr.inc"
_start:
    call map_apertures
    jc .fail
    lea rsi,[bar0]
    lea rdi,[mem+80]
    mov ecx,3
    rep movsq
    mov [mem+104],ebx
    mov eax,[mem+108]
    mov [mem+112],eax
    ; A higher, disjoint GOP must leave BAR2 uncached even with fb_base zero.
    mov rax,0x200000000
    mov [gp_gop_base],rax
    add rax,0x400000
    mov [fb_end],rax
    call map_apertures
    jc .fail
    cmp dword [mem+108],0x9b
    jne .fail
    mov rax,0x1f1000000
    mov [gp_gop_base],rax
    add rax,0x400000
    mov [fb_end],rax
    call map_apertures
    jc .fail
    call prepare_dma
    lea r15,[mem]
    mov dword [r15+0x22700],0x80000036|(6<<26)|(6<<9)
    mov dword [r15+0x22704],0x4f  ; CE sharing runlist 0 with GR
    mov dword [r15+0x22708],0x8000004f
    mov dword [r15+0x2270c],0x80000001
    mov dword [r15+0x22710],(5<<26)|(3<<21)|(17<<9)|0x36
    call find_ce
    jc .fail
    mov eax,[engine]
    mov [r15+12],eax
    mov eax,[run_id]
    mov [r15+16],eax
    mov eax,[reset_bit]
    mov [r15+20],eax
    mov dword [r15+56],0x8a
    mov dword [r15+60],0x4000008a
    mov dword [r15+64],0xbadf1100
%assign off 24
%rep 3
    mov ecx,[r15+off+32]
    call local_mib
    mov [r15+off],eax
%assign off off+4
%endrep
    mov dword [r15+0x22714],0x8006183e
    mov dword [r15+0x22718],3
    call find_gr
    jc .fail
    call gr_ce_mask
    jc .fail
    mov [r15+136],eax
    or dword [r15+0x22700],1<<21  ; no CE left on the GR runlist
    call gr_ce_mask
    jnc .fail
    mov eax,[engine]
    mov [r15+120],eax
    mov eax,[run_id]
    mov [r15+124],eax
    lea r15,[mmio]
    lea r14,[mem-SRC]
%assign g 0
%rep 3
    mov dword [r15+0x500c30+g],3
    mov dword [r15+0x500c34+g],4
    mov dword [r15+0x500c38+g],24
%assign g g+0x8000
%endrep
    call gr_layout
    jc .fail
    mov eax,[r15+0x4064d0]
    mov [mem+128],eax
    mov eax,[r15+0x514698+4*0x800]
    mov [mem+132],eax
    lea rsi,[mem]
    mov [rsi],rsi
    mov eax,[crc_src]
    mov [rsi+8],eax
    mov edx,0x1200000
.write:
    mov eax,1
    mov edi,1
    syscall
    test rax,rax
    jle .fail
    add rsi,rax
    sub rdx,rax
    jnz .write
    mov eax,60
    xor edi,edi
    syscall
.fail:
    ud2
""")
    flags = ["-DGP104_UNIFIED"] if request.param == "unified" else []
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", *flags, relative(src), "-o", obj)
    local_tool("ld", "-static", "-nostdlib", "-o", exe, obj)
    return local_tool(exe)


def test_gp104_pci_bars(descriptors):
    # BAR0 consumes 0x10, BAR1 0x14/18 and BAR2 0x1c/20.
    assert struct.unpack_from("<3QI", descriptors, 80) == (
        0xfc000000, 0xe0000000, 0x1f0000000, 0x24)


def test_bar2_cache_type(descriptors):
    # Keep GOP's WC mapping when the framebuffer lies inside BAR2.
    assert struct.unpack_from("<2I", descriptors, 108) == (0x1083, 0x9b)


def test_gmmu_v2(descriptors, request):
    def q(off):
        return struct.unpack_from("<Q", descriptors, off)[0]

    base = q(0)
    assert base % (2 << 20) == 0
    for off in (0x40000, 0x41000, 0x42000):
        assert q(off) == ((base+off+4096) >> 12 << 8) | 12
    assert q(0x43000) == 0x400009
    assert q(0x43010) == 0
    assert q(0x43018) == ((base+0x44000) >> 4) | 12
    for i in range(4):
        assert q(0x44000+i*8) == ((base+0x49000+i*4096) >> 4) | 13
    for i in range(16):
        off = 0x43000+16*(8+i)
        table = 0x50000+i*4096
        assert q(off) == 0
        assert q(off+8) == ((base+table) >> 4) | 12
        for j in range(512):
            physical = base+0x200000+i*0x200000+j*4096
            assert q(table+j*8) == (physical >> 4) | 13
    for i in range(8):
        off = 0x43000+16*(24+i)
        assert q(off) == ((0x05000000+i*0x200000) >> 4) | 9
        assert q(off+8) == 0
    unified = request.node.callspec.params["descriptors"] == "unified"
    if unified:
        for i in range(13):
            table = 0x60000 + i * 4096
            assert q(0x42008 + i*8) == ((base + table) >> 4) | 12
            for j in range(256):
                phys = 0x40000000 + (256*i+j)*0x200000
                assert q(table + j*16) == (phys >> 4) | 9
                assert q(table + j*16 + 8) == 0
    for offset, size in ((0x45000, 256), (0x46000, 32), (0x47000, 7168 if unified else 512)):
        assert q(offset+0x200) == (base+0x40000) | 0xc06
        assert q(offset+0x208) == (size << 20)-1


def test_pfifo_ce(descriptors):
    base, = struct.unpack_from("<Q", descriptors)
    assert struct.unpack_from("<Q", descriptors, 0x47008) == (base+0x49002,)
    assert struct.unpack_from("<II", descriptors, 0x47048) == (0x201000, 9 << 16)
    assert struct.unpack_from("<4I", descriptors, 0x48000) == (0x600e000, 0, 0, 0x4010)
    pb, size = struct.unpack_from("<II", descriptors, 0x4a000)
    assert pb == 0x202000 and size == 26 << 10
    assert struct.unpack_from("<26I", descriptors, 0x4b000) == (
        0x20018000, 0xc1b5,
        0x20048100, 0, 0x1000000, 0, 0x3000000,
        0x20028106, 1 << 24, 1, 0x200180c0, 0x186,
        0x20048100, 0, 0x3000000, 0, 0x2000000,
        0x20038090, 0, 0x203000, 0x1337c0de,
        0x20028106, 1 << 24, 1, 0x200180c0, 0x18e)


def test_crc32_ieee(descriptors):
    crc, = struct.unpack_from("<I", descriptors, 8)
    assert crc == zlib.crc32(descriptors[0x200000:]) == 0x40fc470b


def test_ptop_and_local_memory(descriptors):
    assert struct.unpack_from("<3I", descriptors, 12) == (5, 3, 17)
    assert struct.unpack_from("<I", descriptors, 136) == (0x40,)
    assert struct.unpack_from("<3I", descriptors, 24) == (8192, 7680, 0)


def test_gr_context_layout(descriptors):
    assert struct.unpack_from("<4I", descriptors, 120) == (0, 0, 0x090909, 14)
    patches = dict(struct.iter_unpack("<II", descriptors[0x20000:0x20000+82*8]))
    assert len(patches) == 82
    assert patches[0x40800c] << 8 == 0x3500000
    assert patches[0x408004] << 8 == 0x3520000
    assert patches[0x419b00] << 12 == 0x3600000
    alpha, beta = 0, 15*0xc00
    for gpc in range(3):
        for ppc, count in enumerate((2, 1, 2)):
            base = 0x503000 + gpc*0x8000 + ppc*0x200
            assert patches[base+0xf8] == alpha
            assert patches[base+0xf4] == beta
            assert patches[base+0xe4] == count*0x800
            alpha += count*0xc00
            beta += 2*0xba8
    assert patches[0x419b04] == 0x80000000 | (beta*32 >> 7)
    assert 0x3600000 + beta*32 <= 0x4000000


def test_remote_stage_configuration(monkeypatch):
    import sys
    from tools import run_gp104_uefi_remote as probe

    scripts, copies = [], []
    monkeypatch.setattr(probe, "remote", lambda args, script: scripts.append(script))
    monkeypatch.setattr(probe, "transfer", lambda args, src, dst: copies.append(dst))
    monkeypatch.setattr("shutil.which", lambda name, **kwargs: name)
    monkeypatch.setenv("WAN_REMOTE_HOST", "test.invalid")
    monkeypatch.setenv("WAN_SSH_KEY", "test-key")
    monkeypatch.setenv("WAN_USB_DRIVE", "X")
    monkeypatch.setenv("WAN_USB_LABEL", "Test's USB")
    monkeypatch.setattr(sys, "argv", ["probe", "--stage-only", "--usb-drive", "Z:"])
    probe.main()
    assert copies == ["test.invalid:Z:/EFI/boot/GP104.NEW"]
    assert all("Get-Volume -DriveLetter Z" in s and "Test''s USB" in s for s in scripts)
    assert r"Z:\GP104.ARM" in scripts[-1] and "if ($false)" in scripts[-1]


def test_remote_log_validation():
    from tools.run_gp104_uefi_remote import validate

    sample = """stage=PRE_GPU
VRAM_MIB=8192
VRAM_8192_OK
PRAMIN_RW_OK
BAR1_RW_OK
BAR2_MMU_OK
CRC32_SRC=40FC470B CRC32_DST=40FC470B
DMA_CE_CRC_OK
Firmware BARs restored
[gp104] firmware restored
"""
    validate(sample)
    acr_log = sample + "GP104_FW_CRC_OK\nACR_PASS\nPGRAPH_0xC1C0_BOUND\n[gp104] Cold reset\n"
    compute_log = sample.split("Firmware BARs")[0] + """GP104_FW_CRC_OK
ACR_PASS
GRCTX_SIZE=000B8B00
GR_CE_MASK=00000040
FECS_BIND_OK
FECS_GOLDEN_OK
PGRAPH_0xC1C0_BOUND
VEC_ADD_CHECKED=4096 MISMATCH=0
SM61_COMPUTE_VEC_ADD_OK
GR_CHANNEL_STOPPED
ACR_UNLOAD_OK
Firmware BARs restored
[gp104] firmware restored
[gp104] Cold reset
"""
    validate(acr_log, "acr")
    with pytest.raises(SystemExit, match="clean shutdown"):
        validate(acr_log + "ACR_INCOMPLETE\n", "acr")
    validate(compute_log, "compute")
    dit_log = (r"[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI" + "\n" +
               compute_log.replace("GP104_FW_CRC_OK", "GP104_FW_CRC_OK\nDIT_INPUT_OK")
               .replace("GR_CHANNEL_STOPPED", "DIT_WEIGHTS_OK\nDIT_ORDERED\n" +
                        "".join(f"DIT_STEP_MS={ms}\n" for ms in range(1, 5)) +
                        "DIT_TOTAL_MS=4\nDIT_OK\nGR_CHANNEL_STOPPED")
               .replace("[gp104] Cold reset", "GPU_LAT.F32_OK\n[gp104] Cold reset"))
    validate(dit_log, "dit")
    for marker in ("DIT_STEP_MS=3", "GPU_LAT.F32_OK", "DIT_OK", "ACR_UNLOAD_OK",
                   "GR_CHANNEL_STOPPED", "Firmware BARs restored", "DIT_TOTAL_MS=4"):
        with pytest.raises(SystemExit):
            validate(dit_log.replace(marker, ""), "dit")
    train_log = (r"[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI" + "\n" +
                 compute_log.replace("GP104_FW_CRC_OK", "GP104_FW_CRC_OK\nTRAIN_CFG_OK\nTRAIN_INPUT_OK")
                 .replace("GR_CHANNEL_STOPPED", "TRAIN_ARENA_BASE=78E00000\nTRAIN_ARENA_END=BD000000\n"
                          "TRAIN_WEIGHTS_OK\nTRAIN_INIT_OK\nTRAIN_START\n"
                          "TRAIN_STEP=1 LOSS_E6=261245 GNORM_E6=412345 TRAIN_STEP_MS=11880\n"
                          "TRAIN_STEP=2 LOSS_E6=240000 GNORM_E6=380000 TRAIN_STEP_MS=11750\n"
                          "LORA_CRC32_MEM=DEADBEEF\nTRAIN_TOTAL_MS=24000\nTRAIN_OK\nGR_CHANNEL_STOPPED")
                 .replace("[gp104] Cold reset",
                          "LORA_OUT_BYTES=43831234 LORA_CRC32_DISK=DEADBEEF\nLORA_OUT.ST_OK\n[gp104] Cold reset"))
    validate(train_log, "train")
    validate(train_log.replace("11880", "11880 TEMP_C=80"), "train")
    for bad in (
        train_log + "\nLIVE_CAP.BIN_WRITE_ERROR",
        train_log + "\nLIVE_AUD.PCM_WRITE_ERROR",
        train_log.replace("11750", "11750 TEMP_C=81"),
        train_log.replace("11750", "11750 TEMP_C=INVALID"),
        train_log.replace("LORA_CRC32_DISK=DEADBEEF", "LORA_CRC32_DISK=CAFEBABE"),
        train_log.replace("TRAIN_STEP=2", "TRAIN_STEP=3"),
        train_log.replace("TRAIN_TOTAL_MS=24000", "TRAIN_TOTAL_MS=1"),
        train_log.replace("TRAIN_STEP_MS=11880", "TRAIN_STEP_MS=0"),
        train_log.replace("LORA_OUT.ST_OK", ""),
        train_log.replace("TRAIN_OK", "TRAIN_NONFINITE"),
        train_log.replace("TRAIN_START", "TRAIN_START\nLOSS_HEX=7FC00000\nGNORM_HEX=7F800000\nTRAIN_NONFINITE"),
    ):
        with pytest.raises(SystemExit):
            validate(bad, "train")
    import json
    from types import SimpleNamespace
    from run_gp104_uefi_remote import _resolve_lora_rank
    hdr = json.dumps({"diffusion_model.blocks.0.self_attn.q.lora_A.weight": {"shape": [8, 1536]}}).encode()
    st_blob = struct.pack("<Q", len(hdr)) + hdr
    assert _resolve_lora_rank(SimpleNamespace(rank=4, train_cfg=None, train_cfg_text="rank=8\n"), st_blob) == 4
    assert _resolve_lora_rank(SimpleNamespace(rank=None, train_cfg=None, train_cfg_text="rank=8\n"), st_blob) == 8
    assert _resolve_lora_rank(SimpleNamespace(rank=None, train_cfg=None, train_cfg_text=None), st_blob) == 8
    for bad in (dit_log.replace("DIT_STEP_MS=3", "DIT_STEP_MS=2"),
                dit_log.replace("DIT_TOTAL_MS=4", "DIT_TOTAL_MS=3")):
        with pytest.raises(SystemExit):
            validate(bad, "dit")
    for bad in (acr_log, compute_log.replace("GR_CHANNEL_STOPPED", "Runlist drain timeout"),
                compute_log.replace("PGRAPH_0xC1C0_BOUND", "PBDMA_INTR_0=01000000"),
                compute_log.replace("SM61_COMPUTE_VEC_ADD_OK", ""),
                compute_log.replace("MISMATCH=0", "MISMATCH=4096"),
                compute_log.replace("FECS_GOLDEN_OK", "GR_INCOMPLETE"),
                compute_log.replace("ACR_UNLOAD_OK", ""), compute_log + "GR_INCOMPLETE\n",
                compute_log.replace("ACR_UNLOAD_OK", "Cold reset"),
                compute_log.replace("ACR_PASS", "ACR_INCOMPLETE"),
                compute_log.replace("MISMATCH=0", "MISMATCH=01")):
        with pytest.raises(SystemExit):
            validate(bad, "compute")
    for bad in ("stage=PRE_GPU", sample + "VECTOR 06", sample.replace("DST=4", "DST=0")):
        with pytest.raises(SystemExit):
            validate(bad)

def test_gp104_wpr_layout(tmp_path):
    """Execute the same NASM builder against a zeroed arena without firmware."""
    src = tmp_path / "wpr.asm"
    obj = relative(tmp_path / "wpr.o")
    exe = relative(tmp_path / "wpr")
    src.write_text("""
bits 64
default rel
global _start
section .bss
alignb 4096
mem: resb 0x210000
section .text
%macro show 2
%endmacro
%macro line 1
%endmacro
VRAM equ 0x4000000
RAMFC equ VRAM+0x10000
SRC equ 0x200000
VA_SRC equ 0x1000000
%define GP104_LAYOUT_ONLY 1
%include "uefi/gp104_fw.inc"
%include "uefi/gp104_acr.inc"
_start:
    lea r14,[mem]
    mov dword [r14+gr_fecs_sig+72],2
    mov dword [r14+gr_gpccs_sig+72],3
    mov dword [r14+sec2_sig_1+72],7
    call build_wpr
    mov eax,1
    mov edi,1
    lea rsi,[r14+WORK]
    mov edx,0x106000
    syscall
    mov eax,60
    xor edi,edi
    syscall
""")
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", relative(src), "-o", obj)
    local_tool("ld", "-o", exe, obj)
    data = local_tool(exe)
    for i, (fid, lsb, img, code, size, bld, flags) in enumerate((
        (2, 0x300, 0x1000, 0x5a00, 0xb00, 0x7500, 0),
        (3, 0x7600, 0x8000, 0x3500, 0x800, 0xbd00, 8),
        (7, 0xbe00, 0xc000, 0x5500, 0x15700, 0x26c00, 0),
    )):
        assert struct.unpack_from("<6I", data, i*24) == (fid, lsb, 7, int(i != 2), 2-(i == 2), 1)
        assert struct.unpack_from("<I", data, lsb+72) == (fid,)
        tail = struct.unpack_from("<12I", data, lsb+192)
        assert tail[:3] == (img, code, size)
        assert tail[5:7] == (bld, 256)
        assert tail[11] == flags
        assert tail[3:5] == ((256, 0x5c00), (256, 0x3400), (512, 0xfd00))[i]
        assert tail[7:11] == ((256, 0x5900, 0x5a00, 0xb00),
                              (256, 0x3400, 0x3500, 0x800),
                              (0x700, 0x21b0, 0x5500, 0x5474))[i]
        base = 0x20040000 + img
        desc = struct.unpack_from("<IQ5IQI", data, bld+32)
        assert desc == (6 if i == 2 else 0, base+tail[3], tail[7]-tail[3],
                        tail[8], 0, 0, 0x500 if i == 2 else 0, base+code, tail[10])
    assert data[72:76] == b"\xff"*4
    assert struct.unpack_from("<II", data, 0x26c00+76) == (1, 0x1000000)
    assert struct.unpack_from("<11I", data, 0x102b10) == (
        1, 0, 0, 2, 0x200400, 0x200800, 1, 15, 12, 2, 0x200000)
    # Private ACR page tree maps only the six coherent HS pages.
    def pte(offset):
        return struct.unpack_from("<Q", data, 0x40000 + offset)[0]

    arena = ((pte(0) & ~0xff) << 4) - 0x141000
    for level, offset in enumerate((0, 4096, 8192, 12288 + 136)):
        assert pte(offset) == ((arena + 0x141000 + level*4096) >> 4) | 12
    assert pte(12288) == pte(12288+128) == pte(16384+48) == 0
    for i in range(6):
        assert pte(16384+i*8) == ((arena + 0x200000 + i*4096) >> 4) | 13

def test_gp104_compute_image(tmp_path):
    raw = tmp_path / "kernels.bin"
    symbols = tmp_path / "kernels.map"
    local_tool("nasm", "-f", "bin", "-Iasm/", "-Werror", "-DMAPFILE="+relative(symbols),
               "asm/gpu/sm61_kernels.asm", "-o", relative(raw))
    end = next(int(line.split()[0], 16) for line in symbols.read_text().splitlines()
               if line.endswith(" abi_sm61"))
    unified = EFI.with_name("BOOTX64.EFI").read_bytes()
    assert unified.index(raw.read_bytes()) % 256 == 0
    code = raw.read_bytes()[:end]
    data = EFI.read_bytes()
    start = data.index(code)
    assert start % 256 == 0 and end > 0
    q = (start + end + 255) & -256
    bits = int.from_bytes(data[q:q+256], "little")

    def field(lo, width):
        return (bits >> lo) & ((1 << width)-1)

    assert (field(576, 4), field(580, 4), field(256, 32)) == (1, 2, 0)
    assert (field(384, 32), field(416, 16), field(448, 16)) == (16, 1, 1)
    assert [field(i, 16) for i in (592, 608, 624)] == [256, 1, 1]
    assert (field(134, 1), field(189, 3), field(378, 1)) == (1, 7, 0)
    assert (field(984, 8), field(1016, 8)) == (16, 0x30)
    assert (field(640, 8), field(1024, 49), field(1075, 13)*16) == (1, 0x1010100, 512)
    assert (field(138, 1), field(736, 40), field(799, 1), field(800, 32)) == (
        1, 0x203040, 1, 0xc1c0beef)
    assert struct.unpack_from("<6I", data, q+264) == (256, 1, 1, 16, 1, 1)
    assert struct.unpack_from("<4Q", data, q+256+0x140) == (0x1014000, 0x1018000, 0x101c000, 4096)
    assert (field(792, 2), field(794, 1)) == (0, 0)
    assert (field(366, 1), field(368, 2)) == (1, 1)
    assert struct.unpack_from("<22I", data, q+768) == (
        0x20012000, 0xc1c0,
        0x200220a8, 0, 0x40000000,
        0x200221ec, 0, 0x80000000,
        0x200320b9, 0, 0, 15,
        0x200221e4, 0, 0x3000000,
        0x20022582, 0, 0x40000, 0x200120ad, 0x10100, 0x200120af, 3)


def test_gp104_qmd_reuse(tmp_path):
    """Exercise descriptor packing with non-unit Y/Z, 24 ABI slots, SMEM align, and reset."""
    src = tmp_path / "qmd.asm"
    obj = relative(tmp_path / "qmd.o")
    exe = relative(tmp_path / "qmd")
    src.write_text("""
bits 64
default rel
global _start
section .bss
mem: resb 0x220000
VA_SRC equ 0x1000000
VA_VRAM equ 0x3000000
VA_SEM equ 0x203000
SEM equ 0x4c000
SRC equ 0x200000
%define GP104_UNIFIED
%define GP104_LAYOUT_ONLY
%include "uefi/gp104_compute.inc"
section .text
gp104_launch_qmd:
    call gp104_pack_qmd
    jmp output
_start:
    lea r14,[mem]
    lea rsi,[vec_qmd]
    lea rdi,[qmd]
    mov ecx,768/4
    rep movsd
    ; 1) Direct pack_qmd with 24 64-bit args, non-unit block.xyz/grid.xyz, 10240 SMEM
    lea rdi,[cbuf+8]
%assign v 2
%rep 6
    mov eax,v
    stosd
%assign v v+1
%endrep
    lea rdi,[cbuf+0x140]
    mov rax,0x1234567890000000
%rep 24
    stosq
    inc rax
%endrep
    mov eax,0x1200
    mov edx,96
    mov ecx,10240
    call gp104_pack_qmd
    call output
    ; 2) Zero SMEM + regs=16
    xor eax,eax
    mov edx,16
    xor ecx,ecx
    call gp104_pack_qmd
    call output
    ; 3) prepare_vec resets to 256x1x1 / 16x1x1
    call prepare_vec
    call output
    ; 4) gp_launch_3d with block=(32,4,2), grid=(17,12,3), 14 args (adamw) & 2176->2304 SMEM
    gp_launch_3d gemm_fp32_nt,17,12,3,32,4,2, 100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123
    ; 5) gp_launch resets block.yz=1 and grid.z=1 cleanly
    gp_launch adamw,64,1,256, 1,2,3,4,5,6,7,8,9,10,11,12,13,14
    mov eax,60
    xor edi,edi
    syscall
output:
    mov eax,1
    mov edi,1
    lea rsi,[r14+SRC+VA_QMD-VA_SRC]
    mov edx,768
    syscall
    ret
""")
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", relative(src), "-o", obj)
    local_tool("ld", "-o", exe, obj)
    data = local_tool(exe)
    assert len(data) == 5 * 768
    assert struct.unpack_from("<I", data, 32) == (0x1200,)
    assert struct.unpack_from("<3I", data, 48) == (5, 6, 7)
    assert struct.unpack_from("<3H", data, 74) == (2, 3, 4)
    assert struct.unpack_from("<6I", data, 264) == (2, 3, 4, 5, 6, 7)
    assert struct.unpack_from("<24Q", data, 256+0x140) == tuple(range(0x1234567890000000, 0x1234567890000018))
    for offset, smem, regs in ((0, 10240, 96), (768, 0, 16), (1536, 0, 16)):
        assert struct.unpack_from("<I", data, offset+68) == (smem,)
        assert data[offset+119] >> 3 == bool(smem)
        assert data[offset+123] == regs
    assert struct.unpack_from("<6I", data, 1536+264) == (256, 1, 1, 16, 1, 1)
    # Check frame 4: gp_launch_3d (24 args, block=(32,4,2), grid=(17,12,3), SMEM 2176->2304)
    off4 = 3 * 768
    assert struct.unpack_from("<3I", data, off4+48) == (17, 12, 3)
    assert struct.unpack_from("<3H", data, off4+74) == (32, 4, 2)
    assert struct.unpack_from("<6I", data, off4+264) == (32, 4, 2, 17, 12, 3)
    assert struct.unpack_from("<24Q", data, off4+256+0x140) == tuple(range(100, 124))
    assert struct.unpack_from("<I", data, off4+68) == (2304,)
    assert data[off4+119] >> 3 == 1 and data[off4+123] == 32
    # Check frame 5: gp_launch (14 args adamw, block.yz and grid.z reset to 1, SMEM=0)
    off5 = 4 * 768
    assert struct.unpack_from("<3I", data, off5+48) == (64, 1, 1)
    assert struct.unpack_from("<3H", data, off5+74) == (256, 1, 1)
    assert struct.unpack_from("<6I", data, off5+264) == (256, 1, 1, 64, 1, 1)
    assert struct.unpack_from("<14Q", data, off5+256+0x140) == tuple(range(1, 15))
    assert struct.unpack_from("<I", data, off5+68) == (0,)
    assert data[off5+119] >> 3 == 0 and data[off5+123] == 36


def test_gp104_vec_oracle(tmp_path):
    """Run the EFI host routines with independently generated output."""
    src = tmp_path / "vector.asm"
    obj = relative(tmp_path / "vector.o")
    exe = relative(tmp_path / "vector")
    src.write_text("""
bits 64
default rel
global _start
section .bss
mem: resb 0x220000
results: resd 3
VA_SRC equ 0x1000000
VA_VRAM equ 0x3000000
VA_SEM equ 0x203000
SEM equ 0x4c000
SRC equ 0x200000
%include "uefi/gp104_compute.inc"
_start:
    lea r14,[mem]
    call prepare_vec
    call check_vec
    mov [results],eax
    lea rsi,[r14+C_HOST]
    xor edi,edi
    mov edx,16384
.read:
    xor eax,eax
    syscall
    test eax,eax
    jle .exit
    add rsi,rax
    sub edx,eax
    jnz .read
    call check_vec
    mov [results+4],eax
    xor dword [r14+C_HOST],1
    xor dword [r14+C_HOST+16380],1
    call check_vec
    mov [results+8],eax
    mov eax,1
    mov edi,1
    lea rsi,[results]
    mov edx,12
    syscall
.exit:
    mov eax,60
    xor edi,edi
    syscall
""")
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", relative(src), "-o", obj)
    local_tool("ld", "-o", exe, obj)
    prefix = ["wsl", "--exec"] if os.name == "nt" else []
    values = struct.pack("<4096f", *(4.75 - i * .25 for i in range(4096)))
    counts = subprocess.check_output(prefix + [exe], input=values, cwd=ROOT, timeout=30)
    assert struct.unpack("<3I", counts) == (4096, 0, 2)


def test_gp104_fw_slots():
    """Check all EFI paths and slot sizes offline, including an empty cache."""
    from tools.fetch_gp104_fw import FILES, CACHE, verify

    image = EFI.read_bytes()
    cursor = 0x80000
    assert len({row[0] for row in FILES}) == len(FILES) == 20
    for row in FILES:
        name, _, size, digest = row
        path = ("\\FW\\GP104\\" + name.replace("/", "\\") + "\0").encode("utf-16le")
        slot, length, checksum = struct.unpack_from("<III", image, image.index(path)-12)
        assert slot == cursor and length == size
        assert len(bytes.fromhex(digest)) == 32
        cursor = (cursor+size+256) & ~255
        assert cursor <= 0x100000
        cached = CACHE / name
        if cached.exists():
            blob = cached.read_bytes()
            verify(blob, row)
            assert zlib.crc32(blob) == checksum
        with pytest.raises(ValueError):
            verify(bytes(size), row)


def test_gp104_train_arena_cfg_and_safetensors(tmp_path):
    """Test TRAIN.CFG defaults/parser, 64-bit Training Arena layout (F=1 & F=5), Kaiming init, and 900-key safetensors."""
    import json
    import sys

    src = tmp_path / "train_layout.asm"
    obj = relative(tmp_path / "train_layout.o")
    exe = relative(tmp_path / "train_layout")
    src.write_text(r"""
bits 64
default rel
global _start
section .bss
seq: resd 1
latent_count: resd 1
alignb 16
hdr_buf: resb 256*1024
layer_buf: resb 4*1024*1024
out_summary: resq 64
section .rodata
cfg_sample:
    db '# comment line',10
    db 'steps = 5',13,10
    db 'rank=16',10
    db 'alpha_e6 = 16000000',10
    db 'lr_e6=250',10
    db 'wd_e6=10000',10
    db 'clip_e6=1000000',10
    db 'shift_e6=3000000',10
    db 'fixed_t_e6=500000',10
    db 'seed=42',10
cfg_sample_len equ $ - cfg_sample
%define GP104_LAYOUT_ONLY 1
%include "uefi/gp104_train.inc"
section .text
_start:
    ; 1) Verify defaults finalize floats even without TRAIN.CFG
    call gt_cfg_defaults
    mov eax,[gt_steps]
    mov [out_summary+0*8],rax
    mov eax,[gt_lr_f]
    mov [out_summary+1*8],rax
    mov eax,[gt_alpha_f]
    mov [out_summary+2*8],rax
    mov eax,[gt_scale_f]
    mov [out_summary+3*8],rax

    ; 2) Parse TRAIN.CFG overrides
    lea rsi,[cfg_sample]
    mov ecx,cfg_sample_len
    call gt_parse_cfg
    mov eax,[gt_steps]
    mov [out_summary+4*8],rax
    mov eax,[gt_rank]
    mov [out_summary+5*8],rax
    mov eax,[gt_lr_f]
    mov [out_summary+6*8],rax
    mov eax,[gt_fixed_t_f]
    mov [out_summary+7*8],rax
    mov eax,[gt_seed]
    mov [out_summary+8*8],rax

    ; 3) Verify arena fits for F=1 (seq=1560, weights end=0x78E00000)
    mov dword [seq],1560
    mov dword [latent_count],1560*64
    mov eax,0x78E00000
    call gt_init_arena
    jc .fail
    mov rax,[gt_arena_base]
    mov [out_summary+9*8],rax
    mov rax,[gt_arena_end]
    mov [out_summary+10*8],rax
    mov eax,[gt_n_params]
    mov [out_summary+11*8],rax
    mov rax,[gt_va_master]
    mov [out_summary+12*8],rax
    mov rax,[gt_va_grad]
    mov [out_summary+13*8],rax
    mov rax,[gt_va_m]
    mov [out_summary+14*8],rax
    mov rax,[gt_va_v]
    mov [out_summary+15*8],rax
    mov rax,[gt_va_ckpt]
    mov [out_summary+16*8],rax
    mov rax,[gt_va_d_k]
    mov [out_summary+17*8],rax
    mov rax,[gt_va_d_v]
    mov [out_summary+18*8],rax
    mov rax,[gt_va_d_o]
    mov [out_summary+19*8],rax
    mov rax,[gt_va_scalar]
    mov [out_summary+20*8],rax
    mov eax,[gt_loss_blocks]
    mov [out_summary+32*8],rax
    mov rax,[gt_va_partials]
    mov [out_summary+33*8],rax

    ; 4) Verify small seq < 512 (seq=390) still gives d_k / d_v >= 512*1536*4 bytes
    mov dword [seq],390
    mov dword [latent_count],390*64
    mov eax,0x78E00000
    call gt_init_arena
    jc .fail
    mov rax,[gt_va_d_k]
    mov [out_summary+21*8],rax
    mov rax,[gt_va_d_v]
    mov [out_summary+22*8],rax
    mov rax,[gt_va_ck_raw]
    mov [out_summary+23*8],rax

    ; 5) Verify 64-bit arena fits F=5 (seq=7800, 17 frames) and crosses 4 GiB into PD1[8..13]
    mov dword [seq],7800
    mov dword [latent_count],7800*64
    mov eax,0x79926900
    call gt_init_arena
    jc .fail
    mov rax,[gt_arena_base]
    mov [out_summary+28*8],rax
    mov rax,[gt_arena_end]
    mov [out_summary+29*8],rax
    mov rax,[gt_va_ffn_pre]
    mov [out_summary+30*8],rax
    mov rax,[gt_va_scalar]
    mov [out_summary+31*8],rax

    ; 6) Verify gt_init_layer_master + gt_sample_t + gt_build_st_header (adapters at F=5)
    mov qword [gt_rng_state],42
    lea rdi,[layer_buf]
    call gt_init_layer_master
    mov [out_summary+24*8],rcx  ; bytes written for 1 layer
    call gt_sample_t
    mov eax,[gt_cur_t_f]
    mov [out_summary+25*8],rax
    call gt_sample_t
    mov eax,[gt_cur_t_f]
    mov [out_summary+26*8],rax

    lea rdi,[hdr_buf]
    call gt_build_st_header
    mov [out_summary+27*8],rax  ; 8 + header_len
    mov rbx,rax

    ; Write out_summary (64 qwords = 512 bytes) + gt_adapters (300*48 = 14400 bytes)
    ; + layer_buf (first 16384 bytes) + hdr_buf (rbx bytes)
    lea rsi,[out_summary]
    mov edx,512
    call write_all
    lea rsi,[gt_adapters]
    mov edx,GT_ADAPTERS * GT_ENT_SIZE
    call write_all
    lea rsi,[layer_buf]
    mov edx,16384
    call write_all
    lea rsi,[hdr_buf]
    mov rdx,rbx
    call write_all

    mov eax,60
    xor edi,edi
    syscall
.fail:
    mov eax,60
    mov edi,1
    syscall

write_all:
    test rdx,rdx
    jz .wdone
    mov eax,1
    mov edi,1
    syscall
    test rax,rax
    jle .fail_w
    add rsi,rax
    sub rdx,rax
    jmp write_all
.wdone:
    ret
.fail_w:
    mov eax,60
    mov edi,2
    syscall
""")
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", relative(src), "-o", obj)
    local_tool("ld", "-static", "-nostdlib", "-o", exe, obj)
    raw = local_tool(exe)

    # Unpack summary (64-bit slots)
    def u64(idx):
        return struct.unpack_from("<Q", raw, idx * 8)[0]

    def f32(idx):
        return struct.unpack_from("<f", raw, idx * 8)[0]

    # 1) Defaults finalized
    assert u64(0) == 10
    assert abs(f32(1) - 2e-4) < 1e-9
    assert abs(f32(2) - 16.0) < 1e-6
    assert abs(f32(3) - 1.0) < 1e-6

    # 2) Parsed TRAIN.CFG
    assert u64(4) == 5 and u64(5) == 16 and u64(8) == 42
    assert abs(f32(6) - 2.5e-4) < 1e-9
    assert abs(f32(7) - 0.5) < 1e-6

    # 3) Arena bounds & alignment for max F=1 (seq=1560)
    arena_base, arena_end, n_params = u64(9), u64(10), u64(11)
    assert arena_base == 0x78E00000
    assert arena_end < 0xD0000000
    assert n_params == 30 * (8 * (1536 + 1536) + 2 * (1536 + 8960)) * 16 == 21_872_640
    va_master, va_grad, va_m, va_v, va_ckpt = u64(12), u64(13), u64(14), u64(15), u64(16)
    for va in (va_master, va_grad, va_m, va_v, va_ckpt, u64(17), u64(18), u64(19), u64(20)):
        assert va % 256 == 0
    assert va_grad - va_master >= n_params * 4
    assert va_m - va_grad >= n_params * 4
    assert va_v - va_m >= n_params * 4
    assert va_ckpt - va_v >= n_params * 4
    assert u64(20) + 256 == arena_end
    assert u64(32) == 390
    assert u64(20) - u64(33) == (390 * 4 + 255) & ~255

    # 4) Small seq < 512 still allocates >= 512*1536*4 bytes for d_k and d_v
    small_dk, small_dv, small_ck_raw = u64(21), u64(22), u64(23)
    assert small_dv - small_dk >= 512 * 1536 * 4
    assert small_ck_raw - small_dv >= 512 * 1536 * 4

    # 5) 64-bit F=5 (seq=7800, 17 frames) crosses 4 GiB and stays inside PD1[1..13] (< 0x1C0000000)
    f5_base, f5_end, f5_ffn_pre, f5_scalar = u64(28), u64(29), u64(30), u64(31)
    assert f5_base == 0x79926900
    assert f5_end > 0x1_0000_0000 and f5_end < 0x1_C000_0000
    assert f5_ffn_pre + 7800 * 8960 * 4 > 0x1_0000_0000
    assert f5_scalar > 0x1_0000_0000
    assert f5_scalar + 256 == f5_end

    # 6) Layer master init + gt_sample_t
    layer_bytes = u64(24)
    assert layer_bytes == (n_params // 30) * 4
    t0, t1 = f32(25), f32(26)
    assert 0.0 < t0 < 1.0 and 0.0 < t1 < 1.0 and t0 != t1

    # Check 300 adapters table (48 bytes each: <4I4Q, laid out for F=5 starting at f5_base)
    adapters_off = 512
    f5_va_master = f5_base
    f5_va_grad = f5_va_master + ((n_params * 4 + 255) & ~255)
    seen_w = set()
    for i in range(300):
        w_idx, in_d, out_d, pad, a_va, b_va, da_va, db_va = struct.unpack_from(
            "<4I4Q", raw, adapters_off + i * 48
        )
        assert w_idx not in seen_w and pad == 0
        seen_w.add(w_idx)
        assert b_va - a_va == in_d * 16 * 4
        assert da_va - f5_va_grad == a_va - f5_va_master
        assert db_va - f5_va_grad == b_va - f5_va_master
    assert len(seen_w) == 300

    # Check first layer Kaiming uniform A bounds (|A| <= 1/sqrt(1536), nonzero)
    layer_sample = struct.unpack_from("<4096f", raw, 512 + 300 * 48)
    lim = 1.0 / (1536 ** 0.5)
    assert max(abs(x) for x in layer_sample) <= lim + 1e-6
    assert any(abs(x) > lim * 0.5 for x in layer_sample)

    # Check 900-key .safetensors header + assemble real file & run verify_lora_comfy.py
    hdr_total = u64(27)
    hdr_raw = raw[512 + 300 * 48 + 16384:]
    assert len(hdr_raw) == hdr_total
    hdr_len, = struct.unpack_from("<Q", hdr_raw, 0)
    assert hdr_len + 8 == hdr_total and hdr_len % 16 == 0
    meta = json.loads(hdr_raw[8:].decode("utf-8"))
    assert len(meta) == 900
    st_path = tmp_path / "uefi_exported.safetensors"
    with st_path.open("wb") as f:
        f.write(hdr_raw)
        f.write(b"\x00\x3c" * n_params)  # FP16 1.0 placeholder weights
        f.write(struct.pack("<300f", *([16.0] * 300)))
    res = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_lora_comfy.py"), str(st_path)],
        capture_output=True, text=True, check=True,
    )
    assert "OK" in res.stdout and "900" in res.stdout


@pytest.mark.parametrize("bad_ckpt", [1, 23])
def test_gp104_b0_replay(tmp_path, bad_ckpt):
    """Run the actual failure path with simulated launches and injected CE data."""
    train = (ROOT / "asm/uefi/gp104_train.inc").read_text(encoding="utf-8")
    prepare = train[train.index("gt_prepare_weight:"):train.index("gt_zero_vram:")]
    forward = train[train.index("gt_verify_layer_weights:"):train.index("gt_block_backward:")]
    failure = train[train.index(".patch_embed:"):train.index("gp_save_lora:")]
    src = tmp_path / "replay.asm"
    obj = relative(tmp_path / "replay.o")
    exe = relative(tmp_path / "replay")
    src.write_text(r"""
bits 64
default rel
global _start
%define GP104_LAYOUT_ONLY
%include "uefi/gp104_train.inc"
GP_CHUNK equ 0x400000
FIRST_ID equ 1000+64*(BAD_CKPT-1)
WAN_BYTES equ GT_WBIN_TABLE+GP_CHUNK+64
section .bss
wbin_ptr: resq 1
wbin: resb WAN_BYTES
exported: resb GP_CHUNK
restores: resd 1
seq: resd 1
latent_count: resd 1
d_weights: resd 3000
d_scratch: resq 1
scratch: resb 1560*GT_DIM*2
saved_rsp: resq 1
target: resq 1
section .text
%macro say 1
    section .rodata
%%msg: db %1
%%len equ $-%%msg
    section .text
    lea rsi,[%%msg]
    mov edx,%%len
    call write
%endmacro
%define line say
%macro gp_launch64 4-*
    %ifidni %1,f16_to_f32
        mov rax,[gt_va_ckpt]
        add rax,(BAD_CKPT-1)*1560*GT_DIM*2
        cmp %5,rax
        jne fail
        cmp dword [gt_arg_layer],BAD_CKPT-1
        jne fail
        inc dword [restores]
    %endif
%endmacro
%macro gp_launch_3d64 7-*
%endmacro
""" + prepare + forward + r"""
gp104_train_run:
.dump_stats:
    ret
""" + failure + r"""
decimal:
hex2:
hex4:
hex8:
    push rax
    mov rsi,rsp
    mov edx,4
    call write
    pop rax
newline:
    ret
write:
    mov edi,1
    mov eax,1
    syscall
    ret
gp104_therm_guard:
    clc
    ret
gp104_ce_d2h:
    push rdi
    push rcx
    xor eax,eax
    shr ecx,2
    rep stosd
    pop rcx
    pop rdi
    cmp rdi,[gt_out_ptr]
    je .weight
    cmp byte [gt_b0_trace],0
    jne .replay
    cmp ebx,BAD_CKPT
    jne .done
    mov word [rdi],0x7c00
    ret
.replay:
    cmp rsi,[target]
    jne .done
    cmp rsi,[gt_va_proj]
    jne .other
    mov dword [rdi+9118*4],0x7fffffff
    ret
.other:
    cmp rsi,[gt_va_d_normed]
    je .half
    cmp rsi,[gt_va_c_o]
    jne .inf
    mov dword [rdi+rcx-4],0x7fffffff
    ret
.inf:
    mov dword [rdi+rcx-4],0xff800000
    ret
.half:
    mov word [rdi+rcx-2],0xfc00
.done:
    ret
.weight:
    cmp rsi,GT_WEIGHTS_BASE+0x10000000+11*65536
    jne .layer
    cmp ecx,9216*4
    jne fail
%if BAD_CKPT = 1
    mov byte [rdi+9118*4],0xaa
%endif
    ret
.layer:
    cmp rsi,GT_WEIGHTS_BASE+0x800000
    jne .scales
    cmp ecx,GP_CHUNK
    jne fail
    mov byte [rdi+262144],0x42
    ret
.scales:
    cmp rsi,GT_WEIGHTS_BASE+0x800000+GP_CHUNK
    jne .done
    cmp ecx,64
    jne fail
    mov byte [rdi+7],0x5a
%if BAD_CKPT = 23
    mov byte [rdi+7],0x99
%endif
    ret
gp104_abort_run:
    mov rsp,[saved_rsp]
    mov byte [gt_b0_trace],0
    ret
run:
    mov [target],rax
    mov [saved_rsp],rsp
    jmp gp104_train_run.nonfinite
fail:
    mov edi,1
    mov eax,60
    syscall
_start:
    lea rax,[exported]
    mov [gt_out_ptr],rax
    lea rbx,[wbin]
    mov [wbin_ptr],rbx
    mov byte [rbx+GT_WBIN_TABLE+4],0x42
    mov byte [rbx+GT_WBIN_TABLE+GP_CHUNK+7],0x5a
    add rbx,128
    lea rdi,[d_weights+FIRST_ID*4]
    mov eax,FIRST_ID
    mov edx,GT_WEIGHTS_BASE
.descriptors:
    mov [rdi],edx
    mov [rbx],eax
    mov dword [rbx+8],GT_WBIN_TABLE
    mov dword [rbx+16],4
    add rdi,4
    add edx,0x800000
    add rbx,64
    inc eax
    cmp eax,FIRST_ID+27
    jb .descriptors
    ; Put IDs 12..14 at the far end of the descriptor table.
    lea rsi,[wbin+GT_WBIN_TABLE]
.fill:
    mov dword [rbx],2999
    add rbx,64
    cmp rbx,rsi
    jb .fill
    lea rbx,[wbin+128+27*64]
    lea rdi,[d_weights]
    xor eax,eax
.globals:
    cmp eax,12
    jne .global
    lea rbx,[wbin+GT_WBIN_TABLE-3*64]
.global:
    mov [rbx],eax
    mov dword [rbx+8],GT_WBIN_TABLE+64
    mov dword [rbx+16],4
    cmp eax,11
    jne .address
    mov dword [rbx+16],9216*4
.address:
    imul edx,eax,65536
    add edx,GT_WEIGHTS_BASE+0x10000000
    mov [rdi+rax*4],edx
    add rbx,64
    inc eax
    cmp eax,15
    jb .globals
    ; One INT8 panel, row 1 starts at byte 262144. Scales are in chunk 2.
    lea rbx,[wbin+128+64]
    mov dword [rbx+4],3
    mov dword [rbx+16],GP_CHUNK+64
    mov dword [rbx+24],2
    mov dword [rbx+28],16
    mov dword [rbx+32],262144
    lea rax,[scratch]
    mov [d_scratch],rax
    mov dword [seq],1560
    mov dword [latent_count],1560*64
    mov dword [gt_rank],16
    mov eax,0x79926900
    call gt_init_arena
    mov rax,[gt_va_proj]
    call run
    mov rax,[gt_va_low]
    call run
    mov rax,[gt_va_c_o]
    call run
    mov rax,[gt_va_ffn_pre]
    add rax,13*GP_CHUNK
    call run
    mov rax,[gt_va_d_normed]
    call run
    xor eax,eax
    call run
    cmp dword [restores],6
    jne fail
    xor edi,edi
    mov eax,60
    syscall
""")
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", f"-DBAD_CKPT={bad_ckpt}",
               relative(src), "-o", obj)
    local_tool("ld", "-o", exe, obj)
    layer = bad_ckpt - 1
    if layer == 0:
        prefix = (b"GLOBAL_WEIGHT_MISMATCH TENSOR=" + struct.pack("<I", 11)
                  + b" OFFSET=" + struct.pack("<I", 9118 * 4)
                  + b" VRAM_HEX=" + struct.pack("<I", 0xaa) + b" RAM_HEX=" + bytes(4))
    else:
        prefix = b"GLOBAL_WEIGHT_MATCH"
    prefix += (b"TRAIN_BAD_CKPT=" + struct.pack("<I", bad_ckpt) + b"TRAIN_BAD_INDEX=" + bytes(4)
              + b"TRAIN_BAD_HALF=" + struct.pack("<I", 0x7c00) + b"BAD_LAYER=" + struct.pack("<I", layer))
    if layer == 22:
        prefix += (b"WEIGHT_MISMATCH WEIGHT_CORRUPT_LAYER=" + struct.pack("<I", layer)
                   + b" TENSOR=" + struct.pack("<I", 1001 + 64 * layer)
                   + b" OFFSET=" + struct.pack("<I", 0x400007)
                   + b" VRAM_HEX=" + struct.pack("<I", 0x99) + b" RAM_HEX=" + struct.pack("<I", 0x5a))
    else:
        prefix += b"WEIGHT_MATCH"
    results = local_tool(exe).split(prefix + b"B0_STAGE=")
    assert results[0] == b""
    for result, (stage, module, count, bits) in zip(results[1:], [
        (b"proj", None, 9119, 0x7fffffff),
        (b"gemm_fp32_nt_A", 0, 1560 * 16, 0xff800000),
        (b"cross_attn", None, 0x100000, 0x7fffffff),
        (b"gemm_w8a32_fwd", 8, 1560 * 8960, 0xff800000),
        (b"f32_to_f16", None, 1560 * 1536, 0xfc00),
    ]):
        if module is not None:
            stage += b"B0_MODULE=" + struct.pack("<I", module)
        assert result == (stage + b"B0_INDEX=" + struct.pack("<I", count - 1) +
                          b"B0_HEX=" + struct.pack("<I", bits) + b"TRAIN_NONFINITE")
    assert len(results) == 7 and results[-1] == b"REPLAY_FINITETRAIN_NONFINITE"


def test_gp104_train_uefi_pic_invariants():
    """Guard against flat-PE32+ PIC hazards in gp104_train.inc (no base relocs)."""
    import re
    src = (ROOT / "asm/uefi/gp104_train.inc").read_text(encoding="utf-8")
    labels = set(re.findall(r"^([A-Za-z_][A-Za-z0-9_]*):", src, re.M))
    labels.update({"d_weights", "d_pos", "d_scratch", "d_freq128"})
    regs = {
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
        "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp",
        "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
    }
    bad_pic = []
    bad_show = []
    for lineno, line in enumerate(src.splitlines(), 1):
        code = line.split(";", 1)[0].strip()
        if not code or code.endswith(":"):
            continue
        if re.match(r"^show\s+'[^']+',\s*(eax|rax|ax|al)\b", code, re.I):
            bad_show.append(f"L{lineno}: {code}")
        for m in re.finditer(r"\[([^\]]+)\]", code):
            expr = re.sub(r"0x[0-9a-fA-F]+", "", m.group(1))
            if "+" in expr or "*" in expr:
                toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr)
                if any(t in labels for t in toks) and any(t.lower() in regs for t in toks):
                    bad_pic.append(f"L{lineno}: {code}")
    assert not bad_pic, f"Non-RIP-relative [symbol+reg] in PE32+ code: {bad_pic}"
    assert not bad_show, f"show macro clobbers al before printing eax: {bad_show}"


def test_gp104_sync_dispatch(tmp_path):
    """Check fixed PB, QMD and CE data before every release across FIFO wraps."""
    compute = (ROOT / "asm/uefi/gp104_compute.inc").read_text(encoding="utf-8")
    for mode in ("dit", "train", "vae"):
        compute = compute.replace(f'%include "uefi/gp104_{mode}.inc"', "")
    src = tmp_path / "pipeline.asm"
    obj = relative(tmp_path / "pipeline.o")
    exe = relative(tmp_path / "pipeline")
    src.write_text("""
bits 64
default rel
global _start
%define GP104_VA64_PROBE
%define INC4(m,n) (0x20008000 | ((n)<<16) | ((m)>>2))
%macro say 1
%endmacro
%macro line 1
%endmacro
%macro show 2
%endmacro
SRC equ 0x200000
DST equ 0x1200000
VA_SRC equ 0x1000000
VA_DST equ 0x2000000
VA_VRAM equ 0x3000000
VA_USER equ 0x200000
VA_PB equ 0x202000
VA_SEM equ 0x203000
USERD equ 0x49000
FIFO equ 0x4a000
PB equ 0x4b000
SEM equ 0x4c000
section .bss
mem: resb 0x2200000
bar: resb 0x500000
input: resb 0x800004
gp_va_limit: resq 1
pbdma: resd 1
callbacks: resd 1
wrong_ack: resb 1
%include "uefi/gp104_clk.inc"
%define GP104_UNIFIED
%define GP104_VEC_ONLY
""" + compute + """
section .text
decimal:
newline:
hex16:
gr_idle:
    ret
dispatch_vec.failed:
fail:
    mov edi,1
    jmp done
release:
    mov eax,[callbacks]
    lea edx,[rax+511]
    and edx,511
    lea rsi,[r14+FIFO+rdx*8]
    and eax,511
    cmp [r12+VA_USER+0x8c],eax
    jne fail
    cmp [gp_put],eax
    jne fail
    cmp dword [rsi],VA_PB
    jne fail
    cmp byte [wrong_ack],1
    je .retry
    cmp dword [r14+SEM+64],0
    jne fail
    cmp byte [wrong_ack],0
    jne .inspect
    mov dword [r14+SEM+64],1    ; a nonzero value is insufficient
    inc byte [wrong_ack]
    ret
.retry:
    cmp dword [r14+SEM+64],1
    jne fail
    inc byte [wrong_ack]
.inspect:
    mov eax,[callbacks]
    lea rdi,[r14+PB]
    cmp eax,1120
    jb .gr
    cmp dword [rsi+4],16<<10
    jne fail
    cmp dword [rdi+32],0
    jne fail
    cmp dword [rdi+36],QMD_SEM
    jne fail
    cmp dword [rdi+40],0xc1c0beef
    jne fail
    cmp dword [rdi+60],0x18e
    jne fail
    cmp eax,1122
    jae .read
    cmp dword [rdi+12],0
    jne fail
    cmp dword [rdi+16],VA_SRC+0x800000
    jne fail
    cmp eax,1120
    jne .tail
    cmp dword [rdi+20],1
    jne fail
    cmp dword [rdi+24],0xffff0000
    jne fail
    cmp dword [rdi+48],0x800000
    jne fail
    cmp dword [r14+SRC+0xfffffc],123
    jne fail
    jmp .ack
.tail:
    cmp dword [rdi+20],2
    jne fail
    cmp dword [rdi+24],0x7f0000
    jne fail
    cmp dword [rdi+48],4
    jne fail
    cmp dword [r14+SRC+0x800000],456
    jne fail
    jmp .ack
.read:
    cmp dword [rdi+16],VA_VRAM
    jne fail
    cmp dword [rdi+48],4
    jne fail
    cmp eax,1123
    je .d2d
    cmp dword [rdi+24],VA_DST
    jne fail
    mov dword [r14+DST],42
    jmp .ack
.d2d:
    cmp dword [rdi+24],VA_VRAM+16
    jne fail
    jmp .ack
.gr:
    cmp dword [rsi+4],4<<10
    jne fail
    cmp dword [rdi],0x200120ad
    jne fail
    cmp dword [rdi+4],VA_QMD>>8
    jne fail
    cmp dword [rdi+8],0x200120af
    jne fail
    cmp dword [rdi+12],3
    jne fail
    lea rdi,[r14+SRC+VA_QMD-VA_SRC]
    cmp [rdi+256+0x140],rax
    jne fail
    cmp dword [rdi+20],0xe0000000
    jne fail
    cmp dword [rdi+44],0x14000
    jne fail
    cmp dword [rdi+92],QMD_SEM
    jne fail
    cmp dword [rdi+100],0xc1c0beef
    jne fail
    cmp dword [rdi+128],VA_CB
    jne fail
    cmp dword [rdi+132],0x01000000
    jne fail
.ack:
    inc dword [callbacks]
    mov dword [r14+SEM+64],0xc1c0beef
    xor r8,r8
    xor r9,r9
    xor r10,r10
    xor r11,r11
    xor rdi,rdi
    xor rcx,rcx
    ret
_start:
    lea r14,[mem]
    lea r15,[bar]
    mov r12,r15
    mov [dispatch_rsp],rsp
    mov dword [r15+0x20400],80
    mov dword [r15+0xe114],540
    call gp104_therm_guard
    jc fail
    cmp dword [gp_pwm_pmgr],540
    jne fail
    inc dword [r15+0x20400]
    call gp104_therm_guard
    jnc fail
    cmp byte [gp_therm_tripped],1
    jne fail
    mov dword [r15+0x20400],0xbadf5040
    call gp104_therm_guard
    jnc fail
    lea rax,[release]
    mov [gp_idle_hook],rax
    lea rsi,[vec_qmd]
    lea rdi,[qmd]
    mov ecx,768/4
    rep movsd
    mov dword [gp_put],511
    xor ebx,ebx
.submit:
    gp_launch64 vec_add,16,1,256,rbx,2,3,4096
    inc ebx
    cmp [callbacks],ebx
    jne fail
    cmp ebx,1120
    jb .submit
    mov dword [input+0x7ffffc],123
    mov dword [input+0x800000],456
    lea rsi,[input]
    mov rdi,0x1ffff0000
    mov ecx,0x800004
    call gp104_ce_h2d
    cmp dword [callbacks],1122
    jne fail
    mov esi,VA_VRAM
    lea rdi,[input]
    mov ecx,4
    call gp104_ce_d2h
    cmp dword [input],42
    jne fail
    mov esi,VA_VRAM
    mov edi,VA_VRAM+16
    mov ecx,4
    call gp104_ce_d2d
    call gp104_sync
    cmp dword [callbacks],1124
    jne fail
    xor edi,edi
done:
    mov eax,60
    syscall
""")
    local_tool("nasm", "-f", "elf64", "-Iasm/", "-Werror", relative(src), "-o", obj)
    local_tool("ld", "-o", exe, obj)
    local_tool(exe)
