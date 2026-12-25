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
        for i in range(7):
            table = 0x60000 + i * 4096
            assert q(0x42008 + i*8) == ((base + table) >> 4) | 12
            for j in range(256):
                phys = 0x40000000 + (256*i+j)*0x200000
                assert q(table + j*16) == (phys >> 4) | 9
                assert q(table + j*16 + 8) == 0
    for offset, size in ((0x45000, 256), (0x46000, 32), (0x47000, 4096 if unified else 512)):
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
    monkeypatch.setattr(probe.shutil, "which", lambda name, **kwargs: name)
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
        0x20022582, 0, 0x20000, 0x200120ad, 0x10100, 0x200120af, 3)


def test_gp104_qmd_reuse(tmp_path):
    """Exercise descriptor packing with non-unit Y/Z and all eight ABI slots."""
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
_start:
    lea r14,[mem]
    lea rsi,[vec_qmd]
    lea rdi,[qmd]
    mov ecx,768/4
    rep movsd
    lea rdi,[cbuf+8]
%assign v 2
%rep 6
    mov eax,v
    stosd
%assign v v+1
%endrep
    lea rdi,[cbuf+0x140]
    mov rax,0x1234567890000000
%rep 8
    stosq
    inc rax
%endrep
    mov eax,0x1200
    mov edx,96
    mov ecx,10240
    call gp104_pack_qmd
    call output
    xor eax,eax
    mov edx,16
    xor ecx,ecx
    call gp104_pack_qmd
    call output
    call prepare_vec
    call output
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
    assert len(data) == 3 * 768
    assert struct.unpack_from("<I", data, 32) == (0x1200,)
    assert struct.unpack_from("<3I", data, 48) == (5, 6, 7)
    assert struct.unpack_from("<3H", data, 74) == (2, 3, 4)
    assert struct.unpack_from("<6I", data, 264) == (2, 3, 4, 5, 6, 7)
    assert struct.unpack_from("<8Q", data, 256+0x140) == tuple(range(0x1234567890000000, 0x1234567890000008))
    for offset, smem, regs in ((0, 10240, 96), (768, 0, 16), (1536, 0, 16)):
        assert struct.unpack_from("<I", data, offset+68) == (smem,)
        assert data[offset+119] >> 3 == bool(smem)
        assert data[offset+123] == regs
    assert struct.unpack_from("<6I", data, 1536+264) == (256, 1, 1, 16, 1, 1)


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
