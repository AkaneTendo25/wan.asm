#!/usr/bin/env python3
"""Zero-dependency pure-Python FAT32 EFI System Partition (.img) builder for wan.asm UEFI."""
import argparse
import os
import struct
from pathlib import Path

SECTOR = 512
PART_START_LBA = 2048  # 1 MiB aligned


def to_83(name: str) -> tuple[bytes, bool]:
    """Return (11-byte short 8.3 name, needs_lfn)."""
    up = name.upper()
    if "." in up:
        stem, ext = up.rsplit(".", 1)
    else:
        stem, ext = up, ""
    if len(stem) <= 8 and len(ext) <= 3 and up == name.upper() and " " not in up:
        return stem.ljust(8).encode("ascii") + ext.ljust(3).encode("ascii"), False
    short_stem = (stem[:6] + "~1")[:8].ljust(8)
    short_ext = ext[:3].ljust(3)
    return (short_stem + short_ext).encode("ascii"), True


def lfn_checksum(name83: bytes) -> int:
    s = 0
    for b in name83:
        s = (((s & 1) << 7) + (s >> 1) + b) & 0xFF
    return s


def lfn_entries(long_name: str, name83: bytes) -> list[bytes]:
    """Encode VFAT Long File Name (LFN) directory entries (order: last-to-first)."""
    chk = lfn_checksum(name83)
    units = [ord(c) for c in long_name] + [0x0000]
    while len(units) % 13 != 0:
        units.append(0xFFFF)
    n_parts = len(units) // 13
    out = []
    for i in range(n_parts, 0, -1):
        chunk = units[(i - 1) * 13 : i * 13]
        order = i | (0x40 if i == n_parts else 0)
        ent = struct.pack(
            "<B5HBBB6HH2H",
            order,
            *chunk[0:5],
            0x0F,  # ATTR_LONG_NAME
            0,     # Type
            chk,
            *chunk[5:11],
            0,     # FstClusLO
            *chunk[11:13],
        )
        out.append(ent)
    return out


def dir_entry(name83: bytes, attr: int, cluster: int, size: int) -> bytes:
    hi = (cluster >> 16) & 0xFFFF
    lo = cluster & 0xFFFF
    return struct.pack(
        "<11sBBBHHHHHHHL",
        name83,
        attr,
        0,      # NTRes
        0,      # CrtTimeTenth
        0,      # CrtTime
        0x5421, # CrtDate
        0x5421, # LstAccDate
        hi,
        0,      # WrtTime
        0x5421, # WrtDate
        lo,
        size,
    )


def build_image(out_path: Path, boot_efi: Path, root_files: dict[str, Path], extra_mb: int = 128,
                *, embedded_music: Path | None = None) -> None:
    patched = None
    if embedded_music is not None:
        if not 1084 <= embedded_music.stat().st_size <= 6144:
            raise ValueError("Embedded MOD must fit the 6144-byte EFI slot")
        module = embedded_music.read_bytes()
        if module[1080:1084] not in (b"M.K.", b"5CHN"):
            raise ValueError("Expected M.K. or 5CHN signature")
        patched = bytearray(boot_efi.read_bytes())
        signature = b"WANMOD01"
        if patched.count(signature) != 1:
            raise ValueError("No unique MOD slot in this EFI")
        start = patched.index(signature) + len(signature)
        if start + 4 + 6144 > len(patched):
            raise ValueError("Truncated MOD slot in this EFI")
        struct.pack_into("<I", patched, start, len(module))
        patched[start+4:start+4+6144] = bytes(6144)
        patched[start+4:start+4+len(module)] = module
    files_spec = [("EFI/BOOT/BOOTX64.EFI", boot_efi)]
    for dst_name, src_path in root_files.items():
        files_spec.append((dst_name.upper(), src_path))

    total_payload = sum(p.stat().st_size for _, p in files_spec)
    # Pick volume size >= max(40 MiB, payload + extra_mb) so FAT32 always has >= 66,000 clusters.
    vol_bytes = max(40 * 1024 * 1024, ((total_payload + extra_mb * 1024 * 1024 + (16 * 1024 * 1024 - 1)) // (16 * 1024 * 1024)) * (16 * 1024 * 1024))

    # Choose largest power-of-2 sectors/cluster that still yields >= 66,000 data clusters (strict FAT32).
    reserved = 32
    num_fats = 2
    spc = 1
    for cand in (64, 32, 16, 8, 4, 2, 1):
        tot_sec = vol_bytes // SECTOR
        fat_sec = ((tot_sec // cand) * 4 + SECTOR - 1) // SECTOR
        data_sec = tot_sec - reserved - num_fats * fat_sec
        if data_sec // cand >= 66000:
            spc = cand
            break

    cluster_bytes = spc * SECTOR
    tot_sec = vol_bytes // SECTOR
    # Exact FAT sector count
    est_clusters = (tot_sec - reserved) // spc + 2
    fat_sec = (est_clusters * 4 + SECTOR - 1) // SECTOR
    data_start_sec = reserved + num_fats * fat_sec
    data_clusters = (tot_sec - data_start_sec) // spc
    if data_clusters < 65525:
        raise RuntimeError(f"Volume too small for FAT32: {data_clusters} clusters")

    # Cluster allocation:
    # 2 = root dir, 3 = /EFI, 4 = /EFI/BOOT, 5+ = contiguous files
    fat = [0] * (data_clusters + 2)
    fat[0] = 0x0FFFFFF8
    fat[1] = 0x0FFFFFFF
    fat[2] = 0x0FFFFFFF  # /
    fat[3] = 0x0FFFFFFF  # /EFI
    fat[4] = 0x0FFFFFFF  # /EFI/BOOT
    next_cl = 5

    allocs = []  # (dst_rel, src_path, start_cl, n_cl, size)
    for dst_rel, src_path in files_spec:
        sz = src_path.stat().st_size
        n_cl = max(1, (sz + cluster_bytes - 1) // cluster_bytes)
        if next_cl + n_cl > len(fat):
            raise RuntimeError("Disk image out of clusters")
        start_cl = next_cl
        for i in range(n_cl - 1):
            fat[start_cl + i] = start_cl + i + 1
        fat[start_cl + n_cl - 1] = 0x0FFFFFFF
        next_cl += n_cl
        allocs.append((dst_rel, src_path, start_cl, n_cl, sz))

    # Build directory sectors (each fits comfortably inside 1 cluster)
    root_dir = bytearray(cluster_bytes)
    efi_dir = bytearray(cluster_bytes)
    boot_dir = bytearray(cluster_bytes)

    def put(buf: bytearray, idx: int, ent: bytes) -> None:
        buf[idx * 32 : (idx + 1) * 32] = ent

    # Root directory: volume label + EFI subdir + root files
    put(root_dir, 0, dir_entry(b"WAN_UEFI   ", 0x08, 0, 0))
    efi83, _ = to_83("EFI")
    put(root_dir, 1, dir_entry(efi83, 0x10, 3, 0))
    r_idx = 2
    for dst_rel, _, start_cl, _, sz in allocs:
        if "/" not in dst_rel:
            n83, need_lfn = to_83(dst_rel)
            if need_lfn:
                for lent in lfn_entries(dst_rel, n83):
                    put(root_dir, r_idx, lent)
                    r_idx += 1
            put(root_dir, r_idx, dir_entry(n83, 0x20, start_cl, sz))
            r_idx += 1

    # /EFI directory
    put(efi_dir, 0, dir_entry(b".          ", 0x10, 3, 0))
    put(efi_dir, 1, dir_entry(b"..         ", 0x10, 0, 0))
    boot83, _ = to_83("BOOT")
    put(efi_dir, 2, dir_entry(boot83, 0x10, 4, 0))

    # /EFI/BOOT directory
    put(boot_dir, 0, dir_entry(b".          ", 0x10, 4, 0))
    put(boot_dir, 1, dir_entry(b"..         ", 0x10, 3, 0))
    _, _, boot_cl, _, boot_sz = allocs[0]
    efi_boot83, _ = to_83("BOOTX64.EFI")
    put(boot_dir, 2, dir_entry(efi_boot83, 0x20, boot_cl, boot_sz))

    # Build MBR (LBA 0) with 1 EFI System Partition (type 0xEF) starting at PART_START_LBA
    mbr = bytearray(SECTOR)
    part_entry = struct.pack(
        "<BBBBBBBBLL",
        0x80,             # bootable
        0xFE, 0xFF, 0xFF, # CHS start
        0xEF,             # EFI System Partition
        0xFE, 0xFF, 0xFF, # CHS end
        PART_START_LBA,
        tot_sec,
    )
    mbr[446:462] = part_entry
    mbr[510:512] = b"\x55\xAA"

    # Build FAT32 VBR (Volume Boot Record)
    vbr = bytearray(SECTOR)
    vbr[0:3] = b"\xEB\x58\x90"
    vbr[3:11] = b"WANASM01"
    struct.pack_into(
        "<HBHBHHBHHHLL",
        vbr,
        11,
        SECTOR,         # BytesPerSector
        spc,            # SectorsPerCluster
        reserved,       # ReservedSectors
        num_fats,       # NumFATs
        0,              # RootEntryCount (0 for FAT32)
        0,              # TotalSectors16
        0xF8,           # Media
        0,              # FATSize16
        63,             # SectorsPerTrack
        255,            # NumHeads
        PART_START_LBA, # HiddenSectors
        tot_sec,        # TotalSectors32
    )
    struct.pack_into(
        "<LHHLHH12sBBBL11s8s",
        vbr,
        36,
        fat_sec,        # FATSize32
        0,              # ExtFlags
        0,              # FSVer
        2,              # RootCluster
        1,              # FSInfo
        6,              # BackupBootSector
        b"\x00" * 12,
        0x80,           # DriveNum
        0,              # Reserved1
        0x29,           # BootSig
        0x20261223,     # VolID
        b"WAN_UEFI   ", # VolLab
        b"FAT32   ",    # FilSysType
    )
    vbr[510:512] = b"\x55\xAA"

    # FSInfo sector
    fsinfo = bytearray(SECTOR)
    struct.pack_into("<L", fsinfo, 0, 0x41615252)
    struct.pack_into("<L", fsinfo, 484, 0x61417272)
    struct.pack_into("<LL", fsinfo, 488, data_clusters - (next_cl - 2), next_cl)
    struct.pack_into("<L", fsinfo, 508, 0xAA550000)

    # Pack FAT table
    fat_bytes = bytearray(fat_sec * SECTOR)
    struct.pack_into(f"<{len(fat)}L", fat_bytes, 0, *fat)

    total_disk_bytes = (PART_START_LBA + tot_sec) * SECTOR
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        # Pre-size file cleanly
        f.truncate(total_disk_bytes)
        f.seek(0)
        f.write(mbr)
        part_off = PART_START_LBA * SECTOR
        # VBR + FSInfo + Backup VBR
        f.seek(part_off)
        f.write(vbr)
        f.seek(part_off + 1 * SECTOR)
        f.write(fsinfo)
        f.seek(part_off + 6 * SECTOR)
        f.write(vbr)
        # FAT 1 & FAT 2
        f.seek(part_off + reserved * SECTOR)
        f.write(fat_bytes)
        f.seek(part_off + (reserved + fat_sec) * SECTOR)
        f.write(fat_bytes)
        # Directories (clusters 2, 3, 4)
        data_off = part_off + data_start_sec * SECTOR
        f.seek(data_off + 0 * cluster_bytes)
        f.write(root_dir)
        f.seek(data_off + 1 * cluster_bytes)
        f.write(efi_dir)
        f.seek(data_off + 2 * cluster_bytes)
        f.write(boot_dir)
        # Stream every file contiguously in 16 MB chunks
        for dst_rel, src_path, start_cl, _, sz in allocs:
            f.seek(data_off + (start_cl - 2) * cluster_bytes)
            if patched is not None and dst_rel == "EFI/BOOT/BOOTX64.EFI":
                f.write(patched)
                continue
            with open(src_path, "rb") as sf:
                while True:
                    chunk = sf.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
    print(
        f"Built UEFI FAT32 image: {out_path} "
        f"({total_disk_bytes / (1024*1024):.1f} MiB, cluster={cluster_bytes//1024} KiB, "
        f"clusters={data_clusters}, files={len(allocs)})"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Build bootable FAT32 UEFI disk image for wan.asm")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--efi", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--embed-music", type=Path, help="Fallback MOD inside the EFI copy (up to 6144 bytes)")
    p.add_argument("--music", type=Path, help="M.K. or 5CHN module (MUSIC.MOD)")
    p.add_argument("--taehv", type=Path, help="Optional TAEHV decoder (.wbin -> TAEHV.WBIN)")
    p.add_argument("--vae", type=Path, help="Optional 3D Causal Wan2.1_VAE decoder (.wbin -> WAN_VAE.WBIN)")
    p.add_argument("--prompt", required=True, type=Path)
    p.add_argument("--t5", type=Path, help="UMT5.WBIN for interactive prompt encoding")
    p.add_argument("--cfg", type=Path)
    p.add_argument("--noise", type=Path)
    p.add_argument("--extra-mb", type=int, default=64)
    args = p.parse_args()
    if not args.taehv and not args.vae:
        p.error("at least one of --taehv or --vae is required")
    root_files = {
        "WAN.WBIN": args.weights,
        "PROMPT.F32": args.prompt,
    }
    if args.music:
        root_files["MUSIC.MOD"] = args.music
    if args.taehv:
        root_files["TAEHV.WBIN"] = args.taehv
    if args.vae:
        root_files["WAN_VAE.WBIN"] = args.vae
    if args.t5:
        root_files["UMT5.WBIN"] = args.t5
    if args.cfg:
        root_files["WAN.CFG"] = args.cfg
    if args.noise:
        root_files["NOISE.F32"] = args.noise
    build_image(args.out, args.efi, root_files, extra_mb=args.extra_mb, embedded_music=args.embed_music)


if __name__ == "__main__":
    main()
