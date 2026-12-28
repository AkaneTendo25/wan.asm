"""SM120 (Blackwell) ISA Round-Trip Verifier & live RTX 5090 smoke test.

Assembles probe kernels covering every macro in asm/gpu/sass_sm120.inc with NASM,
packs them via tools/pack_cubin_sm120.py, verifies 0 INVALID / 0 UNKNOWN / 0 errors
under nvdisasm (-b SM120 and -hex -c), and runs live GPU smoke checks on SM120.
"""
import ctypes as C
import importlib.util
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess as sp
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import pack_cubin_sm120 as pk


def find_nvdisasm():
    candidates = [
        os.environ.get("NVDISASM"),
        shutil.which("nvdisasm"),
        shutil.which("nvdisasm.exe"),
    ]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(str(Path(cuda_path) / "bin" / ("nvdisasm.exe" if os.name == "nt" else "nvdisasm")))
    candidates.extend([
        "/usr/local/cuda/bin/nvdisasm",
        "/opt/cuda-13.0/bin/nvdisasm",
    ])
    spec = importlib.util.find_spec("triton")
    if spec and spec.origin:
        candidates.append(str(Path(spec.origin).parent / "backends/nvidia/bin/nvdisasm"))
    seen = set()
    for p in candidates:
        if not p or p in seen or not Path(p).is_file():
            continue
        seen.add(p)
        try:
            hlp = sp.run([str(p), "--help"], capture_output=True, text=True, timeout=10)
            if "SM120" in (hlp.stdout + hlp.stderr):
                return str(p)
        except OSError:
            continue
    return None


ISA_PROBE_ASM = r"""
bits 64
%ifdef MAPFILE
 [map symbols MAPFILE]
%endif
%include "gpu/sass_sm120.inc"

kernel120 isa_all_macros, 4, 64, 4096, 1
 ldcu_32(8, GRID_X)
 ldcu_64(10, PARAM_BASE)
 ldcu_128(12, PARAM_BASE)
 ldc_32(2, GRID_Y)
 ldc_64(4, PARAM_BASE)
 s2r(12, SR_TID_X)
 s2r(13, SR_CTAID_X)
 s2r(14, SR_CTAID_Y)
 s2r(15, SR_LANEID)
 s2ur(16, SR_CTAID_Z)
 movr(16, 12)
 movr64(18, 4)
 movi(20, 0x12345678)
 fli(21, 1.5)
 clear_pair(22)
 arg_lo(24, 2)
 arg_hi(25, 2)
 arg_64(26, 1)
 imad(28, 12, 13, 14)
 imad_i(28, 12, 16, 14)
 imad_shl(28, 12, 4, ZR)
 imad_sub(28, 12, 1, 14)
 imad_wide_i(30, 12, 8, 26)
 imad_wide_s_i(30, 12, 8, 26)
 imad_hi_u(29, 12, 13, ZR)
 imad_hi_u_i(29, 12, 4, ZR)
 imad_hi_s_i(29, 12, 4, ZR)
 iadd3(28, 12, 13, 14)
 iadd3_i(28, 12, 7, 14)
 iadd3_cc(28, P0, 12, 13, 14)
 iadd3_i_cc(28, P0, 12, 64, ZR)
 iadd3_x(29, ZR, 29, ZR, P0)
 iadd(28, 12, 13)
 iadd_i(28, 12, 5)
 iadd_cc(28, P1, 12, 13)
 iadd_x(29, 29, 14, P1)
 iadd64_u(30, 30, 10)
 lea_r(28, P2, 12, 13, 2)
 lea_hi_r(29, 12, 14, 2, P2)
 ptr_arg_shl 32, 0, 12, 2
 ptr_arg_shl_s 34, 1, 12, 1
 and_i(28, 12, 31)
 and_r(28, 12, 13)
 or_i(28, 12, 1)
 or_r(28, 12, 13)
 xor_i(28, 12, 7)
 xor_r(28, 12, 13)
 shl_i(28, 12, 3)
 shr_u_i(28, 12, 2)
 shr_s_i(28, 12, 1)
 prmt_i(28, 12, 0x5410, 13)
 imin_u_i(28, 12, 16)
 imin_u_r(28, 12, 13)
 imax_u_r(28, 12, 13)
 imin_s_r(28, 12, 13)
 imax_s_r(28, 12, 13)
 imin_s_i(28, 12, 16)
 imax_s_i(28, 12, 0)
 isetp_u_i(P0, 12, 16, 1)
 isetp_s_i(P1, 12, 0, 4)
 isetp_u_r(P2, 12, 13, 6)
 isetp_s_r(P3, 12, 13, 2)
 isetp_u_ur(P4, 12, 8, 1)
 sel120(28, 12, 13, P0)
 sel120_i(28, 12, 127, P0)
 por120(P5, P0, P1)
 pand120(P6, P0, P1)
 ldg_u8(28, 32, 0)
 ldg_s8(28, 32, 1)
 ldg_u16(28, 32, 2)
 ldg_s16(28, 32, 4)
 ldg_32(28, 32, 8)
 ldg_64(36, 32, 16)
 ldg_128(40, 32, 32)
 stg_u8(34, 28, 0)
 stg_u16(34, 28, 2)
 stg_32(34, 28, 4)
 redg_add_f32(34, 28)
 redg_max_u32(34, 28)
 stg_64(34, 36, 8)
 stg_128(34, 40, 16)
 movi(38, 0)
 sts_u8(38, 28, 0)
 sts_u16(38, 28, 2)
 sts_32(38, 28, 4)
 sts_64(38, 36, 8)
 sts_128(38, 40, 16)
 lds_u8(28, 38, 0)
 lds_u16(28, 38, 2)
 lds_32(28, 38, 4)
 lds_64(36, 38, 8)
 lds_128(40, 38, 16)
 ldgsts_128(38, 32, 64)
 ldgsts_128_z(38, 32, 80, NP0)
 ldgdepbar
 depbar_le1
 depbar_le0
 bar_sync0
 ldsm_x2(44, 38, 0)
 ldsm_x4(48, 38, 16)
 ldsm_t_x2(44, 38, 32)
 ldsm_t_x4(48, 38, 48)
 hmma_16816(48, 40, 44, 48)
 hmma_16816_bf16(48, 40, 44, 48)
 hmma_bf16_raw(48, 40, 44, 48, ctl_alu)
 hmma_16816_f16(44, 40, 44, 44)
 imma_16832(48, 40, 44, 48)
 omma_sf_16864(48, 40, 44, 48, 28, 29)
 omma_sf_16864_ue4m3(48, 40, 44, 48, 28, 29)
 omma_ue4m3_raw(48, 40, 44, 48, 28, 29, ctl_alu)
 ffma(20, 21, 22, 23)
 ffma_i(20, 21, __float32__(2.0), 23)
 fmul(20, 21, 22)
 fmul_i(20, 21, __float32__(0.5))
 fadd(20, 21, 22)
 fadd_sat0(20, 21)
 f2ip_u8_rni(28, 21)
 hmax2_zero(28, 28)
 fadd_i(20, 21, __float32__(1.0))
 fsub(20, 21, 22)
 fabs(20, 21)
 fneg(20, 21)
 fmax(20, 21, 22)
 fmin(20, 21, 22)
 fsel(20, 21, 22, P0)
 fsetp_r(P0, 20, 21, 4)
 fsetp_i(P1, 20, __float32__(0.0), 1)
 fsetp_neu(P2, 20, 21)
 mufu_cos(20, 21)
 mufu_sin(20, 21)
 mufu_ex2(20, 21)
 mufu_lg2(20, 21)
 mufu_rcp(20, 21)
 mufu_rsq(20, 21)
 mufu_sqrt(20, 21)
 mufu_tanh(20, 21)
 i2fp_s32(20, 28)
 i2fp_u32(20, 28)
 i2f_u_rp(20, 28)
 f2i_s_rni(28, 20)
 f2i_s_trunc(28, 20)
 f2i_u_trunc(28, 20)
 f2fp_ab(28, 20, 21)
 f2fp_e2m1(28, 20, 21)
 f2fp_e4m3(28, 20, 21)
 f2fp_f16_e4m3(5, 7)
 f2fp_f16_e2m1(9, 4)
 half_float(20, 28, 0)
 half_float(21, 28, 1)
 shfl_bfly(20, 21, 16)
 f2f_f64_f32(52, 20)
 i2f_f64_u32(54, 28)
 dadd(56, 52, 54)
 dsub(56, 52, 54)
 dmul(56, 52, 54)
 dfma(56, 52, 54, 56)
 f2f_f32_f64(20, 56)
 mark120 L_BACK
 jump120 .done, P0
 bra120 L_BACK, P1
.done:
 quit120
 SASS_END

kernel120 smoke_compute, 3, 40, 0, 0
 ; args: [0]=out_f32_ptr, [1]=n_loop (u32), [2]=unused
 ; Thread 0 computes:
 ;   out[0] = sum_{i=1..n_loop} i  (tests jump120/bra120 loop + iadd + isetp)
 ;   out[1] = OMMA.SF.16864 dot(64 ones, 64 ones) = 64.0
 ;   out[2] = F2FP.E2M1 pack(2.0, 1.0) -> byte 0x42 (0b0100_0010)
 ;   out[3] = DFMA(1.5, 2.0, 0.25) -> 3.25
 s2r(2, SR_TID_X)
 isetp_u_i(P0, 2, 0, 5)  ; P0 = (tid != 0)
 arg_lo(3, 1)            ; R3 = n_loop
 movi(4, 0)              ; i = 0
 movi(5, 0)              ; acc = 0
 isetp_u_i(P1, 3, 0, 2)  ; n_loop == 0?
 jump120 .after_loop, P1
.loop:
 iadd_i(4, 4, 1)
 iadd(5, 5, 4)
 isetp_u_r(P1, 4, 3, 1)  ; i < n_loop
 jump120 .loop, P1
.after_loop:
 i2fp_s32(6, 5)          ; R6 = float(sum)
 ; OMMA.SF test across full warp (all 32 lanes must participate!)
 movi(8, 0x22222222)
 movi(9, 0x22222222)
 movi(10, 0x22222222)
 movi(11, 0x22222222)
 movi(12, 0x22222222)
 movi(13, 0x22222222)
 movi(14, 0x7f7f)
 movi(15, 0x7f7f)
 omma_sf_16864(16, 8, 12, ZR, 14, 15) ; R16..19 = 64.0
 ; F2FP.E2M1 test: pack(a=2.0 -> 0x4, b=1.0 -> 0x2) -> 0x42
 fli(20, 2.0)
 fli(21, 1.0)
 f2fp_e2m1(22, 20, 21)
 ; FP64 DFMA test: 1.5 * 2.0 + 0.25 = 3.25
 fli(23, 1.5)
 fli(24, 2.0)
 fli(25, 0.25)
 f2f_f64_f32(26, 23)
 f2f_f64_f32(28, 24)
 f2f_f64_f32(30, 25)
 dfma(26, 26, 28, 30)
 f2f_f32_f64(23, 26)
 quit120_p P0
 arg_64(32, 0)
 stg_32(32, 6, 0)
 stg_32(32, 16, 4)
 stg_32(32, 22, 8)
 stg_32(32, 23, 12)
 quit120
 SASS_END
"""


def test_sm120_isa_roundtrip():
    nasm = shutil.which("nasm")
    nvdisasm = find_nvdisasm()
    if not nasm:
        print("SKIP: nasm unavailable")
        return

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        src = d / "probe.asm"
        raw = d / "probe.bin"
        sym = d / "probe.map"
        elf = d / "probe.cubin"
        src.write_text(ISA_PROBE_ASM, encoding="utf-8")
        # Check each REDG operand independently of the probe's higher registers.
        for addr, value, used in ((34, 7, 36), (2, 37, 38)):
            for op, hi in ((0x79a6, 0x0c12f304), (0x798e, 0x0d12e104)):
                red = struct.pack("<QQ", op | (addr << 24) | (value << 32), hi)
                assert pk._scan_sm120_instructions(red) == ([], [], False, used)

        sp.run(
            [nasm, "-f", "bin", f"-I{ROOT / 'asm'}/", "-Werror", f"-DMAPFILE={sym}", str(src), "-o", str(raw)],
            check=True,
        )
        kernels = list(pk.entries(raw.read_bytes(), sym.read_text(encoding="utf-8"), src))
        elf.write_bytes(pk.cubin(kernels))

        if nvdisasm:
            flat = sp.run([nvdisasm, "-b", "SM120", str(raw)], capture_output=True, text=True)
            assert flat.returncode == 0, flat.stderr
            listing = sp.run([nvdisasm, "-hex", "-c", str(elf)], capture_output=True, text=True)
            assert listing.returncode == 0, listing.stderr

            for label, text in (("flat", flat.stdout + flat.stderr), ("cubin", listing.stdout + listing.stderr)):
                bad = [ln for ln in text.splitlines() if re.search(r"INVALID|UNKNOWN|\?|error", ln, re.I)]
                assert not bad, f"{label} nvdisasm errors:\n" + "\n".join(bad[:20])

            required_mnemonics = [
                "LDCU.64", "LDCU.128", "LDC ", "LDC.64", "S2R", "S2UR", "MOV", "CS2R",
                "IMAD", "IMAD.HI", "IADD3", "IADD ", "IADD.64", "LEA", "LOP3.LUT", "SHF",
                "PRMT", "VIMNMX", "ISETP", "SEL", "PLOP3.LUT",
                "LDG.E.U8", "LDG.E.S8", "LDG.E.U16", "LDG.E.S16", "LDG.E ", "LDG.E.64", "LDG.E.128",
                "STG.E.U8", "STG.E.U16", "STG.E ", "STG.E.64", "STG.E.128",
                "LDS.U8", "LDS.U16", "LDS ", "LDS.64", "LDS.128",
                "STS.U8", "STS.U16", "STS ", "STS.64", "STS.128",
                "LDGSTS.E.BYPASS.128", "LDGDEPBAR", "DEPBAR.LE", "BAR.SYNC",
                "LDSM.16.M88.2", "LDSM.16.M88.4", "LDSM.16.MT88.2", "LDSM.16.MT88.4",
                "REDG.E.MAX.STRONG.GPU", "F2FP.F16.E4M3.UNPACK_B", "F2FP.F16.E2M1.UNPACK_B",
                "HMMA.16816.F32.BF16", "REDG.E.ADD.F32.FTZ.RN.STRONG.GPU",
                "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", "F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C",
                "HMMA.16816.F32", "HMMA.16816.F16", "IMMA.16832.S8.S8",
                "OMMA.SF.16864.F32.E2M1.E2M1.E8",
                "FFMA", "FMUL", "FADD", "FMNMX", "FSEL", "FSETP",
                "MUFU.COS", "MUFU.SIN", "MUFU.EX2", "MUFU.LG2", "MUFU.RCP", "MUFU.RSQ", "MUFU.SQRT", "MUFU.TANH",
                "I2FP.F32.S32", "I2FP.F32.U32", "I2F.U32.RP", "F2I",
                "F2FP.F16.F32.PACK_AB", "F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C",
                "F2IP.U8.F32.NTZ", "HMNMX2", "FADD.SAT",
                "HADD2.F32", "SHFL.BFLY", "F2F.F64.F32", "F2F.F32.F64", "I2F.F64.U32",
                "DADD", "DMUL", "DFMA", "BRA", "EXIT",
            ]
            missing = [m for m in required_mnemonics if m not in listing.stdout]
            assert not missing, f"Missing mnemonics in nvdisasm output: {missing}"
            print(f"ISA_ROUNDTRIP_OK: {len(required_mnemonics)}/{len(required_mnemonics)} mnemonics verified, 0 INVALID")
        else:
            print("SKIP nvdisasm: SM120-capable nvdisasm unavailable")

        # Live RTX 5090 execution test if running on SM120
        try:
            cu = C.CDLL("libcuda.so.1" if os.name != "nt" else "nvcuda.dll")
        except OSError:
            return
        if cu.cuInit(0) != 0:
            return
        dev = C.c_int()
        if cu.cuDeviceGet(C.byref(dev), 0) != 0:
            return
        maj, mn = C.c_int(), C.c_int()
        cu.cuDeviceGetAttribute(C.byref(maj), 75, dev)
        cu.cuDeviceGetAttribute(C.byref(mn), 76, dev)
        if maj.value * 10 + mn.value != 120:
            print(f"SKIP live SM120 run on sm_{maj.value}{mn.value}")
            return

        ctx = C.c_void_p()
        assert cu.cuCtxCreate_v2(C.byref(ctx), 0, dev) == 0
        try:
            mod = C.c_void_p()
            assert cu.cuModuleLoadData(C.byref(mod), elf.read_bytes()) == 0
            fn = C.c_void_p()
            assert cu.cuModuleGetFunction(C.byref(fn), mod, b"smoke_compute") == 0
            local_sz = C.c_int()
            assert cu.cuFuncGetAttribute(C.byref(local_sz), 3, fn) == 0
            assert local_sz.value == 0, f"local memory spill detected: {local_sz.value}"

            d_out = C.c_uint64()
            assert cu.cuMemAlloc_v2(C.byref(d_out), 16) == 0
            assert cu.cuMemsetD32_v2(d_out, 0, 4) == 0
            slots = (C.c_uint64 * 3)(d_out.value, 10, 0)
            params = (C.c_void_p * 1)(C.addressof(slots))
            assert cu.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, params, None) == 0
            assert cu.cuCtxSynchronize() == 0
            out = (C.c_uint32 * 4)()
            assert cu.cuMemcpyDtoH_v2(out, d_out, 16) == 0
            f0 = struct.unpack("<f", struct.pack("<I", out[0]))[0]
            f1 = struct.unpack("<f", struct.pack("<I", out[1]))[0]
            e2m1 = out[2] & 0xFF
            f3 = struct.unpack("<f", struct.pack("<I", out[3]))[0]
            assert f0 == 55.0, f"loop sum expected 55.0, got {f0}"
            assert f1 == 64.0, f"OMMA.SF expected 64.0, got {f1}"
            assert e2m1 == 0x42, f"F2FP.E2M1 expected 0x42, got {e2m1:#x}"
            assert f3 == 3.25, f"DFMA expected 3.25, got {f3}"
            print(f"LIVE_SM120_SMOKE_OK: sum={f0} omma={f1} e2m1={e2m1:#x} dfma={f3} local_bytes={local_sz.value}")
            cu.cuMemFree_v2(d_out)
            cu.cuModuleUnload(mod)
        finally:
            cu.cuCtxDestroy_v2(ctx)


if __name__ == "__main__":
    test_sm120_isa_roundtrip()
