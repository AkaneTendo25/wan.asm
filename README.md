<h1 align="center">wan.asm</h1>

<p align="center">
Wan2.1-T2V-1.3B video generation and LoRA training in x86-64 NASM assembly, SASS, and PTX (Linux, Windows, and OS-free UEFI).
</p>

https://github.com/user-attachments/assets/e754f0eb-3a7a-47da-acec-edcd227e89a6

**Native Windows RTX 3090 (`wan_gpu.exe --ui`, uncut 1x speed):** an 832x480, 81-frame clip (5.06 s) generated in 44.8 s using mixed Q5/Q6 UMT5, 4-step FP16 Perflow DiT with live TAEHV previews, and the 3D Wan2.1 VAE. The NASM 3D menu and ProTracker-compatible MOD player (with an original module) start at `0:00`, generation at `0:03`, and 16 fps playback at `0:48`.

https://github.com/user-attachments/assets/4a4a6474-ee48-49d2-a161-f154f971d59b

**OS-free UEFI CPU (`BOOTX64.EFI`, 266,240 bytes, 260 KiB):** the same NASM 3D demoscene UI and live HDA tracker audio running without an OS, captured directly from QEMU WHPX (10 vCPU on i5-12600KF, QMP framebuffer + Intel HDA `-audiodev wav`): 1x speed 3D menu, ~70x INT8 diffusion + 3D WanVAE timelapse (audio muted), and 1x speed 33-frame 832x480 playback via direct writes to the GOP-provided framebuffer. This capture uses INT8 DiT weights (1.49 GB) and the default precomputed prompt embedding (`T5 0` in telemetry; pressing `P` encodes custom prompts on-device with UMT5-XXL when `UMT5.WBIN` is present).

<a id="lora-training-demos"></a>

https://github.com/user-attachments/assets/23e8790e-936f-439a-a3f8-de4b8e99be72

**Linux GPU LoRA training (`wan_gpu.asm.bin` on RTX 3090):** live terminal run log, loss curve, and VRAM trace while training a Wan2.1-T2V-1.3B LoRA adapter directly in assembly.

https://github.com/user-attachments/assets/2641ab26-84ea-46f4-b174-e4ae2cdce048

**LoRA before vs. after (same seed and prompt):** base Wan2.1-T2V-1.3B (left) vs. the LoRA adapter trained in `wan.asm` (right).

<a id="live-self-trainer-demo"></a>

https://github.com/user-attachments/assets/4ebb8d5b-fd9c-4ab8-a323-e77593a390ca

**OS-free UEFI GPU Live Self-Trainer (`BOOTX64.EFI` on a physical GTX 1070, GP104, 24x timelapse of a 441.7 s dual-scene capture, 1x [`examples/neon_highway.mod`](examples/neon_highway.mod) audio):** lossless 1024x768 GOP framebuffer capture (`record=1`, `steps=56`, `rotate_at=28`) with no OS, no CUDA, and no external dataset. The CPU renders a 320x192 procedural Boing-style sphere at sunset and encodes it on-device with AVX2 TAEHV (`385 ms`), then direct `sm_61` SASS trains 30-layer rank-16 W8A32 QLoRA adapters (`300` matrices, `21.9M` trainable parameters) for 28 steps (`5.72 s/step`, `PSNR 8.88 -> 13.05 dB`). At step 28, `[R]` hot-switches the target to a contrasting neon cyan-emerald 3D pyramid on a midnight laser grid (`388 ms` re-encode without reloading weights) — the loss spikes and converges back down to `0.0524` (`PSNR` to the pyramid jumps `7.48 -> 12.75 dB` over steps 28–56, `44–45 °C`) with live 4-step DMD previews every 4 updates, a live loss/GNORM plot, and a 5-channel `.MOD` oscilloscope backed by the embedded [`examples/neon_highway.mod`](examples/neon_highway.mod) soundtrack (also bundled in this repo alongside [`examples/hypernova.mod`](examples/hypernova.mod) and [`examples/acid_reactor.mod`](examples/acid_reactor.mod)).

<a id="audio-reactive-synth-demo"></a>

https://github.com/user-attachments/assets/fcb54c99-4c1a-41ea-8fbe-cc8661a92af0

**Audio-Reactive Video Synthesizer (`wan_gpu.asm.bin` on RTX 5090, 100% native 1280×720 capture, [`examples/acid_reactor.mod`](examples/acid_reactor.mod) audio):** 320 untouched native framebuffer frames (20.0 s @ 16 fps, rendered in 35.2 s end-to-end at `~148–151 ms` / `6.6–6.7 FPS` live with 4-step FP16 Perflow DiT, SageAttention, CUDA Graph replay, and TAEHV) showcasing 4 live acts from a single 346 KB x86-64 NASM + PTX executable: smooth 256-level Cross-Attention X-Ray (`FOX` / `FOREST` on block 15), frozen-seed SLERP prompt morph (`snowy pine forest -> wet neon cyberpunk street`), and 120 BPM beat-synchronized zoom-punch driven by the built-in 5-channel ProTracker `.MOD` mixer.

```sh
$ wc -c build/wan_gpu.asm.bin
353992 build/wan_gpu.asm.bin
$ readelf -d build/wan_gpu.asm.bin | grep NEEDED
 0x0000000000000001 (NEEDED)             Shared library: [libcuda.so.1]
```

Exact reproduction command in [Audio-reactive video](#audio-reactive-video).

**50 KiB Runtime `sm_120` SASS Emitter (`wan64k`):** uncompressed `51,192`-byte (`49.99 KiB`) Linux ELF64 executable (`libcuda.so.1` only, no embedded PTX or CUBIN) that emits **26 Blackwell kernels (`297,856 B` / `290.88 KiB` SASS — `5.82×` the executable size, packaged into a `339,072 B` in-memory CUBIN)** in `0.36–0.40 ms` at startup (`~0.5–0.9 ms` cold CPU) and runs Wan2.1-1.3B inference in FP16 (`2,840.51 MB` DiT weights, `715.08 ms` at `832×480`), `--mxfp8` (`1,492.02 MB`, `1.90×` smaller, **`533.26 ms` / `1.34×` faster**, `cos=0.9491 / 24.00 dB`), or `--mxfp4` (`796.03 MB`, `3.57×` smaller, **`456.12 ms` / `1.57×` faster**). Model weights (`.wbin`) and prompt embeddings are external.

```sh
$ wc -c build/wan64k
51192 build/wan64k
$ readelf -d build/wan64k | grep NEEDED
 0x0000000000000001 (NEEDED)             Shared library: [libcuda.so.1]
$ ./build/wan64k --no-gpu --dump-jit-cubin /tmp/wan64k.cubin
elf_bytes=51192 sass_bytes=297856 cubin_bytes=339072 jit_ms=0.366292
$ nvdisasm -c /tmp/wan64k.cubin | grep -Ec '(O|Q)MMA\.SF'
384
```

Full measurements (`192 QMMA.SF + 192 OMMA.SF`, FP16 / MXFP8 / MXFP4 tables, synthetic `--probe-14b` block benchmarks, and demo commands) in [50 KiB Runtime `sm_120` SASS Emitter](#wan64k).

- **Assembly runtime.** 62,322 lines of NASM (93 files) and 8,109 lines of PTX (15 files). The x86-64 CPU (`wan.asm.bin`) and UEFI (`BOOTX64.EFI`) binaries are standalone. The Linux and Windows GPU builds use the CUDA Driver API (`libcuda.so.1` and `nvcuda.dll`, respectively).
- **Runs without an OS.** The unified `BOOTX64.EFI` (266,240 bytes, 260 KiB) detects GP104 automatically and falls back to CPU AVX2 when the GPU or required firmware is unavailable. It supports FAT32 on VirtIO-blk and preloads files from USB with live UEFI console progress before `ExitBootServices()`. The `BOOTX64_UEFI_BS.EFI` image (90,112 bytes, 88 KiB) keeps firmware services for disk access and multiprocessing (tested on Ryzen 5 1600).
- **Custom CPU and GPU kernels.** AVX2/FMA/AVX-VNNI GEMM, FlashAttention, Winograd 3D VAE, SentencePiece, and 24-layer UMT5-XXL on CPU (`wan.asm.bin`, 54,864 bytes, 53.578125 KiB static ELF64 with a `futex` thread pool). GPU kernels include 15 PTX modules, direct Pascal `sm_61` SASS, direct Ampere `sm_86` SASS for FP16/INT8 GEMM and FlashAttention, and direct Blackwell `sm_120` Pure-SASS covering 55/55 core inference and training kernels (36 inference, 15 LoRA training, 4 native NVFP4 QLoRA). No cuBLAS, cuDNN, CUTLASS, or BLAS dependencies.
- **Linux and Windows GPU binaries.** `wan_gpu.asm.bin` (353,992 bytes, Linux/WSL2) and `wan_gpu.exe` (376,832 bytes, 368 KiB, Windows PE32+) embed `sm86_kernels.cubin`, `sm120_kernels.cubin`, and PTX. Use `--ptx` or `WAN_GPU_PTX=1` to force PTX. Both read Wan and Diffusers `.safetensors` directly via 64 MiB streaming buffers.
- **Runtime `sm_120` SASS emitter and 14B block probe (`wan64k`).** Unlike `wan_gpu.asm.bin` (which embeds prebuilt CUBINs and PTX), `wan64k` (`51,192 B` on Linux; `51,256 B` with the WSL2 rpath) emits its `26` Blackwell kernels (`297,856 B` SASS, `5.82×` its own binary size) into memory at startup with no embedded PTX, CUBIN, or PCM tables. In addition to external-weight 1.3B FP16 / `--mxfp8` / `--mxfp4` inference, `--probe-14b` benchmarks one synthetic 14B transformer block (`dim=5120`, projected 40-layer DiT VRAM `16.16 GB` in MXFP8 / `9.13 GB` in MXFP4 vs `29.77 GB` in FP16, `1.39×` MXFP8 and `1.60×` MXFP4 block speedup) with no external model files. See [50 KiB Runtime `sm_120` SASS Emitter](#wan64k).
- **LoRA training.** 3D VAE encoder dataset packing (`--pack-wds`), activation checkpointing, 40 KiB SMEM FlashAttention backward (0 register spills reported by `ptxas` on SM86), AdamW, native NVFP4 QLoRA (`--qlora-nvfp4`) on `sm_120`, and ComfyUI-compatible `.safetensors` output. 0.79 s/step (images) and 3.62 s/step (17-frame video) at 832x480, one sample per step on an RTX 3090.
- **Unified assembly 3D UI and tracker audio.** The same x86-64 NASM 3D tunnel, Z-buffered rotating torus, copperbars, sine-scroller, and 5-channel ProTracker-compatible `.MOD` player/mixer (`asm/ui_draw.inc`, `asm/uefi/uefi_demo.asm`, `asm/uefi/uefi_tracker.asm`) drive both OS-free `BOOTX64.EFI` (UEFI GOP + Intel HDA DMA) and native Windows `wan_gpu.exe --ui` (`user32`/`gdi32`/`winmm` loaded dynamically, live per-step TAEHV previews, and 16 fps playback).
- **OS-free DiT inference, 3D Wan2.1 VAE decoding, and video-LoRA training on NVIDIA Pascal GP104.** On a physical GTX 1070 (8 GiB), the GP104 driver ran four INT8 DiT inference steps (`dmd=1`, `shift=5`) in 332.0 s at VBIOS boot clocks using direct `sm_61` SASS, matching the CPU AVX-VNNI reference bit-for-bit (`cos_sim = 1.000000`, `max_abs_err = 0.0`). With its 64-bit GMMU mapping (`PD1[1..13]`, up to `6.5 GiB` VRAM), `BOOTX64.EFI` also decodes full 17-frame `832x480` video via 7 direct `sm_61` SASS 3D `Wan2.1_VAE` kernels in `115.9 s` (`3,766 MiB` peak VRAM, bit-for-bit identical to CUDA `sm_61` and `80.08 dB` PSNR vs PyTorch FP32) and trains 30-layer rank-16 W8A32 QLoRA adapters (`300` target matrices, `21.9M` trainable parameters) for both 1-frame images (`2.24 GiB` VRAM, `37.5 s/step`, `-18.23%` fixed-probe loss drop after 10 steps) and 17-frame `832x480` video clips (`F=5`, `seq=7800`, `4.21 GiB` active VRAM / `4.71 GiB` peak VA, `446.0 s/step`, `900/900` exported `.safetensors` tensors bit-for-bit identical to the CUDA `sm_61` reference).
- **OS-free Live Self-Trainer.** Press `L` in the 3D menu on a GTX 1070 to render a training target, encode it with TAEHV and watch a LoRA learn it in 28 steps. The [live training run](#os-free-live-self-trainer-on-gp104) took 223.4 s with eight previews and no external dataset.

## Where it runs

| Binary | Size | Platform & requirements | Status |
|---|---:|---|---|
| `wan.asm.bin` | 54,864 bytes (53.578125 KiB) | Linux x86-64 (AVX2, FMA, F16C; AVX-VNNI optional) | working |
| `libwan_kernels.so` | 95,136 bytes (92.90625 KiB) | Linux x86-64 CPU kernels | local tests |
| `BOOTX64.EFI` | 266,240 bytes (260 KiB) | Unified UEFI, GP104 (DiT + 3D WanVAE + QLoRA + Live Self-Trainer) or CPU AVX2 | physical GTX 1070 and QEMU |
| `BOOTX64_UEFI_BS.EFI` | 90,112 bytes (88 KiB) | UEFI Boot Services throughout (disk I/O, x2APIC MP Services) | physical Ryzen 5 1600 |
| `wan_gpu.asm.bin` | 353,992 bytes | Linux / WSL2, NVIDIA `sm_86`+ (`sm_120` direct SASS incl. MXFP4 and NVFP4) | working (RTX 3090, RTX 5090) |
| `wan64k` | 51,192 bytes (49.99 KiB) | Linux / WSL2, NVIDIA `sm_120` (runtime SASS, 1.3B FP16 / `--mxfp8` / `--mxfp4`, synthetic `--probe-14b`) | working (RTX 5090) |
| `libwan_gpu.so` | 918,248 bytes | Linux / WSL2, CUDA Driver API | shared library |
| `wan_gpu.exe` | 376,832 bytes (368 KiB) | Windows x64, NVIDIA `sm_86`+ (CLI + native `--ui`) | working (RTX 3090) |
| `BOOTX64_GP104.EFI` | 28,672 bytes (28 KiB) | Standalone UEFI diagnostics | physical GTX 1070 and OVMF |
| `sm61_kernels.cubin` | 122,976 bytes (120.09375 KiB) | Pascal SASS (DiT + 3D WanVAE + QLoRA) for CUDA Driver validation | physical GTX 1070 |
| `sm86_kernels.cubin` | 162,496 bytes (158.6875 KiB) | Ampere Tensor Core SASS for the CUDA Driver API | RTX 3090 |
| `sm120_kernels.cubin` | 556,992 bytes (543.9375 KiB) | Blackwell Pure-SASS (55/55 core inference and training kernels, 0 PTX) for the CUDA Driver API | RTX 5090 |

## Quick start

Build on Linux or WSL2 with `nasm`, GNU `make`, and `ld`. Python 3 compresses the embedded PTX and packages the Pascal cubin at build time, and `libcuda.so.1` is required to link the Linux GPU targets (`wan_gpu.exe` is also built on Linux/WSL2; NASM emits the PE32+ image directly).

```sh
make clean && make
```

Run a quick synthetic-weight check on the CPU pipeline:

```sh
python3 tools/export_wbin.py --out build/tiny
build/wan.asm.bin \
  --weights build/tiny/WanTiny.wbin \
  --prompt build/tiny/prompt.bin \
  --noise build/tiny/noise.bin \
  --taehv build/tiny/TAEHVTiny.wbin \
  --threads 4 \
  --dump-latent build/tiny/final.bin \
  --out build/tiny/tiny.y4m
```

For real Wan2.1-1.3B weights, latent dimensions `F x H x W` produce `4F - 3` frames at `8W x 8H` pixels (`H` and `W` must be even; `5 x 60 x 104` gives 17 frames at 832x480). For inference, `--frames`, `--height`, and `--width` specify latent dimensions (`F`, `H`, `W`); for `--pack-wds` dataset packing, `--frames` specifies the number of input RGB frames (e.g., 17 RGB frames = 5 latent frames). Export weights once (see [Exporting weights](#exporting-weights)), or pass `.safetensors` directly on GPU:

```sh
# CPU: 4-step Perflow INT8 distillate
build/wan.asm.bin --weights build/wan.wbin --t5 build/umt5.wbin \
  --prompt-text "A red kite flying over the ocean" --dump-prompt build/prompt.bin \
  --vae build/wan_2.1_vae.wbin --seed 1337 --threads 16 \
  --frames 5 --height 60 --width 104 --steps 4 --shift 5 --out out.y4m

# GPU (Linux / WSL2): 20-step base model directly from .safetensors (no CFG)
build/wan_gpu.asm.bin --weights model.safetensors --prompt build/prompt.bin \
  --vae build/wan_2.1_vae.wbin --frames 5 --height 60 --width 104 \
  --steps 20 --shift 3 --seed 1337 --out out.y4m
```

```powershell
# GPU (Windows x64 CLI): same arguments, native PE32+ binary
build\wan_gpu.exe --weights model.safetensors --prompt build\prompt.bin `
  --vae build\wan_2.1_vae.wbin --frames 5 --height 60 --width 104 `
  --steps 20 --shift 3 --seed 1337 --out out.y4m

# GPU (Windows x64 interactive 3D UI + ProTracker audio + 16 fps player)
build\wan_gpu.exe --ui --music examples\hypernova.mod `
  --weights build\wan_perflow_fp16.wbin --t5 build\umt5.wbin `
  --vae build\wan_2.1_vae.wbin --taehv build\taew2_1.wbin `
  --frames 21 --height 60 --width 104 --steps 4 --shift 5 --seed 1337 `
  --prompt-text "A red fox running playfully across a snowy pine forest in crisp golden winter sunlight"
```

### Audio-reactive video

Record on Linux or Windows with a local `.MOD` tracker file and either `--t5` text prompts or precomputed FP32 prompt files. Use `build/wan_gpu.exe` in place of `build/wan_gpu.asm.bin` on Windows.

```sh
# 4-act Acid Reactor showcase (320 native 1280x720 frames @ 16 fps, smooth X-Ray + SLERP morph + 120 BPM beat sync)
build/wan_gpu.asm.bin \
  --weights build/wan_perflow_fp16.wbin --t5 build/umt5_q4.wbin --taehv build/taew2_1.wbin \
  --prompt-text "Red fox sitting on white snow in pine forest" \
  --prompt-b "Red fox sitting on wet neon street in cyberpunk city" \
  --music examples/acid_reactor.mod --threads 16 --seed 303 \
  --height 60 --width 104 --steps 4 --shift 5.0 --sage-attn --cuda-graph \
  --xray --xray-block 15 --xray-token 1 \
  --synth --synth-mode live --synth-script demo --synth-frames 320 --ui-record acid_reactor
python3 tools/pack_synth_video.py acid_reactor --fps 16 --out acid_reactor.mp4
```

The recorder writes raw 1280×720 BGRX frames (`.bgra`) and the full 44.1 kHz stereo
S16LE soundtrack (`.pcm`). Pass `--fps 16` (or the default `30`) to `tools/pack_synth_video.py`
to mux `.bgra` + `.pcm` untouched via FFmpeg (`-stream_loop -1` repeats the `.pcm` soundtrack
for the full length of the video). Omit `--synth-frames` to follow the module duration (up to
30 seconds). CLIP decodes 17 pictures per generation; LIVE generates one at a time. With `--t5`,
supply `--prompt-text` and `--prompt-b` for word labels and text encoding (a missing B reuses A).
FP16 LoRA follows bass level in 0.05 increments; MXFP4 excludes LoRA.

For interactive Windows playback replace `--ui-record show` with `--ui`
and omit the script. Tab toggles X-Ray, 1–9 select a word or token, and
Up/Down change the block. V swaps modes, A/D adjust the prompt mix, L/K
adjust LoRA and 0 restores automatic control. Space pauses, M mutes,
R reseeds and Q or Esc exits. Playback speed depends on GPU throughput.

## Exporting weights

Pre-exported `.wbin` weights (`Wan2.1-1.3B` base FP16, Perflow FP16/INT8, `UMT5-XXL` Q4, `Wan2.1 VAE`, `TAEHV`), the cobalt stained-glass video LoRA, and the paired training dataset are hosted on Hugging Face at [huggingface.co/AkaneTendo25/wan.asm](https://huggingface.co/AkaneTendo25/wan.asm).

Python is used for build-time packaging, local `.wbin` export (`WANASM01`), and `pytest`; the binaries run independently of Python. The exporters read reference model definitions (`model.py`, `t5.py`, `vae2_1.py`, `taehv.py`) from the paths in `tools/export_wbin.py` (set `WAN_REFERENCE_ROOT` to override their common parent directory). Use trusted weights only.

```sh
python3 -m pip install torch numpy einops pytest tqdm safetensors ftfy sentencepiece transformers==4.57.3 diffusers==0.35.2
W=weights

python3 tools/export_wbin.py --mode wan1.3b --src "$W/wan" \
  --lora "$W/4step.safetensors" --lora-scale 1 --quant int8 --out build
python3 tools/export_umt5.py build/umt5.wbin --root "$W/wan/text_encoder" \
  --spiece "$W/wan/tokenizer/spiece.model" --mixed
python3 tools/export_wbin.py --mode taehv --src "$W/taew2_1.pth" --quant fp16 --out build
python3 tools/export_wbin.py --mode taehv_enc --src "$W/taew2_1.pth" --out build
python3 tools/export_wbin.py --mode wan_vae --src "$W/wan_2.1_vae.safetensors" --quant fp16 --out build
python3 tools/export_wbin.py --mode wan_vae_enc --src "$W/wan_2.1_vae.safetensors" --out build
```

The INT8 export writes `build/wan.wbin` (`wan_perflow_int8.wbin` on Hugging Face). Omit `--lora` for the base checkpoint; pass `--quant fp16`, `--quant mxfp4`, or `--quant nvfp4` as needed. In single-prompt/single-seed checks across 4-step distillates, Perflow Wan2.1-1.3B NonAR-DMD-4Step-Teacher14B with `--steps 4 --shift 5` gave the best motion and sharpness balance.

## Booting from UEFI

`BOOTX64.EFI` (266,240 bytes, 260 KiB) reads the GOP framebuffer, ACPI RSDP, and memory map from firmware, then calls `ExitBootServices()`. After `ExitBootServices()`, it sets up a GDT/IDT, 4-level 2 MiB page tables, `IA32_PAT` write-combining on the framebuffer, PIT-calibrated RDTSC timing, PCI VirtIO-blk + FAT32 reading, ACPI MADT + LAPIC INIT-SIPI SMP, PS/2 input, and COM1 telemetry.

On real hardware, `BOOTX64.EFI` preloads files through firmware before `ExitBootServices()` (or reads VirtIO-blk directly afterwards). `BOOTX64_UEFI_BS.EFI` (90,112 bytes, 88 KiB) stays in UEFI Boot Services for disk I/O and MP Services throughout (e.g., on x2APIC systems). Both images are emitted directly by NASM (`asm/uefi/uefi_pe.inc`).

```sh
printf '%s\n' frames=5 height=60 width=104 threads=12 seed=1337 steps=4 > build/WAN.CFG
python3 tools/make_uefi_img.py --out wan_uefi.img --efi build/BOOTX64.EFI \
  --weights build/wan.wbin --taehv build/taew2_1.wbin --prompt build/prompt.bin \
  --t5 build/umt5.wbin --cfg build/WAN.CFG
pwsh -NoProfile -File tools/run_uefi_qemu.ps1 -Image wan_uefi.img -Cpus 12 -RamMB 12288
```

Pass both `--taehv` and `--vae` for intermediate TAEHV previews and a final Wan VAE decode. With only `TAEHV.WBIN`, TAEHV handles both. With only `WAN_VAE.WBIN`, the preview is skipped.

The menu targets 60 fps. Use `intro=0` for a static menu or `music=0` to disable audio. Both options default to 1. `autotest=1` skips the menu, audio, previews and playback.

Supply a ProTracker `M.K.` or `5CHN` module with `--music path.mod` to install `\MUSIC.MOD`. This takes priority over `--embed-music path.mod`, which embeds up to 6144 bytes in the EFI copy inside the disk image. Two original procedurally generated 5-channel modules (`examples/hypernova.mod` for the 3D menu and `examples/neon_highway.mod` for the GP104 Live Self-Trainer, MIT-licensed) are bundled in the repository for testing and demos. The player pre-renders up to 30 seconds with stereo feedback echo and loops the PCM via Intel HDA DMA at 44.1 kHz. A backward order jump ends the rendered segment. The QEMU launcher enables `intel-hda` and `hda-duplex` by default. Pass `-NoAudio` to omit both devices.

For the Boot Services variant on a physical USB drive, copy `BOOTX64_UEFI_BS.EFI` to `\EFI\BOOT\BOOTX64.EFI` on a FAT32 volume alongside the weight files and `WAN.CFG`.

| Key | Action |
|---|---|
| `M` | Toggle audio in the menu or during playback |
| `L` (start menu) | Start Live Self-Trainer mode on GP104 |
| `Enter` / `Space` (start menu) | Start generation (`autostart=1` or `autotest=1` in `WAN.CFG` skips the menu) |
| `1` / `2` / `3` | Switch resolution: 416x240, 512x320, or 832x480 |
| `[` / `]` | Cycle length: 9, 17, 33, 49, or 81 frames |
| `S` / `R` | Toggle 2 vs 4 steps / increment seed and regenerate |
| `P` (or `Enter` during playback) | Enter a new text prompt (encoded on-device by UMT5-XXL) |
| `Space` / `Left` / `Right` | Pause/resume and step frames |
| `Esc` / `Q` | Shutdown |

## Benchmarks

### CUDA Graph & Audio-Reactive Synthesizer

Wan2.1-1.3B at 480×832 with `--sage-attn`. Times are steady-state medians over six steps in ms/step. The X-Ray delta is relative to graph replay alone.

| GPU and platform | Format | F | Eager | `--cuda-graph` | `--cuda-graph --xray` |
|---|---|---:|---:|---:|---:|
| RTX 5090 · Linux · `sm_120` | MXFP4 | 1 | 32.06 | 31.92 | 32.06 (+0.14) |
| RTX 5090 · Linux · `sm_120` | MXFP4 | 5 | 164.19 | 164.07 | 164.29 (+0.22) |
| RTX 5090 · Linux · `sm_120` | FP16 | 1 | 34.61 | 34.54 | 34.67 (+0.13) |
| RTX 3090 · Windows 11 · `sm_86` | W8A8 | 1 | 101.36 | 98.94 (1.025×) | — |

All measured replay outputs matched eager execution exactly (`cos_sim = 1.000000`, `max_abs_err = 0.0`). Direct x86-64 CUDA Driver API calls already have low launch overhead on Linux. Graph replay saved 0.07–0.14 ms/step there and 2.42 ms/step under Windows WDDM. Each replay submits the captured transformer sequence in one graph launch, eliminating per-kernel host dispatch. With CFG, X-Ray samples only the positive prompt.

| GPU | Synth workload | Elapsed |
|---|---|---:|
| RTX 5090 | 120-frame headless recording at 1280×720, 30 fps · Wan2.1-1.3B MXFP4 + TAEHV · `neon_highway.mod` · 4 steps | 11.36 s end to end |
| RTX 5090 | 6-frame `LIVE` FP16 LoRA morph | 1.4 s |
| RTX 3090 | 12-frame headless `LIVE` recording at 1280×720 · Wan2.1-1.3B W8A8 + TAEHV · `--cuda-graph --xray` | 11.0 s |

FP16 `--lora` morphing quantizes the strength to increments of 0.05 and applies only the change in place, without a shadow copy of the weights in VRAM.

### End-to-end inference (832x480, 17 frames)

Times in seconds on the same noise input (`seed=1337`). CPU measured on an Intel Core i5-12600KF (16 threads, AVX-VNNI); GPU and PyTorch BF16 measured on an NVIDIA RTX 3090 (WSL2 for Linux CLI rows below). `Load / I/O` covers weight loading (including WSL2 cross-FS NTFS reads for Linux GPU rows), device upload, initialization, and writing the Y4M file.

| Mode | Load / I/O | UMT5 (CPU) | DiT | Decoder | Total |
|---|---:|---:|---:|---:|---:|
| CPU, Perflow INT8, 4 steps (WanVAE FP16) | incl. in UMT5 | 11.50 | 214.30 | 56.20 | 282.00 |
| CPU, Perflow INT8, 4 steps (WanVAE INT8) | incl. in UMT5 | 11.50 | 214.30 | 36.70 | 262.50 |
| CPU, Perflow INT8, 4 steps (TAEHV FP16) | incl. in UMT5 | 11.50 | 214.30 | 5.70 | 231.50 |
| GPU, Perflow FP16, 4 steps | 26.69 | 8.05 | 2.93 | 1.50 | 39.17 |
| GPU, Perflow W8A8 + SageAttention, 4 steps | 14.40 | 8.64 | 2.05 | 1.34 | 26.43 |
| GPU, Base CFG=5, 20 steps | 18.48 | cached | 29.50 | 1.42 | 49.40 |
| GPU, Base CFG=5 + MagCache 0.12 + Sage, 20 steps | 20.09 | cached | 23.32 | 2.42 | 45.83 |
| PyTorch BF16 reference, Base CFG=5, 20 steps | — | — | 33.07 | — | — |

Notes: the PyTorch BF16 row is an untuned eager SDPA baseline (no `torch.compile`; a repeat run took 38.23 s for DiT). With MagCache 0.12, 4 of 20 DiT steps were skipped and 20 per-step TAEHV preview decodes were included in the DiT timer. Standalone GPU decode on the full latent took 1.367 s (WanVAE) and 0.103 s (TAEHV). On native Windows (`wan_gpu.exe --ui`, direct NVMe I/O without WSL2 9P overhead), an **832x480, 81-frame (5.06 s)** 4-step FP16 Perflow clip ran end-to-end in **44.8 s** on RTX 3090 (`6.17 s` UMT5 mixed Q5/Q6 + `28.25 s` DiT with per-step TAEHV previews + `7.88 s` 3D WanVAE + `~2.5 s` CUDA init, weight upload, and frame readback).

### LoRA training on RTX 3090

300 target matrices, `r=16`, `alpha=16`, one sample per step (no gradient accumulation), `lr=2e-4`, `shift=3`, `seed=1337`. Peak VRAM polled every 200 ms; no post-training preview.

| Dataset (832x480) | Steps | Avg s/step | Peak VRAM | Paired loss before -> after (`seed=2026`) |
|---|---:|---:|---:|---|
| Style images (1 RGB frame) | 80 | 0.788 | 8,533 MiB | 0.184957 -> 0.165760 (-10.38%) |
| Video clips (17 RGB frames) | 30 | 3.622 | 10,936 MiB | 0.146294 -> 0.138253 (-5.50%) |
| Video clips (49 RGB frames) | 300 | 17.198 | 14,068 MiB | — |

Paired loss is evaluated on training clips (24 pairs for 1-frame, 8 for 17-frame) with a fresh noise seed to check optimization convergence rather than out-of-distribution generalization. The 300-step 49-frame run produced a rank-16 `.safetensors` adapter with 900 tensors (`verify_lora_comfy.py`); the paired sailboat video below shows its visual effect on a held-out prompt using identical initial noise.

### LoRA and NVFP4 QLoRA training on RTX 5090

Wan2.1-1.3B, 832x480, 10 AdamW steps, `r=16`, `alpha=16`, `lr=1e-4`, `seed=1337`, `--fixed-sample`. `F` counts RGB frames (17 RGB frames encode to 5 latent frames). All Pure-SASS runs used `ptx_modules_loaded = 0`. `tools/verify_lora_comfy.py` verified 900/900 tensors in each ComfyUI `.safetensors` adapter.

| F | Mode | ms/step | Resident DiT | Loss (step 1 -> 10) | `grad_norm` (step 1 -> 10) |
|---:|---|---:|---:|---|---|
| 1 | FP16 Pure-SASS | 270.9 | 2.68 GiB | 0.147692 -> 0.129509 | 0.012292 -> 0.018510 |
| 1 | FP16 `--ptx` | 269.7 | 2.68 GiB | 0.147698 -> 0.129514 | 0.012291 -> 0.018505 |
| 1 | NVFP4 QLoRA Pure-SASS | 316.0 | 0.81 GiB | 0.151603 -> 0.133414 | 0.012598 -> 0.022844 |
| 17 | FP16 Pure-SASS | 1,321.1 | 2.68 GiB | 0.194877 -> 0.175027 | 0.087832 -> 0.017666 |
| 17 | NVFP4 QLoRA Pure-SASS | 1,555.5 | 0.81 GiB | 0.201018 -> 0.178713 | 0.016503 -> 0.020389 |

At `F=1`, FP16 Pure-SASS vs `--ptx` gave `max_abs = 5.15e-4` and `min_cos = 0.999805` across adapter tensors after 10 steps, with `max |Δloss| = 6e-6`. `--qlora-nvfp4` reduced resident DiT memory 3.29x (2,806,956 KiB to 852,951 KiB) and peak upload memory from 2.70 GiB to 885 MiB. Step time increased at both frame counts.

### UEFI: `ExitBootServices()` vs Boot Services

Single-run QEMU WHPX check (12 vCPU, 12 GiB RAM, real UMT5-XXL, DiT INT8, and TAEHV weights, 192x128, 9 frames). Latent and RGB FNV-1a64 hashes matched bit-for-bit across both builds.

| Input | Build | DiT (s) | GOP blit (µs) | Total (s) | Delta |
|---|---|---:|---:|---:|---:|
| `PROMPT.F32` | UEFI BS | 9.81 | 67 | 11.35 | — |
| `PROMPT.F32` | UEFI EBS | 7.49 | 40 | 9.83 | -13.4% |
| `"cat"` (UMT5) | UEFI BS | 7.77 | 45 | 15.26 | — |
| `"cat"` (UMT5) | UEFI EBS | 5.98 | 28 | 14.03 | -8.1% |

## How it works

### CPU runtime (`wan.asm.bin`, `libwan_kernels.so`)
`wan.asm.bin` links with `ld -static -nostdlib` and uses Linux syscalls directly (`mmap`, `clone`, `futex`, `openat`, `read`, `write`); `libwan_kernels.so` exposes the same CPU kernel routines as a shared library for `pytest` unit tests. Worker threads run on aligned `mmap` stacks, synchronize on a generation-counter `futex` barrier, and pull tiles from an atomic counter. GEMM uses AVX2/FMA/F16C panels (switching to AVX-VNNI for INT8 when present), UMT5 uses mixed Q5/Q6 weights (`export_umt5.py --mixed`; Q4 is also supported and is the variant hosted on Hugging Face) with an embedded SentencePiece table (28/28 exact token matches vs reference), and Wan2.1 3D VAE uses Winograd F(2x2,3x3) with a 32-slot causal feature cache. UMT5 output matches the reference at `cos >= 0.993`, with a warm forward pass of 0.45–0.88 s for 9–32 tokens on 16 threads (cold runs including weight loading take 6.17–11.50 s; see [Benchmarks](#benchmarks)). Output is written as BT.601 YUV420p Y4M.

### GPU runtime (`wan_gpu.asm.bin`, `wan_gpu.exe`)
Host orchestration, memory arenas, and file I/O stay in NASM (`asm/gpu/`). Fifteen PTX modules (`sm_86` PTX 7.8 plus lazy-loaded `sm_120a` PTX 8.7) are compressed at build time and JIT-compiled by the NVIDIA driver via `cuModuleLoadData` when selected. On Windows, `asm/gpu/win64_pe.inc` emits the PE32+ executable directly from NASM and `win64_abi.inc` bridges SysV-style internal routines to the Microsoft x64 ABI, importing only `kernel32.dll` and loading `nvcuda.dll` at runtime. With `--ui`, `asm/gpu/win32_ui.asm` dynamically resolves `user32.dll`, `gdi32.dll`, and `winmm.dll` to run the same `asm/ui_draw.inc` / `uefi_demo.asm` / `uefi_tracker.asm` 3D demoscene menu, 5-channel `.MOD` soundtrack (`--music`), background GPU worker with per-step TAEHV previews, 16 fps player, and optional lossless 30 fps frame+PCM capture (`--ui-record`).

`safetensors_in.asm` maps raw Wan or Diffusers checkpoints (single file, comma-separated shards, directory, or `.index.json`) read-only and synthesizes an in-memory descriptor table. `upload_model` streams rows through 64 MiB staging buffers instead of allocating a second copy in VRAM, reducing peak live device allocations by 46.5% (FP16) and 75.3% (W8A8) on synthetic 1.3B weights. Arena tables handle up to 64 layers.

Inference supports FP16 (`mma.sync`), W8A8 (`--w8a8`), SageAttention (`--sage-attn`), CFG (`--cfg 5 --neg-prompt-file ...`), MagCache (`--magcache 0.12`), per-step TAEHV PPM previews (`--live-preview dir`), runtime LoRA hot-merge (`--lora`, 7.35 ms for 300 matrices at `r=16`), and Blackwell MXFP4 (`--mxfp4`, E2M1 + UE8M0 block scales with `e = floor(log2(max_abs)) - 2`, hardware-verified on RTX 5090 via both PTX and direct `sm_120` `OMMA.SF` SASS, and rejected on SM86 (returns `-2`)).

### Direct `sm_86` Ampere Tensor Core SASS

The NASM macros in `asm/gpu/sass_sm86.inc` encode 128-bit instructions for `gemm_nt`, `gemm_fp16`, `gemm_w8a8_nt`, and `flash_attn_fwd` in `asm/gpu/sm86_kernels.asm`. `tools/pack_cubin_sm86.py` wraps the instruction stream in CUDA ELF (`build/sm86_kernels.cubin`). Both CLI binaries store the image as 16 LZ77-compressed byte planes (16,857 bytes). `nvdisasm -b SM86` verifies the raw stream. The driver reports 128, 248, 248, and 226 registers per thread, respectively, and 0 bytes of local memory for all four kernels.

The CUDA driver (`libcuda.so.1` or `nvcuda.dll`) loads the cubin automatically on `sm_86`. On `sm_86`, normalization, RoPE, quantization, VAE, training backward passes, and SageAttention use PTX; `sm_120` loads its own Pure-SASS cubin below, while other CUDA architectures, `--ptx`, and `WAN_GPU_PTX=1` select PTX. OS-free UEFI GPU execution is limited to Pascal GP104.

RTX 3090, WSL2, Wan2.1-1.3B. Median CUDA event times over 20 or 30 launches after warmup. Shapes are M x N x K for GEMM and query length x key length for attention (12 heads). Speedup is `PTX time / SASS time - 1`.

| Kernel | Shape | SASS (ms) | PTX (ms) | Speedup |
|---|---|---:|---:|---:|
| `gemm_nt` | 1560x1536x1536 | 0.1434 | 0.1418 | -1.1% |
| `gemm_nt` | 7800x1536x1536 | 0.5878 | 0.5888 | +0.2% |
| `gemm_nt` | 7800x8960x1536 | 3.5215 | 4.3063 | +22.3% |
| `gemm_nt` | 7800x1536x8960 | 3.4212 | 3.5722 | +4.4% |
| `gemm_fp16` | 7800x8960x1536 bias+GELU | 3.5123 | 3.9306 | +11.9% |
| `gemm_fp16` | 7800x1536x8960 bias+gate+res | 3.3782 | 3.7940 | +12.3% |
| `gemm_w8a8_nt` | 1560x1536x1536 | 0.0532 | 0.0686 | +28.8% |
| `gemm_w8a8_nt` | 7800x1536x1536 | 0.1966 | 0.2499 | +27.1% |
| `gemm_w8a8_nt` | 7800x8960x1536 bias+GELU | 1.1637 | 1.5871 | +36.4% |
| `gemm_w8a8_nt` | 7800x1536x8960 bias+gate+res | 1.3624 | 1.2600 | -7.5% |
| `flash_attn_fwd` | 1560x1560 D128 | 0.4250 | 0.3881 | -8.7% |
| `flash_attn_fwd` | 7800x7800 D128 | 6.5900 | 8.7996 | +33.5% |
| `flash_attn_fwd` | 7800x512 D128 | 0.4342 | 0.4593 | +5.8% |
| `flash_attn_fwd` | 1560x1560 D64 | 0.1677 | 0.1802 | +7.5% |

Full 30-layer Wan2.1-1.3B inference, 832x480, 17 frames, seed 1337, interleaved `AB/BA` pairs on an RTX 3090 running at a 255.5 W power limit (`nvidia-smi` SW Power Cap active across runs). DiT times exclude weight loading and VAE/TAEHV decoding. Cosine similarity compares final SASS and PTX latents.

| Build & mode | Steps | Pairs | SASS DiT (ms) | PTX DiT (ms) | SASS (ms/step) | PTX (ms/step) | Speedup (med / min) | Cosine similarity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Win64 W8A8 | 4 | 5 | 1863.0 | 2192.1 | 465.8 | 548.0 | +17.7% / +11.6% | 0.98751568 |
| Native Win64 W8A8 | 8 | 2 | 3811.7 | 4082.4 | 476.5 | 510.3 | +7.1% / +9.9% | — |
| Native Win64 FP16 | 4 | 3 | 2858.7 | 2867.6 | 714.7 | 716.9 | +0.3% / -3.7% | — |
| WSL2 W8A8 | 4 | 3 | 1969.5 | 1928.0 | 492.4 | 482.0 | -2.1% / +4.1% | 0.98751568 |

On native Windows (`wan_gpu.exe`, 3.4–5.9 s wall time per launch), W8A8 SASS beat PTX in all 7 interleaved pairs (5/5 at 4 steps, 2/2 at 8 steps) while drawing ~13 W less median board power on 8-step runs (238 W vs 251 W). FP16 E2E was within noise on native Win64 at the 255.5 W power limit (a separate non-interleaved WSL2 4-step FP16 run measured 2508.5 vs 2821.9 ms, +12.5%, `cos = 0.99999215`). Under WSL2 (`wan_gpu.asm.bin`), 15–28 s 9P NTFS weight loads and WDDM scheduling add substantial run-to-run jitter (including occasional 2x spikes in non-interleaved runs).

All three GEMMs matched PTX bit for bit on the tested Wan shapes and flags. FlashAttention differed by up to 1 FP16 ULP (mean absolute error ~4e-10). Near INT8 rounding thresholds, per-row activation quantization (`quant_act_per_row_s8`) can amplify these differences. W8A8 latent cosine similarity was ~0.9997 after one step and ~0.988 after four (~0.997 with `--sage-attn`). Both W8A8 variants scored ~0.95–0.97 against FP16.

### Direct `sm_120` Blackwell Pure-SASS

On `sm_120`, the CUDA driver loads `sm120_kernels.cubin` automatically (`sm120_sass=active`). Direct SASS covers **55/55 core inference and training kernels**. Normal inference, FP16 LoRA training, and `--qlora-nvfp4` training report `ptx_modules_loaded = 0`. The three optional kernels in `xray.ptx` load together on first use by `--xray` or `--synth`. Use `--ptx` or `WAN_GPU_PTX=1` to select PTX (`sm120_sass=ptx_fallback`).

| Source | Kernels | Coverage |
|---|---:|---|
| `asm/gpu/sm120_kernels.asm` | 36 | Inference (FP32/FP16/W8A8/MXFP4 GEMM, FlashAttention, SageAttention, norms, RoPE, implicit, LoRA pack, sampling, 3D VAE/TAEHV) |
| `asm/gpu/sm120_train_kernels.asm` | 15 | LoRA training (`adamw_lora` 5, `norms_bwd` 7, `flash_attn_bwd` 3) |
| `asm/gpu/sm120_nvfp4_kernels.asm` | 4 | Native NVFP4 QLoRA (`quant_act_nvfp4`, `quant_grad_nvfp4_sr`, `gemm_nvfp4_nt`, `repack_nvfp4_t`) |

The NASM macros in `asm/gpu/sass_sm120.inc` encode 128-bit Blackwell instructions (`PARAM_BASE=0x380`, uniform descriptor `UR4`), including `HMMA`, `IMMA`, `F2FP.SATFINITE.E2M1`, `OMMA.SF.16864.F32.E2M1.E2M1.E8` (MXFP4) and `OMMA.SF.16864.F32.E2M1.E2M1.E4M3` (NVFP4, disassembled as `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`). `tools/pack_cubin_sm120.py` packages the kernels as CUDA ELF (`build/sm120_kernels.cubin`, 556,992 bytes). Both GPU binaries embed the cubin as 16 LZ77-compressed byte planes (`build/sm120_kernels.ptz`, 83,273 bytes).

With `nvdisasm`, `tests/test_sm120_isa.py` checks 95 roundtrip mnemonics and `tests/test_sm120_sass.py` checks the cubin for required opcodes, invalid or unknown instructions, and local loads/stores (`LDL`/`STL`). The CUDA driver reports 0 bytes of local memory spills across all 55 kernels, including `flash_attn_bwd`.

On an RTX 5090 (median of 3 launches), driver + module startup takes **120.1 ms** with direct `sm_120` SASS vs **1196.0 ms** for uncached PTX JIT (~10.0x faster cold start; warm cached PTX: 119.2 ms). `gemm_mxfp4_nt` matches PTX bit-for-bit across 5x repeated stress runs on Wan shapes (`worst_max_abs = 0.000e+00`).

Full 30-layer Wan2.1-1.3B inference, 832x480, 17 frames, 4 steps, seed 42, interleaved `AB/BA` (warmup + 3 pairs) on an RTX 5090 (460 W limit). DiT and Decode columns are medians; `Cosine` and `PSNR` compare SASS and PTX outputs.

| Mode | PTX DiT (ms) | SASS DiT (ms) | DiT speedup | PTX Dec (ms) | SASS Dec (ms) | Wall PTX / SASS (ms) | Latent cos | Y4M PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` (TAEHV) | 774.2 | 722.4 | **1.07x** | 35.7 | 44.7 | 1225 / 1183 | 0.999999 | 63.20 dB |
| `fp16_sage` (TAEHV) | 723.6 | 669.2 | **1.08x** | 35.8 | 44.6 | 1183 / 1133 | 0.999964 | 59.00 dB |
| `w8a8` (TAEHV) | 552.4 | 483.5 | **1.14x** | 35.8 | 44.8 | 890 / 836 | 0.994156 | 35.81 dB |
| `w8a8_sage` (TAEHV) | 500.0 | 428.7 | **1.17x** | 35.9 | 44.7 | 838 / 779 | 0.989603 | 33.00 dB |
| `mxfp4` (TAEHV) | 1612.7 | 709.6 | **2.27x** | 34.7 | 44.5 | 2077 / 1183 | 0.997569 | 41.49 dB |
| `mxfp4_sage` (TAEHV) | 1562.5 | 661.1 | **2.36x** | 34.7 | 44.5 | 2028 / 1137 | 0.997680 | 41.54 dB |
| `fp16` (Wan2.1 VAE) | 780.4 | 727.6 | **1.07x** | 405.6 | 461.9 | 1622 / 1624 | — | 57.22 dB |

Direct `sm_120` SASS accelerates DiT across all 7 modes (+7% to +17% on FP16/W8A8/SageAttention, and **2.27x–2.36x** on Blackwell MXFP4 via pipelined 128x128 `OMMA.SF` tiling), while the straightforward direct-SASS ports of the 3D VAE / TAEHV decode kernels currently run 12–22% slower than PTX (`0.78x–0.88x`).

<a id="wan64k"></a>
### 50 KiB Runtime `sm_120` SASS Emitter & Wan2.1-1.3B/14B MXFP8/MXFP4 Testbench (`wan64k`)

The uncompressed ELF64 executable (51,192 bytes / 49.99 KiB on Linux, 51,256 bytes with the WSL2 rpath, both `< 65,536 B`) loads external `.wbin` weights for 1.3B inference. `--probe-14b` uses synthetic weights and requires no external model files.

At startup, `build/wan64k` emits 26 Blackwell kernels (297,856 bytes of SASS) into a 339,072-byte in-memory CUBIN and loads it with `cuModuleLoadData`. The 1.3B Perflow runs below reported `jit_ms` of 0.36–0.40 ms. The executable links only against `libcuda.so.1` and contains no embedded PTX, CUBIN or PCM tables. The HUD displays the string `0 PTX | 0 CUBIN | 0 PCM`, so the string check looks for PTX directives and the UPX signature.

```sh
make build/wan64k build/wan64k_probe build/wan64k_jit_test build/wan_gpu.asm.bin build/sm120_kernels.cubin
wc -c build/wan64k                            # 51192 on Linux, 51256 on WSL2
readelf -d build/wan64k | grep NEEDED         # libcuda.so.1 only
strings build/wan64k | grep -E '\.version|\.target|\.entry|// PTX|UPX!'  # no matches (exit 1)
./build/wan64k --no-gpu --dump-jit-cubin /tmp/wan64k.cubin && nvdisasm -c /tmp/wan64k.cubin | grep -Ec '(O|Q)MMA\.SF'  # 384 (192 OMMA.SF + 192 QMMA.SF)
```

#### Wan2.1-T2V-1.3B inference

The 30-layer DiT runs in FP16 by default. With `--mxfp8` (mutually exclusive with `--mxfp4`), `quant_act_mxfp8` (256-thread `LD64` vectorized quantization, reused across `self_q`/`self_k`/`self_v` and `cross_k`/`cross_v`) quantizes all 300 DiT matrices on the GPU at load time into OCP MXFP8 (E4M3 + non-clipping UE8M0 `ceil(log2(max_abs / 448))`), and `gemm_mxfp8_nt` executes 192 `QMMA.SF` instructions (`m16n8k32`, `mxf8f6f4`, double-buffered `K=64` SMEM pipeline), cutting DiT weight VRAM from 2,840.51 to 1,492.02 MB (1.90× reduction) while beating FP16 throughput by `1.34×–1.51×` with near-lossless visual fidelity. With `--mxfp4`, vectorized `quant_act_mxfp4` + `gemm_mxfp4_nt` (192 `OMMA.SF` instructions) cut DiT weight VRAM further to 796.03 MB (3.57× reduction) and accelerate 4-step DiT by `1.57×–1.88×`.

RTX 5090, Perflow, 4 steps, shift 5, `--seed 42`, TAEHV. Cosine similarity compares latents and PSNR compares decoded YUV frames.

| Output | Latent T×H×W | Mode | weight_vram_mb | dit_ms | Speedup | tae_ms | vs FP16 (cos_sim / PSNR) |
|---|---|---|---:|---:|---:|---:|---:|
| 832×480, 17 frames | 5×60×104 | `fp16` | 2,840.51 | 715.08 | 1.00× | 44.57 | 1.0000 / inf |
| 832×480, 17 frames | 5×60×104 | `--mxfp8` | 1,492.02 | **533.26** | **1.34×** | 44.65 | **0.9491 / 24.00 dB** |
| 832×480, 17 frames | 5×60×104 | `--mxfp4` | 796.03 | **456.12** | **1.57×** | 44.49 | 0.6842 / 17.92 dB |
| 384×256, 5 frames | 2×32×48 | `fp16` | 2,840.51 | 109.46 | 1.00× | 4.40 | 1.0000 / inf |
| 384×256, 5 frames | 2×32×48 | `--mxfp8` | 1,492.02 | **72.62** | **1.51×** | 4.41 | **0.9960 / 33.34 dB** |
| 384×256, 5 frames | 2×32×48 | `--mxfp4` | 796.03 | **58.19** | **1.88×** | 4.40 | 0.8439 / 20.10 dB |

FP16 and MXFP4 match `wan_gpu.asm.bin` byte for byte at the same precision (`cos_sim = 1.0`, `PSNR = inf`). The last column measures 4-step end-to-end quantization drift against FP16.

#### Wan2.1-14B synthetic block

`--probe-14b` runs one full transformer block in FP16, MXFP8, and MXFP4 with `dim=5120`, `ffn=13824`, 40 heads × 128 channels and `txt_len=512`. The default latent shape is 5×60×104 (`seq=7800`). RTX 5090 measurements below include activation quantization (`quant_ms`; `self_k`/`self_v` reuse `self_q` quantized activations, and `cross_kv` quantizes `ctx` once) in `mxfp8_ms` and `mxfp4_ms`.

| Stage | fp16_ms | mxfp8_ms (speedup / cos) | mxfp4_ms (speedup / cos) | quant_ms (FP8 / FP4) |
|---|---:|---:|---:|---:|
| `self_q` | 1.828 | 1.127 (1.62× / 0.999652) | 0.905 (2.02× / 0.999592) | 0.054 / 0.045 |
| `self_k` | 1.834 | 1.067 (1.72× / 0.999652) | 0.859 (2.13× / 0.999593) | 0.000 / 0.000 |
| `self_v` | 1.832 | 1.074 (1.70× / 0.999652) | 0.861 (2.13× / 0.999590) | 0.000 / 0.000 |
| `self_o` | 1.843 | 1.153 (1.60× / 1.000000) | 0.937 (1.97× / 0.999999) | 0.057 / 0.051 |
| `cross_q` | 1.829 | 1.133 (1.61× / 0.999642) | 0.907 (2.02× / 0.999565) | 0.053 / 0.045 |
| `cross_kv` | 0.396 | 0.292 (1.36× / 0.999239) | 0.212 (1.87× / 0.999239) | 0.010 / 0.010 |
| `cross_o` | 1.858 | 1.159 (1.60× / 0.999944) | 0.943 (1.97× / 0.999868) | 0.059 / 0.049 |
| `ffn_up` | 4.836 | 3.009 (1.61× / 0.999331) | 2.334 (2.07× / 0.995797) | 0.053 / 0.045 |
| `ffn_down` | 5.058 | 3.088 (1.64× / 0.999854) | 2.505 (2.02× / 0.999363) | 0.198 / 0.166 |
| `norm_rope_attn` | 8.649 | 8.517 (1.02× / 0.999099) | 8.419 (1.03× / 0.999022) | 0.000 / 0.000 |
| `block_total` | 29.833 | **21.473 (1.39× / 0.999854)** | **18.704 (1.60× / 0.999363)** | **0.484 / 0.411** |

**40-layer projection.** With `cross_kv_per_step=1`, the measured block times imply 1,193.34 ms/step (**4.77 s** for 4 DiT steps) in FP16, 858.91 ms/step (**3.44 s**, **1.39×**) in MXFP8, and 748.16 ms/step (**2.99 s**, **1.60×**) in MXFP4. With activation quantization reduced to 0.41–0.48 ms/block, `norm_rope_attn` (~8.4–8.6 ms/block) is now the main remaining non-GEMM share of block latency.

**Estimated DiT memory.** For 40 layers plus 1,183.15 MB of KV, activation and scratch buffers, DiT totals **29.77 GB** in FP16 (28,586.82 MB weights), **16.16 GB** in MXFP8 (14,975.00 MB weights, **18.20 GB headroom** on a 32 GiB RTX 5090), and **9.13 GB** in MXFP4 (7,949.54 MB weights, **25.23 GB headroom**). These decimal totals exclude TAEHV, UMT5 and driver allocations.

#### Examples

`--demo` interpolates between two prompts and renders a 1280×720 HUD with a scrolling SASS listing, a four-channel oscilloscope and a wireframe torus. Both `--hud` and `--demo` accept `--mxfp8` or `--mxfp4` (FP16 by default). Audio is synthesized at 44.1 kHz in stereo. Use `--music` to supply a 4-channel, 31-instrument ProTracker `.MOD` file (`M.K.` or `4CHN`). The bundled 5-channel `examples/*.mod` tracks are for `wan_gpu` and `BOOTX64.EFI`.

```sh
# Use --mxfp8 (near-lossless, 1.49 GB weights), --mxfp4 (0.80 GB), or omit both for FP16.
./build/wan64k --mxfp8 --weights build/wan_perflow_fp16.wbin --taehv build/taew2_1.wbin \
  --prompt build/wan_fox_prompt.bin --frames 5 --height 60 --width 104 \
  --steps 4 --shift 5.0 --seed 42 --dump-latent latent.bin --out video.y4m

./build/wan64k --probe-14b
./build/wan64k --probe-14b --frames 1 --height 32 --width 48

# 20 s demo with a 1280x720 HUD at 16 fps and procedural 4-channel stereo audio
./build/wan64k --demo \
  --weights build/wan_perflow_fp16.wbin --taehv build/taew2_1.wbin \
  --prompt build/wan_fox_prompt.bin --prompt2 build/prompt_b.bin \
  --frames 5 --height 60 --width 80 --steps 4 --shift 5.0 --seed 303 \
  --audio-seconds 20 --audio-out wan64k_demo.wav --out wan64k_demo.y4m
ffmpeg -y -i wan64k_demo.y4m -i wan64k_demo.wav \
  -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags +faststart -c:a aac -b:a 192k wan64k_demo.mp4

# CPU checks, RTX 5090 runtime parity and synthetic 14B block tests
WAN64K_REQUIRE_GPU=1 WAN_WEIGHTS_DIR=build pytest tests/test_wan64k_probe.py tests/test_wan64k.py -s
```

### LoRA training and `--pack-wds`
Dataset packing and training run from the same GPU binary. Place same-resolution Y4M or PPM clips alongside `.txt` captions (or `.bin` embeddings), pack them with the 3D VAE encoder (`kind=7`), and train:

```sh
build/wan_gpu.asm.bin --pack-wds --input-dir clips --vae-enc build/wan_2.1_vae_enc.wbin \
  --t5 build/umt5.wbin --threads 8 --frames 17 --out video.wds

build/wan_gpu.asm.bin --train --weights build/wan_base_fp16.wbin --train-data video.wds \
  --lora-rank 16 --lora-alpha 16 --lr 2e-4 --weight-decay 0.01 --grad-clip 1.0 \
  --warmup 20 --train-shuffle --save-every 100 \
  --train-steps 300 --seed 1337 --shift 3 --save-lora style.safetensors

python3 tools/verify_lora_comfy.py style.safetensors --rank 16
```

On `sm_120`, `--qlora-nvfp4` streams frozen DiT weights through 64 MiB staging buffers and stores the base weight matrices in NVFP4 (E2M1, one UE4M3 scale per 16 values and one FP32 scale per tensor). `quant_act_nvfp4` rounds activations to nearest, ties to even (RTNE). `quant_grad_nvfp4_sr` uses deterministic Philox-4x32-7 stochastic rounding for backward gradients. `gemm_nvfp4_nt` uses `OMMA.SF` for the forward pass and backward `dX`, with `repack_nvfp4_t` repacking transposed weights in 4 bits.

```sh
build/wan_gpu.asm.bin --train --qlora-nvfp4 --weights build/wan_base_fp16.wbin \
  --train-data video.wds --lora-rank 16 --lora-alpha 16 --lr 1e-4 \
  --train-steps 10 --seed 1337 --fixed-sample --save-lora style_nvfp4.safetensors
```

`flash_attn_bwd.ptx` fits both dQ and dK/dV passes in 40 KiB of shared memory with 0 bytes of local memory spills. Combined `dA`/`dB` gradients match FP32 PyTorch at `cos_sim >= 0.9999995` on `WanTiny` and block 0 of `Wan1.3B` (individually, 30/40 tensors on `WanTiny` and 8/20 on block 0 exceed a 0.001 relative L2 threshold due to FP16 accumulation). Pass `--preview-after out.y4m` with standard inference flags to render a clip right after training (see the [LoRA training and before/after demos at the top of this README](#lora-training-demos)).

## OS-free GPU execution (NVIDIA Pascal GP104)

In the original run logged below on a physical GTX 1070 (8 GiB), four INT8 DiT steps (`dmd=1`, `shift=5`) for `Wan2.1-T2V-1.3B` at `832x480`, 17 frames and `seed=123` took **332.1 s** at VBIOS boot clocks, matching the CPU AVX-VNNI reference bit-for-bit (`cos_sim = 1.000000`, `max_abs_err = 0.0`, 0/499,200 differing floats). With `WAN_VAE.WBIN` present, `BOOTX64.EFI` also decodes the 3D `Wan2.1_VAE` directly on GP104 in **115.9 s** (`5x60x104 -> 17x480x832`), falling back to CPU AVX2 when GP104 or firmware is unavailable. UMT5 and per-step TAEHV previews run on CPU AVX2.

The unified `BOOTX64.EFI` includes automatic GP104 detection, CPU fallback, the 3D demoscene, and the embedded Intel HDA tracker soundtracks (`examples/hypernova.mod` for the 3D menu and `examples/neon_highway.mod` for the Live Self-Trainer). To build a bootable interactive USB drive for a GP104 machine:

1. Format a USB drive as **FAT32** (at least 8 GiB free for the full offline bundle including `UMT5.WBIN`, or 2 GiB without on-device text encoding).
2. Copy `build/BOOTX64.EFI` to `\EFI\BOOT\BOOTX64.EFI`.
3. Fetch and SHA-256-verify the official signed `linux-firmware/nvidia/gp104/` microcode with `python3 tools/fetch_gp104_fw.py`, then copy the resulting `FW/GP104/` directory to `\FW\GP104\` on the USB drive.
4. Copy the model weights to the FAT32 root:
   - Required: `WAN.WBIN` (`wan_perflow_int8.wbin`), `TAEHV.WBIN` (`taew2_1.wbin`), and `PROMPT.F32` (initial precomputed text embedding).
   - For live training: `TAEHV_ENC.WBIN` from the `taehv_enc` export.
   - Optional: `WAN_VAE.WBIN` (`wan_2.1_vae.wbin`, for full 3D Wan2.1 VAE final decode on GP104), `UMT5.WBIN` (`umt5_q4.wbin`, to type custom prompts with `P`), and `MUSIC.MOD` (overrides the embedded soundtrack).
5. Create `\WAN.CFG` in the root (space- or newline-separated `key=value` entries; ensure `\GP104.ARM` is **absent**):
   ```text
   frames=5 height=60 width=104 seed=123 steps=4 dmd=1 shift=5 intro=1 music=1
   ```
   *(After `ExitBootServices()`, `BOOTX64.EFI` polls PS/2 (8042) for keyboard input. On modern motherboards with USB-only keyboards and no legacy USB keyboard emulation, add `autostart=1` to `WAN.CFG` to start GP104 generation automatically after USB preload.)*
6. Disable **Secure Boot** in UEFI firmware settings and boot the USB drive in UEFI mode. Live file preload progress is shown on screen before `ExitBootServices()`; press `Enter` in the 3D menu (or use `autostart=1`) to generate on GP104 with per-step TAEHV previews and 16 fps playback via GOP.

The driver checks BAR mappings and a 16 MiB Copy Engine transfer, loads signed firmware, binds Pascal compute class `0xC1C0`, verifies 64-bit GMMU addressing above 4 GiB (`PD1[1..13]`, VA `0x20000000..0x1C0000000`, up to `6.5 GiB` VRAM, dynamically trimmed on smaller cards; `VA64_PROBE_OK`), and dispatches direct `sm_61` SASS. NASM emits the instruction bundles directly (`asm/gpu/sm61_kernels.asm`, `asm/gpu/sm61_train_kernels.asm`, `asm/gpu/sm61_vae_kernels.asm`, and `asm/gpu/sass_sm61.inc`). The separate `sm61_kernels.cubin` packages the same DiT, QLoRA training, and 3D `Wan2.1_VAE` kernels for CUDA Driver validation on Windows (`tools/run_sm61_train_remote.py`, `tools/run_sm61_vae_remote.py`).

### OS-free Live Self-Trainer on GP104

Use the FAT32 drive above with `TAEHV_ENC.WBIN` at the root. Press `L` in the 3D menu for an interactive run with the built-in defaults. For a one-shot run, place both `\GP104.ARM` and `\LIVE_TRAIN.CFG` at the root. **Armed boot removes the marker and `\EFI\BOOT\BOOTX64.EFI` before GPU access.** Live training takes priority over `TRAIN.DAT`. To reproduce the default schedule, use the following contents for `LIVE_TRAIN.CFG`.

```ini
steps=28
preview_every=4
lr=3e-4
timesteps=dmd4
seed=1337
```

The CPU renders a high-contrast 320x192 scene in UEFI, with a Boing-style sphere over a perspective checkerboard at sunset. No external dataset is needed. The AVX2 TAEHV encoder (`asm/kernels/taehv_enc.asm`) maps the RGB image to a `[16,1,24,40]` latent in 388 ms on hardware. Its FP16 weights (`TAEHV_ENC.WBIN`, `model_kind=8`) occupy 2,949,824 bytes (2.81 MiB). The encoder matched PyTorch at `cos_sim > 0.999999999`. The `taehv_enc` to `taehv_dec` round trip gave 25.09 dB PSNR.

`gp104_train.inc` and `gp104_dit.inc` use the same runtime geometry (`H=24`, `W=40`, `seq=240`). The 1.48 GiB `WAN.WBIN` loads once in about 1.05 s. With weights resident, `gt_preview_4step` takes 7.00 s per four-step DMD preview and matches CUDA `sm_61` bit-for-bit (`cos_sim = 1.0`, `max_abs = 0.0`).

The split-screen GOP display shows the 320x192 target on the left and the LoRA preview on the right, first at step 0 and then every four updates. A live loss plot, gradient norm readout and five-channel `.MOD` oscilloscope accompany 44.1 kHz stereo playback via Intel HDA DMA (embedding [`examples/neon_highway.mod`](examples/neon_highway.mod) by default). Press `Space` to pause or resume, `R` to step the scene angle by 30° — toggling between the sunset Boing sphere (even steps) and a neon cyan-emerald 3D pyramid on a midnight laser grid (odd steps) and re-encoding on-device without reloading weights — `M` to mute or unmute, `S` to request a save, or `Esc` to exit cleanly. In armed mode, `rotate_at=N` in `LIVE_TRAIN.CFG` triggers the same live target switch automatically after step `N` (e.g. `steps=56`, `rotate_at=28`, shown in the [top demo video](#live-self-trainer-demo), where PSNR to the pyramid climbs from `7.48` to `12.75 dB` after the step-28 switch and loss converges back to `0.0524` in `441.7 s` total). The interactive menu retains the adapter in RAM; armed mode writes it to FAT32.

For lossless capture, add `record=1` to `LIVE_TRAIN.CFG`. The firmware verifies `LIVE_CAP.BIN` and `LIVE_AUD.PCM` by CRC32 on readback. After copying both files from the drive, unpack them with `python3 tools/pack_live_capture.py LIVE_CAP.BIN --pcm LIVE_AUD.PCM --out build/live` (see the [captured timelapse at the top of this README](#live-self-trainer-demo)).

**Physical GTX 1070** (`10DE:1B81`, VBIOS boot clocks). At 320x192 (`M=240`), training took **5.72 s/step** and the complete 28-step run took **223.4 s**. The first preview showed a photorealistic fox. As the adapter learned the rendered scene, PSNR rose from 8.88 to 13.05 dB and MAE fell from 76.96 to 43.70.

| Update | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSNR (dB) | 8.875 | 9.799 | 10.333 | 10.750 | 11.509 | 12.478 | 12.967 | 13.054 |

The four-update interval samples each complete `dmd4` cycle. Peak `GNORM` was 0.644 at `lr=3e-4`. In a 25-step run at `lr=5e-4` with previews every five updates, `GNORM` spiked to 1.107 at step 22 and the step 25 preview broke down. The 28-step run exported a 43,851,352-byte ComfyUI `.safetensors` adapter (`LORA_OUT.ST`). Readback CRC32 matched and `tools/verify_lora_comfy.py` validated **900/900 tensors**.

Temperature stayed at 43–45 °C. The read-only `NV_THERM` guard in `asm/uefi/gp104_clk.inc` stops execution above 80 °C and makes no writes to VRM I²C or locked PLLs.

The same unified `BOOTX64.EFI` also passed these physical 832x480 regression checks on the GTX 1070.

| Workload | Geometry | Result |
|---|---|---|
| Four-step INT8 DiT | `F=5` | 332.0 s |
| 3D `Wan2.1_VAE` decode | `5x60x104` to 17 RGB frames | 115.9 s, 3,766 MiB peak VRAM |
| Image LoRA training | `M=1560` | 37.5 s/step, 45 °C, 900/900 tensors |

### OS-free W8A32 QLoRA training on GP104

When `\TRAIN.DAT` (`WANDAT01`, `F >= 1`, positive even latent `H,W`, `seq = F*H*W/4 <= 7808`, up to 17 RGB frames at `832x480`) and `\TRAIN.CFG` are present alongside `\WAN.WBIN` in armed mode (`\GP104.ARM`), `BOOTX64.EFI` runs full 30-layer W8A32 QLoRA training (`rank <= 16`, 300 target matrices across self-attention, cross-attention, and FFN, `21,872,640` trainable parameters) directly on the GTX 1070 without an OS or CUDA driver (`asm/uefi/gp104_train.inc`).

- **Zero-atomic `sm_61` training kernels:** W8A32 dequantized backward GEMM, FP32 LoRA forward/backward (`dA`/`dB`), 3-pass split-Q/KV FlashAttention-2 backward (avoiding atomic accumulation on `dK`/`dV`), layer/RMS norm, RoPE, SiLU, and GELU backward kernels, plus FP32 master-weight AdamW with global gradient norm clipping.
- **64-bit VRAM budget & disk export:** Frozen INT8 base weights (`0x20000000..0x79926900`, `1.40 GiB`) and the dynamic training arena (FP32 LoRA master weights, AdamW moments, activation checkpoints, and scratch buffers) live inside the 64-bit `PD1[1..13]` aperture (`0x20000000..0x1C0000000`, up to `6.5 GiB` VRAM). 1-frame training uses `2.24 GiB` active VRAM (`TRAIN_ARENA_END=0xAF89B200`, `2.74 GiB` peak VA); 17-frame video training (`F=5`, `seq=7800`) uses `4.21 GiB` active VRAM (`TRAIN_ARENA_END=0x000000012D2E2000`, `4.71 GiB` peak VA). After training, `BOOTX64.EFI` serializes a ComfyUI-compatible 900-key `.safetensors` adapter (`43,851,352` bytes), computes its IEEE CRC32 in memory, restores firmware state, writes `\LORA_OUT.ST` to FAT32, and re-reads the file from disk to verify the CRC32 before cold reset.
- **`\TRAIN.CFG` keys (defaults shown):** `steps=10`, `rank=16`, `alpha_e6=16000000`, `lr_e6=200`, `wd_e6=10000`, `clip_e6=1000000`, `shift_e6=3000000`, `fixed_t_e6=0` (0 samples logit-normal shifted timesteps; non-zero pins `t = fixed_t_e6 * 1e-6`), `seed=1337`, `preview_every=0`, `preview_seed=123`.
- **Resident previews.** Set `preview_every=N` for a four-step DMD preview before training and after each multiple of N updates. Zero disables previews. Each preview resets its own xorshift64* stream (seed zero maps to 1337) and uses the first text context at step zero, then the most recently trained context. The log records `PREVIEW_STEP`, `PREVIEW_MS` and `PREVIEW_CRC32`. After firmware restoration, the last preview is written to `\PREVIEW.F32` as headerless little-endian FP32 in contiguous `[16,F,H,W]` order. At 320×192 with one frame this is `[16,1,24,40]`, 61,440 bytes. Read with `np.fromfile(path, dtype="<f4").reshape(16,F,H,W)`.
- Use `--expect train --preview-out preview.f32` with the UEFI runner to retrieve and verify the file against the logged IEEE CRC32. For the CUDA runner use matching training settings and e.g. `--steps 2 --uefi-rng --preview-every 2 --preview-seed 123 --preview-out reference.f32`.
- **Physical GTX 1070 benchmarks (`832x480`, `r=16`, `alpha=16`, `lr=2e-4`, `seed=1337`):**
  - **1-frame image (`F=1`, `seq=1560`, 10 steps, `shift=3`):** `37.59–37.61 s/step` (`376.103 s` total at VBIOS boot clocks, vs `~11.0 s/step` running `sm61_kernels.cubin` under the Windows CUDA driver at P0 clocks). Loss moved `0.251253 -> 0.191958` (`gnorm 0.220215 -> 0.045829`); fixed-probe evaluation at `t=0.5` (`seed=2336`) showed a **-18.23%** loss drop (`0.261245 -> 0.213629`). IEEE CRC32 matched identically (`9F49B419`), and `verify_lora_comfy.py` passed (`OK tensors=900 rank=16`).
  - **17-frame video (`F=5`, `seq=7800`, 3 steps, `fixed_t=0.5`, `shift=5`):** `446.01–446.07 s/step` (`1,338.259 s` total at VBIOS boot clocks), peak VA `0x12D2E2000` (`4.71 GiB`, exercising 64-bit GMMU above 4 GiB). Loss dropped monotonically (`0.139423 -> 0.130351 -> 0.121457`, `-12.89%`; `gnorm 0.067576 -> 0.027545 -> 0.028134`). IEEE CRC32 matched across GPU readback, FAT32 readback, and host verification (`E443E278`), `verify_lora_comfy.py` passed (`OK tensors=900 rank=16`), and all **`900/900` exported tensors matched the Windows CUDA `sm_61` reference (`tools/run_sm61_train_remote.py --uefi-rng`) bit-for-bit (`cos = 1.000000000`, `max_abs = 0.0`)**.

### OS-free 3D Wan2.1 VAE decoding on GP104

Seven zero-atomic direct `sm_61` SASS kernels (`asm/gpu/sm61_vae_kernels.asm`: `gemm_fp16`, `vae_latent`, `vae_norm`, `vae_gather`, `vae_softmax`, `vae_post`, `vae_rgb`) and the bare-metal chunked causal decoder (`asm/uefi/gp104_vae.inc`, `chunk=1`) decode `WAN_VAE.WBIN` directly on GP104 using the 64-bit `PD1[1..13]` VRAM aperture and VRAM-to-VRAM Copy Engine DMA (`gp104_ce_d2d`).

- **Interactive & armed execution:** In interactive GOP mode, `BOOTX64.EFI` calls `gp_try_vae` automatically when `WAN_VAE.WBIN` is loaded (falling back to CPU AVX2 otherwise). In one-shot armed mode (`\GP104.ARM` + `\VAE_RUN.ARM` containing `TxHxW` such as `5x60x104`, alongside `\WAN_VAE.WBIN` and `\GPU_LAT.F32`), `BOOTX64.EFI` decodes the latent on GP104, verifies finiteness and in-memory CRC32, restores firmware, writes `\GPU_RGB.F32` to FAT32, and verifies disk readback CRC32 before cold reset (`tools/run_gp104_uefi_remote.py --expect vae`).
- **Physical GTX 1070 benchmark (`5x60x104 -> 17x480x832`, `81,469,440` bytes FP32 RGB):**
  - **Bare-metal UEFI (VBIOS boot clocks):** **`115.882 s`** total (`chunk 1: 8.440 s`, `chunks 2..5: 26.798–26.804 s`, `6.82 s/frame`), peak VRAM **`3,766 MiB`** (straddling the 4 GiB VA boundary at `0x20000000..0x10B600000`), `CRC32=12615F6E` matched across memory and FAT32 readback, **`20,367,360 / 20,367,360` float32 pixels bit-for-bit identical (`max_abs = 0.0`)** to the CUDA `sm_61` reference.
  - **Windows CUDA Driver validation (`sm61_kernels.cubin`, P0 clocks):** **`32.799 s`** (`1.93 s/frame`), peak VRAM `3,766.1 MiB`, **`PSNR = 80.08 dB`** (`min = 77.48 dB`, `cos = 1.0000000`, `mean_abs = 5.58e-5`) against the PyTorch FP32 reference (`tools/run_sm61_vae_remote.py`).

For diagnostics, `BOOTX64_GP104.EFI` writes `\GP104.LOG` on a writable test volume. **Both `BOOTX64.EFI` and `BOOTX64_GP104.EFI` honor `\GP104.ARM`: when present, automatic boot deletes the marker and `\EFI\BOOT\BOOTX64.EFI` before GPU access.** Check the boot order first; a firmware watchdog cannot guarantee recovery from a bus hang.

Not implemented: PMU P0 reclocking — hardware probing on GP104 confirmed that NAFLL clock registers (`0x132884`, `0x1328BC..0x1328C8`, `0x1328F8..0x1328FC`, `0x137FE0..0x137FEC`) return `0xBADF5040` from CPU MMIO (`0x1328A0` silently drops host writes) and legacy `GPCPLL` does not assert `PLL_LOCK` without signed PMU microcode, which is not distributed in `linux-firmware/nvidia/gp104/`.

The logs below were captured in one-shot armed mode (`\GP104.ARM` present on unified `BOOTX64.EFI`): 4-step DiT inference (`GPU_LAT.F32`), 10-step 1-frame and 3-step 17-frame W8A32 QLoRA training (`LORA_OUT.ST`), and 17-frame 3D `Wan2.1_VAE` decoding (`GPU_RGB.F32`).

<details>
<summary><strong>Physical GTX 1070 OS-free execution log (<code>GP104.LOG</code>, 4 steps, 332.1 s)</strong></summary>

```text
[gp104] UEFI GP104 PCIe/BAR0 probe
[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI
stage=PRE_GPU
CRC32_SRC=40FC470B
GP104_FW_CRC_OK
B4_INPUT_OK
GOP_BASE=00000000F1000000
[gp104] 2MiB paging + PAT OK
[gp104] BDF 09:00.0 10DE:1B81 CLASS=030000
PCI_COMMAND=0007
BAR0=00000000FC000000
BAR1=00000000E0000000
BAR2=00000000F0000000
PMC_BOOT_0=134000A1
PMC_ENABLE=40002121
FBPS=00000004
FBPAS_PER_FBP=00000001
FUSE_21C14=00000000
FUSE_21C18=00000000
FBP_DISABLE=00000030
BCAST_10F20C=BADF1100
LOCAL_MEMORY_RANGE=00000208
FBPA 00=00000800
FBPA 01=00000800
FBPA 02=00000800
FBPA 03=00000800
FBPA_SUM_MIB=8192
VRAM_MIB=8192
VRAM_8192_OK
BAR1_BLOCK=00000000
BAR2_BLOCK=40000000
VPR_INFO_2=0000003A
VRAM_SCRATCH=04000000
PRAMIN_OLD=00000200
PRAMIN_DATA=55AA1337
PRAMIN_RW_OK
BAR1_RW_OK
BAR2_MMU_OK
CE_ENGINE=00000005
RUNLIST_ID=00000005
RESET_BIT=00000015
PBDMA_ID=00000002
CRC32_SRC=40FC470B CRC32_DST=40FC470B
DMA_CE_CRC_OK
GOP_GR_STATUS=10021002
GOP_BIND_ERROR=00000000
RESET_GR_STATUS=10021002
VPR_INFO=00000003
WPR_INFO=08000000
WPR_INFO_0=08000000
WPR_INFO_1=08000001
WPR_INFO_2=1FFFFE02
WPR_INFO_3=00000003
WPR_INFO_4=001D3004
WPR_INFO_5=01EFFE05
SEC2_CPUCTL=00000010
PMU_CPUCTL=00000020
FECS_CPUCTL=BADF1201
GPCCS_CPUCTL=BADF1200
PGRAPH_INTR=BADF1201
PGRAPH_EXCEPTION=BADF1201
SEC2_HWCFG=20420100
SEC2_MAILBOX0=00000000
PMC_ENABLE_B2=40202121
PTOP_BASE=00084000
PTOP_ENUM=84289E3E
HALT_MBOX0=00000000
VPR_AFTER=0000002A
CBC_BASE_REG=00000000
ACTIVE_FBPS=00000008
WPR_SHADOW_OK
PTOP_BASE=00400000
PTOP_ENUM=8006183E
GPC_CONFIG=08040003
GPC0_TPCS=00040005
GPC1_TPCS=00040005
GPC2_TPCS=00040005
GR_STATUS=00000000
FECS_ON=00000010
GPCCS_ON=00000010
PTOP_BASE=00087000
PTOP_ENUM=8C679C3E
HALT_MBOX0=00000000
WPR_START=00200402
WPR_LIMIT=00200603
SEC2_SCTL=00007021
SEC2_INST=00000000
SEC2_DMAIDX=00000110
WPR2_START=1FFFFE04
WPR2_LIMIT=00000005
PMU_AFTER=00000020
PMC_AFTER=4020F121
GR_INTR=00000000
GR_EXCEPTION=00000000
FECS_AFTER=00000010
GPCCS_AFTER=00000010
ACR_PASS
SEC2_INIT=00042001
SEC2_Q0=01000000
SEC2_Q0_INFO=00000080
SEC2_Q1=01000080
SEC2_Q1_INFO=00000080
PES_MASK=00000777
LS_ID=00000002
LS_STATUS=00000000
LS_ID=00000003
LS_STATUS=00000000
GRCTX_SIZE=000B8B00
GR_ENGINE=00000000
GR_RUNLIST=00000000
GR_CE_MASK=00000040
FECS_BIND_OK
FECS_GOLDEN_OK
PBDMA_ID=00000000
PBDMA_BEFORE=00000000
PBDMA_READY=00000000
PGRAPH_0xC1C0_BOUND
VEC_ADD_CHECKED=4096 MISMATCH=0
SM61_COMPUTE_VEC_ADD_OK
B4_WEIGHTS_OK
B4_ORDERED
B4_CONTEXT_MS=202
B4_LAYER1_MS=2994
B4_STEP_MS=83204
B4_LAYER1_MS=85979
B4_STEP_MS=166186
B4_LAYER1_MS=168969
B4_STEP_MS=249109
B4_LAYER1_MS=251924
B4_STEP_MS=332102
B4_DIT_MS=332103
B4_DIT_OK
GR_CHANNEL_STOPPED
HALT_MBOX0=0000001D
ACR_UNLOAD_OK
WPR_RELEASE_START=00FFFE02
WPR_RELEASE_LIMIT=00000003
Firmware BARs restored
[gp104] firmware restored
GPU_LAT.F32_OK
[gp104] Cold reset
```

</details>

<details>
<summary><strong>Physical GTX 1070 OS-free QLoRA training log (<code>GP104.LOG</code>, 10 steps, 376.1 s, 900-key ComfyUI export)</strong></summary>

```text
[gp104] UEFI GP104 PCIe/BAR0 probe
[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI
stage=PRE_GPU
CRC32_SRC=40FC470B
GP104_FW_CRC_OK
TRAIN_CFG_OK
TRAIN_INPUT_OK
GOP_BASE=00000000F1000000
[gp104] 2MiB paging + PAT OK
[gp104] BDF 09:00.0 10DE:1B81 CLASS=030000
PCI_COMMAND=0007
BAR0=00000000FC000000
BAR1=00000000E0000000
BAR2=00000000F0000000
PMC_BOOT_0=134000A1
VRAM_MIB=8192
VRAM_8192_OK
DMA_CE_CRC_OK
ACR_PASS
FECS_BIND_OK
FECS_GOLDEN_OK
PGRAPH_0xC1C0_BOUND
VEC_ADD_CHECKED=4096 MISMATCH=0
SM61_COMPUTE_VEC_ADD_OK
TRAIN_ARENA_BASE=79926900
TRAIN_ARENA_END=AF89B200
TRAIN_WEIGHTS_OK
TRAIN_INIT_OK
TRAIN_START
TRAIN_STEP=1 LOSS_E6=251253 GNORM_E6=220215 TRAIN_STEP_MS=37596
TRAIN_STEP=2 LOSS_E6=258229 GNORM_E6=86651 TRAIN_STEP_MS=37593
TRAIN_STEP=3 LOSS_E6=256425 GNORM_E6=78420 TRAIN_STEP_MS=37590
TRAIN_STEP=4 LOSS_E6=197550 GNORM_E6=78842 TRAIN_STEP_MS=37590
TRAIN_STEP=5 LOSS_E6=203995 GNORM_E6=74271 TRAIN_STEP_MS=37609
TRAIN_STEP=6 LOSS_E6=181665 GNORM_E6=74293 TRAIN_STEP_MS=37605
TRAIN_STEP=7 LOSS_E6=172544 GNORM_E6=78071 TRAIN_STEP_MS=37598
TRAIN_STEP=8 LOSS_E6=165531 GNORM_E6=65092 TRAIN_STEP_MS=37592
TRAIN_STEP=9 LOSS_E6=180430 GNORM_E6=44089 TRAIN_STEP_MS=37602
TRAIN_STEP=10 LOSS_E6=191958 GNORM_E6=45829 TRAIN_STEP_MS=37594
LORA_CRC32_MEM=9F49B419
TRAIN_TOTAL_MS=376103
TRAIN_OK
GR_CHANNEL_STOPPED
HALT_MBOX0=0000001D
ACR_UNLOAD_OK
WPR_RELEASE_START=00FFFE02
WPR_RELEASE_LIMIT=00000003
Firmware BARs restored
[gp104] firmware restored
LORA_OUT_BYTES=43851352 LORA_CRC32_DISK=9F49B419
LORA_OUT.ST_OK
[gp104] Cold reset
```

</details>

<details>
<summary><strong>Physical GTX 1070 OS-free 17-frame video QLoRA log (<code>GP104.LOG</code>, 64-bit GMMU, 3 steps, 1,338.3 s, 900/900 bitwise match vs CUDA)</strong></summary>

```text
[gp104] UEFI GP104 PCIe/BAR0 probe
[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI
stage=PRE_GPU
CRC32_SRC=40FC470B
GP104_FW_CRC_OK
TRAIN_CFG_OK
TRAIN_INPUT_OK
VRAM_MIB=8192
VRAM_8192_OK
VA_LIMIT=00000001C0000000
DMA_CE_CRC_OK
ACR_PASS
FECS_BIND_OK
FECS_GOLDEN_OK
PGRAPH_0xC1C0_BOUND
VEC_ADD_CHECKED=4096 MISMATCH=0
SM61_COMPUTE_VEC_ADD_OK
VA64_PROBE_OK
TRAIN_ARENA_BASE=0000000079926900
TRAIN_ARENA_END=000000012D2E2000
TRAIN_WEIGHTS_OK
TRAIN_INIT_OK
TRAIN_START
TRAIN_STEP=1 LOSS_E6=139423 GNORM_E6=67576 TRAIN_STEP_MS=446008
TRAIN_STEP=2 LOSS_E6=130351 GNORM_E6=27545 TRAIN_STEP_MS=446029
TRAIN_STEP=3 LOSS_E6=121457 GNORM_E6=28134 TRAIN_STEP_MS=446067
LORA_CRC32_MEM=E443E278
TRAIN_TOTAL_MS=1338259
TRAIN_OK
GR_CHANNEL_STOPPED
HALT_MBOX0=0000001D
ACR_UNLOAD_OK
WPR_RELEASE_START=00FFFE02
WPR_RELEASE_LIMIT=00000003
Firmware BARs restored
[gp104] firmware restored
LORA_OUT_BYTES=43851352 LORA_CRC32_DISK=E443E278
LORA_OUT.ST_OK
[gp104] Cold reset
```

</details>

<details>
<summary><strong>Physical GTX 1070 OS-free 3D Wan2.1 VAE decode log (<code>GP104.LOG</code>, <code>5x60x104 -&gt; 17x480x832</code>, 115.9 s, bitwise exact vs CUDA)</strong></summary>

```text
[gp104] UEFI GP104 PCIe/BAR0 probe
[gp104] Auto-mode armed: self-disarmed \EFI\BOOT\BOOTX64.EFI
stage=PRE_GPU
CRC32_SRC=40FC470B
GP104_FW_CRC_OK
VAE_INPUT_OK
VRAM_MIB=8192
VRAM_8192_OK
VA_LIMIT=00000001C0000000
DMA_CE_CRC_OK
ACR_PASS
FECS_BIND_OK
FECS_GOLDEN_OK
PGRAPH_0xC1C0_BOUND
VEC_ADD_CHECKED=4096 MISMATCH=0
SM61_COMPUTE_VEC_ADD_OK
VA64_PROBE_OK
VAE_WEIGHTS_OK
VAE_START
VAE_CHUNK=1 VAE_CHUNK_MS=8440
VAE_CHUNK=2 VAE_CHUNK_MS=26802
VAE_CHUNK=3 VAE_CHUNK_MS=26798
VAE_CHUNK=4 VAE_CHUNK_MS=26804
VAE_CHUNK=5 VAE_CHUNK_MS=26802
VAE_RGB_CRC32_MEM=12615F6E
VAE_VRAM_PEAK_MIB=3766
VAE_TOTAL_MS=115882
VAE_OK
GR_CHANNEL_STOPPED
HALT_MBOX0=0000001D
ACR_UNLOAD_OK
WPR_RELEASE_START=00FFFE02
WPR_RELEASE_LIMIT=00000003
Firmware BARs restored
[gp104] firmware restored
VAE_RGB_BYTES=81469440 VAE_RGB_CRC32_DISK=12615F6E
GPU_RGB.F32_OK
[gp104] Cold reset
```

</details>

## Reference

<details>
<summary><strong>Binary formats (<code>WANASM01</code>, <code>WANDAT01</code>) and extra CLI recipes</strong></summary>

- **`WANASM01` (`.wbin`):** 128-byte little-endian header (`"WANASM01"`, `version=1`, `model_kind` 0=WanTiny, 1=Wan1.3B, 2=TAEHVTiny, 3=TAEHV, 4=WanVAETiny, 5=WanVAE, 6=UMT5, 7=WanVAE encoder, 8=TAEHV encoder; hyperparameters at `[16..64)`; `num_tensors` at `[64..68)`), followed by `num_tensors * 64`-byte descriptors (`id, dtype, offset, length, ndim, shape, orig_dims`). `dtype`: `0`=FP32, `2`=FP16 (16-channel packed panels, 32 B/row for CPU GEMM), `3`=INT8, `4`=MXFP4 (DiT) or UMT5 Q4 (kind 6), `5`=NVFP4 (DiT) or UMT5 lexicon blob (kind 6), `6`/`7`=UMT5 packed Q5/Q6. MXFP4 stores E2M1 `[N, K_pad/2]` + UE8M0 `[N, K_pad/32]`, and NVFP4 stores E2M1 `[N, K_pad/2]` + UE4M3 `[N, K_pad/16]` + scalar FP32 `amax` (`K` padded to 64).
- **`WANDAT01` (`.wds`):** 64-byte header (`<8s7I28x`: `"WANDAT01"`, `version=1`, `num_samples, F, H, W, L, D`, 28 zero bytes) followed by contiguous FP16 latent `[16, F, H, W]` + FP16 text `[L, D]` records (`2 * (16*F*H*W + L*D)` bytes each).

```sh
# CPU DMD2 schedule reusing cached prompt
build/wan.asm.bin --weights build/wan.wbin --prompt build/prompt.bin \
  --taehv build/taew2_1.wbin --seed 1337 --threads 16 \
  --frames 5 --height 60 --width 104 --dmd --timesteps 1000,757,522,250 --out dmd.y4m

# GPU W8A8 + SageAttention (4-step Perflow)
build/wan_gpu.asm.bin --weights build/wan.wbin --w8a8 --sage-attn \
  --t5 build/umt5.wbin --prompt-text "A red kite flying over the ocean" \
  --vae build/wan_2.1_vae.wbin --frames 5 --height 60 --width 104 \
  --steps 4 --shift 5 --seed 1337 --threads 6 --out int8.y4m

# GPU Base CFG=5 + MagCache + per-step TAEHV previews
mkdir -p build/preview
build/wan_gpu.asm.bin --weights build/wan_base_fp16.wbin --steps 20 --shift 3 --cfg 5 \
  --prompt build/prompt.bin --neg-prompt-file build/negative.bin \
  --vae build/wan_2.1_vae.wbin --taehv build/taew2_1.wbin \
  --magcache 0.12 --sage-attn --live-preview build/preview \
  --frames 5 --height 60 --width 104 --seed 1337 --out cached.y4m

# Python WDS packer (for MP4/PNG/JPG inputs)
HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO python3 tools/pack_train_clip.py \
  --input clips --frames 17 --vae vae.safetensors --umt5 pipeline --out style.wds
```

</details>

<details>
<summary><strong>Codebase map (108 files, 70,431 lines) and pytest suites</strong></summary>

| Directory | Files | Lines | Contents |
|---|---:|---:|---|
| `asm/kernels/` | 9 | 4,568 | `taehv_enc.asm`, `gemm_avx2`, `gemm_q4`, `attention`, `winograd`, `decoder_nhwc`, `conv2d_im2col`, `norms_rope`, `math_avx2` |
| `asm/models/` | 4 | 2,318 | `umt5_enc`, `wan_dit`, `wan_vae_dec`, `taehv_dec` |
| `asm/sys/` | 5 | 1,393 | `linux_syscalls.inc`, `memory`, `start`, `threads`, `y4m` |
| `asm/uefi/` + `asm/uefi_boot.asm` + `asm/ui_draw.inc` | 30 | 20,211 | `ui_draw.inc`, `demo_sine.inc`, `uefi_pe.inc`, `uefi_sys`, `uefi_demo`, `uefi_tracker`, `uefi_audio_hda`, `uefi_ebs_{sys,disk,fat32,smp,ps2}`, `timing`, `uefi_gp104_probe` + `gp104_*.inc` (incl. `gp104_train.inc`, `gp104_vae.inc`, `gp104_clk.inc`, `gp104_scene.inc`, `gp104_live.inc`, `gp104_live_cfg.inc`, `gp104_live_hud.inc`, `gp104_live_capture.inc`) |
| `asm/gpu/` + `core.asm` + `gpu_core.asm` + `win64_gpu.asm` | 31 | 24,845 | `gpu_start`, `wan_synth`, `synth_hud`, `win32_ui`, `wan_dit_gpu`, `wan_train_gpu`, `lora`, `safetensors_{in,out}`, `wan_vae_{gpu,enc_gpu}`, `y4m_in`, `cuda_drv`, `win64_{pe,abi,sys}`, `sm61_*` (incl. `sm61_train_kernels.asm`, `sm61_vae_kernels.asm`), `sass_sm86.inc`, `sm86_kernels.asm`, `sass_sm120.inc`, `sm120_kernels.asm`, `sm120_train_kernels.asm`, `sm120_nvfp4_kernels.asm` |
| `asm/gpu/jit/` | 14 | 8,987 | `sm120_jit_core`, `cubin_elf64`, `gen_gemm_fp16`, `gen_flash_attn`, `gen_implicit`, `gen_mxfp4_omma`, `ir_dit_kernels.inc`, `ir_taehv_kernels.inc`, `jit_bundle`, `wan64k_probe`, `wan64k_main`, `wan64k_dit_taehv`, `wan64k_synth`, `wan64k_hud` |
| `asm/gpu/ptx/` | 15 | 8,109 | `gemm_fp16`, `gemm_w8a8`, `gemm_mxfp4_sm120`, `gemm_nvfp4_sm120`, `flash_attn_{fwd,bwd}`, `sage_attn_fwd`, `vae_conv3d`, `implicit`, `norms_{rope,bwd}`, `sampling`, `xray`, `lora`, `adamw_lora` |
| **Total** | **108** | **70,431** | **62,322 lines NASM (93 files) + 8,109 lines PTX (15 files)** |

The counts cover NASM and PTX only. `tools/pack_synth_video.py` muxes synth recordings. `tools/pack_live_capture.py` unpacks live captures and `tools/remote_ssh.py` provides shared SSH helpers for the hardware validation scripts.

Running tests:

```sh
# Linux / WSL2
HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONPATH=.:tools:tests python3 -m pytest -q --tb=short tests
```

```powershell
# Windows x64 (native wan_gpu.exe; Linux parity test uses WSL2 Ubuntu-24.04)
python -m pytest -q --tb=short tests/test_win64_gpu.py tests/test_cuda_graph.py tests/test_xray_synth.py
```

Optional env vars for full-weight parity tests: `WAN_REFERENCE_ROOT`, `UMT5_CASES`, `UMT5_WBIN`, `WAN_BASE_MODEL`, `WAN_PERFLOW_LORA`, `WAN_STYLE_LORA`, `WAN_REF_DIR`.

</details>

## Limitations

- GP104 enforces hardware signature verification on Falcon microcode, so OS-free GPU execution requires official `linux-firmware/nvidia/gp104/` blobs placed on FAT32 outside this repository.
- UEFI EBS/BS comparisons and several CLI timings are single runs without multi-trial variance bounds.
- Unit and synthetic tests (`tests/test_wan_large_offsets.py`, `tests/test_gpu_streaming_14b.py`, `build/wan64k --probe-14b`) verify 64-bit tensor offsets, streaming upload, and single-block 14B geometry (`dim=5120`, `ffn_dim=13824`, 40 heads). Full 40-layer inference and training have not been run on a real Wan2.1-T2V-14B checkpoint.
- Direct Ampere SASS covers the four main inference GEMM and FlashAttention forward kernels on `sm_86`. LoRA backward passes on `sm_86` use PTX. Direct Blackwell SASS covers 55/55 core inference and training kernels on `sm_120` (`ptx_modules_loaded = 0` for normal inference, FP16 LoRA training and `--qlora-nvfp4` training). Only the three optional `--xray`/`--synth` kernels require lazy loading of `xray.ptx`. Other supported CUDA architectures (`sm_86`+) use PTX. Pascal `sm_61` uses separate direct SASS verified on a GTX 1070.

## Credits & License

References and upstream projects: **Wan2.1** (Alibaba), **TAEHV** (madebyollin), **SageAttention**, **MagCache**, **Perflow DMD** (`NonAR-DMD-4Step-Teacher14B`), **Linux `nouveau`** (`nvkm`), and **MaxAs** (Scott Gray).

The `wan.asm` source code is released under the [MIT License](LICENSE). Model weights, derived checkpoints, and GPU firmware remain subject to their respective upstream licenses.
