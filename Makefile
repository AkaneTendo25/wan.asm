CORE_SOURCES = $(wildcard asm/kernels/*.asm asm/models/*.asm asm/sys/*.asm asm/sys/*.inc)
UEFI_COMMON_SOURCES = asm/uefi/demo_sine.inc $(CORE_SOURCES) asm/ui_draw.inc examples/hypernova.mod \
    $(filter-out asm/uefi/uefi_gp104_probe.asm,$(wildcard asm/uefi/*.asm)) asm/uefi/uefi_pe.inc
GPU_HOST_SOURCES = $(filter-out asm/gpu/sm61_kernels.asm asm/gpu/sm61_train_kernels.asm asm/gpu/sm61_vae_kernels.asm asm/gpu/sass_sm61.inc asm/gpu/sm86_kernels.asm asm/gpu/sass_sm86.inc asm/gpu/sm120_kernels.asm asm/gpu/sm120_train_kernels.asm asm/gpu/sm120_nvfp4_kernels.asm asm/gpu/sass_sm120.inc,$(wildcard asm/gpu/*.asm asm/gpu/*.inc))

ALL_TARGETS = build/libwan_kernels.so build/wan.asm.bin build/BOOTX64.EFI build/BOOTX64_UEFI_BS.EFI build/libwan_gpu.so build/wan_gpu.asm.bin build/wan_gpu.exe build/BOOTX64_GP104.EFI build/sm61_kernels.cubin build/sm86_kernels.cubin build/sm120_kernels.cubin build/wan64k build/wan64k_probe build/wan64k_jit_test
SYNTH_SOURCES = asm/gpu/wan_synth.asm asm/gpu/synth_hud.asm asm/ui_draw.inc
all: $(ALL_TARGETS)
build/core.o: asm/core.asm $(CORE_SOURCES)
	mkdir -p build
	nasm -f elf64 -Iasm/ -Werror $< -o $@
build/libwan_kernels.so: build/core.o
	ld -shared -z text -z noexecstack -o $@ $<
build/wan.asm.bin: build/core.o
	ld -static -nostdlib -z noexecstack -s -o $@ $<
build/BOOTX64.EFI: asm/uefi_boot.asm $(UEFI_COMMON_SOURCES) examples/neon_highway.mod asm/uefi/uefi_gp104_probe.asm $(wildcard asm/uefi/gp104*.inc) asm/gpu/sm61_kernels.asm asm/gpu/sm61_train_kernels.asm asm/gpu/sm61_vae_kernels.asm asm/gpu/sass_sm61.inc
	mkdir -p build
	nasm -f bin -Iasm/ -Werror $< -o $@

build/BOOTX64_UEFI_BS.EFI: asm/uefi_boot.asm $(UEFI_COMMON_SOURCES)
	mkdir -p build
	nasm -f bin -Iasm/ -Werror -DUEFI_BS $< -o $@

build/BOOTX64_GP104.EFI: asm/uefi/uefi_gp104_probe.asm asm/uefi/gp104_pascal.inc asm/uefi/gp104_clk.inc asm/uefi/gp104_fw.inc asm/uefi/gp104_acr.inc asm/uefi/gp104_compute.inc asm/uefi/gp104_gr.inc asm/uefi/uefi_pe.inc asm/gpu/sm61_kernels.asm asm/gpu/sm61_train_kernels.asm asm/gpu/sm61_vae_kernels.asm asm/gpu/sass_sm61.inc
	mkdir -p build
	nasm -f bin -Iasm/ -Werror $< -o $@

.PHONY: all clean
clean:
	rm -f build/core.o build/libwan_kernels.so build/wan.asm.bin build/BOOTX64.EFI build/BOOTX64_UEFI_BS.EFI build/gpu_core.o build/libwan_gpu.so build/wan_gpu.asm.bin build/wan_gpu.exe build/BOOTX64_GP104.EFI build/gpu_start.o build/*.ptz build/sm61_kernels.bin build/sm61_kernels.map build/sm61_kernels.cubin build/sm86_kernels.bin build/sm86_kernels.map build/sm86_kernels.cubin build/sm120_kernels.bin build/sm120_kernels.map build/sm120_kernels.cubin build/wan64k build/wan64k.o build/wan64k_probe build/wan64k_probe.o build/wan64k_jit_test build/wan64k_jit_test.o

GPU_LIBS = $(if $(wildcard /usr/lib/wsl/lib),-L/usr/lib/wsl/lib -rpath /usr/lib/wsl/lib) --no-as-needed -lcuda
GPU_PTX = $(patsubst asm/gpu/ptx/%.ptx,build/%.ptz,$(wildcard asm/gpu/ptx/*.ptx))
build/%.ptz: asm/gpu/ptx/%.ptx tools/pack_ptx.py
	mkdir -p build
	python3 tools/pack_ptx.py $< $@
build/gpu_core.o build/gpu_start.o build/wan_gpu.exe: $(SYNTH_SOURCES) asm/uefi/uefi_tracker.asm asm/uefi/demo_sine.inc
build/gpu_core.o build/gpu_start.o: asm/gpu_core.asm $(GPU_HOST_SOURCES) $(GPU_PTX) build/sm86_kernels.cubin build/sm120_kernels.cubin
build/gpu_start.o: build/sm86_kernels.ptz build/sm120_kernels.ptz
build/gpu_start.o: $(CORE_SOURCES)
	mkdir -p build
	nasm -f elf64 -Iasm/ -Werror -DGPU_EXE asm/gpu_core.asm -o $@
build/wan_gpu.asm.bin: build/gpu_start.o
	ld -dynamic-linker /lib64/ld-linux-x86-64.so.2 -z text -z noexecstack -s -o $@ $< $(GPU_LIBS)
build/gpu_core.o: asm/gpu_core.asm asm/sys/linux_syscalls.inc
	mkdir -p build
	nasm -f elf64 -Iasm/ -Werror $< -o $@
build/libwan_gpu.so: build/gpu_core.o
	ld -shared -z text -z noexecstack -o $@ $< $(GPU_LIBS)

build/wan_gpu.exe: asm/win64_gpu.asm asm/gpu_core.asm $(CORE_SOURCES) $(GPU_HOST_SOURCES) asm/ui_draw.inc asm/uefi/uefi_demo.asm build/sm86_kernels.ptz build/sm120_kernels.ptz $(GPU_PTX) build/sm86_kernels.cubin build/sm120_kernels.cubin
	mkdir -p build
	nasm -f bin -Iasm/ -Werror -DWIN64 -DGPU_EXE $< -o $@

# Standalone Pascal text and CUDA Driver wrapper. No PTX dependencies.
build/sm61_kernels.bin build/sm61_kernels.map &: asm/gpu/sm61_kernels.asm asm/gpu/sm61_train_kernels.asm asm/gpu/sm61_vae_kernels.asm asm/gpu/sass_sm61.inc
	mkdir -p build
	nasm -f bin -Iasm/ -Werror -DMAPFILE=build/sm61_kernels.map $< -o build/sm61_kernels.bin

build/sm61_kernels.cubin: build/sm61_kernels.bin build/sm61_kernels.map asm/gpu/sm61_kernels.asm asm/gpu/sm61_train_kernels.asm asm/gpu/sm61_vae_kernels.asm tools/pack_cubin_sm61.py
	python3 tools/pack_cubin_sm61.py build/sm61_kernels.bin build/sm61_kernels.map asm/gpu/sm61_kernels.asm $@

build/sm86_kernels.bin build/sm86_kernels.map &: asm/gpu/sm86_kernels.asm asm/gpu/sass_sm86.inc
	mkdir -p build
	nasm -f bin -Iasm/ -Werror -DMAPFILE=build/sm86_kernels.map $< -o build/sm86_kernels.bin

build/sm86_kernels.cubin: build/sm86_kernels.bin build/sm86_kernels.map asm/gpu/sm86_kernels.asm tools/pack_cubin_sm86.py
	python3 tools/pack_cubin_sm86.py build/sm86_kernels.bin build/sm86_kernels.map asm/gpu/sm86_kernels.asm $@

build/sm86_kernels.ptz: build/sm86_kernels.cubin tools/pack_ptx.py
	python3 tools/pack_ptx.py $< $@

build/sm120_kernels.bin build/sm120_kernels.map &: asm/gpu/sm120_kernels.asm asm/gpu/sm120_train_kernels.asm asm/gpu/sm120_nvfp4_kernels.asm asm/gpu/sass_sm120.inc
	mkdir -p build
	nasm -f bin -Iasm/ -Werror -DMAPFILE=build/sm120_kernels.map $< -o build/sm120_kernels.bin

build/sm120_kernels.cubin: build/sm120_kernels.bin build/sm120_kernels.map asm/gpu/sm120_kernels.asm asm/gpu/sm120_train_kernels.asm asm/gpu/sm120_nvfp4_kernels.asm tools/pack_cubin_sm120.py
	python3 tools/pack_cubin_sm120.py build/sm120_kernels.bin build/sm120_kernels.map asm/gpu/sm120_kernels.asm $@

build/sm120_kernels.ptz: build/sm120_kernels.cubin tools/pack_ptx.py
	python3 tools/pack_ptx.py $< $@

# Keep source availability common without rebuilding unrelated firmware.
$(ALL_TARGETS): | $(SYNTH_SOURCES)

build/wan64k_jit_test: JIT_FLAGS = -DWAN_ALL
build/wan64k_probe build/wan64k_jit_test: asm/gpu/jit/wan64k_probe.asm asm/gpu/jit/sm120_jit_core.asm asm/gpu/jit/gen_gemm_fp16.asm asm/gpu/jit/cubin_elf64.asm asm/gpu/sass_sm120.inc asm/sys/linux_syscalls.inc
	mkdir -p build
	nasm -f elf64 -Iasm/ -Werror $(JIT_FLAGS) $< -o $@.o
	ld --build-id=none -z noseparate-code -z text -z noexecstack -s -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o $@ $@.o $(GPU_LIBS)

build/wan64k: asm/gpu/jit/wan64k_main.asm asm/gpu/jit/wan64k_synth.asm asm/gpu/jit/wan64k_dit_taehv.asm asm/gpu/jit/wan64k_hud.asm \
    asm/gpu/jit/sm120_jit_core.asm asm/gpu/jit/gen_gemm_fp16.asm asm/gpu/jit/cubin_elf64.asm \
    asm/gpu/sass_sm120.inc asm/sys/linux_syscalls.inc
	mkdir -p build
	nasm -f elf64 -Iasm/ -Werror $< -o $@.o
	ld --build-id=none -z noseparate-code -z text -z noexecstack -s -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o $@ $@.o $(GPU_LIBS)

build/wan64k build/wan64k_jit_test: asm/gpu/jit/jit_bundle.asm asm/gpu/jit/gen_flash_attn.asm \
    asm/gpu/jit/gen_mxfp4_omma.asm asm/gpu/jit/gen_implicit.asm asm/gpu/jit/ir_dit_kernels.inc asm/gpu/jit/ir_taehv_kernels.inc
