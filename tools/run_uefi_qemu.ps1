<#
.SYNOPSIS
    Boot a FAT32 image containing BOOTX64.EFI (ExitBootServices) or BOOTX64_UEFI_BS.EFI (UEFI Boot Services).
.EXAMPLE
    pwsh -NoProfile -File tools/run_uefi_qemu.ps1 -Image wan_uefi.img -Cpus 16 -RamMB 8192
#>
param(
    [Parameter(Mandatory=$true)][string]$Image,
    [int]$Cpus = 12,
    [int]$RamMB = 8192,
    [switch]$Headless,
    [switch]$NoAudio,
    [string]$QemuExe = "$env:ProgramFiles\qemu\qemu-system-x86_64.exe",
    [string]$OvmfCode = "$env:ProgramFiles\qemu\share\edk2-x86_64-code.fd",
    [string]$SerialLog = ""
)

if (-not (Test-Path $QemuExe)) { throw "QEMU not found at $QemuExe (install via: winget install SoftwareFreedomConservancy.QEMU)" }
if (-not (Test-Path $OvmfCode)) { throw "OVMF firmware not found at $OvmfCode" }
if (-not (Test-Path $Image)) { throw "Disk image not found at $Image" }

$args = @(
    "-machine", "q35,accel=whpx,kernel-irqchip=off",
    "-cpu", "max",
    "-smp", "$Cpus",
    "-m", "$RamMB",
    "-drive", "if=pflash,format=raw,readonly=on,file=$OvmfCode",
    "-drive", "if=virtio,format=raw,file=$Image",
    "-vga", "std",
    "-no-reboot"
)

if (-not $NoAudio) {
    $args += @("-device", "intel-hda", "-device", "hda-duplex")
}
if ($Headless) {
    $args += @("-display", "none", "-monitor", "none")
} else {
    $args += @("-display", "sdl", "-name", "wan.asm - UEFI x86-64 Video Diffusion")
}
if ($SerialLog) {
    $args += @("-serial", "file:$SerialLog")
} else {
    $args += @("-serial", "stdio")
}

Write-Host "[wan.efi] Launching QEMU ($Cpus vCPU WHPX, ${RamMB} MiB RAM): $Image"
& $QemuExe @args
