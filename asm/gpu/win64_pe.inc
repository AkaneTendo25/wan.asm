; Flat x64 console image. All addresses in the headers are RVAs.
BITS 64
default rel

FILE_ALIGN equ 0x1000
HDR_SIZE   equ 0x1000
SECT_ALIGN equ 0x1000

; 4 KB file & section alignment -> file offset == RVA for every section (zero mismatch!).
section .hdr    start=0         align=1
section .text   follows=.hdr    align=SECT_ALIGN
section .rodata follows=.text   align=SECT_ALIGN
section .data   follows=.rodata align=SECT_ALIGN
section .reloc  follows=.data   align=SECT_ALIGN
section .bss    nobits follows=.reloc align=SECT_ALIGN
section .end    nobits follows=.bss   align=SECT_ALIGN

section .hdr
dos_hdr:
    db 'M','Z'                          ; e_magic
    times 58 db 0
    dd pe_hdr - dos_hdr                 ; e_lfanew = 0x40

pe_hdr:
    db 'P','E',0,0                      ; Signature
    ; COFF File Header (20 bytes)
    dw 0x8664                           ; Machine: AMD64
    dw 5                                ; NumberOfSections (.text, .rodata, .data, .reloc, .bss)
    dd 0                                ; TimeDateStamp
    dd 0                                ; PointerToSymbolTable
    dd 0                                ; NumberOfSymbols
    dw opt_hdr_end - opt_hdr            ; SizeOfOptionalHeader (240 bytes)
    dw 0x022E                           ; Characteristics: EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DEBUG_STRIPPED (NO RELOCS_STRIPPED!)

opt_hdr:
    dw 0x020B                           ; Magic: PE32+
    db 0, 1                             ; Linker version
    dd text_raw_size                    ; SizeOfCode
    dd rodata_raw_size + data_raw_size + reloc_raw_size ; SizeOfInitializedData
    dd bss_virt_size                    ; SizeOfUninitializedData
    dd win64_entry                      ; AddressOfEntryPoint
    dd section..text.vstart             ; BaseOfCode
    dq 0x140000000                      ; ImageBase (relocatable via .reloc)
    dd SECT_ALIGN                       ; SectionAlignment (4096)
    dd FILE_ALIGN                       ; FileAlignment (4096)
    dw 6, 0                             ; OS version
    dw 0, 0                             ; Image version
    dw 6, 0                             ; Subsystem version
    dd 0                                ; Win32VersionValue
    dd section..end.vstart              ; SizeOfImage (page-aligned end of .bss)
    dd HDR_SIZE                         ; SizeOfHeaders (4096)
    dd 0                                ; CheckSum
    dw 3                                ; Console
    dw 0x0140                           ; DYNAMIC_BASE | NX_COMPAT
    dq 0x400000                         ; Stack reserve
    dq 0x100000                         ; Stack commit
    dq 0x100000                         ; SizeOfHeapReserve
    dq 0x10000                          ; SizeOfHeapCommit
    dd 0                                ; LoaderFlags
    dd 16                               ; NumberOfRvaAndSizes

    ; 16 Data Directories (128 bytes)
    dq 0                                ; 0: Export
    dd imports, imports_end-imports
    dq 0                                ; 2: Resource
    dq 0                                ; 3: Exception
    dq 0                                ; 4: Security
    dd section..reloc.vstart            ; 5: BaseRelocationTable RVA
    dd reloc_virt_size                  ; 5: BaseRelocationTable Size (12 bytes)
    times 6 dq 0
    dd iat, iat_end-iat
    times 3 dq 0
opt_hdr_end:

; Section Table (5 * 40 = 200 bytes)
; 1. .text (RX, Code)
    db '.text',0,0,0
    dd text_virt_size
    dd section..text.vstart
    dd text_raw_size
    dd section..text.start
    dd 0, 0
    dw 0, 0
    dd 0x60000020                       ; CODE | EXECUTE | READ

; 2. .rodata (R, InitializedData)
    db '.rodata',0
    dd rodata_virt_size
    dd section..rodata.vstart
    dd rodata_raw_size
    dd section..rodata.start
    dd 0, 0
    dw 0, 0
    dd 0x40000040                       ; INITIALIZED_DATA | READ

; 3. .data (RW, InitializedData)
    db '.data',0,0,0
    dd data_virt_size
    dd section..data.vstart
    dd data_raw_size
    dd section..data.start
    dd 0, 0
    dw 0, 0
    dd 0xC0000040                       ; INITIALIZED_DATA | READ | WRITE

; 4. .reloc (R, Discardable, InitializedData)
    db '.reloc',0,0
    dd reloc_virt_size
    dd section..reloc.vstart
    dd reloc_raw_size
    dd section..reloc.start
    dd 0, 0
    dw 0, 0
    dd 0x42000040                       ; INITIALIZED_DATA | DISCARDABLE | READ

; 5. .bss (RW, UninitializedData — zero-filled by PE loader)
    db '.bss',0,0,0,0
    dd bss_virt_size
    dd section..bss.vstart
    dd 0                                ; SizeOfRawData = 0
    dd 0                                ; PointerToRawData = 0
    dd 0, 0
    dw 0, 0
    dd 0xC0000080                       ; UNINITIALIZED_DATA | READ | WRITE

; Pad PE headers to HDR_SIZE (4096 bytes)
    times (HDR_SIZE - ($ - $$)) db 0

; Dummy valid Base Relocation block (12 bytes: 2 IMAGE_REL_BASED_ABSOLUTE NOP entries)
; Satisfies the loader at any load address since all code is RIP-relative.
section .reloc
reloc_start:
    dd section..text.vstart             ; PageRVA
    dd 12                               ; BlockSize (header 8B + two 2B NOP entries)
    dw 0, 0                             ; IMAGE_REL_BASED_ABSOLUTE (0) x2
reloc_end:
    align FILE_ALIGN, db 0
reloc_raw_end:

; Emit lookup and address tables from the same list, in identical order.
%macro kernel_imports 1-*
section .data
imports:
 dd ilt,0,0,kernel_dll,iat
 times 5 dd 0
imports_end:
kernel_dll: db 'kernel32.dll',0
align 8, db 0
ilt:
%rep %0
 dq hint_%1
 %rotate 1
%endrep
 dq 0
iat:
%rep %0
 k_%1: dq hint_%1
 %rotate 1
%endrep
 dq 0
iat_end:
%rep %0
 align 2, db 0
 hint_%1: dw 0
 %defstr %%name %1
 db %%name,0
 %rotate 1
%endrep
%endmacro
kernel_imports ExitProcess,GetCommandLineA,GetEnvironmentVariableA,GetStdHandle,LoadLibraryA, \
               GetProcAddress,GetLastError,VirtualAlloc,VirtualFree, \
               CreateFileA,GetFileSizeEx,CreateFileMappingA,MapViewOfFile, \
               UnmapViewOfFile,WriteFile,CloseHandle,DeleteFileA,SetFilePointerEx, \
               QueryPerformanceCounter,QueryPerformanceFrequency,CreateThread,CreateEventA, \
               WaitForSingleObject,SetEvent,GetFileAttributesA,FindFirstFileA, \
               FindNextFileA,FindClose,Sleep
