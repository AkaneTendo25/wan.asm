; BAR0 telemetry only. Keep the raw fractional sensor for the diagnostic dump.
GP104_THERM_MAX_C equ 80
section .bss
gp_therm_tripped: resb 1
gp_pwm_therm: resd 1
gp_pwm_pmgr: resd 1
section .text
gp104_read_temp_c:
    mov eax,[r15+0x20400]
    cmp eax,255                 ; reject BADFxxxx and unmapped BAR reads
    ja .invalid
    clc
    ret
.invalid:
    stc
    ret

gp104_read_pwm:
    mov eax,[r15+0x200d8]
    mov edx,[r15+0x0e114]
    mov [gp_pwm_therm],eax
    mov [gp_pwm_pmgr],edx
    ret

gp104_therm_guard:
    call gp104_read_pwm
    call gp104_read_temp_c
    jc gp104_sensor_invalid
gp104_check_temp:
    cmp eax,GP104_THERM_MAX_C
    ja .hot
    clc
    ret
.hot:
    push rax
    say 'THERM_TRIP_C='
    pop rax
    call decimal
    call newline
    jmp gp104_trip
gp104_sensor_invalid:
    line 'THERM_SENSOR_INVALID'
gp104_trip:
    mov byte [gp_therm_tripped],1
    stc
    ret

%ifdef GP104_FW
%ifndef GP104_UNIFIED
; puts advances RSI past the terminator. Keep the compact probe under 32 KiB.
gp104_clock_probe:
    lea rsi,[gp_clock_regs]
.next:
    lodsd
    test eax,eax
    jz .done
    mov eax,[r15+rax]
    push rax
    call puts
    pop rax
    push rsi
    call hex8
    call newline
    pop rsi
    jmp .next
.done:
    ret
section .rodata
gp_clock_regs:
    dd 0x20400
    db 'THERM_20400=',0
    dd 0x20460
    db 'THERM_20460=',0
    dd 0x200d8
    db 'THERM_PWM0=',0
    dd 0x200dc
    db 'THERM_PWM1=',0
    dd 0x200e0
    db 'THERM_PWM0A=',0
    dd 0x200e4
    db 'THERM_PWM1A=',0
    dd 0x0e114
    db 'PMGR_PWM0=',0
    dd 0x0e118
    db 'PMGR_PWM1=',0
    dd 0x137000
    db 'GPCPLL_CFG=',0
    dd 0x137004
    db 'GPCPLL_COEF=',0
    dd 0x137010
    db 'GPCPLL_CFG2=',0
    dd 0x137020
    db 'GPCPLL_NDIV=',0
    dd 0x137040
    db 'SYSPLL_CFG=',0
    dd 0x137044
    db 'SYSPLL_COEF=',0
    dd 0x137060
    db 'LTCPLL_CFG=',0
    dd 0x137064
    db 'LTCPLL_COEF=',0
    dd 0x137080
    db 'XBARPLL_CFG=',0
    dd 0x137084
    db 'XBARPLL_COEF=',0
    dd 0x137160
    db 'GPC2CLK_OUT=',0
    dd 0x137250
    db 'SYS2CLK_OUT=',0
    dd 0x137260
    db 'HUB2CLK_OUT=',0
    dd 0x137320
    db 'DRAMCLK_OUT=',0
    dd 0x132000
    db 'DRAMPLL_CFG=',0
    dd 0x132004
    db 'DRAMPLL_COEF=',0
    dd 0x132020
    db 'REFMPLL_CFG=',0
    dd 0x132024
    db 'REFMPLL_COEF=',0
    dd 0x132800
    db 'NAFLL_132800=',0
    dd 0x132804
    db 'NAFLL_132804=',0
    dd 0x132810
    db 'NAFLL_132810=',0
    dd 0x132820
    db 'NAFLL_132820=',0
    dd 0x1373f0
    db 'PTRIM_1373F0=',0
    dd 0x1373f4
    db 'PTRIM_1373F4=',0
    dd 0x1373f8
    db 'PTRIM_1373F8=',0
    dd 0x1373fc
    db 'PTRIM_1373FC=',0
    dd 0x137400
    db 'PTRIM_137400=',0
    dd 0x137404
    db 'PTRIM_137404=',0
    dd 0x10a100
    db 'PMU_CPUCTL=',0
    dd 0x10a040
    db 'PMU_MB0=',0
    dd 0x10a044
    db 'PMU_MB1=',0
    dd 0x300000
    db 'PROM_0=',0
    dd 0x300018
    db 'PROM_18=',0
    dd 0
section .text
%endif
%endif
