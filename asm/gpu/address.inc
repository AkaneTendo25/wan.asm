; The fixed Linux executable uses immediate addresses, sometimes in a
; 32-bit destination. PE addresses must remain full width under ASLR.
%ifdef WIN64
%define wide_edi rdi
%define wide_esi rsi
%define wide_edx rdx
%define wide_ecx rcx
%define wide_ebx rbx
%define wide_ebp rbp
%define shape_ptr rdi
; All indexed kernel argument arrays share the .bss section with slots.
%define slot_at(array,index) [r11+(array-slots)+index]
%else
%define shape_ptr edi
%define slot_at(array,index) [array+index]
%endif

%macro address 2
%ifdef WIN64
 %ifdef wide_%1
 lea wide_%1,[rel %2]
 %else
 lea %1,[rel %2]
 %endif
%else
 mov %1,%2
%endif
%endmacro

%macro address_op 3
%ifdef WIN64
 push r11
 lea r11,[rel %3]
 %ifdef wide_%2
 %1 wide_%2,r11
 %else
 %1 %2,r11
 %endif
 pop r11
%else
 %1 %2,%3
%endif
%endmacro

; RIP+index isn't encodable. Supply a temporary table base to one
; instruction (or an inline macro), retaining its result flags.
%macro with_table 2+
%ifdef WIN64
 push r11
 lea r11,[rel %1]
 %define tbl r11
%else
 %define tbl %1
%endif
 %2
 %undef tbl
%ifdef WIN64
 pop r11
%endif
%endmacro
