default rel
%include "sys/linux_syscalls.inc"
%include "sys/memory.asm"
%include "kernels/math_avx2.asm"
%include "sys/start.asm"

%include "sys/threads.asm"
%include "kernels/gemm_avx2.asm"

%include "kernels/norms_rope.asm"
%include "kernels/attention.asm"

%include "kernels/conv2d_im2col.asm"
%include "models/taehv_dec.asm"
%include "models/wan_vae_dec.asm"
%include "kernels/taehv_enc.asm"

%include "sys/y4m.asm"

%include "models/wan_dit.asm"
%include "kernels/gemm_q4.asm"
%include "models/umt5_enc.asm"
