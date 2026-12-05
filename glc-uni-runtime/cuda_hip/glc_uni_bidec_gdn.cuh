/*
 * GLC-U (GLC-UNI1) Phase 1 (F3): Zero-PyTorch Native CUDA GDN Conv1D + Recurrence ABI
 *
 * Pure C++/CUDA extern "C" header (ZERO <torch/extension.h>, ZERO ATen, ZERO Python).
 * Preserves verbatim IEEE-754 rounding order (__fmaf_rn / __fadd_rn / __fdiv_rn) from
 * release/glc_serve/bidec_kernels.cu for G3a-BI bit-for-bit batch invariance on sm_86/sm_90/sm_120.
 */
#ifndef GLC_UNI_BIDEC_GDN_CUH
#define GLC_UNI_BIDEC_GDN_CUH

#include <stdint.h>
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define GLC_BIDEC_STREAM_T hipStream_t
#else
  #include <cuda_runtime.h>
  #define GLC_BIDEC_STREAM_T cudaStream_t
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
  #define GLC_BIDEC_EXPORT __declspec(dllexport)
#else
  #define GLC_BIDEC_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Per-slot paged causal Conv1D (k=4) + SiLU over power-of-two ring history (BF16 as uint16_t). */
GLC_BIDEC_EXPORT int glc_uni_gpu_launch_bidec_gdn_conv_bf16(
    const uint16_t *d_in_bf16,
    int64_t ldin,
    uint16_t *d_hist_bf16,
    const uint16_t *d_cw_bf16,
    const int32_t *d_seq_slot,
    const int32_t *d_seq_row0,
    const int32_t *d_seq_len,
    const int32_t *d_n_seq,
    const int32_t *d_row_pos,
    uint16_t *d_out_bf16,
    int C,
    int HN,
    int maxseq,
    GLC_BIDEC_STREAM_T stream
);

/* 48-layer exact FP32 recurrent Gated-DeltaNet (GDN) + gated RMSNorm (BF16 I/O, FP32 state). */
GLC_BIDEC_EXPORT int glc_uni_gpu_launch_bidec_gdn_recur_bf16(
    const uint16_t *d_conv_bf16,
    const uint16_t *d_zba_bf16,
    int64_t ldz,
    int z_off,
    int b_off,
    int a_off,
    const uint16_t *d_A_log_bf16,
    const uint16_t *d_dt_bias_bf16,
    const uint16_t *d_nw_bf16,
    float *d_state_all_f32,
    int R,
    const int32_t *d_seq_slot,
    const int32_t *d_seq_row0,
    const int32_t *d_seq_len,
    const int32_t *d_n_seq,
    const int32_t *d_row_pos,
    uint16_t *d_out_bf16,
    float eps,
    int nkh_rep,
    int maxseq,
    GLC_BIDEC_STREAM_T stream
);

#ifdef __cplusplus
}
#endif

#endif /* GLC_UNI_BIDEC_GDN_CUH */
