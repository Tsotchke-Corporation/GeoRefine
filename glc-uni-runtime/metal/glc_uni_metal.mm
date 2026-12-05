/*
 * GLC-U (GLC-UNI1) Native Apple Silicon Metal Compute Runtime Implementation
 *
 * Loads glc_uni_metal.metal source (embedded at build time via glc_uni_metal_src.h)
 * into a native MTLComputePipelineState for all 4 fused decode kernels, using
 * Apple Silicon unified shared memory (MTLResourceStorageModeShared) for zero-copy I/O.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "glc_uni_metal.h"
#include "glc_uni_metal_src.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct glc_mtl_ctx {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLComputePipelineState> pso_bw16;
    id<MTLComputePipelineState> pso_bw16_huff;
    id<MTLComputePipelineState> pso_kv_gqa;
    id<MTLComputePipelineState> pso_mixed128;
    glc_mtl_device_info         info;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "glc_uni_metal: failed PSO %s: %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

static size_t min_buf(size_t n) { return (n == 0u) ? 4u : n; }

extern "C" {

int glc_mtl_ctx_create(glc_mtl_ctx **out_ctx) {
    if (!out_ctx) return -1;
    *out_ctx = nullptr;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -6;

        NSString *src = [[NSString alloc] initWithBytes:GLC_UNI_METAL_MSL_SRC
                                                 length:GLC_UNI_METAL_MSL_LEN
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "glc_uni_metal: MSL compile failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return -6;
        }

        glc_mtl_ctx *ctx = new glc_mtl_ctx();
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->pso_bw16      = make_pso(dev, lib, @"k_bw16_gsr64_gemv");
        ctx->pso_bw16_huff = make_pso(dev, lib, @"k_bw16_huff_gsr64_gemv");
        ctx->pso_kv_gqa    = make_pso(dev, lib, @"k_glc_kv_flash_decode_gqa");
        ctx->pso_mixed128  = make_pso(dev, lib, @"k_mixed128_gemv");

        if (!ctx->queue || !ctx->pso_bw16 || !ctx->pso_bw16_huff || !ctx->pso_kv_gqa || !ctx->pso_mixed128) {
            delete ctx;
            return -6;
        }

        snprintf(ctx->info.device_name, sizeof(ctx->info.device_name), "%s", [[dev name] UTF8String]);
        ctx->info.recommended_working_set_bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
        ctx->info.has_unified_memory = [dev hasUnifiedMemory] ? 1 : 0;

        *out_ctx = ctx;
        return 0;
    }
}

void glc_mtl_ctx_destroy(glc_mtl_ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        delete ctx;
    }
}

int glc_mtl_ctx_device_info(const glc_mtl_ctx *ctx, glc_mtl_device_info *out_info) {
    if (!ctx || !out_info) return -1;
    *out_info = ctx->info;
    return 0;
}

int glc_mtl_bw16_gsr64_gemv(
    glc_mtl_ctx *ctx, const int8_t *z_codes, const uint8_t *cid, const float *scales,
    float delta, const float *x, float *y, uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    if (!ctx || !z_codes || !cid || !scales || !x || !y || (in_features & 63u) != 0u) return -1;
    @autoreleasepool {
        id<MTLBuffer> b_z  = [ctx->device newBufferWithBytes:z_codes length:min_buf((size_t)out_features * in_features) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c  = [ctx->device newBufferWithBytes:cid     length:min_buf((size_t)out_features * (in_features >> 4)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc = [ctx->device newBufferWithBytes:scales  length:min_buf((size_t)out_features * (in_features >> 6) * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x  = [ctx->device newBufferWithBytes:x       length:min_buf((size_t)batch * in_features * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_y  = [ctx->device newBufferWithLength:min_buf((size_t)batch * out_features * sizeof(float)) options:MTLResourceStorageModeShared];

        struct { uint32_t batch, out_features, in_features; float delta; } params = { batch, out_features, in_features, delta };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_bw16];
        [enc setBuffer:b_z  offset:0 atIndex:0];
        [enc setBuffer:b_c  offset:0 atIndex:1];
        [enc setBuffer:b_sc offset:0 atIndex:2];
        [enc setBuffer:b_x  offset:0 atIndex:3];
        [enc setBuffer:b_y  offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((out_features + 3u) / 4u, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -6;
        memcpy(y, [b_y contents], (size_t)batch * out_features * sizeof(float));
        return 0;
    }
}

int glc_mtl_bw16_huff_gsr64_gemv(
    glc_mtl_ctx *ctx, const uint8_t *huff_stream, uint32_t stream_len, const uint32_t *grp_bit_off,
    const uint16_t *huff_lut, const uint8_t *cid, const float *scales, float delta,
    const float *x, float *y, uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    if (!ctx || !huff_stream || !grp_bit_off || !huff_lut || !cid || !scales || !x || !y || (in_features & 63u) != 0u) return -1;
    @autoreleasepool {
        id<MTLBuffer> b_st  = [ctx->device newBufferWithBytes:huff_stream length:min_buf(stream_len) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_go  = [ctx->device newBufferWithBytes:grp_bit_off length:min_buf((size_t)out_features * (in_features >> 6) * sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lut = [ctx->device newBufferWithBytes:huff_lut    length:4096u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c   = [ctx->device newBufferWithBytes:cid         length:min_buf((size_t)out_features * (in_features >> 4)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc  = [ctx->device newBufferWithBytes:scales      length:min_buf((size_t)out_features * (in_features >> 6) * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x   = [ctx->device newBufferWithBytes:x           length:min_buf((size_t)batch * in_features * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_y   = [ctx->device newBufferWithLength:min_buf((size_t)batch * out_features * sizeof(float)) options:MTLResourceStorageModeShared];

        struct { uint32_t stream_len, batch, out_features, in_features; float delta; } params = { stream_len, batch, out_features, in_features, delta };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_bw16_huff];
        [enc setBuffer:b_st  offset:0 atIndex:0];
        [enc setBuffer:b_go  offset:0 atIndex:1];
        [enc setBuffer:b_lut offset:0 atIndex:2];
        [enc setBuffer:b_c   offset:0 atIndex:3];
        [enc setBuffer:b_sc  offset:0 atIndex:4];
        [enc setBuffer:b_x   offset:0 atIndex:5];
        [enc setBuffer:b_y   offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(out_features, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -6;
        memcpy(y, [b_y contents], (size_t)batch * out_features * sizeof(float));
        return 0;
    }
}

int glc_mtl_kv_flash_decode_gqa(
    glc_mtl_ctx *ctx, const float *q, const uint8_t *k_packed, const uint16_t *k_scales_f16,
    const uint8_t *v_packed, const uint16_t *v_scales_f16, float *out,
    uint32_t n_q_heads, uint32_t n_kv_heads, uint32_t seq_len, uint32_t head_dim, uint32_t v_bits, float sm_scale
) {
    if (!ctx || !q || !k_packed || !k_scales_f16 || !v_packed || !v_scales_f16 || !out) return -1;
    if (head_dim == 0u || head_dim > 256u || (head_dim & 31u) != 0u || (v_bits != 4u && v_bits != 2u)) return -1;
    @autoreleasepool {
        size_t slots = (size_t)seq_len * n_kv_heads;
        size_t q_sz  = (size_t)n_q_heads * head_dim * sizeof(float);
        size_t kp_sz = slots * (head_dim >> 1);
        size_t ks_sz = slots * (head_dim >> 5) * sizeof(uint16_t);
        size_t vp_sz = slots * ((v_bits == 4u) ? (head_dim >> 1) : (head_dim >> 2));

        id<MTLBuffer> b_q  = [ctx->device newBufferWithBytes:q            length:min_buf(q_sz)  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_kp = [ctx->device newBufferWithBytes:k_packed     length:min_buf(kp_sz) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ks = [ctx->device newBufferWithBytes:k_scales_f16 length:min_buf(ks_sz) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vp = [ctx->device newBufferWithBytes:v_packed     length:min_buf(vp_sz) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vs = [ctx->device newBufferWithBytes:v_scales_f16 length:min_buf(ks_sz) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o  = [ctx->device newBufferWithLength:min_buf(q_sz) options:MTLResourceStorageModeShared];

        struct { uint32_t n_q_heads, n_kv_heads, seq_len, head_dim, v_bits; float sm_scale; } params = {
            n_q_heads, n_kv_heads, seq_len, head_dim, v_bits, sm_scale
        };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_kv_gqa];
        [enc setBuffer:b_q  offset:0 atIndex:0];
        [enc setBuffer:b_kp offset:0 atIndex:1];
        [enc setBuffer:b_ks offset:0 atIndex:2];
        [enc setBuffer:b_vp offset:0 atIndex:3];
        [enc setBuffer:b_vs offset:0 atIndex:4];
        [enc setBuffer:b_o  offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_q_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -6;
        memcpy(out, [b_o contents], q_sz);
        return 0;
    }
}

int glc_mtl_mixed128_gemv(
    glc_mtl_ctx *ctx, const uint8_t *data, size_t data_bytes, const uint8_t *modes, size_t modes_bytes,
    const uint32_t *offsets, const float *x, float *y, uint32_t batch, uint32_t rows, uint32_t cols
) {
    if (!ctx || !data || !modes || !offsets || !x || !y) return -1;
    @autoreleasepool {
        id<MTLBuffer> b_d = [ctx->device newBufferWithBytes:data    length:min_buf(data_bytes) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_m = [ctx->device newBufferWithBytes:modes   length:min_buf(modes_bytes) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o = [ctx->device newBufferWithBytes:offsets length:min_buf((size_t)rows * sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x = [ctx->device newBufferWithBytes:x       length:min_buf((size_t)batch * cols * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_y = [ctx->device newBufferWithLength:min_buf((size_t)batch * rows * sizeof(float)) options:MTLResourceStorageModeShared];

        struct { uint32_t batch, rows, cols; } params = { batch, rows, cols };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_mixed128];
        [enc setBuffer:b_d offset:0 atIndex:0];
        [enc setBuffer:b_m offset:0 atIndex:1];
        [enc setBuffer:b_o offset:0 atIndex:2];
        [enc setBuffer:b_x offset:0 atIndex:3];
        [enc setBuffer:b_y offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -6;
        memcpy(y, [b_y contents], (size_t)batch * rows * sizeof(float));
        return 0;
    }
}

} /* extern "C" */
