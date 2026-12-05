/*
 * GLC-U (GLC-UNI1) Vendor-Agnostic Vulkan 1.1 Compute Runtime Implementation
 */
#include "glc_uni_vulkan.h"
#include "../glc_uni_core.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

/* Auto-generated SPIR-V headers from glslangValidator -V --vn */
#include "bw16_gsr64_gemv_spv.h"
#include "bw16_huff_gsr64_gemv_spv.h"
#include "glc_kv_flash_decode_gqa_spv.h"
#include "mixed128_gemv_spv.h"

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      layout;
    VkPipeline            pipeline;
    uint32_t              n_bindings;
    uint32_t              push_size;
} glc_vk_pipe;

struct glc_vk_ctx {
    VkInstance               instance;
    VkPhysicalDevice         phys;
    VkDevice                 device;
    VkQueue                  queue;
    uint32_t                 queue_family;
    VkCommandPool            cmd_pool;
    VkDescriptorPool         desc_pool;
    VkPhysicalDeviceMemoryProperties mem_props;
    glc_vk_device_info       info;
    glc_vk_pipe              pipe_bw16;
    glc_vk_pipe              pipe_bw16_huff;
    glc_vk_pipe              pipe_kv_gqa;
    glc_vk_pipe              pipe_mixed128;
};

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    VkDeviceSize   size;
} glc_vk_buf;

static int find_mem_type(const glc_vk_ctx *ctx, uint32_t type_bits, VkMemoryPropertyFlags props, uint32_t *out_idx) {
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((ctx->mem_props.memoryTypes[i].propertyFlags & props) == props)) {
            *out_idx = i;
            return 0;
        }
    }
    return -1;
}

static size_t align4(size_t n) {
    size_t a = (n + 3u) & ~(size_t)3u;
    return (a == 0u) ? 4u : a;
}

static int vk_buf_create(glc_vk_ctx *ctx, size_t bytes, const void *init_data, size_t init_bytes, glc_vk_buf *out) {
    memset(out, 0, sizeof(*out));
    VkDeviceSize sz = (VkDeviceSize)align4(bytes);

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bci, NULL, &out->buf) != VK_SUCCESS) return GLC_UNI_ERR_INTERNAL;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, out->buf, &req);
    uint32_t mem_idx = 0;
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (find_mem_type(ctx, req.memoryTypeBits, flags, &mem_idx) != 0) {
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return GLC_UNI_ERR_OOM;
    }

    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(ctx->device, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return GLC_UNI_ERR_OOM;
    }
    if (vkBindBufferMemory(ctx->device, out->buf, out->mem, 0) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, out->mem, NULL);
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return GLC_UNI_ERR_INTERNAL;
    }
    out->size = sz;

    if (init_data && init_bytes > 0) {
        void *mapped = NULL;
        if (vkMapMemory(ctx->device, out->mem, 0, sz, 0, &mapped) != VK_SUCCESS) {
            vkFreeMemory(ctx->device, out->mem, NULL);
            vkDestroyBuffer(ctx->device, out->buf, NULL);
            memset(out, 0, sizeof(*out));
            return GLC_UNI_ERR_INTERNAL;
        }
        memcpy(mapped, init_data, init_bytes);
        if (sz > init_bytes) memset((uint8_t *)mapped + init_bytes, 0, (size_t)sz - init_bytes);
        vkUnmapMemory(ctx->device, out->mem);
    }
    return GLC_UNI_OK;
}

static void vk_buf_destroy(glc_vk_ctx *ctx, glc_vk_buf *b) {
    if (!b) return;
    if (b->buf) vkDestroyBuffer(ctx->device, b->buf, NULL);
    if (b->mem) vkFreeMemory(ctx->device, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static int vk_pipe_create(glc_vk_ctx *ctx, const uint32_t *spv, size_t spv_bytes, uint32_t n_bindings, uint32_t push_size, glc_vk_pipe *out) {
    memset(out, 0, sizeof(*out));
    out->n_bindings = n_bindings;
    out->push_size = push_size;

    VkDescriptorSetLayoutBinding bindings[8];
    if (n_bindings > 8u) return GLC_UNI_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n_bindings; ++i) {
        memset(&bindings[i], 0, sizeof(bindings[i]));
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.bindingCount = n_bindings;
    dci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dci, NULL, &out->dsl) != VK_SUCCESS) return GLC_UNI_ERR_INTERNAL;

    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_size;

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out->dsl;
    plci.pushConstantRangeCount = (push_size > 0u) ? 1u : 0u;
    plci.pPushConstantRanges = (push_size > 0u) ? &pcr : NULL;
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &out->layout) != VK_SUCCESS) return GLC_UNI_ERR_INTERNAL;

    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &smci, NULL, &sm) != VK_SUCCESS) return GLC_UNI_ERR_INTERNAL;

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = out->layout;
    VkResult res = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &out->pipeline);
    vkDestroyShaderModule(ctx->device, sm, NULL);
    return (res == VK_SUCCESS) ? GLC_UNI_OK : GLC_UNI_ERR_INTERNAL;
}

static void vk_pipe_destroy(glc_vk_ctx *ctx, glc_vk_pipe *p) {
    if (!p) return;
    if (p->pipeline) vkDestroyPipeline(ctx->device, p->pipeline, NULL);
    if (p->layout) vkDestroyPipelineLayout(ctx->device, p->layout, NULL);
    if (p->dsl) vkDestroyDescriptorSetLayout(ctx->device, p->dsl, NULL);
    memset(p, 0, sizeof(*p));
}

static int vk_dispatch_sync(
    glc_vk_ctx *ctx,
    const glc_vk_pipe *pipe,
    const glc_vk_buf *bufs,
    uint32_t n_bufs,
    const void *push_data,
    uint32_t gx, uint32_t gy, uint32_t gz
) {
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe->dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &dset) != VK_SUCCESS) return GLC_UNI_ERR_INTERNAL;

    VkDescriptorBufferInfo dbis[8];
    VkWriteDescriptorSet writes[8];
    for (uint32_t i = 0; i < n_bufs; ++i) {
        dbis[i].buffer = bufs[i].buf;
        dbis[i].offset = 0;
        dbis[i].range = VK_WHOLE_SIZE;
        memset(&writes[i], 0, sizeof(writes[i]));
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(ctx->device, n_bufs, writes, 0, NULL);

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &cmd) != VK_SUCCESS) {
        vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &dset);
        return GLC_UNI_ERR_INTERNAL;
    }

    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout, 0, 1, &dset, 0, NULL);
    if (pipe->push_size > 0u && push_data) {
        vkCmdPushConstants(cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pipe->push_size, push_data);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
    vkEndCommandBuffer(cmd);

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(ctx->device, &fci, NULL, &fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &dset);
        return GLC_UNI_ERR_INTERNAL;
    }

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult res = vkQueueSubmit(ctx->queue, 1, &si, fence);
    if (res == VK_SUCCESS) {
        res = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &dset);
    return (res == VK_SUCCESS) ? GLC_UNI_OK : GLC_UNI_ERR_INTERNAL;
}

static int device_rank(VkPhysicalDeviceType t) {
    if (t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 4;
    if (t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 3;
    if (t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 2;
    if (t == VK_PHYSICAL_DEVICE_TYPE_CPU) return 1;
    return 0;
}

GLC_VK_API int glc_vk_ctx_create(int device_index, glc_vk_ctx **out_ctx) {
    if (!out_ctx) return GLC_UNI_ERR_INVALID_ARG;
    *out_ctx = NULL;

    glc_vk_ctx *ctx = (glc_vk_ctx *)calloc(1, sizeof(glc_vk_ctx));
    if (!ctx) return GLC_UNI_ERR_OOM;

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "glc_uni_vulkan";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) {
        free(ctx);
        return GLC_UNI_ERR_INTERNAL;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, NULL);
    if (dev_count == 0u) {
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_INTERNAL;
    }
    VkPhysicalDevice *devs = (VkPhysicalDevice *)calloc(dev_count, sizeof(VkPhysicalDevice));
    if (!devs) {
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_OOM;
    }
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs);

    int chosen = -1;
    int best_rank = -1;
    for (uint32_t i = 0; i < dev_count; ++i) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (device_index >= 0) {
            if ((int)i == device_index) { chosen = (int)i; break; }
        } else {
            int r = device_rank(props.deviceType);
            if (r > best_rank) { best_rank = r; chosen = (int)i; }
        }
    }
    if (chosen < 0) {
        free(devs);
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_INVALID_ARG;
    }
    ctx->phys = devs[chosen];
    free(devs);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->phys, &props);
    snprintf(ctx->info.device_name, sizeof(ctx->info.device_name), "%s", props.deviceName);
    ctx->info.vendor_id = props.vendorID;
    ctx->info.device_type = (uint32_t)props.deviceType;
    ctx->info.api_version = props.apiVersion;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(VkQueueFamilyProperties));
    if (!qfs) { glc_vk_ctx_destroy(ctx); return GLC_UNI_ERR_OOM; }
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qfs);
    int qf_idx = -1;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf_idx = (int)i; break; }
    }
    free(qfs);
    if (qf_idx < 0) { glc_vk_ctx_destroy(ctx); return GLC_UNI_ERR_INTERNAL; }
    ctx->queue_family = (uint32_t)qf_idx;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(ctx->phys, &dci, NULL, &ctx->device) != VK_SUCCESS) {
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_INTERNAL;
    }
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = ctx->queue_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_INTERNAL;
    }

    VkDescriptorPoolSize dps = {0};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 16;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_INTERNAL;
    }

    if (vk_pipe_create(ctx, bw16_gsr64_gemv_spv, sizeof(bw16_gsr64_gemv_spv), 5, 16, &ctx->pipe_bw16) != GLC_UNI_OK ||
        vk_pipe_create(ctx, bw16_huff_gsr64_gemv_spv, sizeof(bw16_huff_gsr64_gemv_spv), 7, 20, &ctx->pipe_bw16_huff) != GLC_UNI_OK ||
        vk_pipe_create(ctx, glc_kv_flash_decode_gqa_spv, sizeof(glc_kv_flash_decode_gqa_spv), 6, 24, &ctx->pipe_kv_gqa) != GLC_UNI_OK ||
        vk_pipe_create(ctx, mixed128_gemv_spv, sizeof(mixed128_gemv_spv), 5, 12, &ctx->pipe_mixed128) != GLC_UNI_OK) {
        glc_vk_ctx_destroy(ctx);
        return GLC_UNI_ERR_INTERNAL;
    }

    *out_ctx = ctx;
    return GLC_UNI_OK;
}

GLC_VK_API void glc_vk_ctx_destroy(glc_vk_ctx *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        vkDeviceWaitIdle(ctx->device);
        vk_pipe_destroy(ctx, &ctx->pipe_bw16);
        vk_pipe_destroy(ctx, &ctx->pipe_bw16_huff);
        vk_pipe_destroy(ctx, &ctx->pipe_kv_gqa);
        vk_pipe_destroy(ctx, &ctx->pipe_mixed128);
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

GLC_VK_API int glc_vk_ctx_device_info(const glc_vk_ctx *ctx, glc_vk_device_info *out_info) {
    if (!ctx || !out_info) return GLC_UNI_ERR_INVALID_ARG;
    *out_info = ctx->info;
    return GLC_UNI_OK;
}

static int readback_f32(glc_vk_ctx *ctx, const glc_vk_buf *b, float *dst, size_t n_floats) {
    void *mapped = NULL;
    if (vkMapMemory(ctx->device, b->mem, 0, b->size, 0, &mapped) != VK_SUCCESS) return GLC_UNI_ERR_INTERNAL;
    memcpy(dst, mapped, n_floats * sizeof(float));
    vkUnmapMemory(ctx->device, b->mem);
    return GLC_UNI_OK;
}

GLC_VK_API int glc_vk_bw16_gsr64_gemv(
    glc_vk_ctx *ctx, const int8_t *z_codes, const uint8_t *cid, const float *scales,
    float delta, const float *x, float *y, uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    if (!ctx || !z_codes || !cid || !scales || !x || !y || (in_features & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;
    glc_vk_buf bufs[5] = {0};
    size_t z_sz = (size_t)out_features * in_features;
    size_t c_sz = (size_t)out_features * (in_features >> 4);
    size_t s_sz = (size_t)out_features * (in_features >> 6) * sizeof(float);
    size_t x_sz = (size_t)batch * in_features * sizeof(float);
    size_t y_sz = (size_t)batch * out_features * sizeof(float);
    int rc = GLC_UNI_OK;
    if ((rc = vk_buf_create(ctx, z_sz, z_codes, z_sz, &bufs[0])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, c_sz, cid, c_sz, &bufs[1])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, s_sz, scales, s_sz, &bufs[2])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, x_sz, x, x_sz, &bufs[3])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, y_sz, NULL, 0, &bufs[4])) == GLC_UNI_OK) {
        struct { uint32_t batch, out_features, in_features; float delta; } pc = { batch, out_features, in_features, delta };
        rc = vk_dispatch_sync(ctx, &ctx->pipe_bw16, bufs, 5, &pc, (out_features + 3u) / 4u, batch, 1);
        if (rc == GLC_UNI_OK) rc = readback_f32(ctx, &bufs[4], y, (size_t)batch * out_features);
    }
    for (int i = 0; i < 5; ++i) vk_buf_destroy(ctx, &bufs[i]);
    return rc;
}

GLC_VK_API int glc_vk_bw16_huff_gsr64_gemv(
    glc_vk_ctx *ctx, const uint8_t *huff_stream, uint32_t stream_len, const uint32_t *grp_bit_off,
    const uint16_t *huff_lut, const uint8_t *cid, const float *scales, float delta,
    const float *x, float *y, uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    if (!ctx || !huff_stream || !grp_bit_off || !huff_lut || !cid || !scales || !x || !y || (in_features & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;
    glc_vk_buf bufs[7] = {0};
    size_t go_sz = (size_t)out_features * (in_features >> 6) * sizeof(uint32_t);
    size_t lut_sz = 4096u * sizeof(uint16_t);
    size_t c_sz = (size_t)out_features * (in_features >> 4);
    size_t s_sz = (size_t)out_features * (in_features >> 6) * sizeof(float);
    size_t x_sz = (size_t)batch * in_features * sizeof(float);
    size_t y_sz = (size_t)batch * out_features * sizeof(float);
    int rc = GLC_UNI_OK;
    if ((rc = vk_buf_create(ctx, stream_len, huff_stream, stream_len, &bufs[0])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, go_sz, grp_bit_off, go_sz, &bufs[1])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, lut_sz, huff_lut, lut_sz, &bufs[2])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, c_sz, cid, c_sz, &bufs[3])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, s_sz, scales, s_sz, &bufs[4])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, x_sz, x, x_sz, &bufs[5])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, y_sz, NULL, 0, &bufs[6])) == GLC_UNI_OK) {
        struct { uint32_t stream_len, batch, out_features, in_features; float delta; } pc = { stream_len, batch, out_features, in_features, delta };
        rc = vk_dispatch_sync(ctx, &ctx->pipe_bw16_huff, bufs, 7, &pc, out_features, batch, 1);
        if (rc == GLC_UNI_OK) rc = readback_f32(ctx, &bufs[6], y, (size_t)batch * out_features);
    }
    for (int i = 0; i < 7; ++i) vk_buf_destroy(ctx, &bufs[i]);
    return rc;
}

GLC_VK_API int glc_vk_kv_flash_decode_gqa(
    glc_vk_ctx *ctx, const float *q, const uint8_t *k_packed, const uint16_t *k_scales_f16,
    const uint8_t *v_packed, const uint16_t *v_scales_f16, float *out,
    uint32_t n_q_heads, uint32_t n_kv_heads, uint32_t seq_len, uint32_t head_dim, uint32_t v_bits, float sm_scale
) {
    if (!ctx || !q || !k_packed || !k_scales_f16 || !v_packed || !v_scales_f16 || !out) return GLC_UNI_ERR_INVALID_ARG;
    if (head_dim == 0u || head_dim > 256u || (head_dim & 31u) != 0u || (v_bits != 4u && v_bits != 2u)) return GLC_UNI_ERR_INVALID_ARG;
    glc_vk_buf bufs[6] = {0};
    size_t q_sz  = (size_t)n_q_heads * head_dim * sizeof(float);
    size_t slots = (size_t)seq_len * n_kv_heads;
    size_t kp_sz = slots * (head_dim >> 1);
    size_t ks_sz = slots * (head_dim >> 5) * sizeof(uint16_t);
    size_t vp_sz = slots * ((v_bits == 4u) ? (head_dim >> 1) : (head_dim >> 2));
    size_t vs_sz = ks_sz;
    int rc = GLC_UNI_OK;
    if ((rc = vk_buf_create(ctx, q_sz, q, q_sz, &bufs[0])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, kp_sz, k_packed, kp_sz, &bufs[1])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, ks_sz, k_scales_f16, ks_sz, &bufs[2])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, vp_sz, v_packed, vp_sz, &bufs[3])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, vs_sz, v_scales_f16, vs_sz, &bufs[4])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, q_sz, NULL, 0, &bufs[5])) == GLC_UNI_OK) {
        struct { uint32_t n_q_heads, n_kv_heads, seq_len, head_dim, v_bits; float sm_scale; } pc = {
            n_q_heads, n_kv_heads, seq_len, head_dim, v_bits, sm_scale
        };
        rc = vk_dispatch_sync(ctx, &ctx->pipe_kv_gqa, bufs, 6, &pc, n_q_heads, 1, 1);
        if (rc == GLC_UNI_OK) rc = readback_f32(ctx, &bufs[5], out, (size_t)n_q_heads * head_dim);
    }
    for (int i = 0; i < 6; ++i) vk_buf_destroy(ctx, &bufs[i]);
    return rc;
}

GLC_VK_API int glc_vk_mixed128_gemv(
    glc_vk_ctx *ctx, const uint8_t *data, size_t data_bytes, const uint8_t *modes, size_t modes_bytes,
    const uint32_t *offsets, const float *x, float *y, uint32_t batch, uint32_t rows, uint32_t cols
) {
    if (!ctx || !data || !modes || !offsets || !x || !y) return GLC_UNI_ERR_INVALID_ARG;
    glc_vk_buf bufs[5] = {0};
    size_t o_sz = (size_t)rows * sizeof(uint32_t);
    size_t x_sz = (size_t)batch * cols * sizeof(float);
    size_t y_sz = (size_t)batch * rows * sizeof(float);
    int rc = GLC_UNI_OK;
    if ((rc = vk_buf_create(ctx, data_bytes, data, data_bytes, &bufs[0])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, modes_bytes, modes, modes_bytes, &bufs[1])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, o_sz, offsets, o_sz, &bufs[2])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, x_sz, x, x_sz, &bufs[3])) == GLC_UNI_OK &&
        (rc = vk_buf_create(ctx, y_sz, NULL, 0, &bufs[4])) == GLC_UNI_OK) {
        struct { uint32_t batch, rows, cols; } pc = { batch, rows, cols };
        rc = vk_dispatch_sync(ctx, &ctx->pipe_mixed128, bufs, 5, &pc, (rows + 3u) / 4u, batch, 1);
        if (rc == GLC_UNI_OK) rc = readback_f32(ctx, &bufs[4], y, (size_t)batch * rows);
    }
    for (int i = 0; i < 5; ++i) vk_buf_destroy(ctx, &bufs[i]);
    return rc;
}
