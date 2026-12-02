#include "glc_mixed128_word.h"
#include "glc_uni_core.h"

/* Layout 0 stores consecutive row-major groups. Layout 1 stores a tile of
 * 64 rows by 128 inputs. Layout 2 has implicit unrestricted groups. */
static int mixed_geometry(uint32_t rows, uint32_t cols, unsigned layout,
                          size_t tile_count, size_t payload_bytes) {
  if (!rows || !cols || cols % 128 || layout > 2)
    return 0;
  uint64_t groups = (uint64_t)rows * (cols / 128);
  if (layout == 2)
    return tile_count == 0 && groups <= SIZE_MAX / 28 &&
           groups * 28 == payload_bytes;
  return groups % 64 == 0 && groups / 64 == tile_count &&
         (layout == 0 || rows % 64 == 0) && payload_bytes <= UINT32_MAX;
}

GLC_UNI_API int glc_mixed128_validate(const uint8_t *data, size_t nbytes,
                                      const uint8_t *modes,
                                      const uint32_t *offsets, size_t tiles,
                                      uint32_t rows, uint32_t cols,
                                      unsigned layout) {
  if (!data || !mixed_geometry(rows, cols, layout, tiles, nbytes) ||
      (layout != 2 && (!modes || !offsets)))
    return GLC_UNI_ERR_INVALID_ARG;
  uint64_t units = layout == 2 ? (uint64_t)rows * (cols / 128) : tiles;
  size_t cursor = 0;
  for (uint64_t t = 0; t < units; ++t) {
    unsigned m = layout == 2 ? 2u : modes[t];
    if (m > 2 || (layout != 2 && offsets[t] != cursor))
      return GLC_UNI_ERR_CORRUPT_STREAM;
    unsigned codes = glc_m128_code_bytes(m);
    unsigned groups = layout == 2 ? 1u : 64u;
    size_t bytes = (codes + 2u) * groups;
    if (bytes > nbytes - cursor)
      return GLC_UNI_ERR_CORRUPT_STREAM;
    for (unsigned g = 0; g < groups; ++g) {
      const uint8_t *v = data + cursor + (codes + 2u) * g;
      unsigned half = v[codes] | ((unsigned)v[codes + 1] << 8);
      if (!half || half >= 0x7c00u)
        return GLC_UNI_ERR_CORRUPT_STREAM;
      if (m == 0) {
        for (unsigned i = 0; i < 8; ++i)
          if (glc_m128_field(v, i * 19u, 19u) >= 331776u)
            return GLC_UNI_ERR_CORRUPT_STREAM;
      } else if (m == 2) {
        for (unsigned i = 0; i < 25; ++i)
          if (v[i] >= 243u)
            return GLC_UNI_ERR_CORRUPT_STREAM;
        if (v[25] >= 27u)
          return GLC_UNI_ERR_CORRUPT_STREAM;
      }
    }
    cursor += bytes;
  }
  return cursor == nbytes ? GLC_UNI_OK : GLC_UNI_ERR_CORRUPT_STREAM;
}

/* Arithmetic entry points require a previously validated immutable descriptor.
 * Guard every span even when called independently of the admission routine. */
static const uint8_t *mixed_group(const uint8_t *data, size_t bytes,
                                  const uint8_t *modes, const uint32_t *offsets,
                                  uint32_t row, uint32_t g, uint32_t per_row,
                                  unsigned layout, unsigned *mode) {
  uint64_t linear = (uint64_t)row * per_row + g;
  uint64_t off;
  if (layout == 2) {
    *mode = 2;
    off = linear * 28u;
  } else {
    uint64_t tile =
        layout == 0 ? linear / 64 : (uint64_t)(row / 64) * per_row + g;
    uint32_t local = layout == 0 ? (uint32_t)(linear % 64) : row % 64;
    *mode = modes[tile];
    if (*mode > 2)
      return NULL;
    off = offsets[tile] + (uint64_t)local * (glc_m128_code_bytes(*mode) + 2u);
  }
  if (off > bytes || glc_m128_code_bytes(*mode) + 2u > bytes - off)
    return NULL;
  return data + off;
}

GLC_UNI_API int glc_mixed128_linear(const uint8_t *data, size_t bytes,
                                    const uint8_t *modes,
                                    const uint32_t *offsets, size_t tiles,
                                    uint32_t rows, uint32_t cols,
                                    unsigned layout, const float *x,
                                    size_t batch, float *out) {
  if (!data || !x || !out ||
      !mixed_geometry(rows, cols, layout, tiles, bytes) ||
      (layout != 2 && (!modes || !offsets)) ||
      batch > SIZE_MAX / sizeof(float) / rows ||
      batch > SIZE_MAX / sizeof(float) / cols)
    return GLC_UNI_ERR_INVALID_ARG;
  for (size_t b = 0; b < batch; ++b) {
    for (uint32_t r = 0; r < rows; ++r) {
      float sum = 0;
      for (uint32_t g = 0; g < cols / 128; ++g) {
        unsigned mode;
        const uint8_t *v = mixed_group(data, bytes, modes, offsets, r, g,
                                       cols / 128, layout, &mode);
        if (!v)
          return GLC_UNI_ERR_CORRUPT_STREAM;
        float scale = glc_m128_scale(v + glc_m128_code_bytes(mode));
        for (unsigned k = 0; k < 128; ++k)
          sum += ((float)glc_m128_trit(v, mode, k) * scale) *
                 x[b * cols + 128u * g + k];
      }
      out[b * rows + r] = sum;
    }
  }
  return GLC_UNI_OK;
}

GLC_UNI_API int glc_mixed128_linear_backward_input(
    const uint8_t *data, size_t bytes, const uint8_t *modes,
    const uint32_t *offsets, size_t tiles, uint32_t rows, uint32_t cols,
    unsigned layout, const float *dy, size_t batch, float *dx) {
  if (!data || !dy || !dx ||
      !mixed_geometry(rows, cols, layout, tiles, bytes) ||
      (layout != 2 && (!modes || !offsets)) ||
      batch > SIZE_MAX / sizeof(float) / rows ||
      batch > SIZE_MAX / sizeof(float) / cols)
    return GLC_UNI_ERR_INVALID_ARG;
  for (size_t b = 0; b < batch; ++b) {
    float *dx_row = dx + b * cols;
    for (uint32_t c = 0; c < cols; ++c)
      dx_row[c] = 0.0f;
    for (uint32_t r = 0; r < rows; ++r) {
      float gyr = dy[b * rows + r];
      if (gyr == 0.0f)
        continue;
      for (uint32_t g = 0; g < cols / 128; ++g) {
        unsigned mode;
        const uint8_t *v = mixed_group(data, bytes, modes, offsets, r, g,
                                       cols / 128, layout, &mode);
        if (!v)
          return GLC_UNI_ERR_CORRUPT_STREAM;
        float scale = glc_m128_scale(v + glc_m128_code_bytes(mode));
        float gs = gyr * scale;
        float *dst = dx_row + 128u * g;
        for (unsigned k = 0; k < 128; ++k)
          dst[k] += (float)glc_m128_trit(v, mode, k) * gs;
      }
    }
  }
  return GLC_UNI_OK;
}

GLC_UNI_API int glc_mixed128_embedding(const uint8_t *data, size_t bytes,
                                       const uint8_t *modes,
                                       const uint32_t *offsets, size_t tiles,
                                       uint32_t rows, uint32_t cols,
                                       unsigned layout, const int64_t *ids,
                                       size_t count, float *out) {
  if (!data || !ids || !out ||
      !mixed_geometry(rows, cols, layout, tiles, bytes) ||
      (layout != 2 && (!modes || !offsets)) ||
      count > SIZE_MAX / sizeof(float) / cols)
    return GLC_UNI_ERR_INVALID_ARG;
  for (size_t i = 0; i < count; ++i) {
    if (ids[i] < 0 || (uint64_t)ids[i] >= rows)
      return GLC_UNI_ERR_INVALID_ARG;
    for (uint32_t g = 0; g < cols / 128; ++g) {
      unsigned mode;
      const uint8_t *v =
          mixed_group(data, bytes, modes, offsets, (uint32_t)ids[i], g,
                      cols / 128, layout, &mode);
      if (!v)
        return GLC_UNI_ERR_CORRUPT_STREAM;
      float scale = glc_m128_scale(v + glc_m128_code_bytes(mode));
      for (unsigned k = 0; k < 128; ++k)
        out[i * cols + 128u * g + k] = (float)glc_m128_trit(v, mode, k) * scale;
    }
  }
  return GLC_UNI_OK;
}
