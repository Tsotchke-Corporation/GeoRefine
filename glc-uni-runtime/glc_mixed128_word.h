/* GeoRefine group-128 ternary v1. The directory is validated before admission.
 * Little-endian decoding is explicit, including half scales and base-24 words.
 */
#ifndef GLC_MIXED128_WORD_H
#define GLC_MIXED128_WORD_H
#include <stdint.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GLC_WORD_FN static __host__ __device__ inline
#else
#define GLC_WORD_FN static inline
#endif

GLC_WORD_FN unsigned glc_m128_code_bytes(unsigned mode) {
  return mode == 0 ? 19u : mode == 1 ? 20u : 26u;
}

/* Exact half-to-float conversion for admitted finite, positive scales. */
GLC_WORD_FN float glc_m128_scale(const uint8_t *p) {
  unsigned h = (unsigned)p[0] | ((unsigned)p[1] << 8);
  unsigned e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 0)
    return (float)m * (1.0f / 16777216.0f);
  return (float)(1024u + m) * (float)(1u << (e - 1u)) * (1.0f / 16777216.0f);
}

GLC_WORD_FN unsigned glc_m128_field(const uint8_t *p, unsigned start,
                                    unsigned width) {
  unsigned i = start >> 3, shift = start & 7u;
  unsigned value = p[i];
  if (shift + width > 8u)
    value |= (unsigned)p[i + 1] << 8;
  if (shift + width > 16u)
    value |= (unsigned)p[i + 2] << 16;
  if (shift + width > 24u)
    value |= (unsigned)p[i + 3] << 24;
  return (value >> shift) & ((1u << width) - 1u);
}

GLC_WORD_FN int glc_m128_trit(const uint8_t *p, unsigned mode, unsigned k) {
  if (mode == 2) {
    unsigned v = p[k / 5u];
    for (unsigned i = 0; i < k % 5u; ++i)
      v /= 3u;
    return (int)(v % 3u) - 1;
  }
  unsigned quartet = k / 4u, pos = k % 4u;
  if (mode == 1) {
    unsigned word = glc_m128_field(p, 5u * quartet, 5u);
    unsigned zero = word >> 3;
    if (pos == zero)
      return 0;
    return (word & (1u << (pos - (pos > zero)))) ? 1 : -1;
  }
  unsigned rank = glc_m128_field(p, (quartet / 4u) * 19u, 19u);
  for (unsigned i = 0; i < quartet % 4u; ++i)
    rank /= 24u;
  unsigned id = rank % 24u, support = id >> 2;
  unsigned first = support < 3 ? 0u : (support < 5 ? 1u : 2u);
  unsigned second =
      support < 3 ? support + 1u : (support < 5 ? support - 1u : 3u);
  if (pos == first)
    return (id & 1u) ? 1 : -1;
  if (pos == second)
    return (id & 2u) ? 1 : -1;
  return 0;
}
#undef GLC_WORD_FN
#endif
