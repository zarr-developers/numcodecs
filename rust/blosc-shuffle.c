/* Specialize the generic C-Blosc loops for common NumPy widths so compilers
 * can vectorize them, including on targets without Blosc SIMD dispatch.
 * Keeping the submodule's inline functions preserves partial-block handling. */
#include "shuffle-generic.h"

void blosc_internal_shuffle_generic(size_t width, size_t size,
                                    const uint8_t *src, uint8_t *dst) {
  switch (width) {
    case 2: shuffle_generic_inline(2, 0, size, src, dst); break;
    case 4: shuffle_generic_inline(4, 0, size, src, dst); break;
    case 8: shuffle_generic_inline(8, 0, size, src, dst); break;
    default: shuffle_generic_inline(width, 0, size, src, dst); break;
  }
}

void blosc_internal_unshuffle_generic(size_t width, size_t size,
                                      const uint8_t *src, uint8_t *dst) {
  switch (width) {
    case 2: unshuffle_generic_inline(2, 0, size, src, dst); break;
    case 4: unshuffle_generic_inline(4, 0, size, src, dst); break;
    case 8: unshuffle_generic_inline(8, 0, size, src, dst); break;
    default: unshuffle_generic_inline(width, 0, size, src, dst); break;
  }
}
