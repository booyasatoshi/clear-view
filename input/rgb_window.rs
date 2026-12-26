// SPDX-License-Identifier: Apache-2.0
//! Bitwise RGB (HWC interleaved) -> CTHW deinterleave.
//! Each synchronous FFI call owns one nonoverlapping interval of output pixels.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
unsafe fn plane_run(src: *const f32, dst: *mut f32, plane: usize, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return plane_run_avx2(src, dst, plane, len);
    }
    for i in 0..len {
        for channel in 0..3 {
            *dst.add(i + channel * plane) = *src.add(3 * i + channel);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn plane_run_avx2(mut src: *const f32, dst: *mut f32, plane: usize, len: usize) {
    let mut n = 0;
    let ri = _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5);
    let gi = _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6);
    let bi = _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7);
    while n + 8 <= len {
        let x = _mm256_loadu_ps(src);
        let y = _mm256_loadu_ps(src.add(8));
        let z = _mm256_loadu_ps(src.add(16));
        // The three vectors have cyclically shifted RGB phases.
        let r = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(x, y), z);
        let g = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(z, x), y);
        let b = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(y, z), x);
        _mm256_storeu_ps(dst.add(n), _mm256_permutevar8x32_ps(r, ri));
        _mm256_storeu_ps(dst.add(n + plane), _mm256_permutevar8x32_ps(g, gi));
        _mm256_storeu_ps(dst.add(n + plane * 2), _mm256_permutevar8x32_ps(b, bi));
        src = src.add(24);
        n += 8;
    }
    while n < len {
        *dst.add(n) = *src;
        *dst.add(n + plane) = *src.add(1);
        *dst.add(n + plane * 2) = *src.add(2);
        src = src.add(3);
        n += 1;
    }
}

/// # Safety
/// first <= end <= plane. pixels is nonzero, plane is a multiple of pixels,
/// and frames addresses plane/pixels valid pointers. Each frame pointer addresses h*w*3 floats in interleaved RGB order.
/// dst is fresh and addresses 3*plane floats. Frame storage is kept alive by
/// the synchronous Python caller until *all* submitted workers have returned.
#[no_mangle]
pub unsafe extern "C" fn rgb_window(
    frames: *const *const f32,
    dst: *mut f32,
    pixels: usize,
    plane: usize,
    mut first: usize,
    end: usize,
) {
    while first < end {
        let in_frame = first % pixels;
        let src = (*frames.add(first / pixels)).add(in_frame * 3);
        let len = (pixels - in_frame).min(end - first);
        plane_run(src, dst.add(first), plane, len);
        first += len;
    }
}
