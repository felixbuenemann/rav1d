#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_uint};
use std::{cmp, ptr};

use bitflags::bitflags;
use libc::ptrdiff_t;

use crate::align::AlignedVec64;
use crate::cpu::CpuFlags;
use crate::disjoint_mut::DisjointMut;
use crate::ffi_safe::FFISafe;
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
use crate::include::common::bitdepth::BPC;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynPixel, LeftPixelRow2px};
use crate::include::common::intops::{apply_sign, iclip};
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
use crate::pic_or_buf::PicOrBuf;
use crate::strided::Strided as _;
use crate::tables::DAV1D_CDEF_DIRECTIONS;
use crate::with_offset::WithOffset;
use crate::wrap_fn_ptr::wrap_fn_ptr;

bitflags! {
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    pub struct CdefEdgeFlags: u32 {
        const HAVE_LEFT = 1 << 0;
        const HAVE_RIGHT = 1 << 1;
        const HAVE_TOP = 1 << 2;
        const HAVE_BOTTOM = 1 << 3;
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn cdef(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    top_ptr: *const DynPixel,
    bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
    _bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
) -> ());

pub type CdefTop<'a> = WithOffset<&'a DisjointMut<AlignedVec64<u8>>>;
pub type CdefBottom<'a> = WithOffset<PicOrBuf<'a, AlignedVec64<u8>>>;

impl cdef::Fn {
    /// CDEF operates entirely on pre-filter data.
    /// If bottom/right edges are present (according to `edges`),
    /// then the pre-filter data is located in `dst`.
    /// However, the edge pixels above `dst` may be post-filter,
    /// so in order to get access to pre-filter top pixels, use `top`.
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow2px<BD::Pixel>; 8],
        top: CdefTop,
        bottom: CdefBottom,
        pri_strength: c_int,
        sec_strength: u8,
        dir: c_int,
        damping: u8,
        edges: CdefEdgeFlags,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        let left = ptr::from_ref(left).cast();
        let top_ptr = top.as_ptr::<BD>().cast();
        let bottom_ptr = bottom.wrapping_as_ptr::<BD>().cast();
        let sec_strength = sec_strength as c_int;
        let damping = damping as c_int;
        let bd = bd.into_c();

        let dst = dst.into_ffi_safe();
        let top = top.into_ffi_safe();
        let bottom = bottom.as_ref().into_ffi_safe();

        // SAFETY: Rust fallback is safe, asm is assumed to do the same.
        unsafe {
            self.get()(
                dst_ptr,
                stride,
                left,
                top_ptr,
                bottom_ptr,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
                bd,
                dst,
                top,
                bottom,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn cdef_dir(
    dst_ptr: *const DynPixel,
    dst_stride: ptrdiff_t,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> c_int);

impl cdef_dir::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        variance: &mut c_uint,
        bd: BD,
    ) -> c_int {
        let dst_ptr = dst.as_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn cdef_find_dir_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, variance, bd, dst) }
    }
}

pub struct Rav1dCdefDSPContext {
    pub dir: cdef_dir::Fn,

    /// 444/luma, 422, 420
    pub fb: [cdef::Fn; 3],
}

#[inline]
pub fn constrain(diff: c_int, threshold: c_int, shift: c_int) -> c_int {
    let adiff = diff.abs();
    apply_sign(
        cmp::min(adiff, cmp::max(0, threshold - (adiff >> shift))),
        diff,
    )
}

const TMP_STRIDE: usize = 12;

#[inline]
pub fn fill(tmp: &mut [i16], w: usize, h: usize) {
    // Use a value that's a large positive number when interpreted as unsigned,
    // and a large negative number when interpreted as signed.
    for y in 0..h {
        tmp[y * TMP_STRIDE..][..w].fill(i16::MIN);
    }
}

#[expect(clippy::eq_op, reason = "easier to reason about")]
fn padding<BD: BitDepth>(
    tmp: &mut [i16; TMP_STRIDE * TMP_STRIDE],
    src: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
    w: usize,
    h: usize,
    edges: CdefEdgeFlags,
) {
    let top = top - 2_usize;
    let bottom = bottom - 2_usize;
    let stride = src.pixel_stride::<BD>();

    // Fill extended input buffer.
    let mut x_start = 2 - 2;
    let mut x_end = w + 2 + 2;
    let mut y_start = 2 - 2;
    let mut y_end = h + 2 + 2;
    if !edges.contains(CdefEdgeFlags::HAVE_TOP) {
        fill(tmp, w + 4, 2);
        y_start += 2;
    }
    if !edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
        fill(&mut tmp[(h + 2) * TMP_STRIDE..], w + 4, 2);
        y_end -= 2;
    }
    if !edges.contains(CdefEdgeFlags::HAVE_LEFT) {
        fill(&mut tmp[y_start * TMP_STRIDE..], 2, y_end - y_start);
        x_start += 2;
    }
    if !edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
        fill(&mut tmp[y_start * TMP_STRIDE + w + 2..], 2, y_end - y_start);
        x_end -= 2;
    }

    for (i, y) in (y_start..2).enumerate() {
        let top = top + i as isize * stride;
        let top = top.data.slice_as::<_, BD::Pixel>((top.offset.., ..x_end));
        for x in x_start..x_end {
            tmp[x + y * TMP_STRIDE] = top[x].as_::<i16>();
        }
    }
    for y in 0..h {
        for x in x_start..2 {
            tmp[x + (y + 2) * TMP_STRIDE] = left[y][x].as_::<i16>();
        }
    }
    for y in 0..h {
        let tmp = &mut tmp[(y + 2) * TMP_STRIDE..];
        let src = src + (y as isize * stride);
        let src = &*src.slice::<BD>(x_end - 2);
        for x in 2..x_end {
            tmp[x] = src[x - 2].as_::<i16>();
        }
    }
    for (i, y) in (h + 2..y_end).enumerate() {
        let tmp = &mut tmp[y * TMP_STRIDE..];
        let bottom = bottom + i as isize * stride;
        // This is a fallback `fn`, so perf is not as important here, so an extra branch
        // here should be okay.
        let bottom = match bottom.data {
            PicOrBuf::Pic(pic) => &*pic.slice::<BD, _>((bottom.offset.., ..x_end)),
            PicOrBuf::Buf(buf) => &*buf.slice_as((bottom.offset.., ..x_end)),
        };
        for x in x_start..x_end {
            tmp[x] = bottom[x].as_::<i16>();
        }
    }
}

#[inline(never)]
fn cdef_filter_block_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    w: usize,
    h: usize,
    edges: CdefEdgeFlags,
    bd: BD,
) {
    let dir = dir as usize;
    let cdef_dirs = &DAV1D_CDEF_DIRECTIONS[dir..];

    assert!((w == 4 || w == 8) && (h == 4 || h == 8));
    let mut tmp = [0; TMP_STRIDE * TMP_STRIDE]; // `12 * 12` is the maximum value of `TMP_STRIDE * (h + 4)`.

    padding::<BD>(&mut tmp, dst, left, top, bottom, w, h, edges);

    let tmp = tmp;
    let tmp_offset = 2 * TMP_STRIDE + 2;
    let tmp_index = |x: usize, offset: isize| (x + tmp_offset).wrapping_add_signed(offset);

    let dst = |y| {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        dst.slice_mut::<BD>(w)
    };

    if pri_strength != 0 {
        let bitdepth_min_8 = bd.bitdepth() - 8;
        let pri_tap = 4 - (pri_strength >> bitdepth_min_8 & 1);
        let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int);
        if sec_strength != 0 {
            let sec_shift = damping - sec_strength.ilog2() as c_int;
            for y in 0..h {
                let tmp = &tmp[y * TMP_STRIDE..];
                let dst = &mut *dst(y);
                for x in 0..w {
                    let px = dst[x].as_::<c_int>();
                    let mut sum = 0;
                    let mut max = px;
                    let mut min = px;
                    let mut pri_tap_k = pri_tap;
                    for k in 0..2 {
                        let off1 = cdef_dirs[2][k] as isize; // dir
                        let p0 = tmp[tmp_index(x, off1)] as c_int;
                        let p1 = tmp[tmp_index(x, -off1)] as c_int;
                        sum += pri_tap_k * constrain(p0 - px, pri_strength, pri_shift);
                        sum += pri_tap_k * constrain(p1 - px, pri_strength, pri_shift);
                        // If `pri_tap_k == 4`, then it becomes 2, else it remains 3.
                        pri_tap_k = pri_tap_k & 3 | 2;
                        min = cmp::min(p0 as c_uint, min as c_uint) as c_int;
                        max = cmp::max(p0, max);
                        min = cmp::min(p1 as c_uint, min as c_uint) as c_int;
                        max = cmp::max(p1, max);
                        let off2 = cdef_dirs[4][k] as isize;
                        let off3 = cdef_dirs[0][k] as isize;
                        let s0 = tmp[tmp_index(x, off2)] as c_int;
                        let s1 = tmp[tmp_index(x, -off2)] as c_int;
                        let s2 = tmp[tmp_index(x, off3)] as c_int;
                        let s3 = tmp[tmp_index(x, -off3)] as c_int;
                        // `sec_tap` starts at 2 and becomes 1.
                        let sec_tap = 2 - k as c_int;
                        sum += sec_tap * constrain(s0 - px, sec_strength, sec_shift);
                        sum += sec_tap * constrain(s1 - px, sec_strength, sec_shift);
                        sum += sec_tap * constrain(s2 - px, sec_strength, sec_shift);
                        sum += sec_tap * constrain(s3 - px, sec_strength, sec_shift);
                        min = cmp::min(s0 as c_uint, min as c_uint) as c_int;
                        max = cmp::max(s0, max);
                        min = cmp::min(s1 as c_uint, min as c_uint) as c_int;
                        max = cmp::max(s1, max);
                        min = cmp::min(s2 as c_uint, min as c_uint) as c_int;
                        max = cmp::max(s2, max);
                        min = cmp::min(s3 as c_uint, min as c_uint) as c_int;
                        max = cmp::max(s3, max);
                    }
                    dst[x] = iclip(px + (sum - (sum < 0) as c_int + 8 >> 4), min, max)
                        .as_::<BD::Pixel>();
                }
            }
        } else {
            // pri_strength only
            for y in 0..h {
                let tmp = &tmp[y * TMP_STRIDE..];
                let dst = &mut *dst(y);
                for x in 0..w {
                    let px = dst[x].as_::<c_int>();
                    let mut sum = 0;
                    let mut pri_tap_k = pri_tap;
                    for k in 0..2 {
                        let off = cdef_dirs[2][k] as isize;
                        let p0 = tmp[tmp_index(x, off)] as c_int;
                        let p1 = tmp[tmp_index(x, -off)] as c_int;
                        sum += pri_tap_k * constrain(p0 - px, pri_strength, pri_shift);
                        sum += pri_tap_k * constrain(p1 - px, pri_strength, pri_shift);
                        pri_tap_k = pri_tap_k & 3 | 2;
                    }
                    dst[x] = (px + (sum - (sum < 0) as c_int + 8 >> 4)).as_::<BD::Pixel>();
                }
            }
        }
    } else {
        // sec_strength only
        let sec_shift = damping - sec_strength.ilog2() as c_int;
        for y in 0..h {
            let tmp = &tmp[y * TMP_STRIDE..];
            let dst = &mut *dst(y);
            for x in 0..w {
                let px = dst[x].as_::<c_int>();
                let mut sum = 0;
                for k in 0..2 {
                    let off1 = cdef_dirs[4][k] as isize;
                    let off2 = cdef_dirs[0][k] as isize;
                    let s0 = tmp[tmp_index(x, off1)] as c_int;
                    let s1 = tmp[tmp_index(x, -off1)] as c_int;
                    let s2 = tmp[tmp_index(x, off2)] as c_int;
                    let s3 = tmp[tmp_index(x, -off2)] as c_int;
                    let sec_tap = 2 - k as c_int;
                    sum += sec_tap * constrain(s0 - px, sec_strength, sec_shift);
                    sum += sec_tap * constrain(s1 - px, sec_strength, sec_shift);
                    sum += sec_tap * constrain(s2 - px, sec_strength, sec_shift);
                    sum += sec_tap * constrain(s3 - px, sec_strength, sec_shift);
                }
                dst[x] = (px + (sum - (sum < 0) as c_int + 8 >> 4)).as_::<BD::Pixel>();
            }
        }
    };
}

/// # Safety
///
/// Must be called by [`cdef::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn cdef_filter_block_c_erased<BD: BitDepth, const W: usize, const H: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
    bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };

    // SAFETY: Reverse of cast in `cdef::Fn::call`.
    let left = unsafe { &*left.cast() };

    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let top = unsafe { FFISafe::from_with_offset(top) };

    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let bottom = unsafe { FFISafe::from_with_offset(bottom) };

    let bd = BD::from_c(bitdepth_max);
    cdef_filter_block_rust(
        dst,
        left,
        top,
        bottom.map(|bot| *bot),
        pri_strength,
        sec_strength,
        dir,
        damping,
        W,
        H,
        edges,
        bd,
    )
}

/// # Safety
///
/// Must be called by [`cdef_dir::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn cdef_find_dir_c_erased<BD: BitDepth>(
    _img_ptr: *const DynPixel,
    _stride: ptrdiff_t,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    img: FFISafeRav1dPictureDataComponentOffset,
) -> c_int {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef_dir::Fn::call`.
    let img = unsafe { FFISafe::from_with_offset(img) };
    let bd = BD::from_c(bitdepth_max);
    cdef_find_dir_rust(img, variance, bd)
}

fn cdef_find_dir_rust<BD: BitDepth>(
    img: Rav1dPictureDataComponentOffset,
    variance: &mut c_uint,
    bd: BD,
) -> c_int {
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let mut partial_sum_hv = [[0; 8]; 2];
    let mut partial_sum_diag = [[0; 15]; 2];
    let mut partial_sum_alt = [[0; 11]; 4];

    let (w, h) = (8, 8);
    for y in 0..h {
        let img = img + (y as isize * img.pixel_stride::<BD>());
        let img = &*img.slice::<BD>(w);
        for x in 0..w {
            let px = (img[x].as_::<c_int>() >> bitdepth_min_8) - 128;

            partial_sum_diag[0][y + x] += px;
            partial_sum_alt[0][y + (x >> 1)] += px;
            partial_sum_hv[0][y] += px;
            partial_sum_alt[1][3 + y - (x >> 1)] += px;
            partial_sum_diag[1][7 + y - x] += px;
            partial_sum_alt[2][3 - (y >> 1) + x] += px;
            partial_sum_hv[1][x] += px;
            partial_sum_alt[3][(y >> 1) + x] += px;
        }
    }

    cdef_find_dir_from_partial_sums(partial_sum_hv, partial_sum_diag, partial_sum_alt, variance)
}

fn cdef_find_dir_from_partial_sums(
    partial_sum_hv: [[c_int; 8]; 2],
    partial_sum_diag: [[c_int; 15]; 2],
    partial_sum_alt: [[c_int; 11]; 4],
    variance: &mut c_uint,
) -> c_int {
    let mut cost = [0; 8];
    for n in 0..8 {
        cost[2] += (partial_sum_hv[0][n] * partial_sum_hv[0][n]) as c_uint;
        cost[6] += (partial_sum_hv[1][n] * partial_sum_hv[1][n]) as c_uint;
    }
    cost[2] *= 105;
    cost[6] *= 105;

    static DIV_TABLE: [u16; 7] = [840, 420, 280, 210, 168, 140, 120];
    for n in 0..7 {
        let d = DIV_TABLE[n] as c_int;
        cost[0] += ((partial_sum_diag[0][n] * partial_sum_diag[0][n]
            + partial_sum_diag[0][14 - n] * partial_sum_diag[0][14 - n])
            * d) as c_uint;
        cost[4] += ((partial_sum_diag[1][n] * partial_sum_diag[1][n]
            + partial_sum_diag[1][14 - n] * partial_sum_diag[1][14 - n])
            * d) as c_uint;
    }
    cost[0] += (partial_sum_diag[0][7] * partial_sum_diag[0][7] * 105) as c_uint;
    cost[4] += (partial_sum_diag[1][7] * partial_sum_diag[1][7] * 105) as c_uint;

    for n in 0..4 {
        let cost_ptr = &mut cost[n * 2 + 1];
        for m in 0..5 {
            *cost_ptr += (partial_sum_alt[n][3 + m] * partial_sum_alt[n][3 + m]) as c_uint;
        }
        *cost_ptr *= 105;
        for m in 0..3 {
            let d = DIV_TABLE[2 * m + 1] as c_int;
            *cost_ptr += ((partial_sum_alt[n][m] * partial_sum_alt[n][m]
                + partial_sum_alt[n][10 - m] * partial_sum_alt[n][10 - m])
                * d) as c_uint;
        }
    }

    let mut best_dir = 0;
    let mut best_cost = cost[0];
    for n in 0..8 {
        if cost[n] > best_cost {
            best_cost = cost[n];
            best_dir = n;
        }
    }

    *variance = (best_cost - cost[best_dir ^ 4]) >> 10;
    best_dir as c_int
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod sse2 {
    use super::*;
    use crate::x86_intrinsics::{
        __m128i, _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi32,
        _mm_cmpgt_epi16, _mm_cmpgt_epi32, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_hadd_epi16,
        _mm_hadd_epi32, _mm_load_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16,
        _mm_max_epi16, _mm_min_epi16, _mm_movemask_epi8, _mm_mulhi_epu16, _mm_mullo_epi16,
        _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_sad_epu8, _mm_set1_epi16,
        _mm_set1_epi32, _mm_setr_epi16, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi32,
        _mm_shuffle_epi8, _mm_shufflelo_epi16, _mm_slli_epi16, _mm_slli_epi32, _mm_slli_si128,
        _mm_sra_epi16, _mm_srai_epi16, _mm_srai_epi32, _mm_srli_si128,
        _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi32, _mm_unpackhi_epi16,
        _mm_unpackhi_epi32, _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
        _mm_unpacklo_epi64, _mm_unpacklo_epi8, _mm_xor_si128,
    };

    // `MULLD` in cdef_sse.asm's SSSE3 implementation: the duplicated 16-bit
    // factors turn `pmulhuw; pmullw; pslld 16; paddd` into four packed i32
    // multiplications without requiring SSE4.1's `pmulld`.
    #[target_feature(enable = "ssse3")]
    unsafe fn mulld_ssse3(value: __m128i, factors: __m128i) -> __m128i {
        let high = _mm_mulhi_epu16(value, factors);
        let low = _mm_mullo_epi16(value, factors);
        _mm_add_epi32(low, _mm_slli_epi32::<16>(high))
    }
    #[target_feature(enable = "sse2")]
    unsafe fn constrain_4_sse2(
        px: __m128i,
        neighbor: __m128i,
        threshold: c_int,
        shift: c_int,
    ) -> __m128i {
        let diff = _mm_sub_epi16(neighbor, px);
        let sign = _mm_srai_epi16::<15>(diff);
        let abs = _mm_sub_epi16(_mm_xor_si128(diff, sign), sign);
        let limit = _mm_max_epi16(
            _mm_sub_epi16(
                _mm_set1_epi16(threshold as i16),
                _mm_sra_epi16(abs, _mm_cvtsi32_si128(shift)),
            ),
            _mm_setzero_si128(),
        );
        let constrained = _mm_min_epi16(abs, limit);
        _mm_sub_epi16(_mm_xor_si128(constrained, sign), sign)
    }

    #[target_feature(enable = "sse2")]
    unsafe fn widen_4_sse2(values: __m128i) -> __m128i {
        _mm_unpacklo_epi16(values, _mm_srai_epi16::<15>(values))
    }

    #[target_feature(enable = "sse2")]
    unsafe fn mul_small_4_sse2(values: __m128i, multiplier: c_int) -> __m128i {
        match multiplier {
            1 => values,
            2 => _mm_add_epi32(values, values),
            3 => _mm_add_epi32(_mm_add_epi32(values, values), values),
            4 => {
                let doubled = _mm_add_epi32(values, values);
                _mm_add_epi32(doubled, doubled)
            }
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn min_unsigned_4_sse2(current: __m128i, candidate: __m128i) -> __m128i {
        // The padding sentinel is `i16::MIN`. The scalar implementation compares its
        // minimum as an unsigned value, thereby excluding that sentinel from the clamp.
        let sentinel = _mm_cmpgt_epi16(_mm_setzero_si128(), candidate);
        let candidate = _mm_or_si128(
            _mm_andnot_si128(sentinel, candidate),
            _mm_and_si128(sentinel, _mm_set1_epi16(i16::MAX)),
        );
        _mm_min_epi16(current, candidate)
    }

    /// # Safety
    ///
    /// Must be called by [`cdef::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn cdef_filter_sse2_erased<
        BD: BitDepth,
        const W: usize,
        const H: usize,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const [LeftPixelRow2px<DynPixel>; 8],
        _top_ptr: *const DynPixel,
        _bottom_ptr: *const DynPixel,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
        edges: CdefEdgeFlags,
        bitdepth_max: c_int,
        dst: FFISafeRav1dPictureDataComponentOffset,
        top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
        bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
    ) {
        // SAFETY: Was passed through `cdef::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: Reverse of cast in `cdef::Fn::call`.
        let left = unsafe { &*left.cast::<[LeftPixelRow2px<BD::Pixel>; 8]>() };
        // SAFETY: Was passed through `cdef::Fn::call`.
        let top = unsafe { FFISafe::from_with_offset(top) };
        // SAFETY: Was passed through `cdef::Fn::call`.
        let bottom = unsafe { FFISafe::from_with_offset(bottom) };
        let bd = BD::from_c(bitdepth_max);
        let mut tmp = [0i16; TMP_STRIDE * TMP_STRIDE];
        padding::<BD>(
            &mut tmp,
            dst,
            left,
            top,
            bottom.map(|bottom| *bottom),
            W,
            H,
            edges,
        );

        let dirs = &DAV1D_CDEF_DIRECTIONS[dir as usize..];
        let tmp_offset = 2 * TMP_STRIDE + 2;
        for y in 0..H {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            for x in (0..W).step_by(4) {
                // SAFETY: CDEF blocks have a width divisible by four and this processes one
                // four-pixel group at a time.
                let px = if matches!(BD::BPC, BPC::BPC8) {
                    let bytes =
                        unsafe { _mm_cvtsi32_si128(ptr::read_unaligned(row.add(x).cast())) };
                    _mm_unpacklo_epi8(bytes, _mm_setzero_si128())
                } else {
                    unsafe { _mm_loadl_epi64(row.add(x).cast::<__m128i>()) }
                };
                let mut sum = _mm_setzero_si128();
                let mut min = px;
                let mut max = px;
                let load_neighbor = |offset: isize| unsafe {
                    _mm_loadl_epi64(
                        tmp.as_ptr()
                            .add((y * TMP_STRIDE + tmp_offset + x).wrapping_add_signed(offset))
                            .cast::<__m128i>(),
                    )
                };
                let mut add_constrained =
                    |neighbor: __m128i, strength: c_int, shift: c_int, tap: c_int| {
                        let constrained =
                            unsafe { constrain_4_sse2(px, neighbor, strength, shift) };
                        let constrained = unsafe { widen_4_sse2(constrained) };
                        sum = _mm_add_epi32(sum, unsafe { mul_small_4_sse2(constrained, tap) });
                    };

                if pri_strength != 0 {
                    let bitdepth_min_8 = bd.bitdepth() - 8;
                    let pri_tap = 4 - (pri_strength >> bitdepth_min_8 & 1);
                    let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int);
                    for k in 0..2 {
                        let tap = if k == 0 { pri_tap } else { pri_tap & 3 | 2 };
                        let off = dirs[2][k] as isize;
                        let p0 = load_neighbor(off);
                        let p1 = load_neighbor(-off);
                        add_constrained(p0, pri_strength, pri_shift, tap);
                        add_constrained(p1, pri_strength, pri_shift, tap);
                        if sec_strength != 0 {
                            min = unsafe { min_unsigned_4_sse2(min, p0) };
                            min = unsafe { min_unsigned_4_sse2(min, p1) };
                            max = _mm_max_epi16(max, _mm_max_epi16(p0, p1));
                            let sec_tap = 2 - k as c_int;
                            for off in [dirs[4][k], -dirs[4][k], dirs[0][k], -dirs[0][k]] {
                                let neighbor = load_neighbor(off as isize);
                                add_constrained(
                                    neighbor,
                                    sec_strength,
                                    damping - sec_strength.ilog2() as c_int,
                                    sec_tap,
                                );
                                min = unsafe { min_unsigned_4_sse2(min, neighbor) };
                                max = _mm_max_epi16(max, neighbor);
                            }
                        }
                    }
                } else {
                    let sec_shift = damping - sec_strength.ilog2() as c_int;
                    for k in 0..2 {
                        let sec_tap = 2 - k as c_int;
                        for off in [dirs[4][k], -dirs[4][k], dirs[0][k], -dirs[0][k]] {
                            add_constrained(
                                load_neighbor(off as isize),
                                sec_strength,
                                sec_shift,
                                sec_tap,
                            );
                        }
                    }
                }

                let sign = _mm_cmpgt_epi32(_mm_setzero_si128(), sum);
                let delta = _mm_srai_epi32::<4>(_mm_sub_epi32(
                    _mm_add_epi32(sum, _mm_set1_epi32(8)),
                    _mm_and_si128(sign, _mm_set1_epi32(1)),
                ));
                let mut output = _mm_packs_epi32(
                    _mm_add_epi32(unsafe { widen_4_sse2(px) }, delta),
                    _mm_setzero_si128(),
                );
                if pri_strength != 0 && sec_strength != 0 {
                    output = _mm_min_epi16(_mm_max_epi16(output, min), max);
                }
                // SAFETY: This four-pixel group is within the current CDEF row.
                if matches!(BD::BPC, BPC::BPC8) {
                    let output = _mm_packus_epi16(output, _mm_setzero_si128());
                    unsafe { ptr::write_unaligned(row.add(x).cast(), _mm_cvtsi128_si32(output)) };
                } else {
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), output) };
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`cdef_dir::Fn::call`]. This is a direct register
    /// translation of `CDEF_DIR` for the SSSE3 target in cdef_sse.asm.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn cdef_find_dir_ssse3_erased<BD: BitDepth>(
        _img_ptr: *const DynPixel,
        _stride: ptrdiff_t,
        variance: &mut c_uint,
        bitdepth_max: c_int,
        img: FFISafeRav1dPictureDataComponentOffset,
    ) -> c_int {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef_dir::Fn::call`.
        let img = unsafe { FFISafe::from_with_offset(img) };
        let row = |y: isize| (img + (y * img.pixel_stride::<BD>())).as_ptr::<BD>();
        let zero = _mm_setzero_si128();

        // The source preparation is exactly the 8-bit `movq`/`movhps` path,
        // or the high-bit-depth `pmulhuw`/`packuswb` path which joins it at
        // `.main` in cdef16_sse.asm.
        let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5, mut m6, mut m7, mut m9) =
            if matches!(BD::BPC, BPC::BPC8) {
                let r01 = _mm_unpacklo_epi64(
                    unsafe { _mm_loadl_epi64(row(0).cast::<__m128i>()) },
                    unsafe { _mm_loadl_epi64(row(1).cast::<__m128i>()) },
                );
                let r23 = _mm_unpacklo_epi64(
                    unsafe { _mm_loadl_epi64(row(2).cast::<__m128i>()) },
                    unsafe { _mm_loadl_epi64(row(3).cast::<__m128i>()) },
                );
                let r45 = _mm_unpacklo_epi64(
                    unsafe { _mm_loadl_epi64(row(4).cast::<__m128i>()) },
                    unsafe { _mm_loadl_epi64(row(5).cast::<__m128i>()) },
                );
                let r67 = _mm_unpacklo_epi64(
                    unsafe { _mm_loadl_epi64(row(6).cast::<__m128i>()) },
                    unsafe { _mm_loadl_epi64(row(7).cast::<__m128i>()) },
                );
                let s01 = _mm_packs_epi32(_mm_sad_epu8(r01, zero), _mm_sad_epu8(r23, zero));
                let s45 = _mm_packs_epi32(_mm_sad_epu8(r45, zero), _mm_sad_epu8(r67, zero));
                (
                    _mm_unpacklo_epi8(r01, zero),
                    _mm_unpackhi_epi8(r01, zero),
                    _mm_unpacklo_epi8(r23, zero),
                    _mm_unpackhi_epi8(r23, zero),
                    _mm_unpacklo_epi8(r45, zero),
                    _mm_unpackhi_epi8(r45, zero),
                    _mm_unpacklo_epi8(r67, zero),
                    _mm_unpackhi_epi8(r67, zero),
                    _mm_packs_epi32(s01, s45),
                )
            } else {
                let scale = _mm_set1_epi16(if bitdepth_max >> 11 == 0 { 0x4000 } else { 0x1000 });
                let r0 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(0).cast()) }, scale);
                let r1 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(1).cast()) }, scale);
                let r2 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(2).cast()) }, scale);
                let r3 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(3).cast()) }, scale);
                let r4 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(4).cast()) }, scale);
                let r5 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(5).cast()) }, scale);
                let r6 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(6).cast()) }, scale);
                let r7 = _mm_mulhi_epu16(unsafe { _mm_load_si128(row(7).cast()) }, scale);
                let s01 = _mm_packs_epi32(
                    _mm_sad_epu8(_mm_packus_epi16(r0, r1), zero),
                    _mm_sad_epu8(_mm_packus_epi16(r2, r3), zero),
                );
                let s45 = _mm_packs_epi32(
                    _mm_sad_epu8(_mm_packus_epi16(r4, r5), zero),
                    _mm_sad_epu8(_mm_packus_epi16(r6, r7), zero),
                );
                (r0, r1, r2, r3, r4, r5, r6, r7, _mm_packs_epi32(s01, s45))
            };

        let center = _mm_set1_epi16(128);
        m0 = _mm_sub_epi16(m0, center);
        m1 = _mm_sub_epi16(m1, center);
        m2 = _mm_sub_epi16(m2, center);
        m3 = _mm_sub_epi16(m3, center);
        m4 = _mm_sub_epi16(m4, center);
        m5 = _mm_sub_epi16(m5, center);
        m6 = _mm_sub_epi16(m6, center);
        m7 = _mm_sub_epi16(m7, center);
        m9 = _mm_sub_epi16(m9, _mm_slli_epi16::<3>(center));
        let mut m11: __m128i;
        let mut m12: __m128i;
        let mut m13: __m128i;
        let mut m14: __m128i;
        let mut m15: __m128i;

        let mut m8 = _mm_add_epi16(m0, m1);
        let mut m10 = _mm_add_epi16(m2, m3);
        m8 = _mm_add_epi16(m8, m4);
        m10 = _mm_add_epi16(m10, m5);
        m8 = _mm_add_epi16(m8, m6);
        m10 = _mm_add_epi16(m10, m7);
        m8 = _mm_add_epi16(m8, m10);
        m8 = _mm_madd_epi16(m8, m8);
        m9 = _mm_madd_epi16(m9, m9);
        m9 = _mm_hadd_epi32(m9, m8);
        std::mem::swap(&mut m8, &mut m9);
        m8 = unsafe { mulld_ssse3(m8, _mm_setr_epi16(105, 105, 105, 105, 105, 105, 105, 105)) };

        m9 = _mm_add_epi16(_mm_slli_si128::<2>(m1), m0);
        m10 = _mm_add_epi16(_mm_srli_si128::<14>(m1), _mm_srli_si128::<12>(m2));
        m11 = _mm_add_epi16(_mm_slli_si128::<4>(m2), _mm_slli_si128::<6>(m3));
        m10 = _mm_add_epi16(m10, _mm_srli_si128::<10>(m3));
        m9 = _mm_add_epi16(m9, m11);
        m11 = _mm_slli_si128::<8>(m4);
        m12 = _mm_srli_si128::<8>(m4);
        m13 = _mm_slli_si128::<10>(m5);
        m14 = _mm_srli_si128::<6>(m5);
        m9 = _mm_add_epi16(m9, m11);
        m10 = _mm_add_epi16(m10, m12);
        m9 = _mm_add_epi16(m9, m13);
        m10 = _mm_add_epi16(m10, m14);
        m11 = _mm_slli_si128::<12>(m6);
        m12 = _mm_srli_si128::<4>(m6);
        m13 = _mm_slli_si128::<14>(m7);
        m14 = _mm_srli_si128::<2>(m7);
        m9 = _mm_add_epi16(m9, m11);
        m10 = _mm_add_epi16(m10, m12);
        m9 = _mm_add_epi16(m9, m13);
        m10 = _mm_add_epi16(m10, m14);
        m10 = _mm_shuffle_epi8(m10, _mm_setr_epi8(12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15));
        m11 = _mm_madd_epi16(_mm_unpackhi_epi16(m9, m10), _mm_unpackhi_epi16(m9, m10));
        m9 = _mm_madd_epi16(_mm_unpacklo_epi16(m9, m10), _mm_unpacklo_epi16(m9, m10));
        m11 = unsafe { mulld_ssse3(m11, _mm_setr_epi16(168, 168, 140, 140, 120, 120, 105, 105)) };
        m9 = unsafe { mulld_ssse3(m9, _mm_setr_epi16(840, 840, 420, 420, 280, 280, 210, 210)) };
        m9 = _mm_add_epi32(m9, m11);

        m10 = _mm_add_epi16(_mm_slli_si128::<14>(m0), _mm_slli_si128::<12>(m1));
        m11 = _mm_add_epi16(_mm_srli_si128::<2>(m0), _mm_srli_si128::<4>(m1));
        m10 = _mm_add_epi16(m10, _mm_slli_si128::<10>(m2));
        m11 = _mm_add_epi16(m11, _mm_srli_si128::<6>(m2));
        m12 = _mm_slli_si128::<8>(m3);
        m13 = _mm_srli_si128::<8>(m3);
        m14 = _mm_slli_si128::<6>(m4);
        m15 = _mm_srli_si128::<10>(m4);
        m10 = _mm_add_epi16(m10, m12);
        m11 = _mm_add_epi16(m11, m13);
        m10 = _mm_add_epi16(m10, m14);
        m11 = _mm_add_epi16(m11, m15);
        m12 = _mm_slli_si128::<4>(m5);
        m13 = _mm_srli_si128::<12>(m5);
        m14 = _mm_slli_si128::<2>(m6);
        m15 = _mm_srli_si128::<14>(m6);
        m10 = _mm_add_epi16(m10, m12);
        m11 = _mm_add_epi16(m11, m13);
        m10 = _mm_add_epi16(m10, m14);
        m11 = _mm_add_epi16(m11, m15);
        m10 = _mm_add_epi16(m10, m7);
        m11 = _mm_shuffle_epi8(m11, _mm_setr_epi8(12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15));
        m12 = _mm_madd_epi16(_mm_unpackhi_epi16(m10, m11), _mm_unpackhi_epi16(m10, m11));
        m10 = _mm_madd_epi16(_mm_unpacklo_epi16(m10, m11), _mm_unpacklo_epi16(m10, m11));
        m12 = unsafe { mulld_ssse3(m12, _mm_setr_epi16(168, 168, 140, 140, 120, 120, 105, 105)) };
        m10 = unsafe { mulld_ssse3(m10, _mm_setr_epi16(840, 840, 420, 420, 280, 280, 210, 210)) };
        m10 = _mm_add_epi32(m10, m12);
        m9 = _mm_hadd_epi32(m9, m10);

        m10 = _mm_add_epi16(m0, m1);
        m11 = _mm_add_epi16(m2, m3);
        m12 = _mm_add_epi16(m4, m5);
        m13 = _mm_add_epi16(m6, m7);
        m0 = _mm_hadd_epi16(m0, m4);
        m1 = _mm_hadd_epi16(m1, m5);
        m2 = _mm_hadd_epi16(m2, m6);
        m3 = _mm_hadd_epi16(m3, m7);

        m4 = _mm_slli_si128::<2>(m11);
        m5 = _mm_srli_si128::<14>(m11);
        m6 = _mm_slli_si128::<4>(m12);
        m7 = _mm_srli_si128::<12>(m12);
        m14 = _mm_slli_si128::<6>(m13);
        m15 = _mm_srli_si128::<10>(m13);
        m4 = _mm_add_epi16(m4, m10);
        m5 = _mm_add_epi16(m5, m7);
        m4 = _mm_add_epi16(m4, m6);
        m5 = _mm_add_epi16(m5, m15);
        m4 = _mm_add_epi16(m4, m14);
        m6 = _mm_shufflelo_epi16::<0xc6>(m7);
        m5 = _mm_madd_epi16(_mm_unpackhi_epi16(m4, m5), _mm_unpackhi_epi16(m4, m5));
        m4 = _mm_madd_epi16(_mm_unpacklo_epi16(m4, m6), _mm_unpacklo_epi16(m4, m6));
        m5 = unsafe { mulld_ssse3(m5, _mm_setr_epi16(105, 105, 105, 105, 105, 105, 105, 105)) };
        m4 = unsafe { mulld_ssse3(m4, _mm_setr_epi16(420, 420, 210, 210, 140, 140, 105, 105)) };
        m4 = _mm_add_epi32(m4, m5);

        m5 = _mm_add_epi16(_mm_slli_si128::<6>(m10), _mm_slli_si128::<4>(m11));
        m6 = _mm_add_epi16(_mm_srli_si128::<10>(m10), _mm_srli_si128::<12>(m11));
        m5 = _mm_add_epi16(m5, _mm_slli_si128::<2>(m12));
        m6 = _mm_add_epi16(m6, _mm_srli_si128::<14>(m12));
        m5 = _mm_add_epi16(m5, m13);
        m7 = _mm_shufflelo_epi16::<0xc6>(m6);
        m6 = _mm_madd_epi16(_mm_unpackhi_epi16(m5, m6), _mm_unpackhi_epi16(m5, m6));
        m5 = _mm_madd_epi16(_mm_unpacklo_epi16(m5, m7), _mm_unpacklo_epi16(m5, m7));
        m6 = unsafe { mulld_ssse3(m6, _mm_setr_epi16(105, 105, 105, 105, 105, 105, 105, 105)) };
        m5 = unsafe { mulld_ssse3(m5, _mm_setr_epi16(420, 420, 210, 210, 140, 140, 105, 105)) };
        m5 = _mm_add_epi32(m5, m6);

        m6 = _mm_add_epi16(_mm_slli_si128::<2>(m1), m0);
        m7 = _mm_add_epi16(_mm_srli_si128::<14>(m1), _mm_srli_si128::<12>(m2));
        m10 = _mm_add_epi16(_mm_slli_si128::<4>(m2), _mm_slli_si128::<6>(m3));
        m7 = _mm_add_epi16(m7, _mm_srli_si128::<10>(m3));
        m6 = _mm_add_epi16(m6, m10);
        m10 = _mm_shufflelo_epi16::<0xc6>(m7);
        m7 = _mm_madd_epi16(_mm_unpackhi_epi16(m6, m7), _mm_unpackhi_epi16(m6, m7));
        m6 = _mm_madd_epi16(_mm_unpacklo_epi16(m6, m10), _mm_unpacklo_epi16(m6, m10));
        m7 = unsafe { mulld_ssse3(m7, _mm_setr_epi16(105, 105, 105, 105, 105, 105, 105, 105)) };
        m6 = unsafe { mulld_ssse3(m6, _mm_setr_epi16(420, 420, 210, 210, 140, 140, 105, 105)) };
        m6 = _mm_add_epi32(m6, m7);

        m0 = _mm_shuffle_epi32::<0x4e>(m0);
        m1 = _mm_shuffle_epi32::<0x4e>(m1);
        m2 = _mm_shuffle_epi32::<0x4e>(m2);
        m3 = _mm_shuffle_epi32::<0x4e>(m3);
        m10 = _mm_add_epi16(_mm_slli_si128::<6>(m0), _mm_slli_si128::<4>(m1));
        m11 = _mm_add_epi16(_mm_srli_si128::<10>(m0), _mm_srli_si128::<12>(m1));
        m12 = _mm_slli_si128::<2>(m2);
        m14 = _mm_srli_si128::<14>(m2);
        m10 = _mm_add_epi16(m10, m12);
        m11 = _mm_add_epi16(m11, m14);
        m10 = _mm_add_epi16(m10, m3);
        m12 = _mm_shufflelo_epi16::<0xc6>(m11);
        m11 = _mm_madd_epi16(_mm_unpackhi_epi16(m10, m11), _mm_unpackhi_epi16(m10, m11));
        m10 = _mm_madd_epi16(_mm_unpacklo_epi16(m10, m12), _mm_unpacklo_epi16(m10, m12));
        m11 = unsafe { mulld_ssse3(m11, _mm_setr_epi16(105, 105, 105, 105, 105, 105, 105, 105)) };
        m10 = unsafe { mulld_ssse3(m10, _mm_setr_epi16(420, 420, 210, 210, 140, 140, 105, 105)) };
        m10 = _mm_add_epi32(m10, m11);

        m9 = _mm_hadd_epi32(m9, m8);
        m6 = _mm_hadd_epi32(m6, m10);
        m5 = _mm_hadd_epi32(m5, m4);
        m6 = _mm_hadd_epi32(m6, m5);
        // `q3120` names the source-lane order in x86inc, which encodes as
        // `[0, 2, 1, 3]` in Rust's `_mm_shuffle_epi32` immediate.
        m4 = _mm_shuffle_epi32::<0xd8>(m9);

        let mask = _mm_cmpgt_epi32(m9, m6);
        m9 = _mm_or_si128(_mm_and_si128(mask, m9), _mm_andnot_si128(mask, m6));
        m1 = _mm_shuffle_epi32::<0x4e>(m9);
        let mask = _mm_cmpgt_epi32(m9, m1);
        m9 = _mm_or_si128(_mm_and_si128(mask, m9), _mm_andnot_si128(mask, m1));
        m1 = _mm_shuffle_epi32::<0xb1>(m9);
        let mask = _mm_cmpgt_epi32(m9, m1);
        m0 = _mm_or_si128(_mm_and_si128(mask, m9), _mm_andnot_si128(mask, m1));

        m1 = _mm_unpackhi_epi32(m4, m6);
        m4 = _mm_unpacklo_epi32(m4, m6);
        m2 = _mm_sub_epi32(m0, m1);
        m3 = _mm_sub_epi32(m0, m4);
        let best0 = _mm_cmpeq_epi32(m1, m0);
        let best1 = _mm_cmpeq_epi32(m4, m0);
        let best = _mm_packs_epi32(best1, best0);
        let byte_index = _mm_movemask_epi8(best).trailing_zeros() as usize;
        let mut differences = [0i32; 8];
        unsafe {
            _mm_storeu_si128(differences.as_mut_ptr().cast(), m2);
            _mm_storeu_si128(differences.as_mut_ptr().add(4).cast(), m3);
        }
        // This mirrors `mova [tmp]; mov [tmp + rax * 2]` in the asm: each
        // duplicated mask bit addresses the selected signed i32 difference.
        let selected = unsafe {
            differences
                .as_ptr()
                .cast::<u8>()
                .add(byte_index * 2)
                .cast::<i32>()
                .read_unaligned()
        };
        *variance = (selected >> 10) as c_uint;
        (byte_index >> 1) as c_int
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        const DIR_STRIDE: usize = 16;

        #[repr(align(64))]
        struct AlignedDir8([u8; DIR_STRIDE * 8]);

        #[repr(align(64))]
        struct AlignedDir16([u16; DIR_STRIDE * 8]);

        #[test]
        fn find_dir_ssse3_matches_scalar() {
            if !is_x86_feature_detected!("ssse3") {
                return;
            }

            for seed in 0..32u32 {
                let mut pixels = AlignedDir8([0; DIR_STRIDE * 8]);
                for y in 0..8 {
                    for x in 0..8 {
                        pixels.0[y * DIR_STRIDE + x] =
                            ((seed * 23 + y as u32 * 41 + x as u32 * 17) & 0xff) as u8;
                    }
                }
                let picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut pixels.0, DIR_STRIDE);
                let img = picture.with_offset::<BitDepth8>();
                let mut scalar_variance = 0;
                let mut simd_variance = 0;
                let bd = BitDepth8::new(());
                let scalar = super::super::cdef_find_dir_rust(img, &mut scalar_variance, bd);
                let simd = unsafe {
                    cdef_find_dir_ssse3_erased::<BitDepth8>(
                        img.as_ptr::<BitDepth8>().cast(),
                        img.stride(),
                        &mut simd_variance,
                        255,
                        img.into_ffi_safe(),
                    )
                };
                assert_eq!(simd, scalar, "8-bit seed={seed}: direction");
                assert_eq!(simd_variance, scalar_variance, "8-bit seed={seed}: variance");
            }

            for seed in 0..32u32 {
                let mut pixels = AlignedDir16([0; DIR_STRIDE * 8]);
                for y in 0..8 {
                    for x in 0..8 {
                        pixels.0[y * DIR_STRIDE + x] =
                            ((seed * 163 + y as u32 * 239 + x as u32 * 97) & 0x3ff) as u16;
                    }
                }
                let picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut pixels.0, DIR_STRIDE);
                let img = picture.with_offset::<BitDepth16>();
                let mut scalar_variance = 0;
                let mut simd_variance = 0;
                let bd = BitDepth16::new(1023);
                let scalar = super::super::cdef_find_dir_rust(img, &mut scalar_variance, bd);
                let simd = unsafe {
                    cdef_find_dir_ssse3_erased::<BitDepth16>(
                        img.as_ptr::<BitDepth16>().cast(),
                        img.stride(),
                        &mut simd_variance,
                        1023,
                        img.into_ffi_safe(),
                    )
                };
                assert_eq!(simd, scalar, "16-bit seed={seed}: direction");
                assert_eq!(simd_variance, scalar_variance, "16-bit seed={seed}: variance");
            }
        }

        #[test]
        fn constrain_4_sse2_matches_scalar() {
            let pixels = [0i16, 15, 511, 4095];
            let neighbors = [63i16, 3, 448, 0];

            for &(strength, shift) in &[(1, 0), (3, 1), (8, 2), (15, 3)] {
                // SAFETY: Both arrays have the four 16-bit values loaded and stored below.
                let actual = unsafe {
                    let pixels = _mm_loadl_epi64(pixels.as_ptr().cast::<__m128i>());
                    let neighbors = _mm_loadl_epi64(neighbors.as_ptr().cast::<__m128i>());
                    let constrained = constrain_4_sse2(pixels, neighbors, strength, shift);
                    let mut result = [0i16; 4];
                    _mm_storel_epi64(result.as_mut_ptr().cast::<__m128i>(), constrained);
                    result
                };
                let expected = std::array::from_fn(|lane| {
                    constrain((neighbors[lane] - pixels[lane]).into(), strength, shift) as i16
                });
                assert_eq!(actual, expected, "strength={strength}, shift={shift}");
            }
        }

        #[test]
        fn mul_small_4_sse2_matches_scalar() {
            let values = [-12i32, -1, 7, 123];

            for multiplier in 1..=4 {
                // SAFETY: `values` and `actual` each contain exactly four i32 lanes.
                let actual = unsafe {
                    let values = _mm_loadu_si128(values.as_ptr().cast::<__m128i>());
                    let result = mul_small_4_sse2(values, multiplier);
                    let mut actual = [0i32; 4];
                    _mm_storeu_si128(actual.as_mut_ptr().cast::<__m128i>(), result);
                    actual
                };
                assert_eq!(actual, values.map(|value| value * multiplier));
            }
        }

        #[test]
        fn min_unsigned_4_sse2_ignores_padding_sentinel() {
            let pixels = [0i16, 15, 511, 4095];
            let neighbors = [i16::MIN, 3, 448, 0];
            // SAFETY: Both arrays have the four 16-bit values loaded and stored below.
            let actual = unsafe {
                let pixels = _mm_loadl_epi64(pixels.as_ptr().cast::<__m128i>());
                let neighbors = _mm_loadl_epi64(neighbors.as_ptr().cast::<__m128i>());
                let result = min_unsigned_4_sse2(pixels, neighbors);
                let mut actual = [0i16; 4];
                _mm_storel_epi64(actual.as_mut_ptr().cast::<__m128i>(), result);
                actual
            };
            let expected = std::array::from_fn(|lane| {
                cmp::min(neighbors[lane] as c_uint, pixels[lane] as c_uint) as i16
            });
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
#[allow(unsafe_op_in_unsafe_fn)]
mod neon_intrinsics {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64 as neon_arch;
    #[cfg(target_arch = "arm")]
    use std::arch::arm as neon_arch;

    use neon_arch::{
        int16x4_t, int16x8_t, int32x2_t, int32x4_t, vabdq_u16, vadd_s16, vaddq_s16, vaddq_s32,
        vcltq_s16, vcombine_s16, vdup_n_s16, vdup_n_u32, vdupq_n_s16, vdupq_n_s32, vdupq_n_u16,
        vextq_s16, vget_high_s16, vget_high_s32, vget_lane_s16, vget_lane_s32, vget_low_s16,
        vget_low_s32, vget_low_u16, vld1_lane_u32, vld1_s16, vld1_u16, vld1_u8, vld1q_s16,
        vld1q_u16, vmaxq_s16, vminq_s16, vminq_u16, vmlaq_s16, vmlaq_s32, vmovl_s16, vmovl_u8,
        vmull_s16, vmulq_s32, vnegq_s16, vpadd_s16, vpadd_s32, vqmovun_s16, vqsubq_u16,
        vreinterpret_s16_u16, vreinterpret_u16_s16, vreinterpret_u32_u8, vreinterpret_u8_u32,
        vreinterpretq_s16_u16, vreinterpretq_u16_s16, vrev64_s16, vsetq_lane_s16, vshlq_u16,
        vshrq_n_s16, vst1_lane_u32, vst1_s16, vst1_u16, vst1_u8, vst1q_s16, vst1q_u16, vsubq_s16,
    };

    use super::*;
    use crate::include::common::bitdepth::BPC;

    const DIV_TABLE: [i16; 8] = [840, 420, 280, 210, 168, 140, 120, 105];
    const ALT_FACT: [i16; 12] = [420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0];

    /// This is the `addv` reduction used by the assembly after it has formed a
    /// vector of four 32-bit products.
    #[inline]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn addv_s32(value: int32x4_t) -> i32 {
        let pair: int32x2_t = vpadd_s32(vget_low_s32(value), vget_high_s32(value));
        vget_lane_s32::<0>(vpadd_s32(pair, pair))
    }

    /// Translate the assembly's `cost_alt` macro one-for-one.
    #[inline]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn cost_alt_neon(
        sum0: int16x8_t,
        sum1: int16x4_t,
        sum2: int16x8_t,
        sum3: int16x4_t,
        factor0: int32x4_t,
        factor1: int32x4_t,
        factor2: int32x4_t,
    ) -> [i32; 2] {
        let sum0_lo = vmull_s16(vget_low_s16(sum0), vget_low_s16(sum0));
        let sum0_hi = vmull_s16(vget_high_s16(sum0), vget_high_s16(sum0));
        let sum1_lo = vmull_s16(sum1, sum1);
        let sum2_lo = vmull_s16(vget_low_s16(sum2), vget_low_s16(sum2));
        let sum2_hi = vmull_s16(vget_high_s16(sum2), vget_high_s16(sum2));
        let sum3_lo = vmull_s16(sum3, sum3);

        let first = vmlaq_s32(
            vmlaq_s32(vmulq_s32(sum0_lo, factor0), sum0_hi, factor1),
            sum1_lo,
            factor2,
        );
        let second = vmlaq_s32(
            vmlaq_s32(vmulq_s32(sum2_lo, factor0), sum2_hi, factor1),
            sum3_lo,
            factor2,
        );
        [addv_s32(first), addv_s32(second)]
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn cdef_find_dir_neon<BD: BitDepth>(
        img: Rav1dPictureDataComponentOffset,
        variance: &mut c_uint,
        bd: BD,
    ) -> c_int {
        // Direct translation of `find_dir` in arm/*/cdef_tmpl.S.  In
        // particular, the diagonal and alternate partial sums stay in NEON
        // registers; they are not materialized and recomputed in scalar Rust.
        let center = vdupq_n_s16(128);
        let shift = vdupq_n_s16(-((bd.bitdepth() - 8) as i16));
        let zero = vdupq_n_s16(0);
        let zero_low = vdup_n_s16(0);
        let mut src = img.as_ptr::<BD>();
        let stride = img.pixel_stride::<BD>();

        macro_rules! load_row {
            () => {{
                let values = if matches!(BD::BPC, BPC::BPC8) {
                    vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src.cast())))
                } else {
                    vreinterpretq_s16_u16(vshlq_u16(vld1q_u16(src.cast()), shift))
                };
                src = src.offset(stride);
                vsubq_s16(values, center)
            }};
            (last) => {{
                let values = if matches!(BD::BPC, BPC::BPC8) {
                    vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src.cast())))
                } else {
                    vreinterpretq_s16_u16(vshlq_u16(vld1q_u16(src.cast()), shift))
                };
                vsubq_s16(values, center)
            }};
        }

        #[inline]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
        unsafe fn reverse_8(value: int16x8_t) -> int16x8_t {
            vcombine_s16(
                vrev64_s16(vget_high_s16(value)),
                vrev64_s16(vget_low_s16(value)),
            )
        }

        #[inline]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
        unsafe fn horizontal_sum(value: int16x8_t) -> i16 {
            let pair = vpadd_s16(vget_low_s16(value), vget_high_s16(value));
            let pair = vpadd_s16(pair, pair);
            vget_lane_s16::<0>(pair) + vget_lane_s16::<1>(pair)
        }

        let row0 = load_row!();
        let row0_rev = reverse_8(row0);
        let row0_pairs = vcombine_s16(vpadd_s16(vget_low_s16(row0), vget_high_s16(row0)), zero_low);
        let row0_pairs_rev = vcombine_s16(vrev64_s16(vget_low_s16(row0_pairs)), zero_low);

        let mut sum_diag0_lo = row0;
        let mut sum_diag0_hi = zero;
        let mut sum_diag1_lo = row0_rev;
        let mut sum_diag1_hi = zero;
        let mut sum_hv0 = vsetq_lane_s16::<0>(horizontal_sum(row0), zero);
        let mut sum_hv1 = row0;
        let mut sum_alt0_lo = row0_pairs;
        let mut sum_alt0_hi = zero_low;
        let mut sum_alt1_lo = row0_pairs_rev;
        let mut sum_alt1_hi = zero_low;
        let mut sum_alt2_lo = zero;
        let mut sum_alt2_hi = zero_low;
        let mut sum_alt3_lo = row0;
        let mut sum_alt3_hi = zero_low;

        macro_rules! add_row {
            ($row:expr, $lane:literal, $shift_lanes:literal) => {{
                let row = $row;
                let row_rev = reverse_8(row);
                let pairs =
                    vcombine_s16(vpadd_s16(vget_low_s16(row), vget_high_s16(row)), zero_low);
                let pairs_rev = vcombine_s16(vrev64_s16(vget_low_s16(pairs)), zero_low);

                sum_hv0 = vsetq_lane_s16::<$lane>(horizontal_sum(row), sum_hv0);
                sum_hv1 = vaddq_s16(sum_hv1, row);

                sum_diag0_lo = vaddq_s16(sum_diag0_lo, vextq_s16::<$shift_lanes>(zero, row));
                sum_diag0_hi = vaddq_s16(sum_diag0_hi, vextq_s16::<$shift_lanes>(row, zero));
                sum_diag1_lo = vaddq_s16(sum_diag1_lo, vextq_s16::<$shift_lanes>(zero, row_rev));
                sum_diag1_hi = vaddq_s16(sum_diag1_hi, vextq_s16::<$shift_lanes>(row_rev, zero));

                sum_alt0_lo = vaddq_s16(sum_alt0_lo, vextq_s16::<$shift_lanes>(zero, pairs));
                sum_alt0_hi = vadd_s16(
                    sum_alt0_hi,
                    vget_low_s16(vextq_s16::<$shift_lanes>(pairs, zero)),
                );
                sum_alt1_lo = vaddq_s16(sum_alt1_lo, vextq_s16::<$shift_lanes>(zero, pairs_rev));
                sum_alt1_hi = vadd_s16(
                    sum_alt1_hi,
                    vget_low_s16(vextq_s16::<$shift_lanes>(pairs_rev, zero)),
                );

                row
            }};
        }

        macro_rules! add_alt {
            ($sum_lo:ident, $sum_hi:ident, $row:expr, $shift_lanes:literal) => {{
                $sum_lo = vaddq_s16($sum_lo, vextq_s16::<$shift_lanes>(zero, $row));
                $sum_hi = vadd_s16($sum_hi, vget_low_s16(vextq_s16::<$shift_lanes>($row, zero)));
            }};
        }

        add_alt!(sum_alt2_lo, sum_alt2_hi, row0, 5);

        let row1 = add_row!(load_row!(), 1, 7);
        add_alt!(sum_alt2_lo, sum_alt2_hi, row1, 5);
        sum_alt3_lo = vaddq_s16(sum_alt3_lo, row1);

        let row2 = add_row!(load_row!(), 2, 6);
        add_alt!(sum_alt2_lo, sum_alt2_hi, row2, 6);
        add_alt!(sum_alt3_lo, sum_alt3_hi, row2, 7);

        let row3 = add_row!(load_row!(), 3, 5);
        add_alt!(sum_alt2_lo, sum_alt2_hi, row3, 6);
        add_alt!(sum_alt3_lo, sum_alt3_hi, row3, 7);

        let row4 = add_row!(load_row!(), 4, 4);
        add_alt!(sum_alt2_lo, sum_alt2_hi, row4, 7);
        add_alt!(sum_alt3_lo, sum_alt3_hi, row4, 6);

        let row5 = add_row!(load_row!(), 5, 3);
        add_alt!(sum_alt2_lo, sum_alt2_hi, row5, 7);
        add_alt!(sum_alt3_lo, sum_alt3_hi, row5, 6);

        let row6 = add_row!(load_row!(), 6, 2);
        sum_alt2_lo = vaddq_s16(sum_alt2_lo, row6);
        add_alt!(sum_alt3_lo, sum_alt3_hi, row6, 5);

        let row7 = add_row!(load_row!(last), 7, 1);
        sum_alt2_lo = vaddq_s16(sum_alt2_lo, row7);
        add_alt!(sum_alt3_lo, sum_alt3_hi, row7, 5);

        let div_table_lo = vmovl_s16(vget_low_s16(vld1q_s16(DIV_TABLE.as_ptr())));
        let div_table_hi = vmovl_s16(vget_high_s16(vld1q_s16(DIV_TABLE.as_ptr())));
        let alt_factor0 = vmovl_s16(vget_low_s16(vld1q_s16(ALT_FACT.as_ptr())));
        let alt_factor1 = vmovl_s16(vget_high_s16(vld1q_s16(ALT_FACT.as_ptr())));
        let alt_factor2 = vmovl_s16(vget_low_s16(vld1q_s16(ALT_FACT.as_ptr().add(8))));

        // `rev64; ext #10` rotates the upper diagonal halves into the line
        // length order consumed by `div_table`, exactly as in cdef_tmpl.S.
        let diag0_hi_rev64 = vcombine_s16(
            vrev64_s16(vget_low_s16(sum_diag0_hi)),
            vrev64_s16(vget_high_s16(sum_diag0_hi)),
        );
        let diag1_hi_rev64 = vcombine_s16(
            vrev64_s16(vget_low_s16(sum_diag1_hi)),
            vrev64_s16(vget_high_s16(sum_diag1_hi)),
        );
        sum_diag0_hi = vextq_s16::<5>(diag0_hi_rev64, diag0_hi_rev64);
        sum_diag1_hi = vextq_s16::<5>(diag1_hi_rev64, diag1_hi_rev64);

        let diag0_lo = vaddq_s32(
            vmull_s16(vget_low_s16(sum_diag0_lo), vget_low_s16(sum_diag0_lo)),
            vmull_s16(vget_low_s16(sum_diag0_hi), vget_low_s16(sum_diag0_hi)),
        );
        let diag0_hi = vaddq_s32(
            vmull_s16(vget_high_s16(sum_diag0_lo), vget_high_s16(sum_diag0_lo)),
            vmull_s16(vget_high_s16(sum_diag0_hi), vget_high_s16(sum_diag0_hi)),
        );
        let diag1_lo = vaddq_s32(
            vmull_s16(vget_low_s16(sum_diag1_lo), vget_low_s16(sum_diag1_lo)),
            vmull_s16(vget_low_s16(sum_diag1_hi), vget_low_s16(sum_diag1_hi)),
        );
        let diag1_hi = vaddq_s32(
            vmull_s16(vget_high_s16(sum_diag1_lo), vget_high_s16(sum_diag1_lo)),
            vmull_s16(vget_high_s16(sum_diag1_hi), vget_high_s16(sum_diag1_hi)),
        );

        let cost0 = addv_s32(vmlaq_s32(
            vmulq_s32(diag0_lo, div_table_lo),
            diag0_hi,
            div_table_hi,
        ));
        let cost4 = addv_s32(vmlaq_s32(
            vmulq_s32(diag1_lo, div_table_lo),
            diag1_hi,
            div_table_hi,
        ));
        let cost2 = addv_s32(vmulq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(sum_hv0), vget_low_s16(sum_hv0)),
                vmull_s16(vget_high_s16(sum_hv0), vget_high_s16(sum_hv0)),
            ),
            vdupq_n_s32(105),
        ));
        let cost6 = addv_s32(vmulq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(sum_hv1), vget_low_s16(sum_hv1)),
                vmull_s16(vget_high_s16(sum_hv1), vget_high_s16(sum_hv1)),
            ),
            vdupq_n_s32(105),
        ));
        let [cost1, cost3] = cost_alt_neon(
            sum_alt0_lo,
            sum_alt0_hi,
            sum_alt1_lo,
            sum_alt1_hi,
            alt_factor0,
            alt_factor1,
            alt_factor2,
        );
        let [cost5, cost7] = cost_alt_neon(
            sum_alt2_lo,
            sum_alt2_hi,
            sum_alt3_lo,
            sum_alt3_hi,
            alt_factor0,
            alt_factor1,
            alt_factor2,
        );

        let costs = [cost0, cost1, cost2, cost3, cost4, cost5, cost6, cost7];

        let mut best_dir = 0usize;
        let mut best_cost = costs[0];
        macro_rules! find_best {
            ($dir:literal) => {
                if costs[$dir] > best_cost {
                    best_dir = $dir;
                    best_cost = costs[$dir];
                }
            };
        }
        find_best!(1);
        find_best!(2);
        find_best!(3);
        find_best!(4);
        find_best!(5);
        find_best!(6);
        find_best!(7);

        *variance = ((best_cost - costs[best_dir ^ 4]) >> 10) as c_uint;
        best_dir as c_int
    }

    /// # Safety
    ///
    /// Must be called by [`cdef_dir::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn cdef_find_dir_neon_erased<BD: BitDepth>(
        _img_ptr: *const DynPixel,
        _stride: ptrdiff_t,
        variance: &mut c_uint,
        bitdepth_max: c_int,
        img: FFISafeRav1dPictureDataComponentOffset,
    ) -> c_int {
        let img = unsafe { FFISafe::from_with_offset(img) };
        cdef_find_dir_neon(img, variance, BD::from_c(bitdepth_max))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn fill_neon(tmp: *mut i16, w: usize, h: usize) {
        let sentinel = vdupq_n_s16(i16::MIN);
        for y in 0..h {
            let row = unsafe { tmp.add(y * TMP_STRIDE) };
            let mut x = 0;
            while x + 8 <= w {
                unsafe { vst1q_s16(row.add(x), sentinel) };
                x += 8;
            }
            if x + 4 <= w {
                unsafe { vst1_s16(row.add(x), vget_low_s16(sentinel)) };
                x += 4;
            }
            while x < w {
                unsafe { row.add(x).write(i16::MIN) };
                x += 1;
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn load_4_8bpc(src: *const u8) -> int16x4_t {
        // This is the `ldr`/`uxtl` four-byte load used by the width-4 NEON
        // filter. Loading a u32 lane avoids both an over-read and scalar lane
        // insertion.
        let words = vld1_lane_u32::<0>(src.cast(), vdup_n_u32(0));
        let bytes = vreinterpret_u8_u32(words);
        vreinterpret_s16_u16(vget_low_u16(vmovl_u8(bytes)))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn copy_pixels_neon<BD: BitDepth>(dst: *mut i16, src: *const BD::Pixel, len: usize) {
        let mut x = 0;
        while x + 8 <= len {
            let pixels = if matches!(BD::BPC, BPC::BPC8) {
                vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(src.add(x).cast()) }))
            } else {
                vreinterpretq_s16_u16(unsafe { vld1q_u16(src.add(x).cast()) })
            };
            unsafe { vst1q_s16(dst.add(x), pixels) };
            x += 8;
        }
        if x + 4 <= len {
            let pixels = if matches!(BD::BPC, BPC::BPC8) {
                unsafe { load_4_8bpc(src.add(x).cast()) }
            } else {
                vreinterpret_s16_u16(unsafe { vld1_u16(src.add(x).cast()) })
            };
            unsafe { vst1_s16(dst.add(x), pixels) };
            x += 4;
        }
        while x < len {
            unsafe { dst.add(x).write((*src.add(x)).as_::<i16>()) };
            x += 1;
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn padding_neon<BD: BitDepth>(
        tmp: &mut [i16; TMP_STRIDE * TMP_STRIDE],
        src: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow2px<BD::Pixel>; 8],
        top: CdefTop,
        bottom: CdefBottom,
        w: usize,
        h: usize,
        edges: CdefEdgeFlags,
    ) {
        let top = top - 2_usize;
        let bottom = bottom - 2_usize;
        let stride = src.pixel_stride::<BD>();
        let mut x_start = 0;
        let mut x_end = w + 4;
        let mut y_start = 0;
        let mut y_end = h + 4;
        if !edges.contains(CdefEdgeFlags::HAVE_TOP) {
            unsafe { fill_neon(tmp.as_mut_ptr(), w + 4, 2) };
            y_start += 2;
        }
        if !edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
            unsafe { fill_neon(tmp.as_mut_ptr().add((h + 2) * TMP_STRIDE), w + 4, 2) };
            y_end -= 2;
        }
        if !edges.contains(CdefEdgeFlags::HAVE_LEFT) {
            unsafe {
                fill_neon(
                    tmp.as_mut_ptr().add(y_start * TMP_STRIDE),
                    2,
                    y_end - y_start,
                )
            };
            x_start += 2;
        }
        if !edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
            for y in y_start..y_end {
                unsafe { fill_neon(tmp.as_mut_ptr().add(y * TMP_STRIDE + w + 2), 2, 1) };
            }
            x_end -= 2;
        }

        for (i, y) in (y_start..2).enumerate() {
            let row = top + i as isize * stride;
            let row = row.data.slice_as::<_, BD::Pixel>((row.offset.., ..x_end));
            unsafe {
                copy_pixels_neon::<BD>(
                    tmp.as_mut_ptr().add(y * TMP_STRIDE + x_start),
                    row.as_ptr().add(x_start),
                    x_end - x_start,
                )
            };
        }
        for y in 0..h {
            unsafe {
                copy_pixels_neon::<BD>(
                    tmp.as_mut_ptr().add((y + 2) * TMP_STRIDE + x_start),
                    left[y].as_ptr().add(x_start),
                    2 - x_start,
                )
            };
            let row = src + y as isize * stride;
            unsafe {
                copy_pixels_neon::<BD>(
                    tmp.as_mut_ptr().add((y + 2) * TMP_STRIDE + 2),
                    row.as_ptr::<BD>(),
                    x_end - 2,
                )
            };
        }
        for (i, y) in (h + 2..y_end).enumerate() {
            let row = bottom + i as isize * stride;
            match row.data {
                PicOrBuf::Pic(pic) => {
                    let pixels = pic.slice::<BD, _>((row.offset.., ..x_end));
                    unsafe {
                        copy_pixels_neon::<BD>(
                            tmp.as_mut_ptr().add(y * TMP_STRIDE + x_start),
                            pixels.as_ptr().add(x_start),
                            x_end - x_start,
                        )
                    };
                }
                PicOrBuf::Buf(buf) => {
                    let pixels = buf.slice_as::<_, BD::Pixel>((row.offset.., ..x_end));
                    unsafe {
                        copy_pixels_neon::<BD>(
                            tmp.as_mut_ptr().add(y * TMP_STRIDE + x_start),
                            pixels.as_ptr().add(x_start),
                            x_end - x_start,
                        )
                    };
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn constrain_8_neon(
        px: int16x8_t,
        neighbor: int16x8_t,
        threshold: c_int,
        shift: c_int,
    ) -> int16x8_t {
        // Match `uabd`, `ushl`, `uqsub`, `sub`, `smin`, `smax` in
        // cdef_tmpl.S. In particular, `uabd` keeps the padding sentinel out
        // of range before the signed constrained difference is accumulated.
        let abs = vabdq_u16(vreinterpretq_u16_s16(px), vreinterpretq_u16_s16(neighbor));
        let limit = vqsubq_u16(
            vdupq_n_u16(threshold as u16),
            vshlq_u16(abs, vdupq_n_s16(-(shift as i16))),
        );
        let limit = vreinterpretq_s16_u16(limit);
        let diff = vsubq_s16(neighbor, px);
        vminq_s16(vmaxq_s16(diff, vnegq_s16(limit)), limit)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn cdef_filter_neon<
        BD: BitDepth,
        const W: usize,
        const H: usize,
        const PRIMARY: bool,
        const SECONDARY: bool,
    >(
        dst: Rav1dPictureDataComponentOffset,
        tmp: &[i16; TMP_STRIDE * TMP_STRIDE],
        bd: BD,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
    ) {
        let dirs = &DAV1D_CDEF_DIRECTIONS[dir as usize..];
        let tmp_offset = 2 * TMP_STRIDE + 2;
        // The assembly's width-4 kernel packs two four-pixel rows into q0;
        // width 8 processes one complete row in q0.
        let row_step = if W == 8 { 1 } else { 2 };
        let (pri_tap, pri_shift) = if PRIMARY {
            let bitdepth_min_8 = bd.bitdepth() - 8;
            (
                4 - (pri_strength >> bitdepth_min_8 & 1),
                cmp::max(0, damping - pri_strength.ilog2() as c_int),
            )
        } else {
            (0, 0)
        };
        let sec_shift = if SECONDARY {
            cmp::max(0, damping - sec_strength.ilog2() as c_int)
        } else {
            0
        };

        for y in (0..H).step_by(row_step) {
            let row = dst + y as isize * dst.pixel_stride::<BD>();
            let row = row.as_mut_ptr::<BD>();
            let row_next = if W == 8 {
                core::ptr::null_mut()
            } else {
                (dst + (y + 1) as isize * dst.pixel_stride::<BD>()).as_mut_ptr::<BD>()
            };
            let px = if W == 8 {
                if matches!(BD::BPC, BPC::BPC8) {
                    vreinterpretq_s16_u16(vmovl_u8(vld1_u8(row.cast())))
                } else {
                    vreinterpretq_s16_u16(vld1q_u16(row.cast()))
                }
            } else if matches!(BD::BPC, BPC::BPC8) {
                vcombine_s16(load_4_8bpc(row.cast()), load_4_8bpc(row_next.cast()))
            } else {
                vcombine_s16(
                    vreinterpret_s16_u16(vld1_u16(row.cast())),
                    vreinterpret_s16_u16(vld1_u16(row_next.cast())),
                )
            };
            let load_neighbor = |offset: isize| unsafe {
                let row = tmp
                    .as_ptr()
                    .add((y * TMP_STRIDE + tmp_offset).wrapping_add_signed(offset));
                if W == 8 {
                    vld1q_s16(row)
                } else {
                    vcombine_s16(vld1_s16(row), vld1_s16(row.add(TMP_STRIDE)))
                }
            };
            let mut sum = vdupq_n_s16(0);
            let mut min = px;
            let mut max = px;
            let mut add_constrained =
                |neighbor: int16x8_t, strength: c_int, shift: c_int, tap: c_int| {
                    let constrained = unsafe { constrain_8_neon(px, neighbor, strength, shift) };
                    sum = vmlaq_s16(sum, constrained, vdupq_n_s16(tap as i16));
                };

            for k in 0..2 {
                if PRIMARY {
                    let off = dirs[2][k] as isize;
                    let p0 = load_neighbor(off);
                    let p1 = load_neighbor(-off);
                    let tap = if k == 0 { pri_tap } else { pri_tap & 3 | 2 };
                    add_constrained(p0, pri_strength, pri_shift, tap);
                    add_constrained(p1, pri_strength, pri_shift, tap);
                    if SECONDARY {
                        min = vreinterpretq_s16_u16(vminq_u16(
                            vreinterpretq_u16_s16(min),
                            vreinterpretq_u16_s16(p0),
                        ));
                        min = vreinterpretq_s16_u16(vminq_u16(
                            vreinterpretq_u16_s16(min),
                            vreinterpretq_u16_s16(p1),
                        ));
                        max = vmaxq_s16(max, vmaxq_s16(p0, p1));
                    }
                }
                if SECONDARY {
                    let tap = 2 - k as c_int;
                    for off in [dirs[4][k], -dirs[4][k], dirs[0][k], -dirs[0][k]] {
                        let neighbor = load_neighbor(off as isize);
                        add_constrained(neighbor, sec_strength, sec_shift, tap);
                        if PRIMARY {
                            min = vreinterpretq_s16_u16(vminq_u16(
                                vreinterpretq_u16_s16(min),
                                vreinterpretq_u16_s16(neighbor),
                            ));
                            max = vmaxq_s16(max, neighbor);
                        }
                    }
                }
            }

            // `cmlt`/`add`/`srshr` exactly implement the signed CDEF round.
            let sign = vcltq_s16(sum, vdupq_n_s16(0));
            let delta = vshrq_n_s16::<4>(vaddq_s16(
                vaddq_s16(sum, vreinterpretq_s16_u16(sign)),
                vdupq_n_s16(8),
            ));
            let mut output = vaddq_s16(px, delta);
            if PRIMARY && SECONDARY {
                output = vminq_s16(vmaxq_s16(output, min), max);
            }

            if W == 8 {
                if matches!(BD::BPC, BPC::BPC8) {
                    vst1_u8(row.cast(), vqmovun_s16(output));
                } else {
                    vst1q_u16(row.cast(), vreinterpretq_u16_s16(output));
                }
            } else if matches!(BD::BPC, BPC::BPC8) {
                let output = vreinterpret_u32_u8(vqmovun_s16(output));
                vst1_lane_u32::<0>(row.cast(), output);
                vst1_lane_u32::<1>(row_next.cast(), output);
            } else {
                vst1_u16(row.cast(), vreinterpret_u16_s16(vget_low_s16(output)));
                vst1_u16(row_next.cast(), vreinterpret_u16_s16(vget_high_s16(output)));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`cdef::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn cdef_filter_neon_erased<
        BD: BitDepth,
        const W: usize,
        const H: usize,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const [LeftPixelRow2px<DynPixel>; 8],
        _top_ptr: *const DynPixel,
        _bottom_ptr: *const DynPixel,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
        edges: CdefEdgeFlags,
        bitdepth_max: c_int,
        dst: FFISafeRav1dPictureDataComponentOffset,
        top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
        bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let left = unsafe { &*left.cast::<[LeftPixelRow2px<BD::Pixel>; 8]>() };
        let top = unsafe { FFISafe::from_with_offset(top) };
        let bottom = unsafe { FFISafe::from_with_offset(bottom) };
        let bd = BD::from_c(bitdepth_max);
        let mut tmp = [0i16; TMP_STRIDE * TMP_STRIDE];
        unsafe {
            padding_neon::<BD>(
                &mut tmp,
                dst,
                left,
                top,
                bottom.map(|bottom| *bottom),
                W,
                H,
                edges,
            )
        };

        match (pri_strength != 0, sec_strength != 0) {
            (true, true) => unsafe {
                cdef_filter_neon::<BD, W, H, true, true>(
                    dst,
                    &tmp,
                    bd,
                    pri_strength,
                    sec_strength,
                    dir,
                    damping,
                )
            },
            (true, false) => unsafe {
                cdef_filter_neon::<BD, W, H, true, false>(
                    dst,
                    &tmp,
                    bd,
                    pri_strength,
                    sec_strength,
                    dir,
                    damping,
                )
            },
            (false, true) => unsafe {
                cdef_filter_neon::<BD, W, H, false, true>(
                    dst,
                    &tmp,
                    bd,
                    pri_strength,
                    sec_strength,
                    dir,
                    damping,
                )
            },
            (false, false) => unreachable!(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        const STRIDE: usize = 16;

        #[repr(align(64))]
        struct Aligned8([u8; STRIDE * 8]);

        #[repr(align(64))]
        struct Aligned16([u16; STRIDE * 8]);

        #[test]
        fn find_dir_neon_matches_scalar_8bpc() {
            for seed in 0..32u32 {
                let mut pixels = Aligned8([0; STRIDE * 8]);
                for y in 0..8 {
                    for x in 0..8 {
                        pixels.0[y * STRIDE + x] =
                            ((seed * 23 + y as u32 * 41 + x as u32 * 17) & 0xff) as u8;
                    }
                }
                let picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut pixels.0, STRIDE);
                let img = picture.with_offset::<BitDepth8>();
                let mut scalar_variance = 0;
                let mut neon_variance = 0;
                let bd = BitDepth8::new(());
                let scalar = super::super::cdef_find_dir_rust(img, &mut scalar_variance, bd);
                let neon = unsafe { cdef_find_dir_neon(img, &mut neon_variance, bd) };
                assert_eq!(neon, scalar, "seed={seed}: direction");
                assert_eq!(neon_variance, scalar_variance, "seed={seed}: variance");
            }
        }

        #[test]
        fn find_dir_neon_matches_scalar_16bpc() {
            for seed in 0..32u32 {
                let mut pixels = Aligned16([0; STRIDE * 8]);
                for y in 0..8 {
                    for x in 0..8 {
                        pixels.0[y * STRIDE + x] =
                            ((seed * 163 + y as u32 * 239 + x as u32 * 97) & 0x3ff) as u16;
                    }
                }
                let picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut pixels.0, STRIDE);
                let img = picture.with_offset::<BitDepth16>();
                let mut scalar_variance = 0;
                let mut neon_variance = 0;
                let bd = BitDepth16::new(1023);
                let scalar = super::super::cdef_find_dir_rust(img, &mut scalar_variance, bd);
                let neon = unsafe { cdef_find_dir_neon(img, &mut neon_variance, bd) };
                assert_eq!(neon, scalar, "seed={seed}: direction");
                assert_eq!(neon_variance, scalar_variance, "seed={seed}: variance");
            }
        }

        #[test]
        fn constrain_neon_ignores_padding_sentinel() {
            let pixels = [13i16, 511, 1023, 4095, 7, 31, 777, 2047];
            let neighbors = [i16::MIN, 448, 0, 4095, 31, i16::MIN, 771, 0];
            let actual = unsafe {
                let pixels = vld1q_s16(pixels.as_ptr());
                let neighbors = vld1q_s16(neighbors.as_ptr());
                let constrained = constrain_8_neon(pixels, neighbors, 42, 4);
                let mut output = [0i16; 8];
                vst1q_s16(output.as_mut_ptr(), constrained);
                output
            };
            let expected = std::array::from_fn(|lane| {
                if neighbors[lane] == i16::MIN {
                    0
                } else {
                    constrain((neighbors[lane] - pixels[lane]).into(), 42, 4) as i16
                }
            });
            assert_eq!(actual, expected);
        }

        fn scalar_filter_from_tmp<const W: usize, const H: usize>(
            output: &mut [u8; STRIDE * 8],
            source: &[u8; STRIDE * 8],
            tmp: &[i16; TMP_STRIDE * TMP_STRIDE],
            pri_strength: c_int,
            sec_strength: c_int,
        ) {
            let dirs = &DAV1D_CDEF_DIRECTIONS[0..];
            let pri_tap = if pri_strength != 0 {
                4 - (pri_strength & 1)
            } else {
                0
            };
            let pri_shift = if pri_strength != 0 {
                cmp::max(0, 5 - pri_strength.ilog2() as c_int)
            } else {
                0
            };
            let sec_shift = if sec_strength != 0 {
                cmp::max(0, 5 - sec_strength.ilog2() as c_int)
            } else {
                0
            };
            for y in 0..H {
                for x in 0..W {
                    let px = source[y * STRIDE + x] as c_int;
                    let mut sum = 0;
                    let mut min = px;
                    let mut max = px;
                    for k in 0..2 {
                        if pri_strength != 0 {
                            let tap = if k == 0 { pri_tap } else { pri_tap & 3 | 2 };
                            let off = dirs[2][k] as isize;
                            for neighbor in [
                                tmp[(y * TMP_STRIDE + 2 * TMP_STRIDE + 2 + x)
                                    .wrapping_add_signed(off)],
                                tmp[(y * TMP_STRIDE + 2 * TMP_STRIDE + 2 + x)
                                    .wrapping_add_signed(-off)],
                            ] {
                                let neighbor = neighbor as c_int;
                                sum += tap * constrain(neighbor - px, pri_strength, pri_shift);
                                if sec_strength != 0 {
                                    min = cmp::min(min as c_uint, neighbor as c_uint) as c_int;
                                    max = cmp::max(max, neighbor);
                                }
                            }
                        }
                        if sec_strength != 0 {
                            let tap = 2 - k as c_int;
                            for off in [dirs[4][k], -dirs[4][k], dirs[0][k], -dirs[0][k]] {
                                let neighbor = tmp[(y * TMP_STRIDE + 2 * TMP_STRIDE + 2 + x)
                                    .wrapping_add_signed(off as isize)]
                                    as c_int;
                                sum += tap * constrain(neighbor - px, sec_strength, sec_shift);
                                if pri_strength != 0 {
                                    min = cmp::min(min as c_uint, neighbor as c_uint) as c_int;
                                    max = cmp::max(max, neighbor);
                                }
                            }
                        }
                    }
                    let value = px + (sum - (sum < 0) as c_int + 8 >> 4);
                    output[y * STRIDE + x] = if pri_strength != 0 && sec_strength != 0 {
                        iclip(value, min, max) as u8
                    } else {
                        value as u8
                    };
                }
            }
        }

        fn check_filter<
            const W: usize,
            const H: usize,
            const PRIMARY: bool,
            const SECONDARY: bool,
        >() {
            let source = Aligned8(core::array::from_fn(|i| ((i * 37 + 19) & 255) as u8));
            let mut actual = Aligned8(source.0);
            let mut expected = Aligned8(source.0);
            let mut tmp = [0i16; TMP_STRIDE * TMP_STRIDE];
            for y in 0..H + 4 {
                for x in 0..W + 4 {
                    tmp[y * TMP_STRIDE + x] = ((y * 53 + x * 29 + 11) & 255) as i16;
                }
            }
            for y in 0..H {
                for x in 0..W {
                    tmp[(y + 2) * TMP_STRIDE + x + 2] = source.0[y * STRIDE + x].into();
                }
            }
            let pri_strength = if PRIMARY { 8 } else { 0 };
            let sec_strength = if SECONDARY { 4 } else { 0 };
            scalar_filter_from_tmp::<W, H>(
                &mut expected.0,
                &source.0,
                &tmp,
                pri_strength,
                sec_strength,
            );
            let picture = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut actual.0, STRIDE);
            unsafe {
                cdef_filter_neon::<BitDepth8, W, H, PRIMARY, SECONDARY>(
                    picture.with_offset::<BitDepth8>(),
                    &tmp,
                    BitDepth8::new(()),
                    pri_strength,
                    sec_strength,
                    0,
                    5,
                )
            };
            assert_eq!(
                actual.0, expected.0,
                "{W}x{H}, primary={PRIMARY}, secondary={SECONDARY}"
            );
        }

        #[test]
        fn filter_neon_matches_scalar_for_vector_layouts() {
            check_filter::<8, 8, true, true>();
            check_filter::<8, 8, true, false>();
            check_filter::<8, 8, false, true>();
            check_filter::<4, 8, true, true>();
            check_filter::<4, 4, false, true>();
        }
    }
}

impl Rav1dCdefDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        Self {
            dir: cdef_dir::Fn::new(cdef_find_dir_c_erased::<BD>),
            fb: [
                cdef::Fn::new(cdef_filter_block_c_erased::<BD, 8, 8>),
                cdef::Fn::new(cdef_filter_block_c_erased::<BD, 4, 8>),
                cdef::Fn::new(cdef_filter_block_c_erased::<BD, 4, 4>),
            ],
        }
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::NEON) {
            self.dir = cdef_dir::Fn::new(neon_intrinsics::cdef_find_dir_neon_erased::<BD>);
            self.fb[0] = cdef::Fn::new(neon_intrinsics::cdef_filter_neon_erased::<BD, 8, 8>);
            self.fb[1] = cdef::Fn::new(neon_intrinsics::cdef_filter_neon_erased::<BD, 4, 8>);
            self.fb[2] = cdef::Fn::new(neon_intrinsics::cdef_filter_neon_erased::<BD, 4, 4>);
        }
        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_x86_64<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::SSSE3) {
            self.dir = cdef_dir::Fn::new(sse2::cdef_find_dir_ssse3_erased::<BD>);
        }
        if flags.contains(CpuFlags::SSE2) {
            self.fb[0] = cdef::Fn::new(sse2::cdef_filter_sse2_erased::<BD, 8, 8>);
            self.fb[1] = cdef::Fn::new(sse2::cdef_filter_sse2_erased::<BD, 4, 8>);
            self.fb[2] = cdef::Fn::new(sse2::cdef_filter_sse2_erased::<BD, 4, 4>);
        }
        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags) -> Self {
        #[cfg(all(
            feature = "rust_simd",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        {
            return self.init_rust_simd_x86_64::<BD>(flags);
        }

        #[cfg(all(
            feature = "rust_simd",
            any(target_arch = "arm", target_arch = "aarch64")
        ))]
        {
            return self.init_rust_simd_arm::<BD>(flags);
        }

        #[allow(unreachable_code)]
        {
            let _ = flags;
            self
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags) -> Self {
        Self::default::<BD>().init::<BD>(flags)
    }
}
