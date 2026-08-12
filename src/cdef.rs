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
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
use crate::include::common::bitdepth::bd_fn;
#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
use crate::include::common::bitdepth::bpc_fn;
#[cfg(all(
    any(feature = "asm", feature = "rust_simd"),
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
#[cfg(all(feature = "rust_simd", target_arch = "x86_64"))]
mod sse2 {
    use std::arch::x86_64::{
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

    use super::*;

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

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
mod neon {
    use std::mem::MaybeUninit;

    use super::*;

    wrap_fn_ptr!(unsafe extern "C" fn padding(
        tmp: *mut MaybeUninit<u16>,
        src: *const DynPixel,
        src_stride: ptrdiff_t,
        left: *const [LeftPixelRow2px<DynPixel>; 8],
        top: *const DynPixel,
        bottom: *const DynPixel,
        h: c_int,
        edges: CdefEdgeFlags,
    ) -> ());

    impl padding::Fn {
        fn call<BD: BitDepth>(
            &self,
            tmp: &mut [MaybeUninit<u16>],
            src: *const BD::Pixel,
            src_stride: ptrdiff_t,
            left: *const [LeftPixelRow2px<BD::Pixel>; 8],
            top: *const BD::Pixel,
            bottom: *const BD::Pixel,
            h: usize,
            edges: CdefEdgeFlags,
        ) {
            let tmp = tmp.as_mut_ptr();
            let src = src.cast();
            let left = left.cast();
            let top = top.cast();
            let bottom = bottom.cast();
            let h = h as c_int;
            // SAFETY: asm should be safe.
            unsafe { self.get()(tmp, src, src_stride, left, top, bottom, h, edges) }
        }

        const fn neon<BD: BitDepth, const W: usize>() -> Self {
            match W {
                4 => bd_fn!(padding::decl_fn, BD, cdef_padding4, neon),
                8 => bd_fn!(padding::decl_fn, BD, cdef_padding8, neon),
                _ => unreachable!(),
            }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn filter(
        dst: *mut DynPixel,
        dst_stride: ptrdiff_t,
        tmp: *const MaybeUninit<u16>,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
        h: c_int,
        edges: usize,
        bitdepth_max: c_int,
    ) -> ());

    impl filter::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            dst_stride: ptrdiff_t,
            tmp: &[MaybeUninit<u16>],
            pri_strength: c_int,
            sec_strength: c_int,
            dir: c_int,
            damping: c_int,
            h: usize,
            edges: CdefEdgeFlags,
            bd: BD,
        ) {
            let dst = dst.cast();
            let tmp = tmp.as_ptr();
            let h = h as c_int;
            let edges = edges.bits() as usize;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe {
                self.get()(
                    dst,
                    dst_stride,
                    tmp,
                    pri_strength,
                    sec_strength,
                    dir,
                    damping,
                    h,
                    edges,
                    bd,
                )
            }
        }

        const fn neon<BD: BitDepth, const W: usize>() -> Self {
            match W {
                4 => bd_fn!(filter::decl_fn, BD, cdef_filter4, neon),
                8 => bd_fn!(filter::decl_fn, BD, cdef_filter8, neon),
                _ => unreachable!(),
            }
        }
    }

    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn cdef_filter_neon_erased<
        BD: BitDepth,
        const W: usize,
        const H: usize,
        const TMP_STRIDE: usize,
        const TMP_LEN: usize,
    >(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        left: *const [LeftPixelRow2px<DynPixel>; 8],
        top: *const DynPixel,
        bottom: *const DynPixel,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
        edges: CdefEdgeFlags,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
        _bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
    ) {
        use crate::align::Align16;

        let dst = dst.cast();
        let left = left.cast();
        let top = top.cast();
        let bottom = bottom.cast();
        let bd = BD::from_c(bitdepth_max);

        // Use `MaybeUninit` here to avoid over-initialization.
        // C doesn't initialize this either and only partially initializes it in `padding`.
        // Since we're just passing this to a few asm calls that are `unsafe` anyways,
        // initializing this in Rust doesn't really add any extra safety.
        let mut tmp_buf = Align16([MaybeUninit::uninit(); TMP_LEN]);
        let tmp = &mut tmp_buf.0[2 * TMP_STRIDE + 8..];
        padding::Fn::neon::<BD, W>().call::<BD>(tmp, dst, stride, left, top, bottom, H, edges);
        filter::Fn::neon::<BD, W>().call(
            dst,
            stride,
            tmp,
            pri_strength,
            sec_strength,
            dir,
            damping,
            H,
            edges,
            bd,
        );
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

    #[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if matches!(BD::BPC, BPC::BPC8) {
            if !flags.contains(CpuFlags::SSE2) {
                return self;
            }

            self.fb[0] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_8x8, sse2);
            self.fb[1] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x8, sse2);
            self.fb[2] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x4, sse2);
        }

        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_dir, ssse3);
        self.fb[0] = bd_fn!(cdef::decl_fn, BD, cdef_filter_8x8, ssse3);
        self.fb[1] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x8, ssse3);
        self.fb[2] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x4, ssse3);

        if !flags.contains(CpuFlags::SSE41) {
            return self;
        }

        self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_dir, sse4);
        if matches!(BD::BPC, BPC::BPC8) {
            self.fb[0] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_8x8, sse4);
            self.fb[1] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x8, sse4);
            self.fb[2] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x4, sse4);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_dir, avx2);
            self.fb[0] = bd_fn!(cdef::decl_fn, BD, cdef_filter_8x8, avx2);
            self.fb[1] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x8, avx2);
            self.fb[2] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x4, avx2);

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            self.fb[0] = bd_fn!(cdef::decl_fn, BD, cdef_filter_8x8, avx512icl);
            self.fb[1] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x8, avx512icl);
            self.fb[2] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x4, avx512icl);
        }

        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        use self::neon::cdef_filter_neon_erased;

        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_find_dir, neon);
        self.fb[0] = cdef::Fn::new(cdef_filter_neon_erased::<BD, 8, 8, 16, { 12 * 16 + 8 }>);
        self.fb[1] = cdef::Fn::new(cdef_filter_neon_erased::<BD, 4, 8, 8, { 12 * 8 + 8 }>);
        self.fb[2] = cdef::Fn::new(cdef_filter_neon_erased::<BD, 4, 4, 8, { 12 * 8 + 8 }>);

        self
    }

    #[cfg(all(feature = "rust_simd", target_arch = "x86_64"))]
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
        #[cfg(feature = "asm")]
        {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                let context = self.init_x86::<BD>(flags);
                #[cfg(all(feature = "rust_simd", target_arch = "x86_64"))]
                return context.init_rust_simd_x86_64::<BD>(flags);
                #[cfg(not(all(feature = "rust_simd", target_arch = "x86_64")))]
                return context;
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                return self.init_arm::<BD>(flags);
            }
        }

        #[cfg(all(not(feature = "asm"), feature = "rust_simd", target_arch = "x86_64"))]
        return self.init_rust_simd_x86_64::<BD>(flags);

        #[allow(unreachable_code)] // Reachable on some #[cfg]s.
        {
            let _ = flags;
            self
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags) -> Self {
        Self::default::<BD>().init::<BD>(flags)
    }
}
