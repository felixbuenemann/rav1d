#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_uint};
use std::ops::Add;
use std::{cmp, iter, mem, slice};

use bitflags::bitflags;
use libc::ptrdiff_t;
use to_method::To;
use zerocopy::{AsBytes, FromBytes, FromZeroes};

use crate::align::AlignedVec64;
use crate::cpu::CpuFlags;
use crate::cursor::CursorMut;
use crate::disjoint_mut::DisjointMut;
use crate::ffi_safe::FFISafe;
#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
use crate::include::common::bitdepth::bd_fn;
use crate::include::common::bitdepth::{
    AsPrimitive, BitDepth, DynPixel, LeftPixelRow, ToPrimitive, BPC,
};
use crate::include::common::intops::iclip;
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
use crate::strided::Strided as _;
use crate::tables::dav1d_sgr_x_by_x;
use crate::wrap_fn_ptr::wrap_fn_ptr;

bitflags! {
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct LrEdgeFlags: u8 {
        const LEFT = 1 << 0;
        const RIGHT = 1 << 1;
        const TOP = 1 << 2;
        const BOTTOM = 1 << 3;
    }
}

impl LrEdgeFlags {
    pub const fn select(&self, select: bool) -> Self {
        if select {
            *self
        } else {
            Self::empty()
        }
    }
}

#[derive(FromZeroes, FromBytes, AsBytes)]
#[repr(C)]
pub struct LooprestorationParamsSgr {
    pub s0: u32,
    pub s1: u32,
    pub w0: i16,
    pub w1: i16,
}

/// This [`zerocopy`]-based "`union`" has the same layout
/// as an actual `union` would, so it's safe to continue passing to asm,
/// but it's otherwise safe to use from Rust.
///
/// [`zerocopy`]: ::zerocopy
#[derive(Default)]
#[repr(C)]
#[repr(align(16))]
pub struct LooprestorationParams {
    /// [`Align16`] moved to [`Self`] because we can't `#[derive(`[`AsBytes`]`)]` on it due to generics.
    ///
    /// [`Align16`]: crate::align::Align16
    pub filter: [[i16; 8]; 2],
}

impl LooprestorationParams {
    pub fn sgr(&self) -> &LooprestorationParamsSgr {
        // These asserts ensure this is a no-op.
        const _: () = assert!(
            mem::size_of::<LooprestorationParams>() >= mem::size_of::<LooprestorationParamsSgr>()
        );
        let _: () = assert!(
            mem::align_of::<LooprestorationParams>() >= mem::align_of::<LooprestorationParamsSgr>()
        );
        FromBytes::ref_from_prefix(AsBytes::as_bytes(&self.filter)).unwrap()
    }

    pub fn sgr_mut(&mut self) -> &mut LooprestorationParamsSgr {
        // These asserts ensure this is a no-op.
        const _: () = assert!(
            mem::size_of::<LooprestorationParams>() >= mem::size_of::<LooprestorationParamsSgr>()
        );
        const _: () = assert!(
            mem::align_of::<LooprestorationParams>() >= mem::align_of::<LooprestorationParamsSgr>()
        );
        FromBytes::mut_from_prefix(AsBytes::as_bytes_mut(&mut self.filter)).unwrap()
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn loop_restoration_filter(
    dst_ptr: *mut DynPixel,
    dst_stride: ptrdiff_t,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) -> ());

impl loop_restoration_filter::Fn {
    /// Although the spec applies restoration filters over 4x4 blocks,
    /// they can be applied to a bigger surface.
    ///
    /// * `w` is constrained by the restoration unit size (`w <= 256`).
    /// * `h` is constrained by the stripe height (`h <= 64`).
    ///
    /// The filter functions are allowed to do
    /// aligned writes past the right edge of the buffer,
    /// aligned up to the minimum loop restoration unit size
    /// (which is 32 pixels for subsampled chroma and 64 pixels for luma).
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let left = left[..h as usize].as_ptr().cast();
        // NOTE: The calculated pointer may point to before the beginning of
        // `lpf`, so we must use `.wrapping_offset` here. `.wrapping_offset` is
        // needed since `.offset` requires the pointer to be in bounds, which
        // `.wrapping_offset` does not, and delays that requirement to when the
        // pointer is dereferenced.
        let lpf_ptr = lpf
            .as_mut_ptr()
            .cast::<BD::Pixel>()
            .wrapping_offset(lpf_off)
            .cast();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        let lpf = FFISafe::new(lpf);
        // SAFETY: Fallbacks `fn wiener_rust`, `fn sgr_{3x3,5x5,mix}_rust` are safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, dst_stride, left, lpf_ptr, w, h, params, edges, bd, dst, lpf,
            )
        }
    }
}

pub struct Rav1dLoopRestorationDSPContext {
    pub wiener: [loop_restoration_filter::Fn; 2],
    pub sgr: [loop_restoration_filter::Fn; 3],
}

const REST_UNIT_STRIDE: usize = 256 * 3 / 2 + 3 + 3;

// TODO Reuse p when no padding is needed (add and remove lpf pixels in p)
// TODO Chroma only requires 2 rows of padding.
#[inline(never)]
fn padding<BD: BitDepth>(
    dst: &mut [BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<BD::Pixel>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    unit_w: usize,
    stripe_h: usize,
    edges: LrEdgeFlags,
) {
    let left = &left[..stripe_h];
    assert!(stripe_h > 0);
    let stride = p.pixel_stride::<BD>();

    let [have_left, have_right, have_top, have_bottom] = [
        LrEdgeFlags::LEFT,
        LrEdgeFlags::RIGHT,
        LrEdgeFlags::TOP,
        LrEdgeFlags::BOTTOM,
    ]
    .map(|lr_have| edges.contains(lr_have));
    let [have_left_3, have_right_3] = [have_left, have_right].map(|have| 3 * have as usize);

    // Copy more pixels if we don't have to pad them
    let unit_w = unit_w + have_left_3 + have_right_3;
    let dst_l = &mut dst[3 - have_left_3..];
    let p = p - have_left_3;
    let lpf_off = lpf_off - (have_left_3 as isize);
    let abs_stride = stride.unsigned_abs();

    if have_top {
        // Copy previous loop filtered rows
        let lpf_guard;
        let (above_1, above_2) = if stride < 0 {
            lpf_guard = lpf
                .slice_as::<_, BD::Pixel>(((lpf_off + stride) as usize.., ..abs_stride + unit_w));
            let above_2 = &*lpf_guard;
            let above_1 = &above_2[abs_stride..];
            (above_1, above_2)
        } else {
            lpf_guard = lpf.slice_as((lpf_off as usize.., ..abs_stride + unit_w));
            let above_1 = &*lpf_guard;
            let above_2 = &above_1[abs_stride..];
            (above_1, above_2)
        };
        BD::pixel_copy(dst_l, above_1, unit_w);
        BD::pixel_copy(&mut dst_l[REST_UNIT_STRIDE..], above_1, unit_w);
        BD::pixel_copy(&mut dst_l[2 * REST_UNIT_STRIDE..], above_2, unit_w);
    } else {
        // Pad with first row
        let p = &*p.slice::<BD>(unit_w);
        BD::pixel_copy(dst_l, p, unit_w);
        BD::pixel_copy(&mut dst_l[REST_UNIT_STRIDE..], p, unit_w);
        BD::pixel_copy(&mut dst_l[2 * REST_UNIT_STRIDE..], p, unit_w);
        if have_left {
            let left = &left[0][1..];
            BD::pixel_copy(dst_l, left, 3);
            BD::pixel_copy(&mut dst_l[REST_UNIT_STRIDE..], left, left.len());
            BD::pixel_copy(&mut dst_l[2 * REST_UNIT_STRIDE..], left, left.len());
        }
    }

    let dst_tl = &mut dst_l[3 * REST_UNIT_STRIDE..];
    if have_bottom {
        // Copy next loop filtered rows
        let offset = lpf_off + (6 + if stride < 0 { 1 } else { 0 }) * stride;
        let lpf = &*lpf.slice_as((offset as usize.., ..abs_stride + unit_w));
        let (below_1, below_2) = if stride < 0 {
            (&lpf[abs_stride..], lpf)
        } else {
            (lpf, &lpf[abs_stride..])
        };
        BD::pixel_copy(&mut dst_tl[stripe_h * REST_UNIT_STRIDE..], below_1, unit_w);
        BD::pixel_copy(
            &mut dst_tl[(stripe_h + 1) * REST_UNIT_STRIDE..],
            below_2,
            unit_w,
        );
        BD::pixel_copy(
            &mut dst_tl[(stripe_h + 2) * REST_UNIT_STRIDE..],
            below_2,
            unit_w,
        );
    } else {
        // Pad with last row
        let src = p + ((stripe_h - 1) as isize * stride);
        let src = &*src.slice::<BD>(unit_w);
        BD::pixel_copy(&mut dst_tl[stripe_h * REST_UNIT_STRIDE..], src, unit_w);
        BD::pixel_copy(
            &mut dst_tl[(stripe_h + 1) * REST_UNIT_STRIDE..],
            src,
            unit_w,
        );
        BD::pixel_copy(
            &mut dst_tl[(stripe_h + 2) * REST_UNIT_STRIDE..],
            src,
            unit_w,
        );
        if have_left {
            let left = &left[stripe_h - 1][1..];
            BD::pixel_copy(&mut dst_tl[stripe_h * REST_UNIT_STRIDE..], left, left.len());
            BD::pixel_copy(
                &mut dst_tl[(stripe_h + 1) * REST_UNIT_STRIDE..],
                left,
                left.len(),
            );
            BD::pixel_copy(
                &mut dst_tl[(stripe_h + 2) * REST_UNIT_STRIDE..],
                left,
                left.len(),
            );
        }
    }

    // Inner UNIT_WxSTRIPE_H
    let len = unit_w - have_left_3;
    for j in 0..stripe_h {
        let p = p + have_left_3 + (j as isize * stride);
        BD::pixel_copy(
            &mut dst_tl[j * REST_UNIT_STRIDE + have_left_3..],
            &p.slice::<BD>(len),
            len,
        );
    }

    if !have_right {
        // Pad 3x(STRIPE_H+6) with last column
        for j in 0..stripe_h + 6 {
            let row_last = dst_l[(unit_w - 1) + j * REST_UNIT_STRIDE];
            let pad = &mut dst_l[unit_w + j * REST_UNIT_STRIDE..];
            BD::pixel_set(pad, row_last, 3);
        }
    }

    if !have_left {
        // Pad 3x(STRIPE_H+6) with first column
        for j in 0..stripe_h + 6 {
            let offset = j * REST_UNIT_STRIDE;
            // This would be `dst_l[offset]` in C,
            // but that results in multiple mutable borrows of `dst`,
            // so we recalculate `dst_l` here.
            // `3 * (have_left == 0) as c_int` simplifies to `3 * 1` and then `3`.
            let val = dst[3 + offset];
            BD::pixel_set(&mut dst[offset..], val, 3);
        }
    } else {
        let dst = &mut dst[3 * REST_UNIT_STRIDE..];
        for j in 0..stripe_h {
            BD::pixel_copy(&mut dst[j * REST_UNIT_STRIDE..], &left[j][1..], 3);
        }
    };
}

/// Calculates the offset between `lpf` and `ptr`.
///
/// This behaves like [`offset_from`], but allows for `ptr` to point to outside
/// the allocation of `lpf`. This is necessary because `ptr` may point to before
/// the beginning of `lpf`, which violates the safety conditions of
/// [`offset_from`].
///
/// [`offset_from`]: https://doc.rust-lang.org/stable/std/primitive.pointer.html#method.offset_from
fn reconstruct_lpf_offset<BD: BitDepth>(
    lpf: &DisjointMut<AlignedVec64<u8>>,
    ptr: *const BD::Pixel,
) -> isize {
    let base = lpf.as_mut_ptr().cast::<BD::Pixel>();
    (ptr as isize - base as isize) / (mem::size_of::<BD::Pixel>() as isize)
}

/// # Safety
///
/// Must be called by [`loop_restoration_filter::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn wiener_c_erased<BD: BitDepth>(
    _p_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bitdepth_max: c_int,
    p: FFISafeRav1dPictureDataComponentOffset,
    lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
    let p = unsafe { FFISafe::from_with_offset(p) };
    let left = left.cast();
    // SAFETY: Was passed as `FFISafe::new(_)` in `loop_restoration_filter::Fn::call`.
    let lpf = unsafe { FFISafe::get(lpf) };
    let lpf_ptr = lpf_ptr.cast();
    let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr);
    let bd = BD::from_c(bitdepth_max);
    let w = w as usize;
    let h = h as usize;
    // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
    let left = unsafe { slice::from_raw_parts(left, h) };
    wiener_rust(p, left, lpf, lpf_off, w, h, params, edges, bd)
}

// FIXME Could split into luma and chroma specific functions,
// (since first and last tops are always 0 for chroma)
// FIXME Could implement a version that requires less temporary memory
// (should be possible to implement with only 6 rows of temp storage)
fn wiener_rust<BD: BitDepth>(
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<BD::Pixel>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    w: usize,
    h: usize,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bd: BD,
) {
    // Wiener filtering is applied to a maximum stripe height of 64 + 3 pixels
    // of padding above and below
    let mut tmp = [0.into(); (64 + 3 + 3) * REST_UNIT_STRIDE];

    padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);

    // Values stored between horizontal and vertical filtering don't
    // fit in a u8.
    let mut hor = [0; (64 + 3 + 3) * REST_UNIT_STRIDE];

    let filter = &params.filter;
    let bitdepth = bd.bitdepth().as_::<c_int>();
    let round_bits_h = 3 + (bitdepth == 12) as c_int * 2;
    let rounding_off_h = 1 << round_bits_h - 1;
    let clip_limit = 1 << bitdepth + 1 + 7 - round_bits_h;
    for (tmp, hor) in tmp
        .chunks_exact(REST_UNIT_STRIDE)
        .zip(hor.chunks_exact_mut(REST_UNIT_STRIDE))
        .take(h + 6)
    {
        for i in 0..w {
            let mut sum = 1 << bitdepth + 6;

            if BD::BPC == BPC::BPC8 {
                sum += tmp[i + 3].to::<i32>() * 128;
            }

            for (&tmp, &filter) in iter::zip(&tmp[i..i + 7], &filter[0][..7]) {
                sum += tmp.to::<i32>() * filter as c_int;
            }

            hor[i] = iclip(sum + rounding_off_h >> round_bits_h, 0, clip_limit - 1) as u16;
        }
    }

    let round_bits_v = 11 - (bitdepth == 12) as c_int * 2;
    let rounding_off_v = 1 << round_bits_v - 1;
    let round_offset = 1 << bitdepth + (round_bits_v - 1);
    for j in 0..h {
        for i in 0..w {
            let mut sum = -round_offset;
            let z = &hor[j * REST_UNIT_STRIDE + i..(j + 7) * REST_UNIT_STRIDE];

            for k in 0..7 {
                sum += z[k * REST_UNIT_STRIDE] as c_int * filter[1][k] as c_int;
            }

            let p = p + (j as isize * p.pixel_stride::<BD>()) + i;
            *p.index_mut::<BD>() =
                iclip(sum + rounding_off_v >> round_bits_v, 0, bd.into_c()).as_();
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[deny(unsafe_op_in_unsafe_fn)]
mod sse41 {
    use super::*;
    use crate::x86_intrinsics::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi32,
        _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_loadu_si32, _mm_max_epi32,
        _mm_mullo_epi32, _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi32,
        _mm_setzero_si128, _mm_sra_epi32, _mm_srai_epi32, _mm_srli_epi32, _mm_storel_epi64,
        _mm_storeu_si128, _mm_storeu_si32, _mm_sub_epi32, _mm_unpacklo_epi16, _mm_unpacklo_epi8,
    };

    #[target_feature(enable = "sse2")]
    unsafe fn clip(values: __m128i, min: i32, max: i32) -> __m128i {
        let min = _mm_set1_epi32(min);
        let max = _mm_set1_epi32(max);
        let above = _mm_cmpgt_epi32(values, max);
        let values = _mm_or_si128(_mm_and_si128(above, max), _mm_andnot_si128(above, values));
        let below = _mm_cmpgt_epi32(min, values);
        _mm_or_si128(_mm_and_si128(below, min), _mm_andnot_si128(below, values))
    }

    #[target_feature(enable = "sse2")]
    unsafe fn load_pixels_4<BD: BitDepth>(src: *const BD::Pixel) -> __m128i {
        let zero = _mm_setzero_si128();
        if BD::BITDEPTH == 8 {
            let values = unsafe { _mm_loadu_si32(src.cast()) };
            let values = _mm_unpacklo_epi8(values, zero);
            _mm_unpacklo_epi16(values, zero)
        } else {
            let values = unsafe { _mm_loadl_epi64(src.cast()) };
            _mm_unpacklo_epi16(values, zero)
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn store_pixels_4<BD: BitDepth>(dst: *mut BD::Pixel, values: __m128i) {
        let zero = _mm_setzero_si128();
        let values = _mm_packs_epi32(values, zero);
        if BD::BITDEPTH == 8 {
            let values = _mm_packus_epi16(values, zero);
            unsafe { _mm_storeu_si32(dst.cast(), values) };
        } else {
            unsafe { _mm_storel_epi64(dst.cast(), values) };
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn load_i32_4(values: [i32; 4]) -> __m128i {
        unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn store_i32_4(values: __m128i) -> [i32; 4] {
        let mut output = [0; 4];
        unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), values) };
        output
    }

    #[target_feature(enable = "sse2")]
    unsafe fn load_coef_4<BD: BitDepth>(values: &[BD::Coef], start: usize) -> __m128i {
        let values = core::array::from_fn(|i| values[start + i].as_::<i32>());
        unsafe { load_i32_4(values) }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(unused_unsafe)] // Arithmetic intrinsics are safe within this target-feature function.
    fn boxsum<BD: BitDepth>(
        sumsq: &mut [i32; (64 + 2 + 2) * REST_UNIT_STRIDE],
        sum: &mut [BD::Coef; (64 + 2 + 2) * REST_UNIT_STRIDE],
        src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
        w: usize,
        h: usize,
        n: c_int,
    ) {
        let radius = if n == 25 { 2 } else { 1 };
        let y_offset = if n == 25 { -1isize } else { 0 };
        for y in 1..h - 3 {
            for x in (2..w - 2).step_by(4) {
                let count = cmp::min(4, w - 2 - x);
                let mut sum_vector = unsafe { _mm_setzero_si128() };
                let mut sumsq_vector = unsafe { _mm_setzero_si128() };
                for dy in 0..=2 * radius {
                    for dx in 0..=2 * radius {
                        let values: [i32; 4] = core::array::from_fn(|i| {
                            if i < count {
                                src[((y as isize + y_offset + dy as isize) as usize)
                                    * REST_UNIT_STRIDE
                                    + x
                                    - radius
                                    + dx
                                    + i]
                                    .as_()
                            } else {
                                0
                            }
                        });
                        let values = unsafe { load_i32_4(values) };
                        sum_vector = unsafe { _mm_add_epi32(sum_vector, values) };
                        sumsq_vector =
                            unsafe { _mm_add_epi32(sumsq_vector, _mm_mullo_epi32(values, values)) };
                    }
                }
                let sum_vector = unsafe { store_i32_4(sum_vector) };
                let sumsq_vector = unsafe { store_i32_4(sumsq_vector) };
                for i in 0..count {
                    sum[y * REST_UNIT_STRIDE + x + i] = sum_vector[i].as_();
                    sumsq[y * REST_UNIT_STRIDE + x + i] = sumsq_vector[i];
                }
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(unused_unsafe)] // Arithmetic intrinsics are safe within this target-feature function.
    fn selfguided_filter<BD: BitDepth>(
        dst: &mut [BD::Coef; 64 * 384],
        src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
        w: usize,
        h: usize,
        n: c_int,
        s: c_uint,
        bd: BD,
    ) {
        let sgr_one_by_x = if n == 25 { 164 } else { 455 };
        let mut sumsq = [0; (64 + 2 + 2) * REST_UNIT_STRIDE];
        let mut sum = [0.as_::<BD::Coef>(); (64 + 2 + 2) * REST_UNIT_STRIDE];
        let step = (n == 25) as usize + 1;
        boxsum::<BD>(&mut sumsq, &mut sum, src, w + 6, h + 6, n);

        let bitdepth_min_8 = bd.bitdepth() - 8;
        let round_a = (1 << 2 * bitdepth_min_8 >> 1) as i32;
        let round_b = (1 << bitdepth_min_8 >> 1) as i32;
        let base = REST_UNIT_STRIDE + 3;
        for row in (0..h + 2).step_by(step) {
            let offset = base + row * REST_UNIT_STRIDE;
            for x in (0..w + 2).step_by(4) {
                let count = cmp::min(4, w + 2 - x);
                let a = core::array::from_fn(|i| {
                    if i < count {
                        sumsq[offset + x + i - 1]
                    } else {
                        0
                    }
                });
                let b = core::array::from_fn(|i| {
                    if i < count {
                        sum[offset + x + i - 1].as_::<i32>()
                    } else {
                        0
                    }
                });
                let a = unsafe { load_i32_4(a) };
                let b = unsafe { load_i32_4(b) };
                let a = unsafe { _mm_srai_epi32::<0>(_mm_add_epi32(a, _mm_set1_epi32(round_a))) };
                let b = unsafe { _mm_srai_epi32::<0>(_mm_add_epi32(b, _mm_set1_epi32(round_b))) };
                let a = if bitdepth_min_8 == 0 {
                    a
                } else {
                    unsafe { _mm_sra_epi32(a, _mm_cvtsi32_si128((2 * bitdepth_min_8).into())) }
                };
                let b = if bitdepth_min_8 == 0 {
                    b
                } else {
                    unsafe { _mm_sra_epi32(b, _mm_cvtsi32_si128(bitdepth_min_8.into())) }
                };
                let p = unsafe {
                    _mm_max_epi32(
                        _mm_sub_epi32(_mm_mullo_epi32(a, _mm_set1_epi32(n)), _mm_mullo_epi32(b, b)),
                        _mm_setzero_si128(),
                    )
                };
                let z = unsafe {
                    _mm_srli_epi32::<20>(_mm_add_epi32(
                        _mm_mullo_epi32(p, _mm_set1_epi32(s as i32)),
                        _mm_set1_epi32(1 << 19),
                    ))
                };
                let z = unsafe { store_i32_4(z) };
                // SSE has no integer gather. The table lookup is the only scalar part of
                // this otherwise four-pixel arithmetic kernel.
                let x_values: [i32; 4] = core::array::from_fn(|i| {
                    if i < count {
                        dav1d_sgr_x_by_x[cmp::min(z[i] as u32, 255) as usize] as i32
                    } else {
                        0
                    }
                });
                let x_vector = unsafe { load_i32_4(x_values) };
                let b_original = core::array::from_fn(|i| {
                    if i < count {
                        sum[offset + x + i - 1].as_::<i32>()
                    } else {
                        0
                    }
                });
                let a_out = unsafe {
                    _mm_srai_epi32::<12>(_mm_add_epi32(
                        _mm_mullo_epi32(
                            _mm_mullo_epi32(x_vector, load_i32_4(b_original)),
                            _mm_set1_epi32(sgr_one_by_x),
                        ),
                        _mm_set1_epi32(1 << 11),
                    ))
                };
                let a_out = unsafe { store_i32_4(a_out) };
                for i in 0..count {
                    sumsq[offset + x + i - 1] = a_out[i];
                    sum[offset + x + i - 1] = x_values[i].as_();
                }
            }
        }

        let src_base = 3 * REST_UNIT_STRIDE + 3;
        for y in 0..h {
            let row = (2 + y) * REST_UNIT_STRIDE + 3;
            for x in (0..w).step_by(4) {
                let a = unsafe { load_coef_4::<BD>(&sum, row + x) };
                let b = unsafe { load_i32_4(core::array::from_fn(|i| sumsq[row + x + i])) };
                let (a, b, shift) = if n == 25 && y % 2 == 1 {
                    let a_lr = unsafe {
                        _mm_add_epi32(
                            load_coef_4::<BD>(&sum, row + x - 1),
                            load_coef_4::<BD>(&sum, row + x + 1),
                        )
                    };
                    let b_lr = unsafe {
                        _mm_add_epi32(
                            load_i32_4(core::array::from_fn(|i| sumsq[row + x + i - 1])),
                            load_i32_4(core::array::from_fn(|i| sumsq[row + x + i + 1])),
                        )
                    };
                    (
                        unsafe {
                            _mm_add_epi32(
                                _mm_mullo_epi32(a, _mm_set1_epi32(6)),
                                _mm_mullo_epi32(a_lr, _mm_set1_epi32(5)),
                            )
                        },
                        unsafe {
                            _mm_add_epi32(
                                _mm_mullo_epi32(b, _mm_set1_epi32(6)),
                                _mm_mullo_epi32(b_lr, _mm_set1_epi32(5)),
                            )
                        },
                        8,
                    )
                } else if n == 25 {
                    let a_vertical = unsafe {
                        _mm_add_epi32(
                            load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE),
                            load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE),
                        )
                    };
                    let b_vertical = unsafe {
                        _mm_add_epi32(
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i - REST_UNIT_STRIDE]
                            })),
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i + REST_UNIT_STRIDE]
                            })),
                        )
                    };
                    let a_diagonal = unsafe {
                        _mm_add_epi32(
                            _mm_add_epi32(
                                load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE - 1),
                                load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE + 1),
                            ),
                            _mm_add_epi32(
                                load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE - 1),
                                load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE + 1),
                            ),
                        )
                    };
                    let b_diagonal = unsafe {
                        _mm_add_epi32(
                            _mm_add_epi32(
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE - 1]
                                })),
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE + 1]
                                })),
                            ),
                            _mm_add_epi32(
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE - 1]
                                })),
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE + 1]
                                })),
                            ),
                        )
                    };
                    (
                        unsafe {
                            _mm_add_epi32(
                                _mm_mullo_epi32(a_vertical, _mm_set1_epi32(6)),
                                _mm_mullo_epi32(a_diagonal, _mm_set1_epi32(5)),
                            )
                        },
                        unsafe {
                            _mm_add_epi32(
                                _mm_mullo_epi32(b_vertical, _mm_set1_epi32(6)),
                                _mm_mullo_epi32(b_diagonal, _mm_set1_epi32(5)),
                            )
                        },
                        9,
                    )
                } else {
                    let a_cross = unsafe {
                        _mm_add_epi32(
                            _mm_add_epi32(
                                _mm_add_epi32(a, load_coef_4::<BD>(&sum, row + x - 1)),
                                load_coef_4::<BD>(&sum, row + x + 1),
                            ),
                            _mm_add_epi32(
                                load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE),
                                load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE),
                            ),
                        )
                    };
                    let b_cross = unsafe {
                        _mm_add_epi32(
                            _mm_add_epi32(
                                _mm_add_epi32(
                                    b,
                                    load_i32_4(core::array::from_fn(|i| sumsq[row + x + i - 1])),
                                ),
                                load_i32_4(core::array::from_fn(|i| sumsq[row + x + i + 1])),
                            ),
                            _mm_add_epi32(
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE]
                                })),
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE]
                                })),
                            ),
                        )
                    };
                    let a_diagonal = unsafe {
                        _mm_add_epi32(
                            _mm_add_epi32(
                                load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE - 1),
                                load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE + 1),
                            ),
                            _mm_add_epi32(
                                load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE - 1),
                                load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE + 1),
                            ),
                        )
                    };
                    let b_diagonal = unsafe {
                        _mm_add_epi32(
                            _mm_add_epi32(
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE - 1]
                                })),
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE + 1]
                                })),
                            ),
                            _mm_add_epi32(
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE - 1]
                                })),
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE + 1]
                                })),
                            ),
                        )
                    };
                    (
                        unsafe {
                            _mm_add_epi32(
                                _mm_mullo_epi32(a_cross, _mm_set1_epi32(4)),
                                _mm_mullo_epi32(a_diagonal, _mm_set1_epi32(3)),
                            )
                        },
                        unsafe {
                            _mm_add_epi32(
                                _mm_mullo_epi32(b_cross, _mm_set1_epi32(4)),
                                _mm_mullo_epi32(b_diagonal, _mm_set1_epi32(3)),
                            )
                        },
                        9,
                    )
                };
                let src = unsafe {
                    load_pixels_4::<BD>(src[src_base + y * REST_UNIT_STRIDE + x..].as_ptr())
                };
                let output = unsafe {
                    _mm_sra_epi32(
                        _mm_add_epi32(
                            _mm_sub_epi32(b, _mm_mullo_epi32(a, src)),
                            _mm_set1_epi32(1 << (shift - 1)),
                        ),
                        _mm_cvtsi32_si128(shift),
                    )
                };
                let output = unsafe { store_i32_4(output) };
                for i in 0..4 {
                    dst[y * 384 + x + i] = output[i].as_();
                }
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(unused_unsafe)] // Arithmetic intrinsics are safe within this target-feature function.
    fn apply_weighted_1<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        filtered: &[BD::Coef; 64 * 384],
        w: usize,
        h: usize,
        weight: i16,
        bd: BD,
    ) {
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let original = unsafe {
                    load_pixels_4::<BD>(
                        (p + (y as isize * p.pixel_stride::<BD>() + x as isize)).as_ptr::<BD>(),
                    )
                };
                let filtered = unsafe { load_coef_4::<BD>(filtered, y * 384 + x) };
                let delta = unsafe {
                    _mm_sra_epi32(
                        _mm_add_epi32(
                            _mm_mullo_epi32(filtered, _mm_set1_epi32(weight as i32)),
                            _mm_set1_epi32(1 << 10),
                        ),
                        _mm_cvtsi32_si128(11),
                    )
                };
                let output = unsafe { clip(_mm_add_epi32(original, delta), 0, bd.into_c()) };
                let dst = p + (y as isize * p.pixel_stride::<BD>() + x as isize);
                unsafe { store_pixels_4::<BD>(dst.as_mut_ptr::<BD>(), output) };
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(unused_unsafe)] // Arithmetic intrinsics are safe within this target-feature function.
    fn apply_weighted_2<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        filtered0: &[BD::Coef; 64 * 384],
        filtered1: &[BD::Coef; 64 * 384],
        w: usize,
        h: usize,
        weight0: i16,
        weight1: i16,
        bd: BD,
    ) {
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let original = unsafe {
                    load_pixels_4::<BD>(
                        (p + (y as isize * p.pixel_stride::<BD>() + x as isize)).as_ptr::<BD>(),
                    )
                };
                let filtered0 = unsafe { load_coef_4::<BD>(filtered0, y * 384 + x) };
                let filtered1 = unsafe { load_coef_4::<BD>(filtered1, y * 384 + x) };
                let delta = unsafe {
                    _mm_sra_epi32(
                        _mm_add_epi32(
                            _mm_add_epi32(
                                _mm_mullo_epi32(filtered0, _mm_set1_epi32(weight0 as i32)),
                                _mm_mullo_epi32(filtered1, _mm_set1_epi32(weight1 as i32)),
                            ),
                            _mm_set1_epi32(1 << 10),
                        ),
                        _mm_cvtsi32_si128(11),
                    )
                };
                let output = unsafe { clip(_mm_add_epi32(original, delta), 0, bd.into_c()) };
                let dst = p + (y as isize * p.pixel_stride::<BD>() + x as isize);
                unsafe { store_pixels_4::<BD>(dst.as_mut_ptr::<BD>(), output) };
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    fn sgr_5x5<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        let mut filtered = [0.as_(); 64 * 384];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let sgr = params.sgr();
        selfguided_filter(&mut filtered, &tmp, w, h, 25, sgr.s0, bd);
        apply_weighted_1(p, &filtered, w, h, sgr.w0, bd);
    }

    #[target_feature(enable = "sse4.1")]
    fn sgr_3x3<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        let mut filtered = [0.as_(); 64 * 384];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let sgr = params.sgr();
        selfguided_filter(&mut filtered, &tmp, w, h, 9, sgr.s1, bd);
        apply_weighted_1(p, &filtered, w, h, sgr.w1, bd);
    }

    #[target_feature(enable = "sse4.1")]
    fn sgr_mix<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        let mut filtered0 = [0.as_(); 64 * 384];
        let mut filtered1 = [0.as_(); 64 * 384];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let sgr = params.sgr();
        selfguided_filter(&mut filtered0, &tmp, w, h, 25, sgr.s0, bd);
        selfguided_filter(&mut filtered1, &tmp, w, h, 9, sgr.s1, bd);
        apply_weighted_2(p, &filtered0, &filtered1, w, h, sgr.w0, sgr.w1, bd);
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`] after SSE4.1 detection.
    #[target_feature(enable = "sse4.1")]
    unsafe fn sgr_erased<BD: BitDepth, const KIND: usize>(
        left: *const LeftPixelRow<DynPixel>,
        lpf_ptr: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = unsafe { FFISafe::from_with_offset(p) };
        let lpf = unsafe { FFISafe::get(lpf) };
        let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
        let left = unsafe { slice::from_raw_parts(left.cast(), h as usize) };
        let bd = BD::from_c(bitdepth_max);
        match KIND {
            0 => sgr_5x5(
                p, left, lpf, lpf_off, w as usize, h as usize, params, edges, bd,
            ),
            1 => sgr_3x3(
                p, left, lpf, lpf_off, w as usize, h as usize, params, edges, bd,
            ),
            2 => sgr_mix(
                p, left, lpf, lpf_off, w as usize, h as usize, params, edges, bd,
            ),
            _ => unreachable!(),
        }
    }

    macro_rules! sgr_erased_wrapper {
        ($name:ident, $kind:literal) => {
            #[target_feature(enable = "sse4.1")]
            pub(super) unsafe extern "C" fn $name<BD: BitDepth>(
                _p_ptr: *mut DynPixel,
                _stride: ptrdiff_t,
                left: *const LeftPixelRow<DynPixel>,
                lpf_ptr: *const DynPixel,
                w: c_int,
                h: c_int,
                params: &LooprestorationParams,
                edges: LrEdgeFlags,
                bitdepth_max: c_int,
                p: FFISafeRav1dPictureDataComponentOffset,
                lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
            ) {
                unsafe {
                    sgr_erased::<BD, $kind>(
                        left,
                        lpf_ptr,
                        w,
                        h,
                        params,
                        edges,
                        bitdepth_max,
                        p,
                        lpf,
                    )
                };
            }
        };
    }

    sgr_erased_wrapper!(sgr_5x5_erased, 0);
    sgr_erased_wrapper!(sgr_3x3_erased, 1);
    sgr_erased_wrapper!(sgr_mix_erased, 2);

    #[target_feature(enable = "sse4.1")]
    #[allow(unused_unsafe)] // Arithmetic intrinsics are safe within this target-feature function.
    fn wiener<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.into(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let mut hor = [0u16; (64 + 3 + 3) * REST_UNIT_STRIDE];
        let bitdepth = bd.bitdepth().as_::<i32>();
        let round_h = 3 + (bitdepth == 12) as i32 * 2;
        let clip_limit = 1 << bitdepth + 1 + 7 - round_h;
        let zero = unsafe { _mm_setzero_si128() };
        for y in 0..h + 6 {
            for x in (0..w).step_by(4) {
                if x + 4 > w {
                    // The restoration-unit widths are multiples of four.
                    unreachable!();
                }
                let mut sum = unsafe { _mm_set1_epi32(1 << bitdepth + 6) };
                if BD::BPC == BPC::BPC8 {
                    let center = unsafe {
                        load_pixels_4::<BD>(tmp[y * REST_UNIT_STRIDE + x + 3..].as_ptr())
                    };
                    sum =
                        unsafe { _mm_add_epi32(sum, _mm_mullo_epi32(center, _mm_set1_epi32(128))) };
                }
                for k in 0..7 {
                    let values = unsafe {
                        load_pixels_4::<BD>(tmp[y * REST_UNIT_STRIDE + x + k..].as_ptr())
                    };
                    sum = unsafe {
                        _mm_add_epi32(
                            sum,
                            _mm_mullo_epi32(values, _mm_set1_epi32(params.filter[0][k] as i32)),
                        )
                    };
                }
                let sum = unsafe {
                    _mm_sra_epi32(
                        _mm_add_epi32(sum, _mm_set1_epi32(1 << round_h - 1)),
                        _mm_cvtsi32_si128(round_h),
                    )
                };
                let sum = unsafe { clip(sum, 0, clip_limit - 1) };
                let sum = unsafe { _mm_packs_epi32(sum, zero) };
                unsafe {
                    _mm_storel_epi64(hor[y * REST_UNIT_STRIDE + x..].as_mut_ptr().cast(), sum)
                };
            }
        }
        let round_v = 11 - (bitdepth == 12) as i32 * 2;
        let round_offset = 1 << bitdepth + round_v - 1;
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let mut sum = unsafe { _mm_set1_epi32(-round_offset) };
                for k in 0..7 {
                    let values = unsafe {
                        _mm_loadl_epi64(hor[(y + k) * REST_UNIT_STRIDE + x..].as_ptr().cast())
                    };
                    let values = unsafe { _mm_unpacklo_epi16(values, zero) };
                    sum = unsafe {
                        _mm_add_epi32(
                            sum,
                            _mm_mullo_epi32(values, _mm_set1_epi32(params.filter[1][k] as i32)),
                        )
                    };
                }
                let sum = unsafe {
                    _mm_sra_epi32(
                        _mm_add_epi32(sum, _mm_set1_epi32(1 << round_v - 1)),
                        _mm_cvtsi32_si128(round_v),
                    )
                };
                let sum = unsafe { clip(sum, 0, bd.into_c()) };
                let dst = p + (y as isize * p.pixel_stride::<BD>() + x as isize);
                unsafe { store_pixels_4::<BD>(dst.as_mut_ptr::<BD>(), sum) };
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe extern "C" fn wiener_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf_ptr: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = unsafe { FFISafe::from_with_offset(p) };
        let lpf = unsafe { FFISafe::get(lpf) };
        let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
        let left = unsafe { slice::from_raw_parts(left.cast(), h as usize) };
        wiener(
            p,
            left,
            lpf,
            lpf_off,
            w as usize,
            h as usize,
            params,
            edges,
            BD::from_c(bitdepth_max),
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        #[test]
        fn sgr_sse41_matches_scalar_without_external_edges() {
            if !is_x86_feature_detected!("sse4.1") {
                return;
            }
            const W: usize = 64;
            const H: usize = 7;
            #[repr(align(64))]
            struct Aligned([u8; W * H]);
            let mut scalar_pixels = Aligned(core::array::from_fn(|i| 32 + (i * 17 % 192) as u8));
            let mut simd_pixels = Aligned(scalar_pixels.0);
            let original = scalar_pixels.0;
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
            let simd = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd_pixels.0, W);
            let mut scalar_lpf = AlignedVec64::new();
            scalar_lpf.resize(1, 0);
            let mut simd_lpf = AlignedVec64::new();
            simd_lpf.resize(1, 0);
            let scalar_lpf = DisjointMut::new(scalar_lpf);
            let simd_lpf = DisjointMut::new(simd_lpf);
            let left = [[0u8; 4]; H];
            let mut params = LooprestorationParams::default();
            *params.sgr_mut() = LooprestorationParamsSgr {
                s0: 140,
                s1: 3236,
                w0: 45,
                w1: 53,
            };
            let bd = BitDepth8::new(());

            let mut check = |kind: usize| {
                scalar_pixels.0 = original;
                simd_pixels.0 = original;
                match kind {
                    0 => sgr_5x5_rust(
                        scalar.with_offset::<BitDepth8>(),
                        &left,
                        &scalar_lpf,
                        0,
                        W,
                        H,
                        &params,
                        LrEdgeFlags::empty(),
                        bd,
                    ),
                    1 => sgr_3x3_rust(
                        scalar.with_offset::<BitDepth8>(),
                        &left,
                        &scalar_lpf,
                        0,
                        W,
                        H,
                        &params,
                        LrEdgeFlags::empty(),
                        bd,
                    ),
                    2 => sgr_mix_rust(
                        scalar.with_offset::<BitDepth8>(),
                        &left,
                        &scalar_lpf,
                        0,
                        W,
                        H,
                        &params,
                        LrEdgeFlags::empty(),
                        bd,
                    ),
                    _ => unreachable!(),
                }
                unsafe {
                    match kind {
                        0 => sgr_5x5(
                            simd.with_offset::<BitDepth8>(),
                            &left,
                            &simd_lpf,
                            0,
                            W,
                            H,
                            &params,
                            LrEdgeFlags::empty(),
                            bd,
                        ),
                        1 => sgr_3x3(
                            simd.with_offset::<BitDepth8>(),
                            &left,
                            &simd_lpf,
                            0,
                            W,
                            H,
                            &params,
                            LrEdgeFlags::empty(),
                            bd,
                        ),
                        2 => sgr_mix(
                            simd.with_offset::<BitDepth8>(),
                            &left,
                            &simd_lpf,
                            0,
                            W,
                            H,
                            &params,
                            LrEdgeFlags::empty(),
                            bd,
                        ),
                        _ => unreachable!(),
                    }
                }
                assert_eq!(simd_pixels.0, scalar_pixels.0, "kind={kind}");
            };
            check(0);
            check(1);
            check(2);

            #[repr(align(64))]
            struct Aligned16([u16; W * H]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 80 + (i * 29 % 940) as u16));
            let mut simd_pixels = Aligned16(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
            let simd = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd_pixels.0, W);
            let left = [[0u16; 4]; H];
            let bd = BitDepth16::new(1023);
            sgr_mix_rust(
                scalar.with_offset::<BitDepth16>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                sgr_mix(
                    simd.with_offset::<BitDepth16>(),
                    &left,
                    &simd_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(simd_pixels.0, scalar_pixels.0, "16bpc mix");
        }

        #[test]
        fn wiener_sse41_matches_scalar_without_external_edges() {
            if !is_x86_feature_detected!("sse4.1") {
                return;
            }
            const W: usize = 8;
            const H: usize = 8;
            #[repr(align(64))]
            struct Aligned([u8; W * H]);
            let mut scalar_pixels = Aligned(core::array::from_fn(|i| 32 + (i % 192) as u8));
            let mut simd_pixels = Aligned(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
            let simd = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd_pixels.0, W);
            let mut scalar_lpf = AlignedVec64::new();
            scalar_lpf.resize(1, 0);
            let mut simd_lpf = AlignedVec64::new();
            simd_lpf.resize(1, 0);
            let scalar_lpf = DisjointMut::new(scalar_lpf);
            let simd_lpf = DisjointMut::new(simd_lpf);
            let left = [[0u8; 4]; H];
            let params = LooprestorationParams {
                filter: [[3, -7, 15, 106, 15, -7, 3, 0]; 2],
            };
            let bd = BitDepth8::new(());
            wiener_rust(
                scalar.with_offset::<BitDepth8>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                wiener(
                    simd.with_offset::<BitDepth8>(),
                    &left,
                    &simd_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                );
            }
            assert_eq!(simd_pixels.0, scalar_pixels.0);

            #[repr(align(64))]
            struct Aligned16([u16; W * H]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 128 + (i % 768) as u16));
            let mut simd_pixels = Aligned16(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
            let simd = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd_pixels.0, W);
            let left16 = [[0u16; 4]; H];
            let bd = BitDepth16::new(1023);
            wiener_rust(
                scalar.with_offset::<BitDepth16>(),
                &left16,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                wiener(
                    simd.with_offset::<BitDepth16>(),
                    &left16,
                    &simd_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                );
            }
            assert_eq!(simd_pixels.0, scalar_pixels.0);
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
mod neon_intrinsics {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64 as neon_arch;
    #[cfg(target_arch = "arm")]
    use std::arch::arm as neon_arch;

    use neon_arch::{
        int32x4_t, vaddq_s32, vdupq_n_s32, vget_low_u16, vld1_u16, vld1_u8, vld1q_s32, vmaxq_s32,
        vminq_s32, vmlaq_n_s32, vmlaq_s32, vmovl_u16, vmovl_u8, vmulq_n_s32, vmulq_s32,
        vqmovun_s32, vreinterpretq_s32_u32, vshrq_n_s32, vst1_u16, vst1q_s32, vsubq_s32,
    };

    use super::*;

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn load_pixels_4<BD: BitDepth>(src: *const BD::Pixel) -> int32x4_t {
        if BD::BPC == BPC::BPC8 {
            let pixels = unsafe { vld1_u8(src.cast()) };
            let pixels = vmovl_u8(pixels);
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(pixels)))
        } else {
            vreinterpretq_s32_u32(vmovl_u16(unsafe { vld1_u16(src.cast()) }))
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn store_pixels_4<BD: BitDepth>(dst: *mut BD::Pixel, pixels: int32x4_t, bd: BD) {
        let mut values = [0i32; 4];
        unsafe { vst1q_s32(values.as_mut_ptr(), pixels) };
        for (i, &value) in values.iter().enumerate() {
            unsafe { dst.add(i).write(bd.iclip_pixel(value)) };
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn load_i32_4(values: [i32; 4]) -> int32x4_t {
        unsafe { vld1q_s32(values.as_ptr()) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn store_i32_4(values: int32x4_t) -> [i32; 4] {
        let mut output = [0; 4];
        unsafe { vst1q_s32(output.as_mut_ptr(), values) };
        output
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn load_coef_4<BD: BitDepth>(values: &[BD::Coef], start: usize) -> int32x4_t {
        unsafe { load_i32_4(core::array::from_fn(|i| values[start + i].as_::<i32>())) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn boxsum3<BD: BitDepth>(
        sumsq: &mut [i32; (64 + 2 + 2) * REST_UNIT_STRIDE],
        sum: &mut [BD::Coef; (64 + 2 + 2) * REST_UNIT_STRIDE],
        src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
        w: usize,
        h: usize,
    ) {
        for y in 1..h - 3 {
            for x in (2..w - 2).step_by(4) {
                let count = cmp::min(4, w - 2 - x);
                let mut sum_vector = vdupq_n_s32(0);
                let mut sumsq_vector = vdupq_n_s32(0);
                for dy in 0..3 {
                    for dx in 0..3 {
                        let values = core::array::from_fn(|i| {
                            if i < count {
                                src[(y + dy) * REST_UNIT_STRIDE + x - 1 + dx + i].as_()
                            } else {
                                0
                            }
                        });
                        let values = unsafe { load_i32_4(values) };
                        sum_vector = vaddq_s32(sum_vector, values);
                        sumsq_vector = vmlaq_s32(sumsq_vector, values, values);
                    }
                }
                let sum_vector = unsafe { store_i32_4(sum_vector) };
                let sumsq_vector = unsafe { store_i32_4(sumsq_vector) };
                for i in 0..count {
                    sum[y * REST_UNIT_STRIDE + x + i] = sum_vector[i].as_();
                    sumsq[y * REST_UNIT_STRIDE + x + i] = sumsq_vector[i];
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn boxsum5<BD: BitDepth>(
        sumsq: &mut [i32; (64 + 2 + 2) * REST_UNIT_STRIDE],
        sum: &mut [BD::Coef; (64 + 2 + 2) * REST_UNIT_STRIDE],
        src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
        w: usize,
        h: usize,
    ) {
        for y in 1..h - 3 {
            for x in (2..w - 2).step_by(4) {
                let count = cmp::min(4, w - 2 - x);
                let mut sum_vector = vdupq_n_s32(0);
                let mut sumsq_vector = vdupq_n_s32(0);
                for dy in 0..5 {
                    for dx in 0..5 {
                        let values = core::array::from_fn(|i| {
                            if i < count {
                                src[(y + dy - 1) * REST_UNIT_STRIDE + x + dx - 2 + i].as_()
                            } else {
                                0
                            }
                        });
                        let values = unsafe { load_i32_4(values) };
                        sum_vector = vaddq_s32(sum_vector, values);
                        sumsq_vector = vmlaq_s32(sumsq_vector, values, values);
                    }
                }
                let sum_vector = unsafe { store_i32_4(sum_vector) };
                let sumsq_vector = unsafe { store_i32_4(sumsq_vector) };
                for i in 0..count {
                    sum[y * REST_UNIT_STRIDE + x + i] = sum_vector[i].as_();
                    sumsq[y * REST_UNIT_STRIDE + x + i] = sumsq_vector[i];
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn wiener<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        assert_eq!(w & 3, 0);
        let mut tmp = [0.into(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let mut hor = [0u16; (64 + 3 + 3) * REST_UNIT_STRIDE];
        let bitdepth = bd.bitdepth().as_::<i32>();
        let round_h = 3 + (bitdepth == 12) as i32 * 2;
        let clip_limit = 1 << bitdepth + 1 + 7 - round_h;
        let zero = vdupq_n_s32(0);
        let clip_h = vdupq_n_s32(clip_limit - 1);

        for y in 0..h + 6 {
            for x in (0..w).step_by(4) {
                let mut sum = vdupq_n_s32(1 << bitdepth + 6);
                if BD::BPC == BPC::BPC8 {
                    let center = unsafe {
                        load_pixels_4::<BD>(tmp[y * REST_UNIT_STRIDE + x + 3..].as_ptr())
                    };
                    sum = vmlaq_n_s32(sum, center, 128);
                }
                for k in 0..7 {
                    let values = unsafe {
                        load_pixels_4::<BD>(tmp[y * REST_UNIT_STRIDE + x + k..].as_ptr())
                    };
                    sum = vmlaq_n_s32(sum, values, params.filter[0][k] as i32);
                }
                let sum = vaddq_s32(sum, vdupq_n_s32(1 << (round_h - 1)));
                let sum = if round_h == 3 {
                    vshrq_n_s32::<3>(sum)
                } else {
                    vshrq_n_s32::<5>(sum)
                };
                let sum = vminq_s32(vmaxq_s32(sum, zero), clip_h);
                unsafe {
                    vst1_u16(
                        hor[y * REST_UNIT_STRIDE + x..].as_mut_ptr(),
                        vqmovun_s32(sum),
                    )
                };
            }
        }

        let round_v = 11 - (bitdepth == 12) as i32 * 2;
        let round_offset = 1 << bitdepth + round_v - 1;
        let clip_v = vdupq_n_s32(bd.into_c());
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let mut sum = vdupq_n_s32(-round_offset);
                for k in 0..7 {
                    let values = vreinterpretq_s32_u32(vmovl_u16(unsafe {
                        vld1_u16(hor[(y + k) * REST_UNIT_STRIDE + x..].as_ptr())
                    }));
                    sum = vmlaq_n_s32(sum, values, params.filter[1][k] as i32);
                }
                let sum = vaddq_s32(sum, vdupq_n_s32(1 << (round_v - 1)));
                let sum = if round_v == 11 {
                    vshrq_n_s32::<11>(sum)
                } else {
                    vshrq_n_s32::<9>(sum)
                };
                let sum = vminq_s32(vmaxq_s32(sum, zero), clip_v);
                let dst = p + (y as isize * p.pixel_stride::<BD>() + x as isize);
                unsafe { store_pixels_4::<BD>(dst.as_mut_ptr::<BD>(), sum, bd) };
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn wiener_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf_ptr: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = unsafe { FFISafe::from_with_offset(p) };
        let lpf = unsafe { FFISafe::get(lpf) };
        let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
        let left = unsafe { slice::from_raw_parts(left.cast(), h as usize) };
        wiener(
            p,
            left,
            lpf,
            lpf_off,
            w as usize,
            h as usize,
            params,
            edges,
            BD::from_c(bitdepth_max),
        );
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn selfguided_filter_3x3<BD: BitDepth>(
        dst: &mut [BD::Coef; 64 * 384],
        src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
        w: usize,
        h: usize,
        s: c_uint,
        bd: BD,
    ) {
        assert_eq!(w & 3, 0);
        let mut sumsq = [0; (64 + 2 + 2) * REST_UNIT_STRIDE];
        let mut sum = [0.as_::<BD::Coef>(); (64 + 2 + 2) * REST_UNIT_STRIDE];
        boxsum3::<BD>(&mut sumsq, &mut sum, src, w + 6, h + 6);
        let bitdepth_min_8 = bd.bitdepth() - 8;
        let round_a = (1 << (2 * bitdepth_min_8) >> 1) as i32;
        let round_b = (1 << bitdepth_min_8 >> 1) as i32;
        let base = REST_UNIT_STRIDE + 3;
        let zero = vdupq_n_s32(0);
        for row in 0..h + 2 {
            let offset = base + row * REST_UNIT_STRIDE;
            for x in (0..w + 2).step_by(4) {
                let count = cmp::min(4, w + 2 - x);
                let a = unsafe {
                    load_i32_4(core::array::from_fn(|i| {
                        if i < count {
                            sumsq[offset + x + i - 1]
                        } else {
                            0
                        }
                    }))
                };
                let b_original = core::array::from_fn(|i| {
                    if i < count {
                        sum[offset + x + i - 1].as_::<i32>()
                    } else {
                        0
                    }
                });
                let b = unsafe { load_i32_4(b_original) };
                let a = vaddq_s32(a, vdupq_n_s32(round_a));
                let b = vaddq_s32(b, vdupq_n_s32(round_b));
                let a = match bitdepth_min_8 {
                    0 => a,
                    2 => vshrq_n_s32::<4>(a),
                    4 => vshrq_n_s32::<8>(a),
                    _ => unreachable!(),
                };
                let b = match bitdepth_min_8 {
                    0 => b,
                    2 => vshrq_n_s32::<2>(b),
                    4 => vshrq_n_s32::<4>(b),
                    _ => unreachable!(),
                };
                let p = vmaxq_s32(vsubq_s32(vmulq_n_s32(a, 9), vmulq_s32(b, b)), zero);
                let z =
                    vshrq_n_s32::<20>(vaddq_s32(vmulq_n_s32(p, s as i32), vdupq_n_s32(1 << 19)));
                let z = unsafe { store_i32_4(z) };
                let x_values = core::array::from_fn(|i| {
                    if i < count {
                        dav1d_sgr_x_by_x[cmp::min(z[i] as u32, 255) as usize] as i32
                    } else {
                        0
                    }
                });
                let a_out = vshrq_n_s32::<12>(vaddq_s32(
                    vmulq_n_s32(
                        vmulq_s32(unsafe { load_i32_4(x_values) }, unsafe {
                            load_i32_4(b_original)
                        }),
                        455,
                    ),
                    vdupq_n_s32(1 << 11),
                ));
                let a_out = unsafe { store_i32_4(a_out) };
                for i in 0..count {
                    sumsq[offset + x + i - 1] = a_out[i];
                    sum[offset + x + i - 1] = x_values[i].as_();
                }
            }
        }

        let src_base = 3 * REST_UNIT_STRIDE + 3;
        for y in 0..h {
            let row = (2 + y) * REST_UNIT_STRIDE + 3;
            for x in (0..w).step_by(4) {
                let a = unsafe { load_coef_4::<BD>(&sum, row + x) };
                let b = unsafe { load_i32_4(core::array::from_fn(|i| sumsq[row + x + i])) };
                let a_cross = vaddq_s32(
                    vaddq_s32(
                        vaddq_s32(a, unsafe { load_coef_4::<BD>(&sum, row + x - 1) }),
                        unsafe { load_coef_4::<BD>(&sum, row + x + 1) },
                    ),
                    vaddq_s32(
                        unsafe { load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE) },
                        unsafe { load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE) },
                    ),
                );
                let b_cross = vaddq_s32(
                    vaddq_s32(
                        vaddq_s32(b, unsafe {
                            load_i32_4(core::array::from_fn(|i| sumsq[row + x + i - 1]))
                        }),
                        unsafe { load_i32_4(core::array::from_fn(|i| sumsq[row + x + i + 1])) },
                    ),
                    vaddq_s32(
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i - REST_UNIT_STRIDE]
                            }))
                        },
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i + REST_UNIT_STRIDE]
                            }))
                        },
                    ),
                );
                let a_diagonal = vaddq_s32(
                    vaddq_s32(
                        unsafe { load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE - 1) },
                        unsafe { load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE + 1) },
                    ),
                    vaddq_s32(
                        unsafe { load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE - 1) },
                        unsafe { load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE + 1) },
                    ),
                );
                let b_diagonal = vaddq_s32(
                    vaddq_s32(
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i - REST_UNIT_STRIDE - 1]
                            }))
                        },
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i - REST_UNIT_STRIDE + 1]
                            }))
                        },
                    ),
                    vaddq_s32(
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i + REST_UNIT_STRIDE - 1]
                            }))
                        },
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i + REST_UNIT_STRIDE + 1]
                            }))
                        },
                    ),
                );
                let a = vaddq_s32(vmulq_n_s32(a_cross, 4), vmulq_n_s32(a_diagonal, 3));
                let b = vaddq_s32(vmulq_n_s32(b_cross, 4), vmulq_n_s32(b_diagonal, 3));
                let src = unsafe {
                    load_pixels_4::<BD>(src[src_base + y * REST_UNIT_STRIDE + x..].as_ptr())
                };
                let output = vshrq_n_s32::<9>(vaddq_s32(
                    vsubq_s32(b, vmulq_s32(a, src)),
                    vdupq_n_s32(1 << 8),
                ));
                let output = unsafe { store_i32_4(output) };
                for i in 0..4 {
                    dst[y * 384 + x + i] = output[i].as_();
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn selfguided_filter_5x5<BD: BitDepth>(
        dst: &mut [BD::Coef; 64 * 384],
        src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
        w: usize,
        h: usize,
        s: c_uint,
        bd: BD,
    ) {
        assert_eq!(w & 3, 0);
        let mut sumsq = [0; (64 + 2 + 2) * REST_UNIT_STRIDE];
        let mut sum = [0.as_::<BD::Coef>(); (64 + 2 + 2) * REST_UNIT_STRIDE];
        boxsum5::<BD>(&mut sumsq, &mut sum, src, w + 6, h + 6);
        let bitdepth_min_8 = bd.bitdepth() - 8;
        let round_a = (1 << (2 * bitdepth_min_8) >> 1) as i32;
        let round_b = (1 << bitdepth_min_8 >> 1) as i32;
        let base = REST_UNIT_STRIDE + 3;
        let zero = vdupq_n_s32(0);
        for row in (0..h + 2).step_by(2) {
            let offset = base + row * REST_UNIT_STRIDE;
            for x in (0..w + 2).step_by(4) {
                let count = cmp::min(4, w + 2 - x);
                let a = unsafe {
                    load_i32_4(core::array::from_fn(|i| {
                        if i < count {
                            sumsq[offset + x + i - 1]
                        } else {
                            0
                        }
                    }))
                };
                let b_original = core::array::from_fn(|i| {
                    if i < count {
                        sum[offset + x + i - 1].as_::<i32>()
                    } else {
                        0
                    }
                });
                let b = unsafe { load_i32_4(b_original) };
                let a = vaddq_s32(a, vdupq_n_s32(round_a));
                let b = vaddq_s32(b, vdupq_n_s32(round_b));
                let a = match bitdepth_min_8 {
                    0 => a,
                    2 => vshrq_n_s32::<4>(a),
                    4 => vshrq_n_s32::<8>(a),
                    _ => unreachable!(),
                };
                let b = match bitdepth_min_8 {
                    0 => b,
                    2 => vshrq_n_s32::<2>(b),
                    4 => vshrq_n_s32::<4>(b),
                    _ => unreachable!(),
                };
                let p = vmaxq_s32(vsubq_s32(vmulq_n_s32(a, 25), vmulq_s32(b, b)), zero);
                let z = unsafe {
                    store_i32_4(vshrq_n_s32::<20>(vaddq_s32(
                        vmulq_n_s32(p, s as i32),
                        vdupq_n_s32(1 << 19),
                    )))
                };
                let x_values = core::array::from_fn(|i| {
                    if i < count {
                        dav1d_sgr_x_by_x[cmp::min(z[i] as u32, 255) as usize] as i32
                    } else {
                        0
                    }
                });
                let a_out = vshrq_n_s32::<12>(vaddq_s32(
                    vmulq_n_s32(
                        vmulq_s32(unsafe { load_i32_4(x_values) }, unsafe {
                            load_i32_4(b_original)
                        }),
                        164,
                    ),
                    vdupq_n_s32(1 << 11),
                ));
                let a_out = unsafe { store_i32_4(a_out) };
                for i in 0..count {
                    sumsq[offset + x + i - 1] = a_out[i];
                    sum[offset + x + i - 1] = x_values[i].as_();
                }
            }
        }
        let src_base = 3 * REST_UNIT_STRIDE + 3;
        for y in 0..h {
            let row = (2 + y) * REST_UNIT_STRIDE + 3;
            for x in (0..w).step_by(4) {
                let a = unsafe { load_coef_4::<BD>(&sum, row + x) };
                let b = unsafe { load_i32_4(core::array::from_fn(|i| sumsq[row + x + i])) };
                let (a, b, shift) = if y & 1 != 0 {
                    let a_lr = vaddq_s32(unsafe { load_coef_4::<BD>(&sum, row + x - 1) }, unsafe {
                        load_coef_4::<BD>(&sum, row + x + 1)
                    });
                    let b_lr = vaddq_s32(
                        unsafe { load_i32_4(core::array::from_fn(|i| sumsq[row + x + i - 1])) },
                        unsafe { load_i32_4(core::array::from_fn(|i| sumsq[row + x + i + 1])) },
                    );
                    (
                        vaddq_s32(vmulq_n_s32(a, 6), vmulq_n_s32(a_lr, 5)),
                        vaddq_s32(vmulq_n_s32(b, 6), vmulq_n_s32(b_lr, 5)),
                        8,
                    )
                } else {
                    let a_vertical = vaddq_s32(
                        unsafe { load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE) },
                        unsafe { load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE) },
                    );
                    let b_vertical = vaddq_s32(
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i - REST_UNIT_STRIDE]
                            }))
                        },
                        unsafe {
                            load_i32_4(core::array::from_fn(|i| {
                                sumsq[row + x + i + REST_UNIT_STRIDE]
                            }))
                        },
                    );
                    let a_diagonal = vaddq_s32(
                        vaddq_s32(
                            unsafe { load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE - 1) },
                            unsafe { load_coef_4::<BD>(&sum, row + x - REST_UNIT_STRIDE + 1) },
                        ),
                        vaddq_s32(
                            unsafe { load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE - 1) },
                            unsafe { load_coef_4::<BD>(&sum, row + x + REST_UNIT_STRIDE + 1) },
                        ),
                    );
                    let b_diagonal = vaddq_s32(
                        vaddq_s32(
                            unsafe {
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE - 1]
                                }))
                            },
                            unsafe {
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i - REST_UNIT_STRIDE + 1]
                                }))
                            },
                        ),
                        vaddq_s32(
                            unsafe {
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE - 1]
                                }))
                            },
                            unsafe {
                                load_i32_4(core::array::from_fn(|i| {
                                    sumsq[row + x + i + REST_UNIT_STRIDE + 1]
                                }))
                            },
                        ),
                    );
                    (
                        vaddq_s32(vmulq_n_s32(a_vertical, 6), vmulq_n_s32(a_diagonal, 5)),
                        vaddq_s32(vmulq_n_s32(b_vertical, 6), vmulq_n_s32(b_diagonal, 5)),
                        9,
                    )
                };
                let src = unsafe {
                    load_pixels_4::<BD>(src[src_base + y * REST_UNIT_STRIDE + x..].as_ptr())
                };
                let output = vaddq_s32(
                    vsubq_s32(b, vmulq_s32(a, src)),
                    vdupq_n_s32(1 << (shift - 1)),
                );
                let output = if shift == 8 {
                    vshrq_n_s32::<8>(output)
                } else {
                    vshrq_n_s32::<9>(output)
                };
                let output = unsafe { store_i32_4(output) };
                for i in 0..4 {
                    dst[y * 384 + x + i] = output[i].as_();
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn apply_weighted_1<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        filtered: &[BD::Coef; 64 * 384],
        w: usize,
        h: usize,
        weight: i16,
        bd: BD,
    ) {
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let src = p + (y as isize * p.pixel_stride::<BD>() + x as isize);
                let original = unsafe { load_pixels_4::<BD>(src.as_ptr::<BD>()) };
                let filtered = unsafe { load_coef_4::<BD>(filtered, y * 384 + x) };
                let delta = vshrq_n_s32::<11>(vaddq_s32(
                    vmulq_n_s32(filtered, weight as i32),
                    vdupq_n_s32(1 << 10),
                ));
                unsafe {
                    store_pixels_4::<BD>(src.as_mut_ptr::<BD>(), vaddq_s32(original, delta), bd)
                };
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn apply_weighted_2<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        filtered0: &[BD::Coef; 64 * 384],
        filtered1: &[BD::Coef; 64 * 384],
        w: usize,
        h: usize,
        weight0: i16,
        weight1: i16,
        bd: BD,
    ) {
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let dst = p + (y as isize * p.pixel_stride::<BD>() + x as isize);
                let original = unsafe { load_pixels_4::<BD>(dst.as_ptr::<BD>()) };
                let filtered0 = unsafe { load_coef_4::<BD>(filtered0, y * 384 + x) };
                let filtered1 = unsafe { load_coef_4::<BD>(filtered1, y * 384 + x) };
                let delta = vshrq_n_s32::<11>(vaddq_s32(
                    vaddq_s32(
                        vmulq_n_s32(filtered0, weight0 as i32),
                        vmulq_n_s32(filtered1, weight1 as i32),
                    ),
                    vdupq_n_s32(1 << 10),
                ));
                unsafe {
                    store_pixels_4::<BD>(dst.as_mut_ptr::<BD>(), vaddq_s32(original, delta), bd)
                };
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn sgr_3x3<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        let mut filtered = [0.as_(); 64 * 384];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let sgr = params.sgr();
        selfguided_filter_3x3(&mut filtered, &tmp, w, h, sgr.s1, bd);
        apply_weighted_1(p, &filtered, w, h, sgr.w1, bd);
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn sgr_5x5<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        let mut filtered = [0.as_(); 64 * 384];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let sgr = params.sgr();
        selfguided_filter_5x5(&mut filtered, &tmp, w, h, sgr.s0, bd);
        apply_weighted_1(p, &filtered, w, h, sgr.w0, bd);
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    fn sgr_mix<BD: BitDepth>(
        p: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: &DisjointMut<AlignedVec64<u8>>,
        lpf_off: isize,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
        let mut filtered0 = [0.as_(); 64 * 384];
        let mut filtered1 = [0.as_(); 64 * 384];
        padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
        let sgr = params.sgr();
        selfguided_filter_5x5(&mut filtered0, &tmp, w, h, sgr.s0, bd);
        selfguided_filter_3x3(&mut filtered1, &tmp, w, h, sgr.s1, bd);
        apply_weighted_2(p, &filtered0, &filtered1, w, h, sgr.w0, sgr.w1, bd);
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn sgr_3x3_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf_ptr: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = unsafe { FFISafe::from_with_offset(p) };
        let lpf = unsafe { FFISafe::get(lpf) };
        let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
        let left = unsafe { slice::from_raw_parts(left.cast(), h as usize) };
        sgr_3x3(
            p,
            left,
            lpf,
            lpf_off,
            w as usize,
            h as usize,
            params,
            edges,
            BD::from_c(bitdepth_max),
        );
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn sgr_5x5_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf_ptr: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = unsafe { FFISafe::from_with_offset(p) };
        let lpf = unsafe { FFISafe::get(lpf) };
        let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
        let left = unsafe { slice::from_raw_parts(left.cast(), h as usize) };
        sgr_5x5(
            p,
            left,
            lpf,
            lpf_off,
            w as usize,
            h as usize,
            params,
            edges,
            BD::from_c(bitdepth_max),
        );
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn sgr_mix_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf_ptr: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = unsafe { FFISafe::from_with_offset(p) };
        let lpf = unsafe { FFISafe::get(lpf) };
        let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
        let left = unsafe { slice::from_raw_parts(left.cast(), h as usize) };
        sgr_mix(
            p,
            left,
            lpf,
            lpf_off,
            w as usize,
            h as usize,
            params,
            edges,
            BD::from_c(bitdepth_max),
        );
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        #[test]
        fn wiener_neon_matches_scalar_without_external_edges() {
            const W: usize = 8;
            const H: usize = 8;
            let params = LooprestorationParams {
                filter: [[3, -7, 15, 106, 15, -7, 3, 0]; 2],
            };
            let mut scalar_lpf = AlignedVec64::new();
            scalar_lpf.resize(1, 0);
            let mut neon_lpf = AlignedVec64::new();
            neon_lpf.resize(1, 0);
            let scalar_lpf = DisjointMut::new(scalar_lpf);
            let neon_lpf = DisjointMut::new(neon_lpf);

            #[repr(align(64))]
            struct Aligned8([u8; W * H]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 32 + (i % 192) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
            let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, W);
            let left = [[0u8; 4]; H];
            let bd = BitDepth8::new(());
            wiener_rust(
                scalar.with_offset::<BitDepth8>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                wiener(
                    neon.with_offset::<BitDepth8>(),
                    &left,
                    &neon_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(neon_pixels.0, scalar_pixels.0, "8-bit");

            #[repr(align(64))]
            struct Aligned16([u16; W * H]);
            for bitdepth_max in [1023u16, 4095] {
                let mut scalar_pixels = Aligned16(core::array::from_fn(|i| {
                    ((i * 977 + 128) % (usize::from(bitdepth_max) + 1)) as u16
                }));
                let mut neon_pixels = Aligned16(scalar_pixels.0);
                let scalar =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
                let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, W);
                let left = [[0u16; 4]; H];
                let bd = BitDepth16::new(bitdepth_max);
                wiener_rust(
                    scalar.with_offset::<BitDepth16>(),
                    &left,
                    &scalar_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                );
                unsafe {
                    wiener(
                        neon.with_offset::<BitDepth16>(),
                        &left,
                        &neon_lpf,
                        0,
                        W,
                        H,
                        &params,
                        LrEdgeFlags::empty(),
                        bd,
                    )
                };
                assert_eq!(neon_pixels.0, scalar_pixels.0, "bdmax={bitdepth_max}");
            }
        }

        #[test]
        fn sgr_3x3_neon_matches_scalar_without_external_edges() {
            const W: usize = 8;
            const H: usize = 8;
            let mut params = LooprestorationParams::default();
            *params.sgr_mut() = LooprestorationParamsSgr {
                s0: 140,
                s1: 323,
                w0: 56,
                w1: 47,
            };
            let mut scalar_lpf = AlignedVec64::new();
            scalar_lpf.resize(1, 0);
            let mut neon_lpf = AlignedVec64::new();
            neon_lpf.resize(1, 0);
            let scalar_lpf = DisjointMut::new(scalar_lpf);
            let neon_lpf = DisjointMut::new(neon_lpf);

            #[repr(align(64))]
            struct Aligned8([u8; W * H]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 32 + (i % 192) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
            let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, W);
            let left = [[0u8; 4]; H];
            let bd = BitDepth8::new(());
            sgr_3x3_rust(
                scalar.with_offset::<BitDepth8>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                sgr_3x3(
                    neon.with_offset::<BitDepth8>(),
                    &left,
                    &neon_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(neon_pixels.0, scalar_pixels.0, "8-bit");

            #[repr(align(64))]
            struct Aligned16([u16; W * H]);
            for bitdepth_max in [1023u16] {
                let mut scalar_pixels = Aligned16(core::array::from_fn(|i| {
                    ((i * 977 + 128) % (usize::from(bitdepth_max) + 1)) as u16
                }));
                let mut neon_pixels = Aligned16(scalar_pixels.0);
                let scalar =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
                let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, W);
                let left = [[0u16; 4]; H];
                let bd = BitDepth16::new(bitdepth_max);
                sgr_3x3_rust(
                    scalar.with_offset::<BitDepth16>(),
                    &left,
                    &scalar_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                );
                unsafe {
                    sgr_3x3(
                        neon.with_offset::<BitDepth16>(),
                        &left,
                        &neon_lpf,
                        0,
                        W,
                        H,
                        &params,
                        LrEdgeFlags::empty(),
                        bd,
                    )
                };
                assert_eq!(neon_pixels.0, scalar_pixels.0, "bdmax={bitdepth_max}");
            }
        }

        #[test]
        fn sgr_5x5_neon_matches_scalar_without_external_edges() {
            const W: usize = 8;
            const H: usize = 8;
            let mut params = LooprestorationParams::default();
            *params.sgr_mut() = LooprestorationParamsSgr {
                s0: 140,
                s1: 323,
                w0: 56,
                w1: 47,
            };
            let mut scalar_lpf = AlignedVec64::new();
            scalar_lpf.resize(1, 0);
            let mut neon_lpf = AlignedVec64::new();
            neon_lpf.resize(1, 0);
            let scalar_lpf = DisjointMut::new(scalar_lpf);
            let neon_lpf = DisjointMut::new(neon_lpf);
            #[repr(align(64))]
            struct Aligned8([u8; W * H]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 32 + (i % 192) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
            let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, W);
            let left = [[0u8; 4]; H];
            let bd = BitDepth8::new(());
            sgr_5x5_rust(
                scalar.with_offset::<BitDepth8>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                sgr_5x5(
                    neon.with_offset::<BitDepth8>(),
                    &left,
                    &neon_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(neon_pixels.0, scalar_pixels.0, "8-bit");

            #[repr(align(64))]
            struct Aligned16([u16; W * H]);
            let mut scalar_pixels =
                Aligned16(core::array::from_fn(|i| ((i * 977 + 128) & 1023) as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
            let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, W);
            let left = [[0u16; 4]; H];
            let bd = BitDepth16::new(1023);
            sgr_5x5_rust(
                scalar.with_offset::<BitDepth16>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                sgr_5x5(
                    neon.with_offset::<BitDepth16>(),
                    &left,
                    &neon_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(neon_pixels.0, scalar_pixels.0, "10-bit");
        }

        #[test]
        fn sgr_mix_neon_matches_scalar_without_external_edges() {
            const W: usize = 8;
            const H: usize = 8;
            let mut params = LooprestorationParams::default();
            *params.sgr_mut() = LooprestorationParamsSgr {
                s0: 140,
                s1: 323,
                w0: 56,
                w1: 47,
            };
            let mut scalar_lpf = AlignedVec64::new();
            scalar_lpf.resize(1, 0);
            let mut neon_lpf = AlignedVec64::new();
            neon_lpf.resize(1, 0);
            let scalar_lpf = DisjointMut::new(scalar_lpf);
            let neon_lpf = DisjointMut::new(neon_lpf);

            #[repr(align(64))]
            struct Aligned8([u8; W * H]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 32 + (i % 192) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
            let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, W);
            let left = [[0u8; 4]; H];
            let bd = BitDepth8::new(());
            sgr_mix_rust(
                scalar.with_offset::<BitDepth8>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                sgr_mix(
                    neon.with_offset::<BitDepth8>(),
                    &left,
                    &neon_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(neon_pixels.0, scalar_pixels.0, "8-bit");

            #[repr(align(64))]
            struct Aligned16([u16; W * H]);
            let mut scalar_pixels =
                Aligned16(core::array::from_fn(|i| ((i * 977 + 128) & 1023) as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
            let neon = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, W);
            let left = [[0u16; 4]; H];
            let bd = BitDepth16::new(1023);
            sgr_mix_rust(
                scalar.with_offset::<BitDepth16>(),
                &left,
                &scalar_lpf,
                0,
                W,
                H,
                &params,
                LrEdgeFlags::empty(),
                bd,
            );
            unsafe {
                sgr_mix(
                    neon.with_offset::<BitDepth16>(),
                    &left,
                    &neon_lpf,
                    0,
                    W,
                    H,
                    &params,
                    LrEdgeFlags::empty(),
                    bd,
                )
            };
            assert_eq!(neon_pixels.0, scalar_pixels.0, "10-bit");
        }
    }
}

/// Sum over a 3x3 area
///
/// The `dst` and `src` pointers are positioned 3 pixels above and 3 pixels to the
/// left of the top left corner. However, the self guided filter only needs 1
/// pixel above and one pixel to the left. As for the pixels below and to the
/// right they must be computed in the sums, but don't need to be stored.
///
/// Example for a 4x4 block:
///
/// ```text
/// x x x x x x x x x x
/// x c c c c c c c c x
/// x i s s s s s s i x
/// x i s s s s s s i x
/// x i s s s s s s i x
/// x i s s s s s s i x
/// x i s s s s s s i x
/// x i s s s s s s i x
/// x c c c c c c c c x
/// x x x x x x x x x x
/// ```
///
/// * s: Pixel summed and stored
/// * i: Pixel summed and stored (between loops)
/// * c: Pixel summed not stored
/// * x: Pixel not summed not stored
fn boxsum3<BD: BitDepth>(
    sumsq: &mut [i32; (64 + 2 + 2) * REST_UNIT_STRIDE],
    sum: &mut [BD::Coef; (64 + 2 + 2) * REST_UNIT_STRIDE],
    src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
    w: usize,
    h: usize,
) {
    // We skip the first row, as it is never used
    let src = &src[REST_UNIT_STRIDE..];

    // We skip the first and last columns, as they are never used
    for x in 1..w - 1 {
        let mut sum_v = &mut sum[x..];
        let mut sumsq_v = &mut sumsq[x..];
        let mut s = &src[x..];
        let mut a: c_int = s[0].as_();
        let mut a2 = a * a;
        let mut b: c_int = s[REST_UNIT_STRIDE].as_();
        let mut b2 = b * b;

        // We skip the first 2 rows, as they are skipped in the next loop and
        // we don't need the last 2 row as it is skipped in the next loop
        for _ in 2..h - 2 {
            s = &s[REST_UNIT_STRIDE..];
            let c: c_int = s[REST_UNIT_STRIDE].as_();
            let c2 = c * c;
            sum_v = &mut sum_v[REST_UNIT_STRIDE..];
            sumsq_v = &mut sumsq_v[REST_UNIT_STRIDE..];
            sum_v[0] = (a + b + c).as_();
            sumsq_v[0] = a2 + b2 + c2;
            a = b;
            a2 = b2;
            b = c;
            b2 = c2;
        }
    }

    // We skip the first row as it is never read
    let mut sum = &mut sum[REST_UNIT_STRIDE..];
    let mut sumsq = &mut sumsq[REST_UNIT_STRIDE..];

    // We skip the last 2 rows as it is never read
    for _ in 2..h - 2 {
        let mut a = sum[1];
        let mut a2 = sumsq[1];
        let mut b = sum[2];
        let mut b2 = sumsq[2];

        // We don't store the first column as it is never read and
        // we don't store the last 2 columns as they are never read
        for x in 2..w - 2 {
            let c = sum[x + 1];
            let c2 = sumsq[x + 1];
            sum[x] = a + b + c;
            sumsq[x] = a2 + b2 + c2;
            a = b;
            a2 = b2;
            b = c;
            b2 = c2;
        }

        sum = &mut sum[REST_UNIT_STRIDE..];
        sumsq = &mut sumsq[REST_UNIT_STRIDE..];
    }
}

/// Sum over a 5x5 area
///
/// The `dst` and `src` pointers are positioned 3 pixels above and 3 pixels to the
/// left of the top left corner. However, the self guided filter only needs 1
/// pixel above and one pixel to the left. As for the pixels below and to the
/// right they must be computed in the sums, but don't need to be stored.
///
/// Example for a 4x4 block:
///
/// ```text
/// c c c c c c c c c c
/// c c c c c c c c c c
/// i i s s s s s s i i
/// i i s s s s s s i i
/// i i s s s s s s i i
/// i i s s s s s s i i
/// i i s s s s s s i i
/// i i s s s s s s i i
/// c c c c c c c c c c
/// c c c c c c c c c c
/// ```
///
/// * s: Pixel summed and stored
/// * i: Pixel summed and stored (between loops)
/// * c: Pixel summed not stored
/// * x: Pixel not summed not stored
fn boxsum5<BD: BitDepth>(
    sumsq: &mut [i32; (64 + 2 + 2) * REST_UNIT_STRIDE],
    sum: &mut [BD::Coef; (64 + 2 + 2) * REST_UNIT_STRIDE],
    src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
    w: usize,
    h: usize,
) {
    for x in 0..w {
        let mut sum_v = &mut sum[x..];
        let mut sumsq_v = &mut sumsq[x..];
        let s = &src[x..];
        let mut a: c_int = (s[0]).as_();
        let mut a2 = a * a;
        let mut b: c_int = (s[1 * REST_UNIT_STRIDE]).as_();
        let mut b2 = b * b;
        let mut c: c_int = (s[2 * REST_UNIT_STRIDE]).as_();
        let mut c2 = c * c;
        let mut d: c_int = (s[3 * REST_UNIT_STRIDE]).as_();
        let mut d2 = d * d;

        let mut s = &src[3 * REST_UNIT_STRIDE + x..];

        // We skip the first 2 rows, as they are skipped in the next loop and
        // we don't need the last 2 row as it is skipped in the next loop
        for _ in 2..h - 2 {
            s = &s[REST_UNIT_STRIDE..];
            let e: c_int = s[0].as_();
            let e2 = e * e;
            sum_v = &mut sum_v[REST_UNIT_STRIDE..];
            sumsq_v = &mut sumsq_v[REST_UNIT_STRIDE..];
            sum_v[0] = (a + b + c + d + e).as_();
            sumsq_v[0] = a2 + b2 + c2 + d2 + e2;
            a = b;
            b = c;
            c = d;
            d = e;
            a2 = b2;
            b2 = c2;
            c2 = d2;
            d2 = e2;
        }
    }

    // We skip the first row as it is never read
    let mut sum = &mut sum[REST_UNIT_STRIDE..];
    let mut sumsq = &mut sumsq[REST_UNIT_STRIDE..];
    for _ in 2..h - 2 {
        let mut a = sum[0];
        let mut a2 = sumsq[0];
        let mut b = sum[1];
        let mut b2 = sumsq[1];
        let mut c = sum[2];
        let mut c2 = sumsq[2];
        let mut d = sum[3];
        let mut d2 = sumsq[3];

        for x in 2..w - 2 {
            let e = sum[x + 2];
            let e2 = sumsq[x + 2];
            sum[x] = a + b + c + d + e;
            sumsq[x] = a2 + b2 + c2 + d2 + e2;
            a = b;
            b = c;
            c = d;
            d = e;
            a2 = b2;
            b2 = c2;
            c2 = d2;
            d2 = e2;
        }
        sum = &mut sum[REST_UNIT_STRIDE..];
        sumsq = &mut sumsq[REST_UNIT_STRIDE..];
    }
}

#[inline(never)]
fn selfguided_filter<BD: BitDepth>(
    dst: &mut [BD::Coef; 64 * 384],
    src: &[BD::Pixel; (64 + 3 + 3) * REST_UNIT_STRIDE],
    w: usize,
    h: usize,
    n: c_int,
    s: c_uint,
    bd: BD,
) {
    let sgr_one_by_x = if n == 25 { 164 } else { 455 };

    // Selfguided filter is applied to a maximum stripe height of 64 + 3 pixels
    // of padding above and below
    let mut sumsq = [0; (64 + 2 + 2) * REST_UNIT_STRIDE];
    // By inverting `a` and `b` after the boxsums, `b` can be of `BD::Coef` instead of `i32`.
    let mut sum = [0.as_::<BD::Coef>(); (64 + 2 + 2) * REST_UNIT_STRIDE];

    let step = (n == 25) as usize + 1;
    if n == 25 {
        boxsum5::<BD>(&mut sumsq, &mut sum, src, w + 6, h + 6);
    } else {
        boxsum3::<BD>(&mut sumsq, &mut sum, src, w + 6, h + 6);
    }
    let bitdepth_min_8 = bd.bitdepth() - 8;

    let mut a = CursorMut::new(&mut sumsq) + 2 * REST_UNIT_STRIDE + 3;
    let mut b = CursorMut::new(&mut sum) + 2 * REST_UNIT_STRIDE + 3;

    let mut aa = a.clone() - REST_UNIT_STRIDE;
    let mut bb = b.clone() - REST_UNIT_STRIDE;
    for _ in (-1..h as isize + 1).step_by(step) {
        for i in -1..w as isize + 1 {
            let a = aa[i] + (1 << 2 * bitdepth_min_8 >> 1) >> 2 * bitdepth_min_8;
            let b = bb[i].as_::<c_int>() + (1 << bitdepth_min_8 >> 1) >> bitdepth_min_8;

            let p = cmp::max(a * n - b * b, 0) as c_uint;
            let z = (p * s + (1 << 19)) >> 20;
            let x = dav1d_sgr_x_by_x[cmp::min(z, 255) as usize] as c_uint;

            // This is where we invert A and B, so that B is of size coef.
            aa[i] = ((x * bb[i].as_::<c_uint>() * sgr_one_by_x + (1 << 11)) >> 12) as c_int;
            bb[i] = x.as_::<BD::Coef>();
        }
        aa += step as usize * REST_UNIT_STRIDE;
        bb += step as usize * REST_UNIT_STRIDE;
    }

    fn six_neighbors<P>(p: &CursorMut<P>, i: isize) -> c_int
    where
        P: Add<Output = P> + ToPrimitive<c_int> + Copy,
    {
        let stride = REST_UNIT_STRIDE as isize;
        (p[i - stride] + p[i + stride]).as_::<c_int>() * 6
            + (p[i - 1 - stride] + p[i - 1 + stride] + p[i + 1 - stride] + p[i + 1 + stride])
                .as_::<c_int>()
                * 5
    }

    fn eight_neighbors<P>(p: &CursorMut<P>, i: isize) -> c_int
    where
        P: Add<Output = P> + ToPrimitive<c_int> + Copy,
    {
        let stride = REST_UNIT_STRIDE as isize;
        (p[i] + p[i - 1] + p[i + 1] + p[i - stride] + p[i + stride]).as_::<c_int>() * 4
            + (p[i - 1 - stride] + p[i - 1 + stride] + p[i + 1 - stride] + p[i + 1 + stride])
                .as_::<c_int>()
                * 3
    }

    const MAX_RESTORATION_WIDTH: usize = 256 * 3 / 2;

    let mut src = &src[3 * REST_UNIT_STRIDE + 3..];
    let mut dst = dst.as_mut_slice();
    if n == 25 {
        let mut j = 0;
        while j < h - 1 {
            for i in 0..w {
                let (a, b) = (six_neighbors(&b, i as isize), six_neighbors(&a, i as isize));
                dst[i] = ((b - a * src[i].as_::<c_int>() + (1 << 8)) >> 9).as_();
            }
            dst = &mut dst[MAX_RESTORATION_WIDTH..];
            src = &src[REST_UNIT_STRIDE..];
            b += REST_UNIT_STRIDE;
            a += REST_UNIT_STRIDE;
            for i in 0..w {
                let (a, b) = (
                    b[i].as_::<c_int>() * 6 + (b[i as isize - 1] + b[i + 1]).as_::<c_int>() * 5,
                    a[i] * 6 + (a[i as isize - 1] + a[i + 1]) * 5,
                );
                dst[i] = (b - a * src[i].as_::<c_int>() + (1 << 7) >> 8).as_();
            }
            dst = &mut dst[MAX_RESTORATION_WIDTH..];
            src = &src[REST_UNIT_STRIDE..];
            b += REST_UNIT_STRIDE;
            a += REST_UNIT_STRIDE;
            j += 2;
        }
        // Last row, when number of rows is odd
        if j + 1 == h {
            for i in 0..w {
                let (a, b) = (six_neighbors(&b, i as isize), six_neighbors(&a, i as isize));
                dst[i] = (b - a * src[i].as_::<c_int>() + (1 << 8) >> 9).as_();
            }
        }
    } else {
        for _ in 0..h {
            for i in 0..w {
                let (a, b) = (
                    eight_neighbors(&b, i as isize),
                    eight_neighbors(&a, i as isize),
                );
                dst[i] = (b - a * src[i].as_::<c_int>() + (1 << 8) >> 9).as_();
            }
            dst = &mut dst[384..];
            src = &src[REST_UNIT_STRIDE..];
            b += REST_UNIT_STRIDE;
            a += REST_UNIT_STRIDE;
        }
    };
}

/// # Safety
///
/// Must be called by [`loop_restoration_filter::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn sgr_5x5_c_erased<BD: BitDepth>(
    _p_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bitdepth_max: c_int,
    p: FFISafeRav1dPictureDataComponentOffset,
    lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
    let p = unsafe { FFISafe::from_with_offset(p) };
    let left = left.cast();
    // SAFETY: Was passed as `FFISafe::new(_)` in `loop_restoration_filter::Fn::call`.
    let lpf = unsafe { FFISafe::get(lpf) };
    let lpf_ptr = lpf_ptr.cast();
    let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr);
    let w = w as usize;
    let h = h as usize;
    let bd = BD::from_c(bitdepth_max);
    // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
    let left = unsafe { slice::from_raw_parts(left, h) };
    sgr_5x5_rust(p, left, lpf, lpf_off, w, h, params, edges, bd)
}

fn sgr_5x5_rust<BD: BitDepth>(
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<BD::Pixel>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    w: usize,
    h: usize,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bd: BD,
) {
    // Selfguided filter is applied to a maximum stripe height of 64 + 3 pixels
    // of padding above and below
    let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];

    // Selfguided filter outputs to a maximum stripe height of 64 and a
    // maximum restoration width of 384 (256 * 1.5)
    let mut dst = [0.as_(); 64 * 384];

    padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
    let sgr = params.sgr();
    selfguided_filter(&mut dst, &mut tmp, w, h, 25, sgr.s0, bd);

    let w0 = sgr.w0 as c_int;
    for j in 0..h {
        let p = p + (j as isize * p.pixel_stride::<BD>());
        let p = &mut *p.slice_mut::<BD>(w);
        for i in 0..w {
            let v = w0 * dst[j * 384 + i].as_::<c_int>();
            p[i] = bd.iclip_pixel(p[i].as_::<c_int>() + (v + (1 << 10) >> 11));
        }
    }
}

/// # Safety
///
/// Must be called by [`loop_restoration_filter::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn sgr_3x3_c_erased<BD: BitDepth>(
    _p_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bitdepth_max: c_int,
    p: FFISafeRav1dPictureDataComponentOffset,
    lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
    let p = unsafe { FFISafe::from_with_offset(p) };
    let left = left.cast();
    // SAFETY: Was passed as `FFISafe::new(_)` in `loop_restoration_filter::Fn::call`.
    let lpf = unsafe { FFISafe::get(lpf) };
    let lpf_ptr = lpf_ptr.cast();
    let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr);
    let w = w as usize;
    let h = h as usize;
    let bd = BD::from_c(bitdepth_max);
    // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
    let left = unsafe { slice::from_raw_parts(left, h) };
    sgr_3x3_rust(p, left, lpf, lpf_off, w, h, params, edges, bd)
}

fn sgr_3x3_rust<BD: BitDepth>(
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<BD::Pixel>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    w: usize,
    h: usize,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bd: BD,
) {
    let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
    let mut dst = [0.as_(); 64 * 384];

    padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
    let sgr = params.sgr();
    selfguided_filter(&mut dst, &mut tmp, w, h, 9, sgr.s1, bd);

    let w1 = sgr.w1 as c_int;
    for j in 0..h {
        let p = p + (j as isize * p.pixel_stride::<BD>());
        let p = &mut *p.slice_mut::<BD>(w);
        for i in 0..w {
            let v = w1 * dst[j * 384 + i].as_::<c_int>();
            p[i] = bd.iclip_pixel(p[i].as_::<c_int>() + (v + (1 << 10) >> 11));
        }
    }
}

/// # Safety
///
/// Must be called by [`loop_restoration_filter::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn sgr_mix_c_erased<BD: BitDepth>(
    _p_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bitdepth_max: c_int,
    p: FFISafeRav1dPictureDataComponentOffset,
    lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
    let p = unsafe { FFISafe::from_with_offset(p) };
    let left = left.cast();
    // SAFETY: Was passed as `FFISafe::new(_)` in `loop_restoration_filter::Fn::call`.
    let lpf = unsafe { FFISafe::get(lpf) };
    let lpf_ptr = lpf_ptr.cast();
    let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr);
    let w = w as usize;
    let h = h as usize;
    let bd = BD::from_c(bitdepth_max);
    // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
    let left = unsafe { slice::from_raw_parts(left, h) };
    sgr_mix_rust(p, left, lpf, lpf_off, w, h, params, edges, bd)
}

fn sgr_mix_rust<BD: BitDepth>(
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<BD::Pixel>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    w: usize,
    h: usize,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bd: BD,
) {
    let mut tmp = [0.as_(); (64 + 3 + 3) * REST_UNIT_STRIDE];
    let mut dst0 = [0.as_(); 64 * 384];
    let mut dst1 = [0.as_(); 64 * 384];

    padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
    let sgr = params.sgr();
    selfguided_filter(&mut dst0, &mut tmp, w, h, 25, sgr.s0, bd);
    selfguided_filter(&mut dst1, &mut tmp, w, h, 9, sgr.s1, bd);

    let w0 = sgr.w0 as c_int;
    let w1 = sgr.w1 as c_int;
    for j in 0..h {
        let p = p + (j as isize * p.pixel_stride::<BD>());
        let p = &mut *p.slice_mut::<BD>(w);
        for i in 0..w {
            let v = w0 * dst0[j * 384 + i].as_::<c_int>() + w1 * dst1[j * 384 + i].as_::<c_int>();
            p[i] = bd.iclip_pixel(p[i].as_::<c_int>() + (v + (1 << 10) >> 11));
        }
    }
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(feature = "asm", target_arch = "arm"))]
mod neon {
    use std::ptr;

    use libc::intptr_t;

    use super::*;
    use crate::align::Align16;
    use crate::include::common::bitdepth::bd_fn;

    wrap_fn_ptr!(unsafe extern "C" fn wiener_filter_h(
        dst: *mut i16,
        left: *const LeftPixelRow<DynPixel>,
        src: *const DynPixel,
        stride: ptrdiff_t,
        fh: &[i16; 8],
        w: intptr_t,
        h: c_int,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
    ) -> ());

    impl wiener_filter_h::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: &mut [i16],
            left: *const LeftPixelRow<BD::Pixel>,
            src: *const BD::Pixel,
            stride: ptrdiff_t,
            fh: &[i16; 8],
            w: c_int,
            h: c_int,
            edges: LrEdgeFlags,
            bd: BD,
        ) {
            let dst = dst.as_mut_ptr();
            let left = left.cast();
            let src = src.cast();
            let w = w as intptr_t;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(dst, left, src, stride, fh, w, h, edges, bd) }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn wiener_filter_v(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        mid: *const i16,
        w: c_int,
        h: c_int,
        fv: &[i16; 8],
        edges: LrEdgeFlags,
        mid_stride: ptrdiff_t,
        bitdepth_max: c_int,
    ) -> ());

    impl wiener_filter_v::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            stride: ptrdiff_t,
            mid: &mut [i16],
            w: c_int,
            h: c_int,
            fv: &[i16; 8],
            edges: LrEdgeFlags,
            mid_stride: usize,
            bd: BD,
        ) {
            let dst = dst.cast();
            let mid = mid.as_mut_ptr();
            let mid_stride = (mid_stride * mem::size_of::<i16>()) as ptrdiff_t;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(dst, stride, mid, w, h, fv, edges, mid_stride, bd) }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn wiener_filter_neon_erased<BD: BitDepth>(
        p: *mut DynPixel,
        stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        _p: FFISafeRav1dPictureDataComponentOffset,
        _lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        let p = p.cast();
        let left = left.cast();
        let lpf = lpf.cast();
        let bd = BD::from_c(bitdepth_max);
        wiener_filter_neon(p, stride, left, lpf, w, h, params, edges, bd)
    }

    fn wiener_filter_neon<BD: BitDepth>(
        dst: *mut BD::Pixel,
        stride: ptrdiff_t,
        left: *const LeftPixelRow<BD::Pixel>,
        lpf: *const BD::Pixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let filter = &params.filter;
        let mut mid = Align16([0; 68 * 384]);
        let mid_stride = w as usize + 7 & !7;
        bd_fn!(wiener_filter_h::decl_fn, BD, wiener_filter_h, neon).call(
            &mut mid.0[2 * mid_stride..],
            left,
            dst,
            stride,
            &filter[0],
            w,
            h,
            edges,
            bd,
        );
        if edges.contains(LrEdgeFlags::TOP) {
            bd_fn!(wiener_filter_h::decl_fn, BD, wiener_filter_h, neon).call(
                &mut mid.0[..],
                ptr::null(),
                lpf,
                stride,
                &filter[0],
                w,
                2,
                edges,
                bd,
            );
        }
        if edges.contains(LrEdgeFlags::BOTTOM) {
            bd_fn!(wiener_filter_h::decl_fn, BD, wiener_filter_h, neon).call(
                &mut mid.0[(2 + h as usize) * mid_stride..],
                ptr::null(),
                // `lpf` may be negatively out of bounds.
                lpf.wrapping_offset(6 * BD::pxstride(stride)),
                stride,
                &filter[0],
                w,
                2,
                edges,
                bd,
            );
        }
        bd_fn!(wiener_filter_v::decl_fn, BD, wiener_filter_v, neon).call(
            dst,
            stride,
            &mut mid.0[2 * mid_stride..],
            w,
            h,
            &filter[1],
            edges,
            mid_stride,
            bd,
        );
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_box3_h(
        sumsq: *mut i32,
        sum: *mut i16,
        left: *const LeftPixelRow<DynPixel>,
        src: *const DynPixel,
        stride: ptrdiff_t,
        w: c_int,
        h: c_int,
        edges: LrEdgeFlags,
    ) -> ());

    impl sgr_box3_h::Fn {
        fn call<BD: BitDepth>(
            &self,
            sumsq: &mut [i32],
            sum: &mut [i16],
            left: Option<&[LeftPixelRow<BD::Pixel>]>,
            src: *const BD::Pixel,
            stride: ptrdiff_t,
            w: c_int,
            h: c_int,
            edges: LrEdgeFlags,
        ) {
            let sumsq = sumsq.as_mut_ptr();
            let sum = sum.as_mut_ptr();
            let left = left
                .map(|left| left.as_ptr().cast())
                .unwrap_or_else(ptr::null);
            let src = src.cast();
            // SAFETY: asm should be safe.
            unsafe { self.get()(sumsq, sum, left, src, stride, w, h, edges) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(sgr_box3_h::decl_fn, BD, sgr_box3_h, neon)
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_box_v(
        sumsq: *mut i32,
        sum: *mut i16,
        w: c_int,
        h: c_int,
        edges: LrEdgeFlags,
    ) -> ());

    impl sgr_box_v::Fn {
        fn call(&self, sumsq: &mut [i32], sum: &mut [i16], w: c_int, h: c_int, edges: LrEdgeFlags) {
            let sumsq = sumsq.as_mut_ptr();
            let sum = sum.as_mut_ptr();
            // SAFETY: asm should be safe.
            unsafe { self.get()(sumsq, sum, w, h, edges) }
        }

        const fn neon3() -> Self {
            sgr_box_v::decl_fn!(fn dav1d_sgr_box3_v_neon)
        }

        const fn neon5() -> Self {
            sgr_box_v::decl_fn!(fn dav1d_sgr_box5_v_neon)
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_calc_ab(
        a: *mut i32,
        b: *mut i16,
        w: c_int,
        h: c_int,
        strength: c_int,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_calc_ab::Fn {
        fn call<BD: BitDepth>(
            &self,
            a: &mut [i32],
            b: &mut [i16],
            w: c_int,
            h: c_int,
            strength: u32,
            bd: BD,
        ) {
            let a = a.as_mut_ptr();
            let b = b.as_mut_ptr();
            let strength = strength as c_int;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(a, b, w, h, strength, bd) }
        }

        const fn neon1() -> Self {
            sgr_calc_ab::decl_fn!(fn dav1d_sgr_calc_ab1_neon)
        }

        const fn neon2() -> Self {
            sgr_calc_ab::decl_fn!(fn dav1d_sgr_calc_ab2_neon)
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_finish_filter(
        tmp: &mut Align16<[i16; 64 * 384]>,
        src: *const DynPixel,
        stride: ptrdiff_t,
        a: *const i32,
        b: *const i16,
        w: c_int,
        h: c_int,
    ) -> ());

    impl sgr_finish_filter::Fn {
        fn call<BD: BitDepth>(
            &self,
            tmp: &mut Align16<[i16; 64 * 384]>,
            src: Rav1dPictureDataComponentOffset,
            a: &[i32],
            b: &[i16],
            w: c_int,
            h: c_int,
        ) {
            let src_ptr = src.as_ptr::<BD>().cast();
            let stride = src.stride();
            let a = a.as_ptr();
            let b = b.as_ptr();
            // SAFETY: asm should be safe.
            unsafe { self.get()(tmp, src_ptr, stride, a, b, w, h) }
        }

        const fn neon1<BD: BitDepth>() -> Self {
            bd_fn!(sgr_finish_filter::decl_fn, BD, sgr_finish_filter1, neon)
        }

        const fn neon2<BD: BitDepth>() -> Self {
            bd_fn!(sgr_finish_filter::decl_fn, BD, sgr_finish_filter2, neon)
        }
    }

    /// Filter with a 3x3 box (radius=1).
    fn rav1d_sgr_filter1_neon<BD: BitDepth>(
        tmp: &mut Align16<[i16; 64 * 384]>,
        src: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: *const BD::Pixel,
        w: c_int,
        h: c_int,
        strength: u32,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        const STRIDE: usize = 384 + 16;

        let mut sumsq_mem = Align16([0; STRIDE * 68 + 8]);
        let sumsq = &mut sumsq_mem.0[8..];
        let mut sum_mem = Align16([0; STRIDE * 68 + 16]);
        let sum = &mut sum_mem.0[16..];
        sgr_box3_h::Fn::neon::<BD>().call::<BD>(
            &mut sumsq[2 * STRIDE..],
            &mut sum[2 * STRIDE..],
            Some(left),
            src.as_ptr::<BD>(),
            src.stride(),
            w,
            h,
            edges,
        );
        if edges.contains(LrEdgeFlags::TOP) {
            sgr_box3_h::Fn::neon::<BD>().call::<BD>(
                sumsq,
                sum,
                None,
                lpf,
                src.stride(),
                w,
                2,
                edges,
            );
        }
        if edges.contains(LrEdgeFlags::BOTTOM) {
            let h = h as usize;
            sgr_box3_h::Fn::neon::<BD>().call::<BD>(
                &mut sumsq[(h + 2) * STRIDE..],
                &mut sum[(h + 2) * STRIDE..],
                None,
                // `lpf` may be negatively out of bounds.
                lpf.wrapping_offset(6 * src.pixel_stride::<BD>()),
                src.stride(),
                w,
                2,
                edges,
            );
        }
        sgr_box_v::Fn::neon3().call(
            &mut sumsq[2 * STRIDE..],
            &mut sum[2 * STRIDE..],
            w,
            h,
            edges,
        );
        let a = &mut sumsq[2 * STRIDE..];
        let b = &mut sum[2 * STRIDE..];
        sgr_calc_ab::Fn::neon1().call(a, b, w, h, strength, bd);
        sgr_finish_filter::Fn::neon1::<BD>().call::<BD>(tmp, src, a, b, w, h);
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_box5_h(
        sumsq: *mut i32,
        sum: *mut i16,
        left: *const LeftPixelRow<DynPixel>,
        src: *const DynPixel,
        stride: ptrdiff_t,
        w: c_int,
        h: c_int,
        edges: LrEdgeFlags,
    ) -> ());

    impl sgr_box5_h::Fn {
        fn call<BD: BitDepth>(
            &self,
            sumsq: &mut [i32],
            sum: &mut [i16],
            left: Option<&[LeftPixelRow<BD::Pixel>]>,
            src: *const BD::Pixel,
            stride: ptrdiff_t,
            w: c_int,
            h: c_int,
            edges: LrEdgeFlags,
        ) {
            let sumsq = sumsq.as_mut_ptr();
            let sum = sum.as_mut_ptr();
            let left = left
                .map(|left| left.as_ptr().cast())
                .unwrap_or_else(ptr::null);
            let src = src.cast();
            // SAFETY: asm should be safe.
            unsafe { self.get()(sumsq, sum, left, src, stride, w, h, edges) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(sgr_box5_h::decl_fn, BD, sgr_box5_h, neon)
        }
    }

    /// Filter with a 5x5 box (radius=2).
    fn rav1d_sgr_filter2_neon<BD: BitDepth>(
        tmp: &mut Align16<[i16; 64 * 384]>,
        src: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: *const BD::Pixel,
        w: c_int,
        h: c_int,
        strength: u32,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        const STRIDE: usize = 384 + 16;

        let mut sumsq_mem = Align16([0; STRIDE * 68 + 8]);
        let sumsq = &mut sumsq_mem.0[8..];
        let mut sum_mem = Align16([0; STRIDE * 68 + 16]);
        let sum = &mut sum_mem.0[16..];
        sgr_box5_h::Fn::neon::<BD>().call::<BD>(
            &mut sumsq[2 * STRIDE..],
            &mut sum[2 * STRIDE..],
            Some(left),
            src.as_ptr::<BD>(),
            src.stride(),
            w,
            h,
            edges,
        );
        if edges.contains(LrEdgeFlags::TOP) {
            sgr_box5_h::Fn::neon::<BD>().call::<BD>(
                sumsq,
                sum,
                None,
                lpf,
                src.stride(),
                w,
                2,
                edges,
            );
        }
        if edges.contains(LrEdgeFlags::BOTTOM) {
            let h = h as usize;
            sgr_box5_h::Fn::neon::<BD>().call::<BD>(
                &mut sumsq[(h + 2) * STRIDE..],
                &mut sum[(h + 2) * STRIDE..],
                None,
                // `lpf` may be negatively out of bounds.
                lpf.wrapping_offset(6 * src.pixel_stride::<BD>()),
                src.stride(),
                w,
                2,
                edges,
            );
        }
        sgr_box_v::Fn::neon5().call(
            &mut sumsq[2 * STRIDE..],
            &mut sum[2 * STRIDE..],
            w,
            h,
            edges,
        );
        let a = &mut sumsq[2 * STRIDE..];
        let b = &mut sum[2 * STRIDE..];
        sgr_calc_ab::Fn::neon2().call(a, b, w, h, strength, bd);
        sgr_finish_filter::Fn::neon2::<BD>().call::<BD>(tmp, src, a, b, w, h);
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_weighted1(
        dst: *mut DynPixel,
        dst_stride: ptrdiff_t,
        src: *const DynPixel,
        src_stride: ptrdiff_t,
        t1: &mut Align16<[i16; 64 * 384]>,
        w: c_int,
        h: c_int,
        wt: c_int,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_weighted1::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: Rav1dPictureDataComponentOffset,
            src: Rav1dPictureDataComponentOffset,
            t1: &mut Align16<[i16; 64 * 384]>,
            w: c_int,
            h: c_int,
            wt: i16,
            bd: BD,
        ) {
            let dst_ptr = dst.as_mut_ptr::<BD>().cast();
            let dst_stride = dst.stride();
            let src_ptr = src.as_ptr::<BD>().cast();
            let src_stride = src.stride();
            let wt = wt.into();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(dst_ptr, dst_stride, src_ptr, src_stride, t1, w, h, wt, bd) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(sgr_weighted1::decl_fn, BD, sgr_weighted1, neon)
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_weighted2(
        dst: *mut DynPixel,
        dst_stride: ptrdiff_t,
        src: *const DynPixel,
        src_stride: ptrdiff_t,
        t1: &mut Align16<[i16; 64 * 384]>,
        t2: &mut Align16<[i16; 64 * 384]>,
        w: c_int,
        h: c_int,
        wt: &[i16; 2],
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_weighted2::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: Rav1dPictureDataComponentOffset,
            src: Rav1dPictureDataComponentOffset,
            t1: &mut Align16<[i16; 64 * 384]>,
            t2: &mut Align16<[i16; 64 * 384]>,
            w: c_int,
            h: c_int,
            wt: &[i16; 2],
            bd: BD,
        ) {
            let dst_ptr = dst.as_mut_ptr::<BD>().cast();
            let dst_stride = dst.stride();
            let src_ptr = src.as_ptr::<BD>().cast();
            let src_stride = src.stride();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe {
                self.get()(
                    dst_ptr, dst_stride, src_ptr, src_stride, t1, t2, w, h, wt, bd,
                )
            }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(sgr_weighted2::decl_fn, BD, sgr_weighted2, neon)
        }
    }

    pub fn sgr_filter_5x5_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: *const BD::Pixel,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let w = w as c_int;
        let h = h as c_int;
        let mut tmp = Align16([0; 64 * 384]);
        let sgr = params.sgr();
        rav1d_sgr_filter2_neon(&mut tmp, dst, left, lpf, w, h, sgr.s0, edges, bd);
        sgr_weighted1::Fn::neon::<BD>().call(dst, dst, &mut tmp, w, h, sgr.w0, bd);
    }

    pub fn sgr_filter_3x3_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: *const BD::Pixel,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let w = w as c_int;
        let h = h as c_int;
        let mut tmp = Align16([0; 64 * 384]);
        let sgr = params.sgr();
        rav1d_sgr_filter1_neon(&mut tmp, dst, left, lpf, w, h, sgr.s1, edges, bd);
        sgr_weighted1::Fn::neon::<BD>().call(dst, dst, &mut tmp, w, h, sgr.w1, bd);
    }

    pub fn sgr_filter_mix_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow<BD::Pixel>],
        lpf: *const BD::Pixel,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let w = w as c_int;
        let h = h as c_int;
        let mut tmp1 = Align16([0; 64 * 384]);
        let mut tmp2 = Align16([0; 64 * 384]);
        let sgr = params.sgr();
        rav1d_sgr_filter2_neon(&mut tmp1, dst, left, lpf, w, h, sgr.s0, edges, bd);
        rav1d_sgr_filter1_neon(&mut tmp2, dst, left, lpf, w, h, sgr.s1, edges, bd);
        let wt = [sgr.w0, sgr.w1];
        sgr_weighted2::Fn::neon::<BD>().call(dst, dst, &mut tmp1, &mut tmp2, w, h, &wt, bd);
    }
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(feature = "asm", target_arch = "aarch64"))]
mod neon {
    use std::{array, ptr};

    use super::*;
    use crate::align::Align16;

    fn rotate<const LEN: usize, const MID: usize>(
        a: &mut [*mut i32; LEN],
        b: &mut [*mut i16; LEN],
    ) {
        a.rotate_left(MID);
        b.rotate_left(MID);
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_box_row_h(
        sumsq: *mut i32,
        sum: *mut i16,
        left: *const LeftPixelRow<DynPixel>,
        src: *const DynPixel,
        w: c_int,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_box_row_h::Fn {
        fn call<BD: BitDepth>(
            &self,
            sumsq: *mut i32,
            sum: *mut i16,
            left: Option<&[LeftPixelRow<BD::Pixel>]>,
            src: *const BD::Pixel,
            w: c_int,
            edges: LrEdgeFlags,
            bd: BD,
        ) {
            let left = left
                .map(|left| left.as_ptr().cast())
                .unwrap_or_else(ptr::null);
            let src = src.cast();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(sumsq, sum, left, src, w, edges, bd) }
        }

        const fn neon3<BD: BitDepth>() -> Self {
            bd_fn!(sgr_box_row_h::decl_fn, BD, sgr_box3_row_h, neon)
        }

        const fn neon5<BD: BitDepth>() -> Self {
            bd_fn!(sgr_box_row_h::decl_fn, BD, sgr_box5_row_h, neon)
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_box35_row_h(
        sumsq3: *mut i32,
        sum3: *mut i16,
        sumsq5: *mut i32,
        sum5: *mut i16,
        left: *const LeftPixelRow<DynPixel>,
        src: *const DynPixel,
        w: c_int,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_box35_row_h::Fn {
        fn call<BD: BitDepth>(
            &self,
            sumsq3: *mut i32,
            sum3: *mut i16,
            sumsq5: *mut i32,
            sum5: *mut i16,
            left: Option<&[LeftPixelRow<BD::Pixel>]>,
            src: *const BD::Pixel,
            w: c_int,
            edges: LrEdgeFlags,
            bd: BD,
        ) {
            let left = left
                .map(|left| left.as_ptr().cast())
                .unwrap_or_else(ptr::null);
            let src = src.cast();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(sumsq3, sum3, sumsq5, sum5, left, src, w, edges, bd) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(sgr_box35_row_h::decl_fn, BD, sgr_box35_row_h, neon)
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_box_vert(
        sumsq: *mut *mut i32,
        sum: *mut *mut i16,
        aa: *mut i32,
        bb: *mut i16,
        w: c_int,
        s: c_int,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_box_vert::Fn {
        fn call<BD: BitDepth, const N: usize>(
            &self,
            sumsq: &mut [*mut i32; N],
            sum: &mut [*mut i16; N],
            sumsq_out: *mut i32,
            sum_out: *mut i16,
            w: c_int,
            s: c_int,
            bd: BD,
        ) {
            const { assert!(N == 3 || N == 5) };
            let sumsq = sumsq.as_mut_ptr();
            let sum = sum.as_mut_ptr();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(sumsq, sum, sumsq_out, sum_out, w, s, bd) }
        }

        const fn neon3() -> Self {
            sgr_box_vert::decl_fn!(fn dav1d_sgr_box3_vert_neon)
        }

        const fn neon5() -> Self {
            sgr_box_vert::decl_fn!(fn dav1d_sgr_box5_vert_neon)
        }
    }

    fn sgr_box3_vert_neon<BD: BitDepth>(
        sumsq: &mut [*mut i32; 3],
        sum: &mut [*mut i16; 3],
        sumsq_out: *mut i32,
        sum_out: *mut i16,
        w: c_int,
        s: c_int,
        bd: BD,
    ) {
        sgr_box_vert::Fn::neon3().call(sumsq, sum, sumsq_out, sum_out, w, s, bd);
        rotate::<3, 1>(sumsq, sum);
    }

    fn sgr_box5_vert_neon<BD: BitDepth>(
        sumsq: &mut [*mut i32; 5],
        sum: &mut [*mut i16; 5],
        sumsq_out: *mut i32,
        sum_out: *mut i16,
        w: c_int,
        s: c_int,
        bd: BD,
    ) {
        sgr_box_vert::Fn::neon5().call(sumsq, sum, sumsq_out, sum_out, w, s, bd);
        rotate::<5, 2>(sumsq, sum);
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_finish_weighted1(
        dst: *mut DynPixel,
        a_ptrs: *mut *mut i32,
        b_ptrs: *mut *mut i16,
        w: c_int,
        w1: c_int,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_finish_weighted1::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: Rav1dPictureDataComponentOffset,
            a_ptrs: &mut [*mut i32; 3],
            b_ptrs: &mut [*mut i16; 3],
            w: c_int,
            w1: c_int,
            bd: BD,
        ) {
            let dst = dst.as_mut_ptr::<BD>().cast();
            let a_ptrs = a_ptrs.as_mut_ptr();
            let b_ptrs = b_ptrs.as_mut_ptr();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(dst, a_ptrs, b_ptrs, w, w1, bd) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(
                sgr_finish_weighted1::decl_fn,
                BD,
                sgr_finish_weighted1,
                neon
            )
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_finish_weighted2(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        a_ptrs: *mut *mut i32,
        b_ptrs: *mut *mut i16,
        w: c_int,
        h: c_int,
        w1: c_int,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_finish_weighted2::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: Rav1dPictureDataComponentOffset,
            a_ptrs: &mut [*mut i32; 2],
            b_ptrs: &mut [*mut i16; 2],
            w: c_int,
            h: c_int,
            w1: c_int,
            bd: BD,
        ) {
            let dst_ptr = dst.as_mut_ptr::<BD>().cast();
            let dst_stride = dst.stride();
            let a_ptrs = a_ptrs.as_mut_ptr();
            let b_ptrs = b_ptrs.as_mut_ptr();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(dst_ptr, dst_stride, a_ptrs, b_ptrs, w, h, w1, bd) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(
                sgr_finish_weighted2::decl_fn,
                BD,
                sgr_finish_weighted2,
                neon
            )
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn sgr_finish_filter_2rows(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: ptrdiff_t,
        a_ptrs: *mut *mut i32,
        b_ptrs: *mut *mut i16,
        w: c_int,
        h: c_int,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_finish_filter_2rows::Fn {
        fn call<BD: BitDepth, const N: usize>(
            &self,
            tmp: &mut Align16<[i16; 2 * FILTER_OUT_STRIDE]>,
            src: Rav1dPictureDataComponentOffset,
            a_ptrs: &mut [*mut i32; N],
            b_ptrs: &mut [*mut i16; N],
            w: c_int,
            h: c_int,
            bd: BD,
        ) {
            const { assert!(N == 2 || N == 4) };
            let tmp = tmp.0.as_mut_ptr();
            let src_ptr = src.as_ptr::<BD>().cast();
            let src_stride = src.stride();
            let a_ptrs = a_ptrs.as_mut_ptr();
            let b_ptrs = b_ptrs.as_mut_ptr();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(tmp, src_ptr, src_stride, a_ptrs, b_ptrs, w, h, bd) }
        }

        const fn neon1<BD: BitDepth>() -> Self {
            bd_fn!(
                sgr_finish_filter_2rows::decl_fn,
                BD,
                sgr_finish_filter1_2rows,
                neon
            )
        }

        const fn neon2<BD: BitDepth>() -> Self {
            bd_fn!(
                sgr_finish_filter_2rows::decl_fn,
                BD,
                sgr_finish_filter2_2rows,
                neon
            )
        }
    }

    fn sgr_box3_hv_neon<BD: BitDepth>(
        sumsq: &mut [*mut i32; 3],
        sum: &mut [*mut i16; 3],
        aa: *mut i32,
        bb: *mut i16,
        left: Option<&[LeftPixelRow<BD::Pixel>]>,
        src: *const BD::Pixel,
        w: c_int,
        s: c_int,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        sgr_box_row_h::Fn::neon3::<BD>().call(sumsq[2], sum[2], left, src, w, edges, bd);
        sgr_box3_vert_neon(sumsq, sum, aa, bb, w, s, bd);
    }

    fn sgr_finish1_neon<BD: BitDepth>(
        dst: &mut Rav1dPictureDataComponentOffset,
        a_ptrs: &mut [*mut i32; 3],
        b_ptrs: &mut [*mut i16; 3],
        w: c_int,
        w1: c_int,
        bd: BD,
    ) {
        sgr_finish_weighted1::Fn::neon::<BD>().call(*dst, a_ptrs, b_ptrs, w, w1, bd);
        *dst += dst.pixel_stride::<BD>();
        rotate::<3, 1>(a_ptrs, b_ptrs);
    }

    fn sgr_finish2_neon<BD: BitDepth>(
        dst: &mut Rav1dPictureDataComponentOffset,
        a_ptrs: &mut [*mut i32; 2],
        b_ptrs: &mut [*mut i16; 2],
        w: c_int,
        h: c_int,
        w1: c_int,
        bd: BD,
    ) {
        sgr_finish_weighted2::Fn::neon::<BD>().call(*dst, a_ptrs, b_ptrs, w, h, w1, bd);
        *dst += 2 * dst.pixel_stride::<BD>();
        rotate::<2, 1>(a_ptrs, b_ptrs);
    }

    const FILTER_OUT_STRIDE: usize = 384;

    wrap_fn_ptr!(unsafe extern "C" fn sgr_weighted2(
        dst: *mut DynPixel,
        dst_stride: ptrdiff_t,
        t1: *const i16,
        t2: *const i16,
        w: c_int,
        h: c_int,
        wt: *const i16,
        bitdepth_max: c_int,
    ) -> ());

    impl sgr_weighted2::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: Rav1dPictureDataComponentOffset,
            t1: &Align16<[i16; 2 * FILTER_OUT_STRIDE]>,
            t2: &Align16<[i16; 2 * FILTER_OUT_STRIDE]>,
            w: c_int,
            h: c_int,
            wt: &[i16; 2],
            bd: BD,
        ) {
            let dst_ptr = dst.as_mut_ptr::<BD>().cast();
            let dst_stride = dst.stride();
            let t1 = t1.0.as_ptr();
            let t2 = t2.0.as_ptr();
            let wt = wt.as_ptr();
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe { self.get()(dst_ptr, dst_stride, t1, t2, w, h, wt, bd) }
        }

        const fn neon<BD: BitDepth>() -> Self {
            bd_fn!(sgr_weighted2::decl_fn, BD, sgr_weighted2, neon)
        }
    }

    fn sgr_finish_mix_neon<BD: BitDepth>(
        dst: &mut Rav1dPictureDataComponentOffset,
        a5_ptrs: &mut [*mut i32; 2],
        b5_ptrs: &mut [*mut i16; 2],
        a3_ptrs: &mut [*mut i32; 4],
        b3_ptrs: &mut [*mut i16; 4],
        w: c_int,
        h: c_int,
        w0: c_int,
        w1: c_int,
        bd: BD,
    ) {
        let mut tmp5 = Align16([0; 2 * FILTER_OUT_STRIDE]);
        let mut tmp3 = Align16([0; 2 * FILTER_OUT_STRIDE]);

        sgr_finish_filter_2rows::Fn::neon2::<BD>()
            .call(&mut tmp5, *dst, a5_ptrs, b5_ptrs, w, h, bd);
        sgr_finish_filter_2rows::Fn::neon1::<BD>()
            .call(&mut tmp3, *dst, a3_ptrs, b3_ptrs, w, h, bd);

        let wt = [w0 as i16, w1 as i16];
        sgr_weighted2::Fn::neon::<BD>().call(*dst, &tmp5, &tmp3, w, h, &wt, bd);

        *dst += h as isize * dst.pixel_stride::<BD>();
        rotate::<2, 1>(a5_ptrs, b5_ptrs);
        rotate::<4, 1>(a3_ptrs, b3_ptrs);
    }

    pub fn sgr_filter_3x3_neon<BD: BitDepth>(
        mut dst: Rav1dPictureDataComponentOffset,
        mut left: &[LeftPixelRow<BD::Pixel>],
        mut lpf: *const BD::Pixel,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let w = w as c_int;
        let mut h = h as c_int;

        let stride = dst.pixel_stride::<BD>();

        const BUF_STRIDE: usize = 384 + 16;

        let mut sumsq_buf = Align16([0; BUF_STRIDE * 3 + 16]);
        let mut sum_buf = Align16([0; BUF_STRIDE * 3 + 16]);

        let mut sumsq_ptrs;
        let mut sum_ptrs;
        let sumsq_rows =
            array::from_fn(|i| sumsq_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let sum_rows = array::from_fn(|i| sum_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut a_buf = Align16([0; BUF_STRIDE * 3 + 16]);
        let mut b_buf = Align16([0; BUF_STRIDE * 3 + 16]);

        let mut a_ptrs = array::from_fn(|i| a_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let mut b_ptrs = array::from_fn(|i| b_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut src = dst;
        // `lpf` may be negatively out of bounds.
        let mut lpf_bottom = lpf.wrapping_offset(6 * stride);

        #[derive(PartialEq, Eq)]
        enum Track {
            Main,
            Vert1,
            Vert2,
        }
        let mut track = Track::Main;

        let sgr = params.sgr();

        if edges.contains(LrEdgeFlags::TOP) {
            sumsq_ptrs = sumsq_rows;
            sum_ptrs = sum_rows;

            sgr_box_row_h::Fn::neon3::<BD>().call(
                sumsq_rows[0],
                sum_rows[0],
                None,
                lpf,
                w,
                edges,
                bd,
            );
            // `lpf` may be negatively out of bounds.
            lpf = lpf.wrapping_offset(stride);
            sgr_box_row_h::Fn::neon3::<BD>().call(
                sumsq_rows[1],
                sum_rows[1],
                None,
                lpf,
                w,
                edges,
                bd,
            );

            sgr_box3_hv_neon(
                &mut sumsq_ptrs,
                &mut sum_ptrs,
                a_ptrs[2],
                b_ptrs[2],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                sgr.s1 as c_int,
                edges,
                bd,
            );

            left = &left[1..];
            src += stride;
            rotate::<3, 1>(&mut a_ptrs, &mut b_ptrs);

            h -= 1;
            if h <= 0 {
                track = Track::Vert1;
            } else {
                sgr_box3_hv_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[2],
                    b_ptrs[2],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    sgr.s1 as c_int,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;
                rotate::<3, 1>(&mut a_ptrs, &mut b_ptrs);

                h -= 1;
                if h <= 0 {
                    track = Track::Vert2;
                }
            }
        } else {
            sumsq_ptrs = [sumsq_rows[0]; 3];
            sum_ptrs = [sum_rows[0]; 3];

            sgr_box_row_h::Fn::neon3::<BD>().call(
                sumsq_rows[0],
                sum_rows[0],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );
            left = &left[1..];
            src += stride;

            sgr_box3_vert_neon(
                &mut sumsq_ptrs,
                &mut sum_ptrs,
                a_ptrs[2],
                b_ptrs[2],
                w,
                sgr.s1 as c_int,
                bd,
            );
            rotate::<3, 1>(&mut a_ptrs, &mut b_ptrs);

            h -= 1;
            if h <= 0 {
                track = Track::Vert1;
            } else {
                sumsq_ptrs[2] = sumsq_rows[1];
                sum_ptrs[2] = sum_rows[1];

                sgr_box3_hv_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[2],
                    b_ptrs[2],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    sgr.s1 as c_int,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;
                rotate::<3, 1>(&mut a_ptrs, &mut b_ptrs);

                h -= 1;
                if h <= 0 {
                    track = Track::Vert2;
                } else {
                    sumsq_ptrs[2] = sumsq_rows[2];
                    sum_ptrs[2] = sum_rows[2];
                }
            }
        }

        // `h > 0` can be true only if `track == Track::Main`.
        // The original C code uses `goto`s and skips over this loop when `h <= 0`.
        while h > 0 {
            sgr_box3_hv_neon(
                &mut sumsq_ptrs,
                &mut sum_ptrs,
                a_ptrs[2],
                b_ptrs[2],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                sgr.s1 as c_int,
                edges,
                bd,
            );
            left = &left[1..];
            src += stride;

            sgr_finish1_neon(&mut dst, &mut a_ptrs, &mut b_ptrs, w, sgr.w1 as c_int, bd);
            h -= 1;
        }

        if track == Track::Main && !edges.contains(LrEdgeFlags::BOTTOM) {
            track = Track::Vert2;
        }

        match track {
            Track::Main => {
                sgr_box3_hv_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[2],
                    b_ptrs[2],
                    None,
                    lpf_bottom,
                    w,
                    sgr.s1 as c_int,
                    edges,
                    bd,
                );
                // `lpf` and thus `lpf_bottom` may be negatively out of bounds.
                lpf_bottom = lpf_bottom.wrapping_offset(stride);

                sgr_finish1_neon(&mut dst, &mut a_ptrs, &mut b_ptrs, w, sgr.w1 as c_int, bd);

                sgr_box3_hv_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[2],
                    b_ptrs[2],
                    None,
                    lpf_bottom,
                    w,
                    sgr.s1 as c_int,
                    edges,
                    bd,
                );

                sgr_finish1_neon(&mut dst, &mut a_ptrs, &mut b_ptrs, w, sgr.w1 as c_int, bd);
            }
            Track::Vert1 => {
                sumsq_ptrs[2] = sumsq_ptrs[1];
                sum_ptrs[2] = sum_ptrs[1];
                sgr_box3_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[2],
                    b_ptrs[2],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<3, 1>(&mut a_ptrs, &mut b_ptrs);
            }
            Track::Vert2 => {
                sumsq_ptrs[2] = sumsq_ptrs[1];
                sum_ptrs[2] = sum_ptrs[1];
                sgr_box3_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[2],
                    b_ptrs[2],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );

                sgr_finish1_neon(&mut dst, &mut a_ptrs, &mut b_ptrs, w, sgr.w1 as c_int, bd);
            }
        }

        if track != Track::Main {
            sumsq_ptrs[2] = sumsq_ptrs[1];
            sum_ptrs[2] = sum_ptrs[1];
            sgr_box3_vert_neon(
                &mut sumsq_ptrs,
                &mut sum_ptrs,
                a_ptrs[2],
                b_ptrs[2],
                w,
                sgr.s1 as c_int,
                bd,
            );

            sgr_finish1_neon(&mut dst, &mut a_ptrs, &mut b_ptrs, w, sgr.w1 as c_int, bd);
        }
    }

    pub fn sgr_filter_5x5_neon<BD: BitDepth>(
        mut dst: Rav1dPictureDataComponentOffset,
        mut left: &[LeftPixelRow<BD::Pixel>],
        mut lpf: *const BD::Pixel,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let w = w as c_int;
        let mut h = h as c_int;

        let stride = dst.pixel_stride::<BD>();

        const BUF_STRIDE: usize = 384 + 16;

        let mut sumsq_buf = Align16([0; BUF_STRIDE * 5 + 16]);
        let mut sum_buf = Align16([0; BUF_STRIDE * 5 + 16]);

        let mut sumsq_ptrs;
        let mut sum_ptrs;
        let sumsq_rows: [_; 5] =
            array::from_fn(|i| sumsq_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let sum_rows: [_; 5] =
            array::from_fn(|i| sum_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut a_buf = Align16([0; BUF_STRIDE * 2 + 16]);
        let mut b_buf = Align16([0; BUF_STRIDE * 2 + 16]);

        let mut a_ptrs = array::from_fn(|i| a_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let mut b_ptrs = array::from_fn(|i| b_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut src = dst;
        // `lpf` may be negatively out of bounds.
        let mut lpf_bottom = lpf.wrapping_offset(6 * stride);

        #[derive(PartialEq, Eq)]
        enum Track {
            Main,
            Vert1,
            Vert2,
            Odd,
        }
        let mut track = Track::Main;

        let sgr = params.sgr();

        if edges.contains(LrEdgeFlags::TOP) {
            sumsq_ptrs = array::from_fn(|i| sumsq_rows[if i > 0 { i - 1 } else { 0 }]);
            sum_ptrs = array::from_fn(|i| sum_rows[if i > 0 { i - 1 } else { 0 }]);

            sgr_box_row_h::Fn::neon5::<BD>().call(
                sumsq_rows[0],
                sum_rows[0],
                None,
                lpf,
                w,
                edges,
                bd,
            );
            // `lpf` may be negatively out of bounds.
            lpf = lpf.wrapping_offset(stride);
            sgr_box_row_h::Fn::neon5::<BD>().call(
                sumsq_rows[1],
                sum_rows[1],
                None,
                lpf,
                w,
                edges,
                bd,
            );

            sgr_box_row_h::Fn::neon5::<BD>().call(
                sumsq_rows[2],
                sum_rows[2],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );

            left = &left[1..];
            src += stride;

            h -= 1;
            if h <= 0 {
                track = Track::Vert1;
            } else {
                sgr_box_row_h::Fn::neon5::<BD>().call(
                    sumsq_rows[3],
                    sum_rows[3],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;
                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                rotate::<2, 1>(&mut a_ptrs, &mut b_ptrs);

                h -= 1;
                if h <= 0 {
                    track = Track::Vert2;
                } else {
                    // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
                    // one of them to point at the previously unused rows[4].
                    sumsq_ptrs[3] = sumsq_rows[4];
                    sum_ptrs[3] = sum_rows[4];
                }
            }
        } else {
            sumsq_ptrs = [sumsq_rows[0]; 5];
            sum_ptrs = [sum_rows[0]; 5];

            sgr_box_row_h::Fn::neon5::<BD>().call(
                sumsq_rows[0],
                sum_rows[0],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );
            left = &left[1..];
            src += stride;

            h -= 1;
            if h <= 0 {
                track = Track::Vert1;
            } else {
                sumsq_ptrs[4] = sumsq_rows[1];
                sum_ptrs[4] = sum_rows[1];

                sgr_box_row_h::Fn::neon5::<BD>().call(
                    sumsq_rows[1],
                    sum_rows[1],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;

                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                rotate::<2, 1>(&mut a_ptrs, &mut b_ptrs);

                h -= 1;
                if h <= 0 {
                    track = Track::Vert2;
                } else {
                    sumsq_ptrs[3] = sumsq_rows[2];
                    sumsq_ptrs[4] = sumsq_rows[3];
                    sum_ptrs[3] = sum_rows[2];
                    sum_ptrs[4] = sum_rows[3];

                    sgr_box_row_h::Fn::neon5::<BD>().call(
                        sumsq_rows[2],
                        sum_rows[2],
                        Some(left),
                        src.as_ptr::<BD>(),
                        w,
                        edges,
                        bd,
                    );
                    left = &left[1..];
                    src += stride;

                    h -= 1;
                    if h <= 0 {
                        track = Track::Odd;
                    } else {
                        sgr_box_row_h::Fn::neon5::<BD>().call(
                            sumsq_rows[3],
                            sum_rows[3],
                            Some(left),
                            src.as_ptr::<BD>(),
                            w,
                            edges,
                            bd,
                        );
                        left = &left[1..];
                        src += stride;

                        sgr_box5_vert_neon(
                            &mut sumsq_ptrs,
                            &mut sum_ptrs,
                            a_ptrs[1],
                            b_ptrs[1],
                            w,
                            sgr.s0 as c_int,
                            bd,
                        );

                        sgr_finish2_neon(
                            &mut dst,
                            &mut a_ptrs,
                            &mut b_ptrs,
                            w,
                            2,
                            sgr.w0 as c_int,
                            bd,
                        );

                        h -= 1;
                        if h <= 0 {
                            track = Track::Vert2;
                        } else {
                            // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
                            // one of them to point at the previously unused rows[4].
                            sumsq_ptrs[3] = sumsq_rows[4];
                            sum_ptrs[3] = sum_rows[4];
                        }
                    }
                }
            }
        }

        // `h > 0` can be true only if `track == Track::Main`.
        // The original C code uses `goto`s and skips over this loop when `h <= 0`.
        while h > 0 {
            sgr_box_row_h::Fn::neon5::<BD>().call(
                sumsq_ptrs[3],
                sum_ptrs[3],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );
            left = &left[1..];
            src += stride;

            h -= 1;
            if h <= 0 {
                track = Track::Odd;
            } else {
                sgr_box_row_h::Fn::neon5::<BD>().call(
                    sumsq_ptrs[4],
                    sum_ptrs[4],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;

                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_finish2_neon(
                    &mut dst,
                    &mut a_ptrs,
                    &mut b_ptrs,
                    w,
                    2,
                    sgr.w0 as c_int,
                    bd,
                );
                h -= 1;
            }
        }

        if track == Track::Main && !edges.contains(LrEdgeFlags::BOTTOM) {
            track = Track::Vert2;
        }

        match track {
            Track::Main => {
                sgr_box_row_h::Fn::neon5::<BD>().call(
                    sumsq_ptrs[3],
                    sum_ptrs[3],
                    None,
                    lpf_bottom,
                    w,
                    edges,
                    bd,
                );
                // `lpf` and thus `lpf_bottom` may be negatively out of bounds.
                lpf_bottom = lpf_bottom.wrapping_offset(stride);
                sgr_box_row_h::Fn::neon5::<BD>().call(
                    sumsq_ptrs[4],
                    sum_ptrs[4],
                    None,
                    lpf_bottom,
                    w,
                    edges,
                    bd,
                );
            }
            Track::Vert1 => {
                // Copy the last row as padding once
                sumsq_ptrs[4] = sumsq_ptrs[3];
                sum_ptrs[4] = sum_ptrs[3];
                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                rotate::<2, 1>(&mut a_ptrs, &mut b_ptrs);
            }
            Track::Vert2 => {
                // Duplicate the last row twice more
                sumsq_ptrs[3] = sumsq_ptrs[2];
                sumsq_ptrs[4] = sumsq_ptrs[2];
                sum_ptrs[3] = sum_ptrs[2];
                sum_ptrs[4] = sum_ptrs[2];
            }
            Track::Odd => {
                // Copy the last row as padding once
                sumsq_ptrs[4] = sumsq_ptrs[3];
                sum_ptrs[4] = sum_ptrs[3];

                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_finish2_neon(
                    &mut dst,
                    &mut a_ptrs,
                    &mut b_ptrs,
                    w,
                    2,
                    sgr.w0 as c_int,
                    bd,
                );
            }
        }

        match track {
            Track::Main | Track::Vert2 => {
                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_finish2_neon(
                    &mut dst,
                    &mut a_ptrs,
                    &mut b_ptrs,
                    w,
                    2,
                    sgr.w0 as c_int,
                    bd,
                );
            }
            Track::Odd | Track::Vert1 => {
                // Duplicate the last row twice more
                sumsq_ptrs[3] = sumsq_ptrs[2];
                sumsq_ptrs[4] = sumsq_ptrs[2];
                sum_ptrs[3] = sum_ptrs[2];
                sum_ptrs[4] = sum_ptrs[2];

                sgr_box5_vert_neon(
                    &mut sumsq_ptrs,
                    &mut sum_ptrs,
                    a_ptrs[1],
                    b_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_finish2_neon(
                    &mut dst,
                    &mut a_ptrs,
                    &mut b_ptrs,
                    w,
                    1,
                    sgr.w0 as c_int,
                    bd,
                );
            }
        }
    }

    pub fn sgr_filter_mix_neon<BD: BitDepth>(
        mut dst: Rav1dPictureDataComponentOffset,
        mut left: &[LeftPixelRow<BD::Pixel>],
        mut lpf: *const BD::Pixel,
        w: usize,
        h: usize,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bd: BD,
    ) {
        let w = w as c_int;
        let mut h = h as c_int;

        let stride = dst.pixel_stride::<BD>();

        const BUF_STRIDE: usize = 384 + 16;

        let mut sumsq5_buf = Align16([0; BUF_STRIDE * 5 + 16]);
        let mut sum5_buf = Align16([0; BUF_STRIDE * 5 + 16]);

        let sumsq5_rows: [_; 5] =
            array::from_fn(|i| sumsq5_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let sum5_rows: [_; 5] =
            array::from_fn(|i| sum5_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut sumsq3_buf = Align16([0; BUF_STRIDE * 3 + 16]);
        let mut sum3_buf = Align16([0; BUF_STRIDE * 3 + 16]);

        let sumsq3_rows: [_; 3] =
            array::from_fn(|i| sumsq3_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let sum3_rows: [_; 3] =
            array::from_fn(|i| sum3_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut a5_buf = Align16([0; BUF_STRIDE * 2 + 16]);
        let mut b5_buf = Align16([0; BUF_STRIDE * 2 + 16]);

        let mut a5_ptrs = array::from_fn(|i| a5_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let mut b5_ptrs = array::from_fn(|i| b5_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut a3_buf = Align16([0; BUF_STRIDE * 4 + 16]);
        let mut b3_buf = Align16([0; BUF_STRIDE * 4 + 16]);

        let mut a3_ptrs = array::from_fn(|i| a3_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());
        let mut b3_ptrs = array::from_fn(|i| b3_buf.0[i * BUF_STRIDE..][..BUF_STRIDE].as_mut_ptr());

        let mut src = dst;
        // `lpf` may be negatively out of bounds.
        let mut lpf_bottom = lpf.wrapping_offset(6 * stride);

        #[derive(PartialEq, Eq)]
        enum Track {
            Main,
            Vert1,
            Vert2,
            Odd,
        }
        let mut track = Track::Main;

        let lr_have_top = edges.contains(LrEdgeFlags::TOP);

        let mut sumsq3_ptrs = array::from_fn(|i| sumsq3_rows[if lr_have_top { i } else { 0 }]);
        let mut sum3_ptrs = array::from_fn(|i| sum3_rows[if lr_have_top { i } else { 0 }]);

        let mut sumsq5_ptrs =
            array::from_fn(|i| sumsq5_rows[if lr_have_top && i > 0 { i - 1 } else { 0 }]);
        let mut sum5_ptrs =
            array::from_fn(|i| sum5_rows[if lr_have_top && i > 0 { i - 1 } else { 0 }]);

        let sgr = params.sgr();

        if lr_have_top {
            sgr_box35_row_h::Fn::neon::<BD>().call(
                sumsq3_rows[0],
                sum3_rows[0],
                sumsq5_rows[0],
                sum5_rows[0],
                None,
                lpf,
                w,
                edges,
                bd,
            );
            // `lpf` may be negatively out of bounds.
            lpf = lpf.wrapping_offset(stride);
            sgr_box35_row_h::Fn::neon::<BD>().call(
                sumsq3_rows[1],
                sum3_rows[1],
                sumsq5_rows[1],
                sum5_rows[1],
                None,
                lpf,
                w,
                edges,
                bd,
            );

            sgr_box35_row_h::Fn::neon::<BD>().call(
                sumsq3_rows[2],
                sum3_rows[2],
                sumsq5_rows[2],
                sum5_rows[2],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );

            left = &left[1..];
            src += stride;

            sgr_box3_vert_neon(
                &mut sumsq3_ptrs,
                &mut sum3_ptrs,
                a3_ptrs[3],
                b3_ptrs[3],
                w,
                sgr.s1 as c_int,
                bd,
            );
            rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

            h -= 1;
            if h <= 0 {
                track = Track::Vert1;
            } else {
                sgr_box35_row_h::Fn::neon::<BD>().call(
                    sumsq3_ptrs[2],
                    sum3_ptrs[2],
                    sumsq5_rows[3],
                    sum5_rows[3],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;

                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                rotate::<2, 1>(&mut a5_ptrs, &mut b5_ptrs);

                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

                h -= 1;
                if h <= 0 {
                    track = Track::Vert2;
                } else {
                    // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
                    // one of them to point at the previously unused rows[4].
                    sumsq5_ptrs[3] = sumsq5_rows[4];
                    sum5_ptrs[3] = sum5_rows[4];
                }
            }
        } else {
            sgr_box35_row_h::Fn::neon::<BD>().call(
                sumsq3_rows[0],
                sum3_rows[0],
                sumsq5_rows[0],
                sum5_rows[0],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );
            left = &left[1..];
            src += stride;

            sgr_box3_vert_neon(
                &mut sumsq3_ptrs,
                &mut sum3_ptrs,
                a3_ptrs[3],
                b3_ptrs[3],
                w,
                sgr.s1 as i32,
                bd,
            );
            rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

            h -= 1;
            if h <= 0 {
                track = Track::Vert1;
            } else {
                sumsq5_ptrs[4] = sumsq5_rows[1];
                sum5_ptrs[4] = sum5_rows[1];

                sumsq3_ptrs[2] = sumsq3_rows[1];
                sum3_ptrs[2] = sum3_rows[1];

                sgr_box35_row_h::Fn::neon::<BD>().call(
                    sumsq3_rows[1],
                    sum3_rows[1],
                    sumsq5_rows[1],
                    sum5_rows[1],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;

                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                rotate::<2, 1>(&mut a5_ptrs, &mut b5_ptrs);

                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

                h -= 1;
                if h <= 0 {
                    track = Track::Vert2;
                } else {
                    sumsq5_ptrs[3] = sumsq5_rows[2];
                    sumsq5_ptrs[4] = sumsq5_rows[3];
                    sum5_ptrs[3] = sum5_rows[2];
                    sum5_ptrs[4] = sum5_rows[3];

                    sumsq3_ptrs[2] = sumsq3_rows[2];
                    sum3_ptrs[2] = sum3_rows[2];

                    sgr_box35_row_h::Fn::neon::<BD>().call(
                        sumsq3_rows[2],
                        sum3_rows[2],
                        sumsq5_rows[2],
                        sum5_rows[2],
                        Some(left),
                        src.as_ptr::<BD>(),
                        w,
                        edges,
                        bd,
                    );
                    left = &left[1..];
                    src += stride;

                    sgr_box3_vert_neon(
                        &mut sumsq3_ptrs,
                        &mut sum3_ptrs,
                        a3_ptrs[3],
                        b3_ptrs[3],
                        w,
                        sgr.s1 as c_int,
                        bd,
                    );
                    rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

                    h -= 1;
                    if h <= 0 {
                        track = Track::Odd;
                    } else {
                        sgr_box35_row_h::Fn::neon::<BD>().call(
                            sumsq3_ptrs[2],
                            sum3_ptrs[2],
                            sumsq5_rows[3],
                            sum5_rows[3],
                            Some(left),
                            src.as_ptr::<BD>(),
                            w,
                            edges,
                            bd,
                        );
                        left = &left[1..];
                        src += stride;

                        sgr_box5_vert_neon(
                            &mut sumsq5_ptrs,
                            &mut sum5_ptrs,
                            a5_ptrs[1],
                            b5_ptrs[1],
                            w,
                            sgr.s0 as c_int,
                            bd,
                        );
                        sgr_box3_vert_neon(
                            &mut sumsq3_ptrs,
                            &mut sum3_ptrs,
                            a3_ptrs[3],
                            b3_ptrs[3],
                            w,
                            sgr.s1 as c_int,
                            bd,
                        );
                        sgr_finish_mix_neon(
                            &mut dst,
                            &mut a5_ptrs,
                            &mut b5_ptrs,
                            &mut a3_ptrs,
                            &mut b3_ptrs,
                            w,
                            2,
                            sgr.w0 as c_int,
                            sgr.w1 as c_int,
                            bd,
                        );

                        h -= 1;
                        if h <= 0 {
                            track = Track::Vert2;
                        } else {
                            // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
                            // one of them to point at the previously unused rows[4].
                            sumsq5_ptrs[3] = sumsq5_rows[4];
                            sum5_ptrs[3] = sum5_rows[4];
                        }
                    }
                }
            }
        }

        // `h > 0` can be true only if `track == Track::Main`.
        // The original C code uses `goto`s and skips over this loop when `h <= 0`.
        while h > 0 {
            sgr_box35_row_h::Fn::neon::<BD>().call(
                sumsq3_ptrs[2],
                sum3_ptrs[2],
                sumsq5_ptrs[3],
                sum5_ptrs[3],
                Some(left),
                src.as_ptr::<BD>(),
                w,
                edges,
                bd,
            );
            left = &left[1..];
            src += stride;

            sgr_box3_vert_neon(
                &mut sumsq3_ptrs,
                &mut sum3_ptrs,
                a3_ptrs[3],
                b3_ptrs[3],
                w,
                sgr.s1 as c_int,
                bd,
            );
            rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

            h -= 1;
            if h <= 0 {
                track = Track::Odd;
            } else {
                sgr_box35_row_h::Fn::neon::<BD>().call(
                    sumsq3_ptrs[2],
                    sum3_ptrs[2],
                    sumsq5_ptrs[4],
                    sum5_ptrs[4],
                    Some(left),
                    src.as_ptr::<BD>(),
                    w,
                    edges,
                    bd,
                );
                left = &left[1..];
                src += stride;

                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                sgr_finish_mix_neon(
                    &mut dst,
                    &mut a5_ptrs,
                    &mut b5_ptrs,
                    &mut a3_ptrs,
                    &mut b3_ptrs,
                    w,
                    2,
                    sgr.w0 as c_int,
                    sgr.w1 as c_int,
                    bd,
                );
                h -= 1;
            }
        }

        if track == Track::Main && !edges.contains(LrEdgeFlags::BOTTOM) {
            track = Track::Vert2;
        }

        match track {
            Track::Main => {
                sgr_box35_row_h::Fn::neon::<BD>().call(
                    sumsq3_ptrs[2],
                    sum3_ptrs[2],
                    sumsq5_ptrs[3],
                    sum5_ptrs[3],
                    None,
                    lpf_bottom,
                    w,
                    edges,
                    bd,
                );
                // `lpf` and thus `lpf_bottom` may be negatively out of bounds.
                lpf_bottom = lpf_bottom.wrapping_offset(stride);

                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

                sgr_box35_row_h::Fn::neon::<BD>().call(
                    sumsq3_ptrs[2],
                    sum3_ptrs[2],
                    sumsq5_ptrs[4],
                    sum5_ptrs[4],
                    None,
                    lpf_bottom,
                    w,
                    edges,
                    bd,
                );
            }
            Track::Vert1 => {
                // Copy the last row as padding once
                sumsq5_ptrs[4] = sumsq5_ptrs[3];
                sum5_ptrs[4] = sum5_ptrs[3];

                sumsq3_ptrs[2] = sumsq3_ptrs[1];
                sum3_ptrs[2] = sum3_ptrs[1];

                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                rotate::<2, 1>(&mut a5_ptrs, &mut b5_ptrs);
                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);
            }
            Track::Vert2 => {
                // Duplicate the last row twice more
                sumsq5_ptrs[3] = sumsq5_ptrs[2];
                sumsq5_ptrs[4] = sumsq5_ptrs[2];
                sum5_ptrs[3] = sum5_ptrs[2];
                sum5_ptrs[4] = sum5_ptrs[2];

                sumsq3_ptrs[2] = sumsq3_ptrs[1];
                sum3_ptrs[2] = sum3_ptrs[1];
                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);

                sumsq3_ptrs[2] = sumsq3_ptrs[1];
                sum3_ptrs[2] = sum3_ptrs[1];
            }
            Track::Odd => {
                // Copy the last row as padding once
                sumsq5_ptrs[4] = sumsq5_ptrs[3];
                sum5_ptrs[4] = sum5_ptrs[3];

                sumsq3_ptrs[2] = sumsq3_ptrs[1];
                sum3_ptrs[2] = sum3_ptrs[1];

                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                sgr_finish_mix_neon(
                    &mut dst,
                    &mut a5_ptrs,
                    &mut b5_ptrs,
                    &mut a3_ptrs,
                    &mut b3_ptrs,
                    w,
                    2,
                    sgr.w0 as c_int,
                    sgr.w1 as c_int,
                    bd,
                );
            }
        }

        match track {
            Track::Main | Track::Vert2 => {
                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                sgr_finish_mix_neon(
                    &mut dst,
                    &mut a5_ptrs,
                    &mut b5_ptrs,
                    &mut a3_ptrs,
                    &mut b3_ptrs,
                    w,
                    2,
                    sgr.w0 as c_int,
                    sgr.w1 as c_int,
                    bd,
                );
            }
            Track::Vert1 | Track::Odd => {
                // Duplicate the last row twice more
                sumsq5_ptrs[3] = sumsq5_ptrs[2];
                sumsq5_ptrs[4] = sumsq5_ptrs[2];
                sum5_ptrs[3] = sum5_ptrs[2];
                sum5_ptrs[4] = sum5_ptrs[2];

                sumsq3_ptrs[2] = sumsq3_ptrs[1];
                sum3_ptrs[2] = sum3_ptrs[1];

                sgr_box5_vert_neon(
                    &mut sumsq5_ptrs,
                    &mut sum5_ptrs,
                    a5_ptrs[1],
                    b5_ptrs[1],
                    w,
                    sgr.s0 as c_int,
                    bd,
                );
                sgr_box3_vert_neon(
                    &mut sumsq3_ptrs,
                    &mut sum3_ptrs,
                    a3_ptrs[3],
                    b3_ptrs[3],
                    w,
                    sgr.s1 as c_int,
                    bd,
                );
                rotate::<4, 1>(&mut a3_ptrs, &mut b3_ptrs);
                // Output only one row
                sgr_finish_mix_neon(
                    &mut dst,
                    &mut a5_ptrs,
                    &mut b5_ptrs,
                    &mut a3_ptrs,
                    &mut b3_ptrs,
                    w,
                    1,
                    sgr.w0 as c_int,
                    sgr.w1 as c_int,
                    bd,
                );
            }
        }
    }
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
mod neon_erased {
    use super::*;

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn sgr_filter_5x5_neon_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        _lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
        let p = unsafe { FFISafe::from_with_offset(p) };
        let left = left.cast();
        let lpf = lpf.cast();
        let bd = BD::from_c(bitdepth_max);
        let w = w as usize;
        let h = h as usize;
        // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
        let left = unsafe { slice::from_raw_parts(left, h) };
        neon::sgr_filter_5x5_neon(p, left, lpf, w, h, params, edges, bd)
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn sgr_filter_3x3_neon_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        _lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
        let p = unsafe { FFISafe::from_with_offset(p) };
        let left = left.cast();
        let lpf = lpf.cast();
        let w = w as usize;
        let h = h as usize;
        let bd = BD::from_c(bitdepth_max);
        // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
        let left = unsafe { slice::from_raw_parts(left, h) };
        neon::sgr_filter_3x3_neon(p, left, lpf, w, h, params, edges, bd)
    }

    /// # Safety
    ///
    /// Must be called by [`loop_restoration_filter::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn sgr_filter_mix_neon_erased<BD: BitDepth>(
        _p_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        left: *const LeftPixelRow<DynPixel>,
        lpf: *const DynPixel,
        w: c_int,
        h: c_int,
        params: &LooprestorationParams,
        edges: LrEdgeFlags,
        bitdepth_max: c_int,
        p: FFISafeRav1dPictureDataComponentOffset,
        _lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
        let p = unsafe { FFISafe::from_with_offset(p) };
        let left = left.cast();
        let lpf = lpf.cast();
        let bd = BD::from_c(bitdepth_max);
        let w = w as usize;
        let h = h as usize;
        // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
        let left = unsafe { slice::from_raw_parts(left, h) };
        neon::sgr_filter_mix_neon(p, left, lpf, w, h, params, edges, bd)
    }
}

impl Rav1dLoopRestorationDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        Self {
            wiener: [loop_restoration_filter::Fn::new(wiener_c_erased::<BD>); 2],
            sgr: [
                loop_restoration_filter::Fn::new(sgr_5x5_c_erased::<BD>),
                loop_restoration_filter::Fn::new(sgr_3x3_c_erased::<BD>),
                loop_restoration_filter::Fn::new(sgr_mix_c_erased::<BD>),
            ],
        }
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags, bpc: u8) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        #[cfg(target_arch = "aarch64")]
        {
            self.wiener[0] = bd_fn!(loop_restoration_filter::decl_fn, BD, wiener_filter7, neon);
            self.wiener[1] = bd_fn!(loop_restoration_filter::decl_fn, BD, wiener_filter5, neon);
        }

        #[cfg(target_arch = "arm")]
        {
            use neon::*;

            self.wiener[0] = loop_restoration_filter::Fn::new(wiener_filter_neon_erased::<BD>);
            self.wiener[1] = loop_restoration_filter::Fn::new(wiener_filter_neon_erased::<BD>);
        }

        if matches!(BD::BPC, BPC::BPC8) || bpc == 10 {
            use neon_erased::*;

            self.sgr[0] = loop_restoration_filter::Fn::new(sgr_filter_5x5_neon_erased::<BD>);
            self.sgr[1] = loop_restoration_filter::Fn::new(sgr_filter_3x3_neon_erased::<BD>);
            self.sgr[2] = loop_restoration_filter::Fn::new(sgr_filter_mix_neon_erased::<BD>);
        }

        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_x86_64<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::SSE41) {
            self.wiener[0] = loop_restoration_filter::Fn::new(sse41::wiener_erased::<BD>);
            self.wiener[1] = loop_restoration_filter::Fn::new(sse41::wiener_erased::<BD>);
            self.sgr = [
                loop_restoration_filter::Fn::new(sse41::sgr_5x5_erased::<BD>),
                loop_restoration_filter::Fn::new(sse41::sgr_3x3_erased::<BD>),
                loop_restoration_filter::Fn::new(sse41::sgr_mix_erased::<BD>),
            ];
        }
        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_arm<BD: BitDepth>(mut self, flags: CpuFlags, bpc: u8) -> Self {
        if flags.contains(CpuFlags::NEON) {
            self.wiener[0] = loop_restoration_filter::Fn::new(neon_intrinsics::wiener_erased::<BD>);
            self.wiener[1] = loop_restoration_filter::Fn::new(neon_intrinsics::wiener_erased::<BD>);
            if matches!(BD::BPC, BPC::BPC8) || bpc == 10 {
                self.sgr[0] =
                    loop_restoration_filter::Fn::new(neon_intrinsics::sgr_5x5_erased::<BD>);
                self.sgr[1] =
                    loop_restoration_filter::Fn::new(neon_intrinsics::sgr_3x3_erased::<BD>);
                self.sgr[2] =
                    loop_restoration_filter::Fn::new(neon_intrinsics::sgr_mix_erased::<BD>);
            }
        }
        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags, bpc: u8) -> Self {
        #[cfg(feature = "asm")]
        {
            #[cfg(all(
                feature = "rust_simd",
                any(target_arch = "x86", target_arch = "x86_64")
            ))]
            {
                return self.init_rust_simd_x86_64::<BD>(flags);
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                #[cfg(feature = "rust_simd")]
                {
                    return self
                        .init_arm::<BD>(flags, bpc)
                        .init_rust_simd_arm::<BD>(flags, bpc);
                }
                #[cfg(not(feature = "rust_simd"))]
                {
                    return self.init_arm::<BD>(flags, bpc);
                }
            }
        }

        #[cfg(all(
            not(feature = "asm"),
            feature = "rust_simd",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        {
            let _ = bpc;
            return self.init_rust_simd_x86_64::<BD>(flags);
        }

        #[cfg(all(
            not(feature = "asm"),
            feature = "rust_simd",
            any(target_arch = "arm", target_arch = "aarch64")
        ))]
        {
            let _ = bpc;
            return self.init_rust_simd_arm::<BD>(flags, bpc);
        }

        #[allow(unreachable_code)] // Reachable on some #[cfg]s.
        {
            let _ = flags;
            let _ = bpc;
            self
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags, bpc: u8) -> Self {
        Self::default::<BD>().init::<BD>(flags, bpc)
    }
}
