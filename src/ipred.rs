#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_uint};
use std::{cmp, slice};

use libc::ptrdiff_t;
use strum::FromRepr;
use zerocopy::{AsBytes, FromBytes};

use crate::cpu::CpuFlags;
use crate::enum_map::{enum_map, enum_map_ty, DefaultValue};
use crate::ffi_safe::FFISafe;
#[cfg(all(
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
use crate::include::common::bitdepth::bd_fn;
#[cfg(all(feature = "asm", target_arch = "x86_64"))]
use crate::include::common::bitdepth::bpc_fn;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynPixel, BPC};
use crate::include::common::intops::{apply_sign, iclip};
use crate::include::dav1d::headers::Rav1dPixelLayoutSubSampled;
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
use crate::internal::{SCRATCH_AC_TXTP_LEN, SCRATCH_EDGE_LEN};
use crate::levels::{
    DC_128_PRED, DC_PRED, FILTER_PRED, HOR_PRED, LEFT_DC_PRED, N_IMPL_INTRA_PRED_MODES, PAETH_PRED,
    SMOOTH_H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, TOP_DC_PRED, VERT_PRED, Z1_PRED, Z2_PRED, Z3_PRED,
};
use crate::strided::Strided as _;
use crate::tables::{
    dav1d_dr_intra_derivative, dav1d_filter_intra_taps, dav1d_sm_weights, filter_fn, FLT_INCR,
};
use crate::wrap_fn_ptr::wrap_fn_ptr;

wrap_fn_ptr!(pub unsafe extern "C" fn angular_ipred(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    angle: c_int,
    max_width: c_int,
    max_height: c_int,
    bitdepth_max: c_int,
    _topleft_off: usize,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl angular_ipred::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: c_int,
        height: c_int,
        angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        let topleft = topleft[topleft_off..].as_ptr().cast();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallbacks are safe; asm is supposed to do the same, where the fallbacks are:
        // * `fn splat_dc`
        // * `fn ipred_{v,h}_rust`
        // * `fn ipred_paeth_rust`
        // * `fn ipred_smooth_rust`
        // * `fn ipred_smooth_{v,h}_rust`
        // * `fn ipred_z{1,2,3}_rust`
        // * `fn ipred_filter_rust`
        unsafe {
            self.get()(
                dst_ptr,
                stride,
                topleft,
                width,
                height,
                angle,
                max_width,
                max_height,
                bd,
                topleft_off,
                dst,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn cfl_ac(
    ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
    y_ptr: *const DynPixel,
    stride: ptrdiff_t,
    w_pad: c_int,
    h_pad: c_int,
    cw: c_int,
    ch: c_int,
    _y: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl cfl_ac::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
        y: Rav1dPictureDataComponentOffset,
        w_pad: c_int,
        h_pad: c_int,
        cw: c_int,
        ch: c_int,
    ) {
        let y_ptr = y.as_ptr::<BD>().cast();
        let stride = y.stride();
        let y = y.into_ffi_safe();
        // SAFETY: Fallback `fn cfl_ac_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(ac, y_ptr, stride, w_pad, h_pad, cw, ch, y) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn cfl_pred(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    ac: &[i16; SCRATCH_AC_TXTP_LEN],
    alpha: c_int,
    bitdepth_max: c_int,
    _topleft_off: usize,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl cfl_pred::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: c_int,
        height: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        let topleft = topleft[topleft_off..].as_ptr().cast();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn cfl_pred` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr,
                stride,
                topleft,
                width,
                height,
                ac,
                alpha,
                bd,
                topleft_off,
                dst,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn pal_pred(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    pal: *const [DynPixel; 8],
    idx: *const u8,
    w: c_int,
    h: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl pal_pred::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        pal: &[BD::Pixel; 8],
        idx: &[u8],
        w: c_int,
        h: c_int,
    ) {
        // SAFETY: `DisjointMut` is unchecked for asm `fn`s,
        // but passed through as an extra arg for the fallback `fn`.
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        let pal = pal.as_ptr().cast();
        let idx = idx[..(w * h) as usize / 2].as_ptr();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn pal_pred_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, stride, pal, idx, w, h, dst) }
    }
}

pub struct Rav1dIntraPredDSPContext {
    pub intra_pred: [angular_ipred::Fn; 14],
    pub cfl_ac: enum_map_ty!(Rav1dPixelLayoutSubSampled, cfl_ac::Fn),
    pub cfl_pred: [cfl_pred::Fn; 6],
    pub pal_pred: pal_pred::Fn,
}

#[inline(never)]
fn splat_dc<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    width: c_int,
    height: c_int,
    dc: c_int,
    bd: BD,
) {
    let height = height as isize;
    let width = width as usize;
    assert!(dc <= bd.bitdepth_max().as_::<c_int>());
    let dc = dc.as_::<BD::Pixel>();
    if BD::BPC == BPC::BPC8 && width > 4 {
        for y in 0..height {
            let dst = dst + y * dst.pixel_stride::<BD>();
            let dst = &mut *dst.slice_mut::<BD>(width);
            let dst = FromBytes::mut_slice_from(AsBytes::as_bytes_mut(dst)).unwrap();
            dst.fill([dc; 8]);
        }
    } else {
        for y in 0..height {
            let dst = dst + y * dst.pixel_stride::<BD>();
            let dst = &mut *dst.slice_mut::<BD>(width);
            let dst = FromBytes::mut_slice_from(AsBytes::as_bytes_mut(dst)).unwrap();
            dst.fill([dc; 4]);
        }
    };
}

#[inline(never)]
fn cfl_pred<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    width: c_int,
    height: c_int,
    dc: c_int,
    ac: &[i16; SCRATCH_AC_TXTP_LEN],
    alpha: c_int,
    bd: BD,
) {
    let width = width as usize;
    let height = height as usize;
    let mut ac = &ac[..width * height];
    for y in 0..height {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let diff = alpha * ac[x] as c_int;
            dst[x] = bd.iclip_pixel(dc + apply_sign(diff.abs() + 32 >> 6, diff));
        }
        ac = &ac[width..];
    }
}

fn dc_gen_top<BD: BitDepth>(
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    offset: usize,
    width: c_int,
) -> c_uint {
    let mut dc = width as u32 >> 1;
    for i in 0..width as usize {
        dc += topleft[offset + 1 + i].as_::<c_uint>();
    }
    return dc >> width.trailing_zeros();
}

fn dc_gen_left<BD: BitDepth>(
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    offset: usize,
    height: c_int,
) -> c_uint {
    let mut dc = height as u32 >> 1;
    for i in 0..height as usize {
        dc += topleft[offset - (1 + i)].as_::<c_uint>();
    }
    return dc >> height.trailing_zeros();
}

fn dc_gen<BD: BitDepth>(
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    offset: usize,
    width: c_int,
    height: c_int,
) -> c_uint {
    let (multiplier_1x2, multiplier_1x4, base_shift) = match BD::BPC {
        BPC::BPC8 => (0x5556, 0x3334, 16),
        BPC::BPC16 => (0xAAAB, 0x6667, 17),
    };

    let mut dc = (width + height >> 1) as u32;
    for i in 0..width as usize {
        dc += topleft[offset + i + 1].as_::<c_uint>();
    }
    for i in 0..height as usize {
        dc += topleft[offset - (i + 1)].as_::<c_uint>();
    }
    dc >>= (width + height).trailing_zeros();

    if width != height {
        dc *= if width > height * 2 || height > width * 2 {
            multiplier_1x4
        } else {
            multiplier_1x2
        };
        dc >>= base_shift;
    }
    return dc;
}

#[derive(FromRepr)]
#[repr(u8)]
enum DcGen {
    Top,
    Left,
    TopLeft,
}

impl DcGen {
    fn call<BD: BitDepth>(
        &self,
        topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
        offset: usize,
        width: c_int,
        height: c_int,
    ) -> c_uint {
        match self {
            Self::Top => dc_gen_top::<BD>(topleft, offset, width),
            Self::Left => dc_gen_left::<BD>(topleft, offset, height),
            Self::TopLeft => dc_gen::<BD>(topleft, offset, width, height),
        }
    }
}

/// Reconstructs the reference to the topleft edge array from a pointer into the
/// array and an offset from the start of the array.
///
/// The topleft pointer passed to asm is always a pointer into a buffer of
/// length [`SCRATCH_EDGE_LEN`]. For the Rust fallbacks we also pass in the
/// offset from the front of the buffer so that we can reconstruct the original
/// array reference in order to use safe array operations within the fallbacks.
///
/// # Safety
///
/// `topleft_ptr` must be a pointer into an array of length [`SCRATCH_EDGE_LEN`]
/// and is `topleft_off` elements from the beginning of the array. This should
/// be guaranteed by the logic in `angular_ipred::call`.
unsafe fn reconstruct_topleft<'a, BD: BitDepth>(
    topleft_ptr: *const DynPixel,
    topleft_off: usize,
) -> &'a [BD::Pixel; SCRATCH_EDGE_LEN] {
    // SAFETY: Same as `# Safety` preconditions.
    unsafe {
        &*topleft_ptr
            .cast::<BD::Pixel>()
            .sub(topleft_off)
            .cast::<[BD::Pixel; SCRATCH_EDGE_LEN]>()
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_dc_c_erased<BD: BitDepth, const DC_GEN: u8>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    let dc_gen = DcGen::from_repr(DC_GEN).unwrap();

    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    let dc = dc_gen.call::<BD>(topleft, topleft_off, width, height) as c_int;
    let bd = BD::from_c(bitdepth_max);
    splat_dc(dst, width, height, dc, bd)
}

/// # Safety
///
/// Must be called by [`cfl_pred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_cfl_c_erased<BD: BitDepth, const DC_GEN: u8>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    ac: &[i16; SCRATCH_AC_TXTP_LEN],
    alpha: c_int,
    bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    let dc_gen = DcGen::from_repr(DC_GEN).unwrap();

    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cfl_pred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn cfl_pred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    let dc = dc_gen.call::<BD>(topleft, topleft_off, width, height) as c_int;
    let bd = BD::from_c(bitdepth_max);
    cfl_pred(dst, width, height, dc, ac, alpha, bd)
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_dc_128_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    _topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    bitdepth_max: c_int,
    _topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let bd = BD::from_c(bitdepth_max);
    let dc = bd.bitdepth_max().as_::<c_int>() + 1 >> 1;
    splat_dc(dst, width, height, dc, bd)
}

/// # Safety
///
/// Must be called by [`cfl_pred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_cfl_128_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    _topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    ac: &[i16; SCRATCH_AC_TXTP_LEN],
    alpha: c_int,
    bitdepth_max: c_int,
    _topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cfl_pred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let bd = BD::from_c(bitdepth_max);
    let dc = bd.bitdepth_max().as_::<c_int>() + 1 >> 1;
    cfl_pred(dst, width, height, dc, ac, alpha, bd)
}

fn ipred_v_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_off: usize,
    width: c_int,
    height: c_int,
) {
    let width = width as usize;
    let height = height as usize;

    for y in 0..height {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        BD::pixel_copy(
            &mut *dst.slice_mut::<BD>(width),
            &topleft[topleft_off + 1..][..width],
            width,
        );
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_v_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    _bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    ipred_v_rust::<BD>(dst, topleft, topleft_off, width, height)
}

fn ipred_h_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_off: usize,
    width: c_int,
    height: c_int,
) {
    let width = width as usize;
    let height = height as usize;

    for y in 0..height {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        BD::pixel_set(
            &mut *dst.slice_mut::<BD>(width),
            topleft[topleft_off - (1 + y)],
            width,
        );
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_h_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    _bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    ipred_h_rust::<BD>(dst, topleft, topleft_off, width, height)
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod sse2 {
    use super::*;
    use crate::x86_intrinsics::{
        __m128i, _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_andnot_si128,
        _mm_avg_epu16, _mm_cmpgt_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_loadl_epi64,
        _mm_loadu_si128, _mm_loadu_si32, _mm_madd_epi16, _mm_maddubs_epi16,
        _mm_maskmoveu_si128, _mm_max_epi16, _mm_min_epi16, _mm_mulhi_epu16, _mm_or_si128,
        _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi8,
        _mm_set_epi16, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi32,
        _mm_shuffle_epi8, _mm_shufflelo_epi16, _mm_srai_epi16, _mm_srl_epi16,
        _mm_slli_epi16, _mm_srai_epi32, _mm_srl_epi32, _mm_srli_epi16, _mm_storel_epi64,
        _mm_storeu_si128,
        _mm_sub_epi16, _mm_sub_epi32, _mm_unpackhi_epi16, _mm_unpackhi_epi64,
        _mm_unpackhi_epi8, _mm_unpacklo_epi16,
        _mm_unpacklo_epi8, _mm_xor_si128,
    };

    #[target_feature(enable = "ssse3")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn dc_sum_8bpc_ssse3(src: *const u8, len: usize) -> __m128i {
        // SAFETY: The caller provides `len` readable 8-bit edge pixels.
        let minus_one = _mm_set1_epi8(-1);
        let pairs = match len {
            4 => _mm_maddubs_epi16(_mm_loadu_si32(src.cast()), minus_one),
            8 => _mm_maddubs_epi16(_mm_loadl_epi64(src.cast()), minus_one),
            16 => _mm_maddubs_epi16(_mm_loadu_si128(src.cast()), minus_one),
            32 => _mm_add_epi16(
                _mm_maddubs_epi16(_mm_loadu_si128(src.cast()), minus_one),
                _mm_maddubs_epi16(_mm_loadu_si128(src.add(16).cast()), minus_one),
            ),
            64 => {
                let mut pairs = _mm_add_epi16(
                    _mm_maddubs_epi16(_mm_loadu_si128(src.cast()), minus_one),
                    _mm_maddubs_epi16(_mm_loadu_si128(src.add(16).cast()), minus_one),
                );
                pairs = _mm_add_epi16(
                    pairs,
                    _mm_maddubs_epi16(_mm_loadu_si128(src.add(32).cast()), minus_one),
                );
                _mm_add_epi16(
                    pairs,
                    _mm_maddubs_epi16(_mm_loadu_si128(src.add(48).cast()), minus_one),
                )
            }
            _ => unreachable!("AV1 intra block edge has a power-of-two length"),
        };
        let pairs = if len >= 16 {
            _mm_add_epi16(pairs, _mm_shuffle_epi32::<0xee>(pairs))
        } else {
            pairs
        };
        let pairs = if len >= 8 {
            _mm_add_epi16(pairs, _mm_shufflelo_epi16::<0x4e>(pairs))
        } else {
            pairs
        };
        _mm_madd_epi16(pairs, _mm_set1_epi16(-1))
    }

    #[target_feature(enable = "ssse3")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn dc_sum_16bpc_ssse3(src: *const u16, len: usize) -> __m128i {
        // SAFETY: The caller provides `len` readable 16-bit edge pixels.
        let words = match len {
            4 => _mm_loadl_epi64(src.cast()),
            8 => _mm_loadu_si128(src.cast()),
            16 => _mm_add_epi16(
                _mm_loadu_si128(src.cast()),
                _mm_loadu_si128(src.add(8).cast()),
            ),
            32 => {
                let mut words = _mm_add_epi16(
                    _mm_loadu_si128(src.cast()),
                    _mm_loadu_si128(src.add(8).cast()),
                );
                words = _mm_add_epi16(words, _mm_loadu_si128(src.add(16).cast()));
                _mm_add_epi16(words, _mm_loadu_si128(src.add(24).cast()))
            }
            64 => {
                let mut even = _mm_add_epi16(
                    _mm_loadu_si128(src.cast()),
                    _mm_loadu_si128(src.add(16).cast()),
                );
                even = _mm_add_epi16(even, _mm_loadu_si128(src.add(32).cast()));
                even = _mm_add_epi16(even, _mm_loadu_si128(src.add(48).cast()));
                let mut odd = _mm_add_epi16(
                    _mm_loadu_si128(src.add(8).cast()),
                    _mm_loadu_si128(src.add(24).cast()),
                );
                odd = _mm_add_epi16(odd, _mm_loadu_si128(src.add(40).cast()));
                odd = _mm_add_epi16(odd, _mm_loadu_si128(src.add(56).cast()));
                _mm_add_epi16(even, odd)
            }
            _ => unreachable!("AV1 intra block edge has a power-of-two length"),
        };
        let zero = _mm_setzero_si128();
        let sums = _mm_add_epi32(
            _mm_unpacklo_epi16(words, zero),
            _mm_unpackhi_epi16(words, zero),
        );
        let sums = _mm_add_epi32(sums, _mm_unpackhi_epi64(sums, sums));
        _mm_add_epi32(sums, _mm_shufflelo_epi16::<0x4e>(sums))
    }

    #[target_feature(enable = "ssse3")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn splat_dc_8bpc_ssse3<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        width: usize,
        height: usize,
        values: __m128i,
    ) {
        // SAFETY: The caller provides a writable `width` by `height` output block.
        let row = |y| {
            (dst + (y as isize * dst.pixel_stride::<BD>()))
                .as_mut_ptr::<BD>()
                .cast::<u8>()
        };
        match width {
            4 => for y in (0..height).step_by(4) {
                store_4_ssse3::<BD>(row(y).cast(), values);
                store_4_ssse3::<BD>(row(y + 1).cast(), values);
                store_4_ssse3::<BD>(row(y + 2).cast(), values);
                store_4_ssse3::<BD>(row(y + 3).cast(), values);
            },
            8 => for y in (0..height).step_by(4) {
                _mm_storel_epi64(row(y).cast(), values);
                _mm_storel_epi64(row(y + 1).cast(), values);
                _mm_storel_epi64(row(y + 2).cast(), values);
                _mm_storel_epi64(row(y + 3).cast(), values);
            },
            16 => for y in (0..height).step_by(4) {
                _mm_storeu_si128(row(y).cast(), values);
                _mm_storeu_si128(row(y + 1).cast(), values);
                _mm_storeu_si128(row(y + 2).cast(), values);
                _mm_storeu_si128(row(y + 3).cast(), values);
            },
            32 => for y in (0..height).step_by(4) {
                for y in y..y + 4 {
                    _mm_storeu_si128(row(y).cast(), values);
                    _mm_storeu_si128(row(y).add(16).cast(), values);
                }
            },
            64 => for y in (0..height).step_by(2) {
                for y in y..y + 2 {
                    _mm_storeu_si128(row(y).cast(), values);
                    _mm_storeu_si128(row(y).add(16).cast(), values);
                    _mm_storeu_si128(row(y).add(32).cast(), values);
                    _mm_storeu_si128(row(y).add(48).cast(), values);
                }
            },
            _ => unreachable!("AV1 intra block width is a power of two"),
        }
    }

    #[target_feature(enable = "ssse3")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn splat_dc_16bpc_ssse3<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        width: usize,
        height: usize,
        values: __m128i,
    ) {
        // SAFETY: The caller provides a writable `width` by `height` output block.
        let row = |y| {
            (dst + (y as isize * dst.pixel_stride::<BD>()))
                .as_mut_ptr::<BD>()
                .cast::<u16>()
        };
        match width {
            4 => for y in (0..height).step_by(4) {
                _mm_storel_epi64(row(y).cast(), values);
                _mm_storel_epi64(row(y + 1).cast(), values);
                _mm_storel_epi64(row(y + 2).cast(), values);
                _mm_storel_epi64(row(y + 3).cast(), values);
            },
            8 => for y in (0..height).step_by(4) {
                _mm_storeu_si128(row(y).cast(), values);
                _mm_storeu_si128(row(y + 1).cast(), values);
                _mm_storeu_si128(row(y + 2).cast(), values);
                _mm_storeu_si128(row(y + 3).cast(), values);
            },
            16 => for y in (0..height).step_by(4) {
                for y in y..y + 4 {
                    _mm_storeu_si128(row(y).cast(), values);
                    _mm_storeu_si128(row(y).add(8).cast(), values);
                }
            },
            32 => for y in (0..height).step_by(2) {
                for y in y..y + 2 {
                    _mm_storeu_si128(row(y).cast(), values);
                    _mm_storeu_si128(row(y).add(8).cast(), values);
                    _mm_storeu_si128(row(y).add(16).cast(), values);
                    _mm_storeu_si128(row(y).add(24).cast(), values);
                }
            },
            64 => for y in 0..height {
                _mm_storeu_si128(row(y).cast(), values);
                _mm_storeu_si128(row(y).add(8).cast(), values);
                _mm_storeu_si128(row(y).add(16).cast(), values);
                _mm_storeu_si128(row(y).add(24).cast(), values);
                _mm_storeu_si128(row(y).add(32).cast(), values);
                _mm_storeu_si128(row(y).add(40).cast(), values);
                _mm_storeu_si128(row(y).add(48).cast(), values);
                _mm_storeu_si128(row(y).add(56).cast(), values);
            },
            _ => unreachable!("AV1 intra block width is a power of two"),
        }
    }

    #[target_feature(enable = "ssse3")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn dc_8bpc_ssse3<const DC_GEN: u8>(
        topleft: *const u8,
        width: usize,
        height: usize,
    ) -> __m128i {
        // SAFETY: The caller supplies readable top and left edge pixels.
        let zero = _mm_setzero_si128();
        let top = topleft.add(1);
        let left = topleft.sub(height);
        let mut dc = match DC_GEN {
            x if x == DcGen::Top as u8 => _mm_add_epi16(
                dc_sum_8bpc_ssse3(top, width),
                _mm_avg_epu16(_mm_cvtsi32_si128(width as c_int), zero),
            ),
            x if x == DcGen::Left as u8 => _mm_add_epi16(
                dc_sum_8bpc_ssse3(left, height),
                _mm_avg_epu16(_mm_cvtsi32_si128(height as c_int), zero),
            ),
            x if x == DcGen::TopLeft as u8 => _mm_add_epi16(
                _mm_add_epi16(
                    dc_sum_8bpc_ssse3(top, width),
                    dc_sum_8bpc_ssse3(left, height),
                ),
                _mm_cvtsi32_si128(((width + height) >> 1) as c_int),
            ),
            _ => unreachable!("valid DcGen discriminant"),
        };
        let total = match DC_GEN {
            x if x == DcGen::Top as u8 => width,
            x if x == DcGen::Left as u8 => height,
            _ => width + height,
        };
        dc = _mm_srl_epi16(dc, _mm_cvtsi32_si128(total.trailing_zeros() as c_int));
        if DC_GEN == DcGen::TopLeft as u8 && width != height {
            let multiplier = if width > height * 2 || height > width * 2 { 0x3334 } else { 0x5556 };
            dc = _mm_mulhi_epu16(dc, _mm_set1_epi16(multiplier));
        }
        _mm_shuffle_epi8(dc, zero)
    }

    #[target_feature(enable = "ssse3")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn dc_16bpc_ssse3<const DC_GEN: u8>(
        topleft: *const u16,
        width: usize,
        height: usize,
    ) -> __m128i {
        // SAFETY: The caller supplies readable top and left edge pixels.
        let zero = _mm_setzero_si128();
        let top = topleft.add(1);
        let left = topleft.sub(height);
        let mut dc = match DC_GEN {
            x if x == DcGen::Top as u8 => _mm_add_epi32(
                dc_sum_16bpc_ssse3(top, width),
                _mm_avg_epu16(_mm_cvtsi32_si128(width as c_int), zero),
            ),
            x if x == DcGen::Left as u8 => _mm_add_epi32(
                dc_sum_16bpc_ssse3(left, height),
                _mm_avg_epu16(_mm_cvtsi32_si128(height as c_int), zero),
            ),
            x if x == DcGen::TopLeft as u8 => _mm_add_epi32(
                _mm_add_epi32(
                    dc_sum_16bpc_ssse3(top, width),
                    dc_sum_16bpc_ssse3(left, height),
                ),
                _mm_cvtsi32_si128(((width + height) >> 1) as c_int),
            ),
            _ => unreachable!("valid DcGen discriminant"),
        };
        let total = match DC_GEN {
            x if x == DcGen::Top as u8 => width,
            x if x == DcGen::Left as u8 => height,
            _ => width + height,
        };
        dc = _mm_srl_epi32(dc, _mm_cvtsi32_si128(total.trailing_zeros() as c_int));
        if DC_GEN == DcGen::TopLeft as u8 && width != height {
            let multiplier = if width > height * 2 || height > width * 2 { 0x6667 } else { 0xAAABu16 as i16 };
            dc = _mm_mulhi_epu16(dc, _mm_set1_epi16(multiplier));
            dc = _mm_srli_epi16::<1>(dc);
        }
        let dc = _mm_shufflelo_epi16::<0>(dc);
        _mm_unpacklo_epi64(dc, dc)
    }

    #[target_feature(enable = "sse2")]
    unsafe fn paeth_16bpc_sse2_pixels(top: __m128i, left: i16, topleft: i16) -> __m128i {
        let left = _mm_set1_epi16(left);
        let topleft = _mm_set1_epi16(topleft);
        let base = _mm_sub_epi16(_mm_add_epi16(left, top), topleft);
        let abs_diff = |a, b| {
            let diff = _mm_sub_epi16(a, b);
            let sign = _mm_srai_epi16::<15>(diff);
            _mm_sub_epi16(_mm_xor_si128(diff, sign), sign)
        };
        let ldiff = abs_diff(left, base);
        let tdiff = abs_diff(top, base);
        let tldiff = abs_diff(topleft, base);
        let left_invalid = _mm_or_si128(
            _mm_cmpgt_epi16(ldiff, tdiff),
            _mm_cmpgt_epi16(ldiff, tldiff),
        );
        let top_invalid = _mm_cmpgt_epi16(tdiff, tldiff);
        let non_left = _mm_or_si128(
            _mm_and_si128(top_invalid, topleft),
            _mm_andnot_si128(top_invalid, top),
        );
        _mm_or_si128(
            _mm_and_si128(left_invalid, non_left),
            _mm_andnot_si128(left_invalid, left),
        )
    }

    #[target_feature(enable = "sse2")]
    unsafe fn smooth_v_4_sse2(top: __m128i, bottom: i16, weight: i16) -> __m128i {
        let bottom_v = _mm_set1_epi16(bottom);
        let diff = _mm_sub_epi16(top, bottom_v);
        let values = _mm_unpacklo_epi16(diff, _mm_setzero_si128());
        let weights = _mm_unpacklo_epi16(_mm_set1_epi16(weight), _mm_setzero_si128());
        let products = _mm_madd_epi16(values, weights);
        let values = _mm_add_epi32(
            _mm_srai_epi32::<8>(_mm_add_epi32(products, _mm_set1_epi32(128))),
            _mm_set1_epi32(bottom as i32),
        );
        _mm_packs_epi32(values, _mm_setzero_si128())
    }

    #[target_feature(enable = "sse2")]
    unsafe fn smooth_h_4_sse2(left: i16, right: i16, weights: __m128i) -> __m128i {
        let diff = _mm_set1_epi16(left - right);
        let values = _mm_unpacklo_epi16(diff, _mm_setzero_si128());
        let weights = _mm_unpacklo_epi16(weights, _mm_setzero_si128());
        let products = _mm_madd_epi16(values, weights);
        let values = _mm_add_epi32(
            _mm_srai_epi32::<8>(_mm_add_epi32(products, _mm_set1_epi32(128))),
            _mm_set1_epi32(right as i32),
        );
        _mm_packs_epi32(values, _mm_setzero_si128())
    }

    #[target_feature(enable = "sse2")]
    unsafe fn smooth_4_sse2(
        top: __m128i,
        bottom: i16,
        left: i16,
        right: i16,
        weight_ver: i16,
        weights_hor: __m128i,
    ) -> __m128i {
        let top = _mm_unpacklo_epi16(
            _mm_sub_epi16(top, _mm_set1_epi16(bottom)),
            _mm_setzero_si128(),
        );
        let weight_ver = _mm_unpacklo_epi16(_mm_set1_epi16(weight_ver), _mm_setzero_si128());
        let top = _mm_madd_epi16(top, weight_ver);
        let left = _mm_unpacklo_epi16(_mm_set1_epi16(left - right), _mm_setzero_si128());
        let weights_hor = _mm_unpacklo_epi16(weights_hor, _mm_setzero_si128());
        let left = _mm_madd_epi16(left, weights_hor);
        let values = _mm_add_epi32(
            _mm_add_epi32(top, left),
            _mm_set1_epi32((i32::from(bottom) + i32::from(right)) * 256 + 256),
        );
        _mm_packs_epi32(_mm_srai_epi32::<9>(values), _mm_setzero_si128())
    }

    #[target_feature(enable = "sse2")]
    unsafe fn cfl_pred_4_sse2(ac: __m128i, alpha: i16, dc: i16, bitdepth_max: i16) -> __m128i {
        let ac = _mm_unpacklo_epi16(ac, _mm_setzero_si128());
        let alpha = _mm_unpacklo_epi16(_mm_set1_epi16(alpha), _mm_setzero_si128());
        let diff = _mm_madd_epi16(ac, alpha);
        let sign = _mm_srai_epi32::<31>(diff);
        let magnitude = _mm_sub_epi32(_mm_xor_si128(diff, sign), sign);
        let magnitude = _mm_srai_epi32::<6>(_mm_add_epi32(magnitude, _mm_set1_epi32(32)));
        let diff = _mm_sub_epi32(_mm_xor_si128(magnitude, sign), sign);
        let values = _mm_packs_epi32(
            _mm_add_epi32(diff, _mm_set1_epi32(dc as i32)),
            _mm_setzero_si128(),
        );
        _mm_min_epi16(
            _mm_max_epi16(values, _mm_setzero_si128()),
            _mm_set1_epi16(bitdepth_max),
        )
    }

    #[target_feature(enable = "sse2")]
    unsafe fn cfl_pred_sse2<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        width: c_int,
        height: c_int,
        dc: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bd: BD,
    ) {
        let width = width as usize;
        let height = height as usize;
        let alpha = alpha as i16;
        let dc = dc as i16;
        let bitdepth_max = bd.bitdepth_max().as_::<i16>();
        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let mut x = 0;
            while x + 4 <= width {
                // SAFETY: The CFL scratch buffer and destination each contain four pixels.
                let ac =
                    unsafe { _mm_loadl_epi64(ac.as_ptr().add(y * width + x).cast::<__m128i>()) };
                let values = unsafe { cfl_pred_4_sse2(ac, alpha, dc, bitdepth_max) };
                if matches!(BD::BPC, BPC::BPC8) {
                    let values = _mm_packus_epi16(values, _mm_setzero_si128());
                    // SAFETY: This four-pixel group is within the destination row.
                    unsafe {
                        std::ptr::write_unaligned(row.add(x).cast(), _mm_cvtsi128_si32(values))
                    };
                } else {
                    // SAFETY: This four-pixel group is within the destination row.
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), values) };
                }
                x += 4;
            }
            while x < width {
                let diff = alpha as c_int * ac[y * width + x] as c_int;
                let value = dc as c_int + apply_sign(diff.abs() + 32 >> 6, diff);
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write(bd.iclip_pixel(value)) };
                x += 1;
            }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn load_4_pixels_sse2<BD: BitDepth>(src: *const BD::Pixel) -> __m128i {
        if matches!(BD::BPC, BPC::BPC8) {
            let values = unsafe { _mm_cvtsi32_si128(std::ptr::read_unaligned(src.cast())) };
            _mm_unpacklo_epi8(values, _mm_setzero_si128())
        } else {
            unsafe { _mm_loadl_epi64(src.cast::<__m128i>()) }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn load_8_pixels_sse2<BD: BitDepth>(src: *const BD::Pixel) -> __m128i {
        if matches!(BD::BPC, BPC::BPC8) {
            let values = unsafe { _mm_loadl_epi64(src.cast::<__m128i>()) };
            _mm_unpacklo_epi8(values, _mm_setzero_si128())
        } else {
            unsafe { _mm_loadu_si128(src.cast::<__m128i>()) }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn cfl_ac_sse2<BD: BitDepth, const IS_SS_HOR: bool, const IS_SS_VER: bool>(
        ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
        y_src: Rav1dPictureDataComponentOffset,
        w_pad: c_int,
        h_pad: c_int,
        width: usize,
        height: usize,
    ) {
        let ac = &mut ac[..width * height];
        let [w_pad, h_pad] = [w_pad, h_pad].map(|pad| usize::try_from(pad).unwrap() * 4);
        assert!(w_pad < width);
        assert!(h_pad < height);
        let y_pxstride = y_src.pixel_stride::<BD>();
        let valid_width = width - w_pad;
        let valid_height = height - h_pad;
        let ones = _mm_set1_epi16(1);

        for y in 0..valid_height {
            let src = y_src + (y as isize * y_pxstride << IS_SS_VER as u8);
            let src0 = src.as_ptr::<BD>();
            let aci = y * width;
            let mut x = 0;
            while x + 4 <= valid_width {
                let values = if IS_SS_HOR {
                    let mut values = unsafe { load_8_pixels_sse2::<BD>(src0.add(x * 2)) };
                    if IS_SS_VER {
                        let src1 = (src + y_pxstride).as_ptr::<BD>();
                        values = _mm_add_epi16(values, unsafe {
                            load_8_pixels_sse2::<BD>(src1.add(x * 2))
                        });
                    }
                    let values = _mm_packs_epi32(_mm_madd_epi16(values, ones), _mm_setzero_si128());
                    if IS_SS_VER {
                        _mm_slli_epi16::<1>(values)
                    } else {
                        _mm_slli_epi16::<2>(values)
                    }
                } else {
                    let mut values = unsafe { load_4_pixels_sse2::<BD>(src0.add(x)) };
                    if IS_SS_VER {
                        let src1 = (src + y_pxstride).as_ptr::<BD>();
                        values =
                            _mm_add_epi16(values, unsafe { load_4_pixels_sse2::<BD>(src1.add(x)) });
                        _mm_slli_epi16::<2>(values)
                    } else {
                        _mm_slli_epi16::<3>(values)
                    }
                };
                // SAFETY: This four-sample group is in bounds in the CFL scratch buffer.
                unsafe { _mm_storel_epi64(ac.as_mut_ptr().add(aci + x).cast::<__m128i>(), values) };
                x += 4;
            }
            while x < valid_width {
                let sx = (x << IS_SS_HOR as usize) as isize;
                let mut sum = (*(src + sx).index::<BD>()).as_::<i32>();
                if IS_SS_HOR {
                    sum += (*(src + sx + 1_isize).index::<BD>()).as_::<i32>();
                }
                if IS_SS_VER {
                    sum += (*(src + sx + y_pxstride).index::<BD>()).as_::<i32>();
                    if IS_SS_HOR {
                        sum += (*(src + sx + y_pxstride + 1_isize).index::<BD>()).as_::<i32>();
                    }
                }
                ac[aci + x] = (sum << 1 + !IS_SS_VER as u8 + !IS_SS_HOR as u8) as i16;
                x += 1;
            }
            for x in valid_width..width {
                ac[aci + x] = ac[aci + x - 1];
            }
        }
        for y in valid_height..height {
            let aci = y * width;
            let (src, dst) = ac.split_at_mut(aci);
            dst[..width].copy_from_slice(&src[src.len() - width..]);
        }

        let log2sz = width.trailing_zeros() + height.trailing_zeros();
        let mut sum = 1 << log2sz >> 1;
        for &value in ac.iter() {
            sum += i32::from(value);
        }
        let sum = (sum >> log2sz) as i16;
        let sum_v = _mm_set1_epi16(sum);
        let mut chunks = ac.chunks_exact_mut(4);
        for values in &mut chunks {
            // SAFETY: `values` contains four initialized i16 CFL samples.
            let values_v = unsafe { _mm_loadl_epi64(values.as_ptr().cast::<__m128i>()) };
            // SAFETY: `values` contains four writable i16 CFL samples.
            unsafe {
                _mm_storel_epi64(
                    values.as_mut_ptr().cast::<__m128i>(),
                    _mm_sub_epi16(values_v, sum_v),
                )
            };
        }
        for value in chunks.into_remainder() {
            *value -= sum;
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn filter_intra_4_sse2(filter: &[i8], pixels: [i32; 7]) -> __m128i {
        const FILTER_INDICES: [usize; 7] = [0, 1, 16, 17, 32, 33, 48];
        let mut sum = _mm_setzero_si128();
        for (index, pixel) in pixels.into_iter().enumerate() {
            let offset = FILTER_INDICES[index];
            let taps = _mm_set_epi16(
                0,
                filter[offset + 3 * FLT_INCR] as i16,
                0,
                filter[offset + 2 * FLT_INCR] as i16,
                0,
                filter[offset + FLT_INCR] as i16,
                0,
                filter[offset] as i16,
            );
            let pixel = _mm_set_epi16(
                0,
                pixel as i16,
                0,
                pixel as i16,
                0,
                pixel as i16,
                0,
                pixel as i16,
            );
            sum = _mm_add_epi32(sum, _mm_madd_epi16(taps, pixel));
        }
        _mm_srai_epi32::<4>(_mm_add_epi32(sum, _mm_set1_epi32(8)))
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_paeth_8bpc_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        debug_assert!(matches!(BD::BPC, BPC::BPC8));
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let tl = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
        let width = width as usize;
        let height = height as usize;
        let topleft = tl[topleft_off].as_::<c_int>();
        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let left = tl[topleft_off - (y + 1)].as_::<c_int>();
            let top = tl[topleft_off + 1..].as_ptr().cast::<u8>();
            let mut x = 0;
            while x + 8 <= width {
                // SAFETY: The prediction edge contains eight readable bytes.
                let top_values = unsafe { _mm_loadl_epi64(top.add(x).cast::<__m128i>()) };
                let top_values = _mm_unpacklo_epi8(top_values, _mm_setzero_si128());
                // SAFETY: The helper operates on eight widened u8 lanes.
                let values =
                    unsafe { paeth_16bpc_sse2_pixels(top_values, left as i16, topleft as i16) };
                let values = _mm_packus_epi16(values, _mm_setzero_si128());
                // SAFETY: The destination has eight writable pixels remaining.
                unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), values) };
                x += 8;
            }
            while x < width {
                let top = tl[topleft_off + 1 + x].as_::<c_int>();
                let base = left + top - topleft;
                let ldiff = (left - base).abs();
                let tdiff = (top - base).abs();
                let tldiff = (topleft - base).abs();
                let value = if ldiff <= tdiff && ldiff <= tldiff {
                    left
                } else if tdiff <= tldiff {
                    top
                } else {
                    topleft
                };
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write(value.as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_paeth_16bpc_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        debug_assert!(matches!(BD::BPC, BPC::BPC16));
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let tl = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
        let width = width as usize;
        let height = height as usize;
        let topleft = tl[topleft_off].as_::<c_int>();
        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let left = tl[topleft_off - (y + 1)].as_::<c_int>();
            let top = tl[topleft_off + 1..].as_ptr().cast::<u16>();
            let mut x = 0;
            while x + 8 <= width {
                // SAFETY: The prediction edge and destination each contain eight 16-bit pixels.
                let top_values = unsafe { _mm_loadu_si128(top.add(x).cast::<__m128i>()) };
                let values =
                    unsafe { paeth_16bpc_sse2_pixels(top_values, left as i16, topleft as i16) };
                // SAFETY: The destination has eight writable pixels remaining.
                unsafe { _mm_storeu_si128(row.add(x).cast::<__m128i>(), values) };
                x += 8;
            }
            while x < width {
                let top = tl[topleft_off + 1 + x].as_::<c_int>();
                let base = left + top - topleft;
                let ldiff = (left - base).abs();
                let tdiff = (top - base).abs();
                let tldiff = (topleft - base).abs();
                let value = if ldiff <= tdiff && ldiff <= tldiff {
                    left
                } else if tdiff <= tldiff {
                    top
                } else {
                    topleft
                };
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write(value.as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_smooth_v_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let tl = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
        let width = width as usize;
        let height = height as usize;
        let weights = &dav1d_sm_weights.0[height..][..height];
        let bottom = tl[topleft_off - height].as_::<i16>();
        let top = tl[topleft_off + 1..].as_ptr();

        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let weight = weights[y] as i16;
            let mut x = 0;
            while x + 4 <= width {
                let top_values = if matches!(BD::BPC, BPC::BPC8) {
                    // SAFETY: The prediction edge contains four readable bytes.
                    let values =
                        unsafe { _mm_cvtsi32_si128(std::ptr::read_unaligned(top.add(x).cast())) };
                    _mm_unpacklo_epi8(values, _mm_setzero_si128())
                } else {
                    // SAFETY: The prediction edge contains four readable 16-bit pixels.
                    unsafe { _mm_loadl_epi64(top.add(x).cast::<__m128i>()) }
                };
                // SAFETY: The helper operates on four widened pixel lanes.
                let values = unsafe { smooth_v_4_sse2(top_values, bottom, weight) };
                // SAFETY: The destination contains four writable pixels.
                if matches!(BD::BPC, BPC::BPC8) {
                    let values = _mm_packus_epi16(values, _mm_setzero_si128());
                    unsafe {
                        std::ptr::write_unaligned(row.add(x).cast(), _mm_cvtsi128_si32(values))
                    };
                } else {
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), values) };
                }
                x += 4;
            }
            while x < width {
                let value = tl[topleft_off + 1 + x].as_::<c_int>() * weight as c_int
                    + bottom as c_int * (256 - weight as c_int);
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write((value + 128 >> 8).as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_smooth_h_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let tl = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
        let width = width as usize;
        let height = height as usize;
        let weights = &dav1d_sm_weights.0[width..][..width];
        let right = tl[topleft_off + width].as_::<i16>();

        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let left = tl[topleft_off - (y + 1)].as_::<i16>();
            let mut x = 0;
            while x + 4 <= width {
                // SAFETY: The weight table contains four readable byte weights.
                let weights = unsafe {
                    _mm_cvtsi32_si128(std::ptr::read_unaligned(weights.as_ptr().add(x).cast()))
                };
                let weights = _mm_unpacklo_epi8(weights, _mm_setzero_si128());
                // SAFETY: The helper operates on four widened weights.
                let values = unsafe { smooth_h_4_sse2(left, right, weights) };
                // SAFETY: The destination contains four writable pixels.
                if matches!(BD::BPC, BPC::BPC8) {
                    let values = _mm_packus_epi16(values, _mm_setzero_si128());
                    unsafe {
                        std::ptr::write_unaligned(row.add(x).cast(), _mm_cvtsi128_si32(values))
                    };
                } else {
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), values) };
                }
                x += 4;
            }
            while x < width {
                let weight = weights[x] as c_int;
                let value = left as c_int * weight + right as c_int * (256 - weight);
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write((value + 128 >> 8).as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_smooth_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let tl = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
        let width = width as usize;
        let height = height as usize;
        let weights_hor = &dav1d_sm_weights.0[width..][..width];
        let weights_ver = &dav1d_sm_weights.0[height..][..height];
        let right = tl[topleft_off + width].as_::<i16>();
        let bottom = tl[topleft_off - height].as_::<i16>();
        let top = tl[topleft_off + 1..].as_ptr();

        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let left = tl[topleft_off - (y + 1)].as_::<i16>();
            let weight_ver = weights_ver[y] as i16;
            let mut x = 0;
            while x + 4 <= width {
                let top_values = if matches!(BD::BPC, BPC::BPC8) {
                    // SAFETY: The prediction edge contains four readable bytes.
                    let values =
                        unsafe { _mm_cvtsi32_si128(std::ptr::read_unaligned(top.add(x).cast())) };
                    _mm_unpacklo_epi8(values, _mm_setzero_si128())
                } else {
                    // SAFETY: The prediction edge contains four readable 16-bit pixels.
                    unsafe { _mm_loadl_epi64(top.add(x).cast::<__m128i>()) }
                };
                // SAFETY: The weight table contains four readable byte weights.
                let weights = unsafe {
                    _mm_cvtsi32_si128(std::ptr::read_unaligned(weights_hor.as_ptr().add(x).cast()))
                };
                let weights = _mm_unpacklo_epi8(weights, _mm_setzero_si128());
                // SAFETY: The helper operates on four widened pixel and weight lanes.
                let values =
                    unsafe { smooth_4_sse2(top_values, bottom, left, right, weight_ver, weights) };
                // SAFETY: The destination contains four writable pixels.
                if matches!(BD::BPC, BPC::BPC8) {
                    let values = _mm_packus_epi16(values, _mm_setzero_si128());
                    unsafe {
                        std::ptr::write_unaligned(row.add(x).cast(), _mm_cvtsi128_si32(values))
                    };
                } else {
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), values) };
                }
                x += 4;
            }
            while x < width {
                let weight_hor = weights_hor[x] as c_int;
                let value = tl[topleft_off + 1 + x].as_::<c_int>() * weight_ver as c_int
                    + bottom as c_int * (256 - weight_ver as c_int)
                    + left as c_int * weight_hor
                    + right as c_int * (256 - weight_hor);
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write((value + 256 >> 9).as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_filter_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        filt_idx: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let mut dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        let width = width as usize / 4 * 4;
        let height = height as usize;
        let filter = &dav1d_filter_intra_taps[(filt_idx as usize) & 511];
        let bd = BD::from_c(bitdepth_max);
        let stride = dst.pixel_stride::<BD>();
        let mut top = &topleft_in[topleft_off + 1..][..width];
        let mut top_guard;

        for y in (0..height).step_by(2) {
            let mut topleft = topleft_in[topleft_off - y];
            for x in (0..width).step_by(4) {
                let p0 = topleft;
                let [p1, p2, p3, p4] = top[x..][..4].try_into().unwrap();
                let (p5, p6) = if x == 0 {
                    let left = &topleft_in[topleft_off - y - 2..][..2];
                    (left[1], left[0])
                } else {
                    let left = dst + (x - 1);
                    // SAFETY: The prior pixels of both rows in this two-row tile are written.
                    (*left.index::<BD>(), *(left + stride).index::<BD>())
                };
                let pixels = [p0, p1, p2, p3, p4, p5, p6].map(|pixel| pixel.as_::<i32>());
                let mut ptr = dst + x;
                let mut taps = filter.0.as_slice();

                for _ in 0..2 {
                    let values = unsafe { filter_intra_4_sse2(taps, pixels) };
                    let mut values_out = [0i32; 4];
                    // SAFETY: `values_out` contains four writable 32-bit lanes.
                    unsafe { _mm_storeu_si128(values_out.as_mut_ptr().cast::<__m128i>(), values) };
                    let row = &mut *ptr.slice_mut::<BD>(4);
                    for (dst, value) in row.iter_mut().zip(values_out) {
                        *dst = bd.iclip_pixel(value);
                    }
                    ptr += stride;
                    taps = &taps[4 * FLT_INCR..];
                }
                topleft = p4;
            }
            dst += stride;
            top_guard = dst.slice::<BD>(width);
            top = &*top_guard;
            dst += stride;
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn interpolate_4_sse2(first: [i16; 4], second: [i16; 4], frac: i16) -> __m128i {
        // SAFETY: Each local array contains four 16-bit input lanes.
        let first = unsafe { _mm_loadl_epi64(first.as_ptr().cast::<__m128i>()) };
        // SAFETY: Each local array contains four 16-bit input lanes.
        let second = unsafe { _mm_loadl_epi64(second.as_ptr().cast::<__m128i>()) };
        let pixels = _mm_unpacklo_epi16(first, second);
        let weights = _mm_set_epi16(
            frac,
            64 - frac,
            frac,
            64 - frac,
            frac,
            64 - frac,
            frac,
            64 - frac,
        );
        let values = _mm_madd_epi16(pixels, weights);
        let values = _mm_srai_epi32::<6>(_mm_add_epi32(values, _mm_set1_epi32(32)));
        _mm_packs_epi32(values, _mm_setzero_si128())
    }

    #[target_feature(enable = "sse2")]
    unsafe fn ipred_z1_sse2<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_in_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        bd: BD,
    ) {
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = (angle >> 10) != 0;
        angle &= 511;
        assert!(angle < 90);
        let mut dx = dav1d_dr_intra_derivative[(angle >> 1) as usize] as c_int;
        let mut top_out = [0.into(); 64 + 64];
        let upsample_above = if enable_intra_edge_filter {
            get_upsample(width + height, 90 - angle, is_sm)
        } else {
            false
        };
        let (top, max_base_x) = if upsample_above {
            upsample_edge::<BD>(
                &mut top_out,
                width + height,
                topleft_in,
                topleft_in_off + 1,
                -1,
                width + cmp::min(width, height),
                bd,
            );
            dx <<= 1;

            (top_out.as_slice(), 2 * (width + height) - 2)
        } else {
            let filter_strength = if enable_intra_edge_filter {
                get_filter_strength(width + height, 90 - angle, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                filter_edge::<BD>(
                    &mut top_out,
                    width + height,
                    0,
                    width + height,
                    topleft_in,
                    topleft_in_off + 1,
                    -1,
                    width + cmp::min(width, height),
                    filter_strength,
                );
                (top_out.as_slice(), width + height - 1)
            } else {
                (
                    &topleft_in[topleft_in_off + 1..],
                    width + cmp::min(width, height) - 1,
                )
            }
        };
        let width = width as usize;
        let max_base_x = max_base_x as usize;
        let base_inc = 1 + upsample_above as usize;
        for y in 0..height {
            let xpos = (y + 1) * dx;
            let frac = (xpos & 0x3e) as i16;
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let mut x = 0;
            while x + 4 <= width {
                let base = (xpos >> 6) as usize + base_inc * x;
                if base + base_inc * 3 >= max_base_x {
                    break;
                }
                let first: [i16; 4] =
                    core::array::from_fn(|lane| top[base + base_inc * lane].as_::<i16>());
                let second: [i16; 4] =
                    core::array::from_fn(|lane| top[base + base_inc * lane + 1].as_::<i16>());
                // SAFETY: The helper operates on four independently validated edge pairs.
                let values = unsafe { interpolate_4_sse2(first, second, frac) };
                let mut values_out = [0i16; 4];
                // SAFETY: `values_out` holds exactly four writable 16-bit lanes.
                unsafe { _mm_storel_epi64(values_out.as_mut_ptr().cast::<__m128i>(), values) };
                for (lane, value) in values_out.into_iter().enumerate() {
                    // SAFETY: The four output lanes are within the current prediction row.
                    unsafe {
                        row.add(x + lane)
                            .write(value.as_::<c_int>().as_::<BD::Pixel>())
                    };
                }
                x += 4;
            }
            while x < width {
                let base = (xpos >> 6) as usize + base_inc * x;
                if base < max_base_x {
                    let value = top[base].as_::<c_int>() * (64 - frac as c_int)
                        + top[base + 1].as_::<c_int>() * frac as c_int;
                    // SAFETY: `x < width` is a row-local destination store.
                    unsafe { row.add(x).write((value + 32 >> 6).as_::<BD::Pixel>()) };
                    x += 1;
                } else {
                    // SAFETY: The remaining prediction row is within the output block.
                    unsafe {
                        BD::pixel_set(
                            std::slice::from_raw_parts_mut(row.add(x), width - x),
                            top[max_base_x],
                            width - x,
                        )
                    };
                    break;
                }
            }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn ipred_z2_sse2<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_in_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bd: BD,
    ) {
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        assert!(angle > 90 && angle < 180);
        let mut dy = dav1d_dr_intra_derivative[((angle - 90) >> 1) as usize] as c_int;
        let mut dx = dav1d_dr_intra_derivative[((180 - angle) >> 1) as usize] as c_int;
        let upsample_left = if enable_intra_edge_filter != 0 {
            get_upsample(width + height, 180 - angle, is_sm)
        } else {
            false
        };
        let upsample_above = if enable_intra_edge_filter != 0 {
            get_upsample(width + height, angle - 90, is_sm)
        } else {
            false
        };
        let mut edge = [0.into(); 64 + 64 + 1];
        let topleft = 64;

        if upsample_above {
            upsample_edge::<BD>(
                &mut edge[topleft..],
                width + 1,
                topleft_in,
                topleft_in_off,
                0,
                width + 1,
                bd,
            );
            dx <<= 1;
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, angle - 90, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                filter_edge::<BD>(
                    &mut edge[topleft + 1..],
                    width,
                    0,
                    max_width,
                    topleft_in,
                    topleft_in_off + 1,
                    -1,
                    width,
                    filter_strength,
                );
            } else {
                let width = width as usize;
                BD::pixel_copy(
                    &mut edge[topleft + 1..][..width],
                    &topleft_in[topleft_in_off + 1..][..width],
                    width,
                );
            }
        }
        if upsample_left {
            upsample_edge::<BD>(
                &mut edge[topleft - height as usize * 2..],
                height + 1,
                topleft_in,
                topleft_in_off - height as usize,
                0,
                height + 1,
                bd,
            );
            dy <<= 1;
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, 180 - angle, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                filter_edge::<BD>(
                    &mut edge[topleft - height as usize..],
                    height,
                    height - max_height,
                    height,
                    topleft_in,
                    topleft_in_off - height as usize,
                    0,
                    height + 1,
                    filter_strength,
                );
            } else {
                let height = height as usize;
                BD::pixel_copy(
                    &mut edge[topleft - height..][..height],
                    &topleft_in[topleft_in_off - height..][..height],
                    height,
                );
            }
        }
        edge[topleft] = topleft_in[topleft_in_off];

        let base_inc_x = 1 + upsample_above as usize;
        let left = topleft - (1 + upsample_left as usize);
        let width = width as usize;
        for y in 0..height {
            let xpos = (1 + (upsample_above as c_int) << 6) - (dx * (y + 1));
            let base_x_start = xpos >> 6;
            let frac_x = (xpos & 0x3e) as i16;
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let mut x = 0;
            while x < width {
                let base_x = base_x_start + (base_inc_x * x) as c_int;
                if base_x >= 0 && x + 4 <= width {
                    let first = core::array::from_fn(|lane| {
                        edge[topleft + base_x as usize + base_inc_x * lane].as_::<i16>()
                    });
                    let second = core::array::from_fn(|lane| {
                        edge[topleft + base_x as usize + base_inc_x * lane + 1].as_::<i16>()
                    });
                    // SAFETY: The helper operates on four readable upper-edge pairs.
                    let values = unsafe { interpolate_4_sse2(first, second, frac_x) };
                    let mut values_out = [0i16; 4];
                    // SAFETY: `values_out` holds exactly four writable 16-bit lanes.
                    unsafe { _mm_storel_epi64(values_out.as_mut_ptr().cast::<__m128i>(), values) };
                    for (lane, value) in values_out.into_iter().enumerate() {
                        // SAFETY: The four output lanes are within the current prediction row.
                        unsafe {
                            row.add(x + lane)
                                .write(value.as_::<c_int>().as_::<BD::Pixel>())
                        };
                    }
                    x += 4;
                    continue;
                }

                let ypos = (y << (6 + upsample_left as c_int)) - (dy * (x + 1) as c_int);
                let value = if base_x >= 0 {
                    edge[topleft + base_x as usize].as_::<c_int>() * (64 - frac_x as c_int)
                        + edge[topleft + base_x as usize + 1].as_::<c_int>() * frac_x as c_int
                } else {
                    let base_y = ypos >> 6;
                    assert!(base_y >= -(1 + upsample_left as c_int));
                    let frac_y = ypos & 0x3e;
                    edge[left.wrapping_add_signed(-base_y as isize)].as_::<c_int>() * (64 - frac_y)
                        + edge[left.wrapping_add_signed(-(base_y + 1) as isize)].as_::<c_int>()
                            * frac_y
                };
                // SAFETY: `x < width` is a row-local destination store.
                unsafe { row.add(x).write((value + 32 >> 6).as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn ipred_z3_sse2<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_in_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        bd: BD,
    ) {
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        assert!(angle > 180);
        let mut dy = dav1d_dr_intra_derivative[(270 - angle >> 1) as usize] as usize;
        let mut left_out = [0.into(); 64 + 64];
        let upsample_left =
            enable_intra_edge_filter != 0 && get_upsample(width + height, angle - 180, is_sm);
        let (left, left_off, max_base_y) = if upsample_left {
            upsample_edge::<BD>(
                &mut left_out,
                width + height,
                topleft_in,
                topleft_in_off - (width + height) as usize,
                cmp::max(width - height, 0),
                width + height + 1,
                bd,
            );
            dy <<= 1;
            (
                left_out.as_slice(),
                2 * (width + height) as usize - 2,
                2 * (width + height) - 2,
            )
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, angle - 180, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                filter_edge::<BD>(
                    &mut left_out,
                    width + height,
                    0,
                    width + height,
                    topleft_in,
                    topleft_in_off - (width + height) as usize,
                    cmp::max(width - height, 0),
                    width + height + 1,
                    filter_strength,
                );
                (
                    left_out.as_slice(),
                    (width + height - 1) as usize,
                    width + height - 1,
                )
            } else {
                (
                    topleft_in.as_slice(),
                    topleft_in_off - 1,
                    height + cmp::min(width, height) - 1,
                )
            }
        };
        let base_inc = 1 + upsample_left as usize;
        let width = width as usize;
        let height = height as usize;
        let max_base_y = max_base_y as usize;
        for x in 0..width {
            let ypos = dy * (x + 1);
            let frac = (ypos & 0x3e) as i16;
            let mut y = 0;
            while y + 4 <= height {
                let base = (ypos >> 6) + base_inc * y;
                if base + base_inc * 3 >= max_base_y {
                    break;
                }
                let first = core::array::from_fn(|lane| {
                    left[left_off - (base + base_inc * lane)].as_::<i16>()
                });
                let second = core::array::from_fn(|lane| {
                    left[left_off - (base + base_inc * lane + 1)].as_::<i16>()
                });
                // SAFETY: The helper operates on four independently validated edge pairs.
                let values = unsafe { interpolate_4_sse2(first, second, frac) };
                let mut values_out = [0i16; 4];
                // SAFETY: `values_out` holds exactly four writable 16-bit lanes.
                unsafe { _mm_storel_epi64(values_out.as_mut_ptr().cast::<__m128i>(), values) };
                for (lane, value) in values_out.into_iter().enumerate() {
                    // SAFETY: The four output lanes are within the current prediction column.
                    *(dst + (y as isize + lane as isize) * dst.pixel_stride::<BD>() + x)
                        .index_mut::<BD>() = value.as_::<c_int>().as_::<BD::Pixel>();
                }
                y += 4;
            }
            while y < height {
                let base = (ypos >> 6) + base_inc * y;
                if base < max_base_y {
                    let value = left[left_off - base].as_::<c_int>() * (64 - frac as c_int)
                        + left[left_off - (base + 1)].as_::<c_int>() * frac as c_int;
                    // SAFETY: The output coordinate is within the prediction block.
                    *(dst + y as isize * dst.pixel_stride::<BD>() + x).index_mut::<BD>() =
                        (value + 32 >> 6).as_::<BD::Pixel>();
                    y += 1;
                } else {
                    for y in y..height {
                        // SAFETY: The output coordinate is within the prediction block.
                        *(dst + y as isize * dst.pixel_stride::<BD>() + x).index_mut::<BD>() =
                            left[left_off - max_base_y];
                    }
                    break;
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_z_sse2_erased<BD: BitDepth, const Z: usize>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        let bd = BD::from_c(bitdepth_max);
        if Z == 1 {
            // SAFETY: The dispatch checks SSE2 before calling this implementation.
            unsafe { ipred_z1_sse2(dst, topleft_in, topleft_off, width, height, angle, bd) };
        } else if Z == 2 {
            // SAFETY: The dispatch checks SSE2 before calling this implementation.
            unsafe {
                ipred_z2_sse2(
                    dst,
                    topleft_in,
                    topleft_off,
                    width,
                    height,
                    angle,
                    max_width,
                    max_height,
                    bd,
                )
            };
        } else {
            debug_assert_eq!(Z, 3);
            // SAFETY: The dispatch checks SSE2 before calling this implementation.
            unsafe { ipred_z3_sse2(dst, topleft_in, topleft_off, width, height, angle, bd) };
        }
    }

    /// # Safety
    ///
    /// Must be called by [`cfl_ac::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn cfl_ac_sse2_erased<
        BD: BitDepth,
        const IS_SS_HOR: bool,
        const IS_SS_VER: bool,
    >(
        ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
        _y_ptr: *const DynPixel,
        _stride: ptrdiff_t,
        w_pad: c_int,
        h_pad: c_int,
        cw: c_int,
        ch: c_int,
        y: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cfl_ac::Fn::call`.
        let y = unsafe { FFISafe::from_with_offset(y) };
        // SAFETY: The dispatch checks SSE2 before calling this implementation.
        unsafe {
            cfl_ac_sse2::<BD, IS_SS_HOR, IS_SS_VER>(ac, y, w_pad, h_pad, cw as usize, ch as usize)
        };
    }

    /// # Safety
    ///
    /// Must be called by [`cfl_pred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_cfl_sse2_erased<BD: BitDepth, const DC_GEN: u8>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dc_gen = DcGen::from_repr(DC_GEN).unwrap();
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cfl_pred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `cfl_pred::Fn::call` derives this pointer from `topleft_off`.
        let tl = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
        let bd = BD::from_c(bitdepth_max);
        let dc = dc_gen.call::<BD>(tl, topleft_off, width, height) as c_int;
        // SAFETY: The dispatch checks SSE2 before calling this implementation.
        unsafe { cfl_pred_sse2(dst, width, height, dc, ac, alpha, bd) };
    }

    /// # Safety
    ///
    /// Must be called by [`cfl_pred::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn ipred_cfl_128_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        _tl_ptr: *const DynPixel,
        width: c_int,
        height: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bitdepth_max: c_int,
        _topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cfl_pred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let bd = BD::from_c(bitdepth_max);
        let dc = bd.bitdepth_max().as_::<c_int>() + 1 >> 1;
        // SAFETY: The dispatch checks SSE2 before calling this implementation.
        unsafe { cfl_pred_sse2(dst, width, height, dc, ac, alpha, bd) };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn ipred_dc_ssse3_erased<BD: BitDepth, const DC_GEN: u8>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        _topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let width = width as usize;
        let height = height as usize;
        if matches!(BD::BPC, BPC::BPC8) {
            let values = unsafe { dc_8bpc_ssse3::<DC_GEN>(topleft.cast(), width, height) };
            // SAFETY: This function requires SSSE3 and the dispatch checks the same CPU flag.
            unsafe { splat_dc_8bpc_ssse3::<BD>(dst, width, height, values) };
        } else {
            let values = unsafe { dc_16bpc_ssse3::<DC_GEN>(topleft.cast(), width, height) };
            // SAFETY: This function requires SSSE3 and the dispatch checks the same CPU flag.
            unsafe { splat_dc_16bpc_ssse3::<BD>(dst, width, height, values) };
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn ipred_dc_128_ssse3_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        _topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bitdepth_max: c_int,
        _topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let width = width as usize;
        let height = height as usize;
        if matches!(BD::BPC, BPC::BPC8) {
            let values = _mm_set1_epi8(-128);
            // SAFETY: This function requires SSSE3 and the dispatch checks the same CPU flag.
            unsafe { splat_dc_8bpc_ssse3::<BD>(dst, width, height, values) };
        } else {
            // This selects `pw_512` or the adjacent `pw_2048`, exactly as
            // the assembly's `bitdepth_max >> 11` table index does.
            let dc = if bitdepth_max >> 11 == 0 { 512 } else { 2048 };
            let values = _mm_set1_epi16(dc);
            // SAFETY: This function requires SSSE3 and the dispatch checks the same CPU flag.
            unsafe { splat_dc_16bpc_ssse3::<BD>(dst, width, height, values) };
        }
    }

    // Rust does not expose a direct `movd xmm, m32` store intrinsic.  This is
    // the four-byte vector store used by the SSSE3 8-bit width-four paths.
    #[target_feature(enable = "ssse3")]
    unsafe fn store_4_ssse3<BD: BitDepth>(row: *mut BD::Pixel, values: __m128i) {
        let mask = _mm_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // SAFETY: `row` has four writable 8-bit pixels and the mask enables
        // exactly those four bytes.
        unsafe { _mm_maskmoveu_si128(values, mask, row.cast()) };
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn store_h_8bpc_ssse3<BD: BitDepth>(row: *mut BD::Pixel, width: usize, values: __m128i) {
        if width == 4 {
            // SAFETY: Width-four intra blocks provide four output bytes.
            unsafe { store_4_ssse3::<BD>(row, values) };
        } else if width == 8 {
            // SAFETY: Width-eight intra blocks provide eight output bytes.
            unsafe { _mm_storel_epi64(row.cast(), values) };
        } else {
            for x in (0..width).step_by(16) {
                // SAFETY: Width is a multiple of 16 in this branch.
                unsafe { _mm_storeu_si128(row.add(x).cast(), values) };
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn store_h_16bpc_ssse3<BD: BitDepth>(row: *mut BD::Pixel, width: usize, values: __m128i) {
        if width == 4 {
            // SAFETY: Width-four high-bit-depth intra blocks provide eight bytes.
            unsafe { _mm_storel_epi64(row.cast(), values) };
        } else {
            for x in (0..width).step_by(8) {
                // SAFETY: All remaining high-bit-depth widths are multiples of eight.
                unsafe { _mm_storeu_si128(row.add(x).cast(), values) };
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn ipred_v_ssse3_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        let width = width as usize;
        let height = height as usize;
        let src = topleft[topleft_off + 1..].as_ptr();

        for y in 0..height {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = row.as_mut_ptr::<BD>();
            let mut x = 0;
            let lanes = if matches!(BD::BPC, BPC::BPC8) { 16 } else { 8 };
            while width - x >= lanes {
                // SAFETY: Both source and destination have `lanes` pixels remaining.
                let values = unsafe { _mm_loadu_si128(src.add(x).cast::<__m128i>()) };
                // SAFETY: Both source and destination have `lanes` pixels remaining.
                unsafe { _mm_storeu_si128(row.add(x).cast::<__m128i>(), values) };
                x += lanes;
            }
            let tail_lanes = if matches!(BD::BPC, BPC::BPC8) { 8 } else { 4 };
            if width - x >= tail_lanes {
                // SAFETY: The remaining block is at least four 16-bit pixels or eight 8-bit pixels.
                let values = unsafe { _mm_loadl_epi64(src.add(x).cast::<__m128i>()) };
                // SAFETY: The remaining block is at least four 16-bit pixels or eight 8-bit pixels.
                unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), values) };
                x += tail_lanes;
            }
            if x != width {
                // The only remaining shape is 8-bit width four. Keep this as
                // a packed vector load and masked vector store, rather than a
                // scalar copy fallback.
                let values = unsafe { _mm_loadu_si128(src.add(x).cast::<__m128i>()) };
                // SAFETY: Four 8-bit output pixels remain in this shape.
                unsafe { store_4_ssse3::<BD>(row.add(x), values) };
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn ipred_h_ssse3_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `angular_ipred::Fn::call` derives this pointer from `topleft_off`.
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        let width = width as usize;
        let height = height as usize;

        let masks_8bpc = [
            _mm_setr_epi8(3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
            _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2),
            _mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
            _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        ];
        let masks_16bpc = [
            _mm_setr_epi8(6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7),
            _mm_setr_epi8(4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5),
            _mm_setr_epi8(2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3),
            _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1),
        ];

        // The source and stores follow the assembly's four-row cadence. Each
        // left-edge load is shuffled entirely in SIMD; no pixel is extracted
        // into scalar code.
        for y in (0..height).step_by(4) {
            let left = unsafe { topleft.as_ptr().add(topleft_off - y - 4) };
            let values = unsafe { _mm_loadl_epi64(left.cast::<__m128i>()) };
            let masks = if matches!(BD::BPC, BPC::BPC8) {
                &masks_8bpc
            } else {
                &masks_16bpc
            };
            let values = masks.map(|mask| _mm_shuffle_epi8(values, mask));
            let rows = [
                (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>(),
                (dst + ((y + 1) as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>(),
                (dst + ((y + 2) as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>(),
                (dst + ((y + 3) as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>(),
            ];
            if matches!(BD::BPC, BPC::BPC8) {
                for (row, values) in rows.into_iter().zip(values) {
                    // SAFETY: Each row has the requested 8-bit block width.
                    unsafe { store_h_8bpc_ssse3::<BD>(row, width, values) };
                }
            } else {
                for (row, values) in rows.into_iter().zip(values) {
                    // SAFETY: Each row has the requested high-bit-depth block width.
                    unsafe { store_h_16bpc_ssse3::<BD>(row, width, values) };
                }
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn pal_pred_ssse3<BD: BitDepth>(
        dst: *mut BD::Pixel,
        stride: isize,
        pal: &[BD::Pixel; 8],
        idx: &[u8],
        width: usize,
        height: usize,
    ) {
        debug_assert!((4..=64).contains(&width) && width.is_power_of_two());
        debug_assert!((4..=64).contains(&height) && height.is_power_of_two());
        debug_assert_eq!(idx.len(), width * height / 2);

        let expand = |packed: __m128i| {
            let high = _mm_srli_epi16::<4>(packed);
            (
                _mm_unpacklo_epi8(packed, high),
                _mm_unpackhi_epi8(packed, high),
            )
        };

        if matches!(BD::BPC, BPC::BPC8) {
            // SAFETY: An 8-bit palette has exactly eight byte entries.
            let pal = unsafe { _mm_loadl_epi64(pal.as_ptr().cast::<__m128i>()) };
            for y in 0..height {
                // SAFETY: Every row has `width` pixels and `idx` has one packed byte per pair.
                let row = unsafe { dst.offset(y as isize * stride) };
                let idx = unsafe { idx.as_ptr().add(y * width / 2) };
                let mut x = 0;

                while width - x >= 16 {
                    // SAFETY: Sixteen pixels use eight source index bytes.
                    let packed = unsafe { _mm_loadl_epi64(idx.add(x / 2).cast::<__m128i>()) };
                    let (indices, _) = expand(packed);
                    let pixels = _mm_shuffle_epi8(pal, indices);
                    // SAFETY: The sixteen output pixels fit in this row.
                    unsafe { _mm_storeu_si128(row.add(x).cast::<__m128i>(), pixels) };
                    x += 16;
                }
                if width - x >= 8 {
                    // SAFETY: Eight pixels use four source index bytes.
                    let packed = unsafe {
                        _mm_cvtsi32_si128(std::ptr::read_unaligned(idx.add(x / 2).cast::<i32>()))
                    };
                    let (lo, _) = expand(packed);
                    let pixels = _mm_shuffle_epi8(pal, lo);
                    // SAFETY: The eight output pixels fit in this row.
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), pixels) };
                    x += 8;
                }
                if width - x == 4 {
                    // SAFETY: Four pixels use two source index bytes.
                    let packed = unsafe {
                        _mm_cvtsi32_si128(i32::from(std::ptr::read_unaligned(
                            idx.add(x / 2).cast::<u16>(),
                        )))
                    };
                    let (lo, _) = expand(packed);
                    let pixels = _mm_shuffle_epi8(pal, lo);
                    // SAFETY: The four output pixels fit in this row.
                    unsafe {
                        row.add(x)
                            .cast::<u32>()
                            .write_unaligned(_mm_cvtsi128_si32(pixels) as u32)
                    };
                }
            }
        } else {
            // A byte shuffle is used as an eight-entry `u16` lookup table: split the palette
            // into its low and high bytes, shuffle both, then interleave the results.
            // SAFETY: A 16-bit palette has exactly sixteen bytes.
            let pal = unsafe { _mm_loadu_si128(pal.as_ptr().cast::<__m128i>()) };
            let pal = _mm_shuffle_epi8(
                pal,
                _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15),
            );
            let pal_hi = _mm_unpackhi_epi64(pal, pal);
            for y in 0..height {
                // SAFETY: Every row has `width` pixels and `idx` has one packed byte per pair.
                let row = unsafe { dst.offset(y as isize * stride) };
                let idx = unsafe { idx.as_ptr().add(y * width / 2) };
                let mut x = 0;

                while width - x >= 8 {
                    // SAFETY: Eight pixels use four source index bytes.
                    let packed = unsafe {
                        _mm_cvtsi32_si128(std::ptr::read_unaligned(idx.add(x / 2).cast::<i32>()))
                    };
                    let (indices, _) = expand(packed);
                    let lo = _mm_shuffle_epi8(pal, indices);
                    let hi = _mm_shuffle_epi8(pal_hi, indices);
                    let pixels = _mm_unpacklo_epi8(lo, hi);
                    // SAFETY: The eight output pixels fit in this row.
                    unsafe { _mm_storeu_si128(row.add(x).cast::<__m128i>(), pixels) };
                    x += 8;
                }
                if width - x == 4 {
                    // SAFETY: Four pixels use two source index bytes.
                    let packed = unsafe {
                        _mm_cvtsi32_si128(i32::from(std::ptr::read_unaligned(
                            idx.add(x / 2).cast::<u16>(),
                        )))
                    };
                    let (indices, _) = expand(packed);
                    let lo = _mm_shuffle_epi8(pal, indices);
                    let hi = _mm_shuffle_epi8(pal_hi, indices);
                    let pixels = _mm_unpacklo_epi8(lo, hi);
                    // SAFETY: The four output pixels fit in this row.
                    unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), pixels) };
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`pal_pred::Fn::call`].
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn pal_pred_ssse3_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        pal: *const [DynPixel; 8],
        idx: *const u8,
        width: c_int,
        height: c_int,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `FFISafe::new(dst)` in `pal_pred::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: Undoing the dynamic pixel cast in `pal_pred::Fn::call`.
        let pal = unsafe { &*pal.cast::<[BD::Pixel; 8]>() };
        let [width, height] = [width, height].map(|it| it as usize);
        // SAFETY: `pal_pred::Fn::call` slices `idx` to this exact length.
        let idx = unsafe { slice::from_raw_parts(idx, width * height / 2) };
        // SAFETY: The pointer, stride, palette, and index slice were reconstructed above.
        unsafe {
            pal_pred_ssse3::<BD>(
                dst.as_mut_ptr::<BD>(),
                dst.pixel_stride::<BD>(),
                pal,
                idx,
                width,
                height,
            )
        };
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::x86_intrinsics::{
            __m128i, _mm_loadl_epi64, _mm_loadu_si128, _mm_storel_epi64, _mm_storeu_si128,
        };

        #[test]
        fn pal_pred_ssse3_matches_scalar() {
            for width in [4, 8, 16, 32, 64] {
                for height in [4, 8, 16] {
                    let idx: Vec<u8> = (0..width * height / 2)
                        .map(|i| ((i * 5 + 3) & 7) as u8 | (((i * 7 + 1) & 7) as u8) << 4)
                        .collect();

                    let stride = width + 3;
                    let pal8 = [7u8, 29, 53, 83, 113, 149, 191, 239];
                    let mut got8 = vec![0xa5u8; stride * height];
                    let mut expected8 = got8.clone();
                    for y in 0..height {
                        for x in (0..width).step_by(2) {
                            let index = idx[y * width / 2 + x / 2];
                            expected8[y * stride + x] = pal8[(index & 7) as usize];
                            expected8[y * stride + x + 1] = pal8[(index >> 4) as usize];
                        }
                    }
                    // SAFETY: `got8` has `height` rows of at least `width` pixels.
                    unsafe {
                        pal_pred_ssse3::<BitDepth8>(
                            got8.as_mut_ptr(),
                            stride as isize,
                            &pal8,
                            &idx,
                            width,
                            height,
                        )
                    };
                    assert_eq!(got8, expected8, "8-bit {width}x{height}");

                    let pal16 = [7u16, 301, 677, 1023, 1597, 2047, 3071, 4095];
                    let mut got16 = vec![0xa5a5u16; stride * height];
                    let mut expected16 = got16.clone();
                    for y in 0..height {
                        for x in (0..width).step_by(2) {
                            let index = idx[y * width / 2 + x / 2];
                            expected16[y * stride + x] = pal16[(index & 7) as usize];
                            expected16[y * stride + x + 1] = pal16[(index >> 4) as usize];
                        }
                    }
                    // SAFETY: `got16` has `height` rows of at least `width` pixels.
                    unsafe {
                        pal_pred_ssse3::<BitDepth16>(
                            got16.as_mut_ptr(),
                            stride as isize,
                            &pal16,
                            &idx,
                            width,
                            height,
                        )
                    };
                    assert_eq!(got16, expected16, "16-bit {width}x{height}");
                }
            }
        }

        #[test]
        fn paeth_16bpc_sse2_matches_scalar_formula() {
            for bitdepth_max in [1023, 4095] {
                for case in 0..32 {
                    let top = core::array::from_fn(|x| {
                        ((case * 719 + x * 977 + x * x * 37) % (bitdepth_max + 1)) as u16
                    });
                    let left = ((case * 487 + 19) % (bitdepth_max + 1)) as i16;
                    let topleft = ((case * 293 + 71) % (bitdepth_max + 1)) as i16;
                    let mut got = [0u16; 8];
                    // SAFETY: Both arrays hold exactly eight 16-bit pixels.
                    unsafe {
                        let top = _mm_loadu_si128(top.as_ptr().cast::<__m128i>());
                        let values = paeth_16bpc_sse2_pixels(top, left, topleft);
                        _mm_storeu_si128(got.as_mut_ptr().cast::<__m128i>(), values);
                    }
                    let expected = top.map(|top| {
                        let base = i32::from(left) + i32::from(top) - i32::from(topleft);
                        let ldiff = (i32::from(left) - base).abs();
                        let tdiff = (i32::from(top) - base).abs();
                        let tldiff = (i32::from(topleft) - base).abs();
                        if ldiff <= tdiff && ldiff <= tldiff {
                            left as u16
                        } else if tdiff <= tldiff {
                            top
                        } else {
                            topleft as u16
                        }
                    });
                    assert_eq!(got, expected, "bitdepth_max={bitdepth_max}, case={case}");
                }
            }
        }

        #[test]
        fn paeth_8bpc_sse2_matches_scalar_formula() {
            for case in 0..32 {
                let top = core::array::from_fn(|x| ((case * 37 + x * 61 + x * x * 11) & 255) as u8);
                let left = ((case * 23 + 7) & 255) as i16;
                let topleft = ((case * 53 + 29) & 255) as i16;
                let mut got = [0u8; 8];
                // SAFETY: Both arrays hold exactly eight byte pixels.
                unsafe {
                    let top = _mm_loadl_epi64(top.as_ptr().cast::<__m128i>());
                    let top = _mm_unpacklo_epi8(top, _mm_setzero_si128());
                    let values = paeth_16bpc_sse2_pixels(top, left, topleft);
                    let values = _mm_packus_epi16(values, _mm_setzero_si128());
                    _mm_storel_epi64(got.as_mut_ptr().cast::<__m128i>(), values);
                }
                let expected = top.map(|top| {
                    let base = i32::from(left) + i32::from(top) - i32::from(topleft);
                    let ldiff = (i32::from(left) - base).abs();
                    let tdiff = (i32::from(top) - base).abs();
                    let tldiff = (i32::from(topleft) - base).abs();
                    if ldiff <= tdiff && ldiff <= tldiff {
                        left as u8
                    } else if tdiff <= tldiff {
                        top
                    } else {
                        topleft as u8
                    }
                });
                assert_eq!(got, expected, "case={case}");
            }
        }

        #[test]
        fn smooth_v_4_sse2_matches_scalar_formula() {
            for &(bottom, weight) in &[(0i16, 0i16), (255, 64), (1023, 127), (4095, 255)] {
                let top = [17i16, 301, 777, 4095];
                // SAFETY: Both arrays hold exactly four 16-bit lanes.
                let got = unsafe {
                    let top = _mm_loadl_epi64(top.as_ptr().cast::<__m128i>());
                    let values = smooth_v_4_sse2(top, bottom, weight);
                    let mut got = [0i16; 4];
                    _mm_storel_epi64(got.as_mut_ptr().cast::<__m128i>(), values);
                    got
                };
                let expected = top.map(|top| {
                    ((i32::from(top) * i32::from(weight)
                        + i32::from(bottom) * (256 - i32::from(weight))
                        + 128)
                        >> 8) as i16
                });
                assert_eq!(got, expected, "bottom={bottom}, weight={weight}");
            }
        }

        #[test]
        fn smooth_h_4_sse2_matches_scalar_formula() {
            for &(left, right) in &[(0i16, 255i16), (1023, 511), (4095, 0)] {
                let weights = [0u8, 64, 127, 255];
                // SAFETY: The weights and result each contain four lanes.
                let got = unsafe {
                    let weights =
                        _mm_cvtsi32_si128(std::ptr::read_unaligned(weights.as_ptr().cast()));
                    let weights = _mm_unpacklo_epi8(weights, _mm_setzero_si128());
                    let values = smooth_h_4_sse2(left, right, weights);
                    let mut got = [0i16; 4];
                    _mm_storel_epi64(got.as_mut_ptr().cast::<__m128i>(), values);
                    got
                };
                let expected = weights.map(|weight| {
                    ((i32::from(left) * i32::from(weight)
                        + i32::from(right) * (256 - i32::from(weight))
                        + 128)
                        >> 8) as i16
                });
                assert_eq!(got, expected, "left={left}, right={right}");
            }
        }

        #[test]
        fn smooth_4_sse2_matches_scalar_formula() {
            let top = [17i16, 301, 777, 4095];
            let weights_hor = [0u8, 64, 127, 255];
            for &(bottom, left, right, weight_ver) in &[
                (0i16, 255i16, 127i16, 0i16),
                (1023, 511, 777, 64),
                (4095, 0, 4095, 255),
            ] {
                // SAFETY: The inputs and result each contain four lanes.
                let got = unsafe {
                    let top = _mm_loadl_epi64(top.as_ptr().cast::<__m128i>());
                    let weights =
                        _mm_cvtsi32_si128(std::ptr::read_unaligned(weights_hor.as_ptr().cast()));
                    let weights = _mm_unpacklo_epi8(weights, _mm_setzero_si128());
                    let values = smooth_4_sse2(top, bottom, left, right, weight_ver, weights);
                    let mut got = [0i16; 4];
                    _mm_storel_epi64(got.as_mut_ptr().cast::<__m128i>(), values);
                    got
                };
                let expected = std::array::from_fn(|lane| {
                    ((i32::from(top[lane]) * i32::from(weight_ver)
                        + i32::from(bottom) * (256 - i32::from(weight_ver))
                        + i32::from(left) * i32::from(weights_hor[lane])
                        + i32::from(right) * (256 - i32::from(weights_hor[lane]))
                        + 256)
                        >> 9) as i16
                });
                assert_eq!(got, expected, "bottom={bottom}, left={left}, right={right}");
            }
        }

        #[test]
        fn cfl_pred_4_sse2_matches_scalar_formula() {
            let ac = [-4095i16, -127, 511, 4095];
            for &(alpha, dc, bitdepth_max) in
                &[(-16i16, 128i16, 255i16), (-7, 511, 1023), (16, 2048, 4095)]
            {
                // SAFETY: Both arrays contain exactly four 16-bit lanes.
                let got = unsafe {
                    let ac = _mm_loadl_epi64(ac.as_ptr().cast::<__m128i>());
                    let values = cfl_pred_4_sse2(ac, alpha, dc, bitdepth_max);
                    let mut got = [0i16; 4];
                    _mm_storel_epi64(got.as_mut_ptr().cast::<__m128i>(), values);
                    got
                };
                let expected = ac.map(|ac| {
                    let diff = i32::from(alpha) * i32::from(ac);
                    (i32::from(dc) + apply_sign((diff.abs() + 32) >> 6, diff))
                        .clamp(0, i32::from(bitdepth_max)) as i16
                });
                assert_eq!(
                    got, expected,
                    "alpha={alpha}, dc={dc}, bitdepth_max={bitdepth_max}"
                );
            }
        }

        #[test]
        fn cfl_ac_sse2_accumulation_matches_scalar_formula() {
            let top = [11i16, 23, 37, 41, 53, 67, 71, 83];
            let bottom = [7i16, 19, 29, 43, 47, 59, 73, 79];
            // SAFETY: The source and result arrays have the lane counts used below.
            let (got_444, got_422, got_420) = unsafe {
                let top_4 = _mm_loadl_epi64(top.as_ptr().cast::<__m128i>());
                let got_444 = _mm_slli_epi16::<3>(top_4);
                let top_8 = _mm_loadu_si128(top.as_ptr().cast::<__m128i>());
                let bottom_8 = _mm_loadu_si128(bottom.as_ptr().cast::<__m128i>());
                let ones = _mm_set1_epi16(1);
                let got_422 = _mm_slli_epi16::<2>(_mm_packs_epi32(
                    _mm_madd_epi16(top_8, ones),
                    _mm_setzero_si128(),
                ));
                let got_420 = _mm_slli_epi16::<1>(_mm_packs_epi32(
                    _mm_madd_epi16(_mm_add_epi16(top_8, bottom_8), ones),
                    _mm_setzero_si128(),
                ));
                let mut out_444 = [0i16; 4];
                let mut out_422 = [0i16; 4];
                let mut out_420 = [0i16; 4];
                _mm_storel_epi64(out_444.as_mut_ptr().cast::<__m128i>(), got_444);
                _mm_storel_epi64(out_422.as_mut_ptr().cast::<__m128i>(), got_422);
                _mm_storel_epi64(out_420.as_mut_ptr().cast::<__m128i>(), got_420);
                (out_444, out_422, out_420)
            };
            assert_eq!(got_444, std::array::from_fn(|lane| top[lane] << 3));
            assert_eq!(
                got_422,
                std::array::from_fn(|lane| (top[lane * 2] + top[lane * 2 + 1]) << 2)
            );
            assert_eq!(
                got_420,
                std::array::from_fn(|lane| {
                    (top[lane * 2] + top[lane * 2 + 1] + bottom[lane * 2] + bottom[lane * 2 + 1])
                        << 1
                })
            );
        }

        #[test]
        fn interpolate_4_sse2_matches_scalar_formula() {
            let first = [0i16, 17, 511, 1023];
            let second = [255i16, 301, 777, 4095];
            for frac in [0i16, 2, 26, 38, 62] {
                // SAFETY: The helper accepts four 16-bit pairs and returns four 16-bit lanes.
                let got = unsafe {
                    let values = interpolate_4_sse2(first, second, frac);
                    let mut got = [0i16; 4];
                    _mm_storel_epi64(got.as_mut_ptr().cast::<__m128i>(), values);
                    got
                };
                let expected = std::array::from_fn(|lane| {
                    ((i32::from(first[lane]) * (64 - i32::from(frac))
                        + i32::from(second[lane]) * i32::from(frac)
                        + 32)
                        >> 6) as i16
                });
                assert_eq!(got, expected, "frac={frac}");
            }
        }

        #[test]
        fn filter_intra_4_sse2_matches_scalar_formula() {
            let pixels = [17i32, 31, 53, 71, 97, 127, 149];
            for filter in &dav1d_filter_intra_taps {
                // SAFETY: The helper returns exactly four 32-bit output lanes.
                let actual = unsafe {
                    let result = filter_intra_4_sse2(filter.0.as_slice(), pixels);
                    let mut actual = [0i32; 4];
                    _mm_storeu_si128(actual.as_mut_ptr().cast::<__m128i>(), result);
                    actual
                };
                let expected = std::array::from_fn(|output| {
                    (filter_fn(&filter.0.as_slice()[output * FLT_INCR..], pixels) + 8) >> 4
                });
                assert_eq!(actual, expected);
            }
        }
    }
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
mod neon_intrinsics {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::{
        int16x4_t, int16x8_t, int32x4_t, uint16x4_t, uint16x8_t, uint8x16_t, uint8x8_t, vabsq_s16,
        vabsq_s32, vadd_s16, vaddq_s16, vaddq_s32, vand_u8, vbslq_s16, vbslq_s32, vcgtq_s16,
        vcltq_s32, vcombine_s16, vdup_n_s16, vdup_n_u16, vdup_n_u8, vdupq_n_s16, vdupq_n_s32,
        vdupq_n_u16, vdupq_n_u8, vget_high_s16, vget_high_u8, vget_low_s16, vget_low_u8,
        vgetq_lane_s32, vld1_lane_u8, vld1_s16, vld1_u16, vld1_u8, vld1q_s32, vld1q_u16, vld1q_u8,
        vmaxq_s32, vminq_s32, vmovl_s16, vmovl_u8, vmulq_n_s32, vmulq_s32, vnegq_s32, vorrq_u16,
        vqmovn_s32, vqmovun_s16, vreinterpret_s16_u16, vreinterpret_u16_s16, vreinterpret_u16_u8,
        vreinterpretq_s16_u16, vreinterpretq_u16_s16, vreinterpretq_u8_u16, vrev32q_s16,
        vshl_n_s16, vshr_n_u8, vshrq_n_s32, vst1_lane_u8, vst1_s16, vst1_u16, vst1_u8, vst1q_u16,
        vst1q_u8, vsub_s16, vsubq_s16, vtbl1_u8, vuzp_s16, vuzp_u8, vzip_u8,
    };
    #[cfg(target_arch = "arm")]
    use std::arch::arm::{
        int16x4_t, int16x8_t, int32x4_t, uint16x4_t, uint16x8_t, uint8x16_t, uint8x8_t, vabsq_s16,
        vabsq_s32, vadd_s16, vaddq_s16, vaddq_s32, vand_u8, vbslq_s16, vbslq_s32, vcgtq_s16,
        vcltq_s32, vcombine_s16, vdup_n_s16, vdup_n_u16, vdup_n_u8, vdupq_n_s16, vdupq_n_s32,
        vdupq_n_u16, vdupq_n_u8, vget_high_s16, vget_high_u8, vget_low_s16, vget_low_u8,
        vgetq_lane_s32, vld1_lane_u8, vld1_s16, vld1_u16, vld1_u8, vld1q_s32, vld1q_u16, vld1q_u8,
        vmaxq_s32, vminq_s32, vmovl_s16, vmovl_u8, vmulq_n_s32, vmulq_s32, vnegq_s32, vorrq_u16,
        vqmovn_s32, vqmovun_s16, vreinterpret_s16_u16, vreinterpret_u16_s16, vreinterpret_u16_u8,
        vreinterpretq_s16_u16, vreinterpretq_u16_s16, vreinterpretq_u8_u16, vrev32q_s16,
        vshl_n_s16, vshr_n_u8, vshrq_n_s32, vst1_lane_u8, vst1_s16, vst1_u16, vst1_u8, vst1q_u16,
        vst1q_u8, vsub_s16, vsubq_s16, vtbl1_u8, vuzp_s16, vuzp_u8, vzip_u8,
    };

    use super::*;

    #[inline]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn load4_u8(src: *const u8) -> uint8x8_t {
        let values = vdup_n_u8(0);
        let values = unsafe { vld1_lane_u8::<0>(src, values) };
        let values = unsafe { vld1_lane_u8::<1>(src.add(1), values) };
        let values = unsafe { vld1_lane_u8::<2>(src.add(2), values) };
        unsafe { vld1_lane_u8::<3>(src.add(3), values) }
    }

    #[inline]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn store4_u8(dst: *mut u8, values: uint8x8_t) {
        unsafe { vst1_lane_u8::<0>(dst, values) };
        unsafe { vst1_lane_u8::<1>(dst.add(1), values) };
        unsafe { vst1_lane_u8::<2>(dst.add(2), values) };
        unsafe { vst1_lane_u8::<3>(dst.add(3), values) };
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn splat_dc_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        width: usize,
        height: usize,
        dc: c_int,
    ) {
        if matches!(BD::BPC, BPC::BPC8) {
            let values_q: uint8x16_t = vdupq_n_u8(dc as u8);
            let values_d: uint8x8_t = vdup_n_u8(dc as u8);
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
                let row = row.cast::<u8>();
                let mut x = 0;
                while x + 16 <= width {
                    unsafe { vst1q_u8(row.add(x), values_q) };
                    x += 16;
                }
                if x + 8 <= width {
                    unsafe { vst1_u8(row.add(x), values_d) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    unsafe { store4_u8(row.add(x), values_d) };
                }
            }
        } else {
            let values_q: uint16x8_t = vdupq_n_u16(dc as u16);
            let values_d: uint16x4_t = vdup_n_u16(dc as u16);
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
                let row = row.cast::<u16>();
                let mut x = 0;
                while x + 8 <= width {
                    unsafe { vst1q_u16(row.add(x), values_q) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    unsafe { vst1_u16(row.add(x), values_d) };
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_v_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: usize,
        height: usize,
    ) {
        if matches!(BD::BPC, BPC::BPC8) {
            let src = topleft[topleft_off + 1..].as_ptr().cast::<u8>();
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u8>();
                let mut x = 0;
                while x + 16 <= width {
                    let values = unsafe { vld1q_u8(src.add(x)) };
                    unsafe { vst1q_u8(row.add(x), values) };
                    x += 16;
                }
                if x + 8 <= width {
                    let values = unsafe { vld1_u8(src.add(x)) };
                    unsafe { vst1_u8(row.add(x), values) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    let values = unsafe { load4_u8(src.add(x)) };
                    unsafe { store4_u8(row.add(x), values) };
                }
            }
        } else {
            let src = topleft[topleft_off + 1..].as_ptr().cast::<u16>();
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u16>();
                let mut x = 0;
                while x + 8 <= width {
                    let values = unsafe { vld1q_u16(src.add(x)) };
                    unsafe { vst1q_u16(row.add(x), values) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    let values = unsafe { vld1_u16(src.add(x)) };
                    unsafe { vst1_u16(row.add(x), values) };
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_h_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: usize,
        height: usize,
    ) {
        if matches!(BD::BPC, BPC::BPC8) {
            for y in 0..height {
                let pixel = topleft[topleft_off - (y + 1)].as_::<c_int>() as u8;
                let values_q: uint8x16_t = vdupq_n_u8(pixel);
                let values_d: uint8x8_t = vdup_n_u8(pixel);
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u8>();
                let mut x = 0;
                while x + 16 <= width {
                    unsafe { vst1q_u8(row.add(x), values_q) };
                    x += 16;
                }
                if x + 8 <= width {
                    unsafe { vst1_u8(row.add(x), values_d) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    unsafe { store4_u8(row.add(x), values_d) };
                }
            }
        } else {
            for y in 0..height {
                let pixel = topleft[topleft_off - (y + 1)].as_::<c_int>() as u16;
                let values_q: uint16x8_t = vdupq_n_u16(pixel);
                let values_d: uint16x4_t = vdup_n_u16(pixel);
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u16>();
                let mut x = 0;
                while x + 8 <= width {
                    unsafe { vst1q_u16(row.add(x), values_q) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    unsafe { vst1_u16(row.add(x), values_d) };
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn paeth_pixels_neon(top: int16x8_t, left: i16, topleft: i16) -> int16x8_t {
        let left = vdupq_n_s16(left);
        let topleft = vdupq_n_s16(topleft);
        let base = vsubq_s16(vaddq_s16(left, top), topleft);
        let left_diff = vabsq_s16(vsubq_s16(left, base));
        let top_diff = vabsq_s16(vsubq_s16(top, base));
        let topleft_diff = vabsq_s16(vsubq_s16(topleft, base));
        let left_invalid = vorrq_u16(
            vcgtq_s16(left_diff, top_diff),
            vcgtq_s16(left_diff, topleft_diff),
        );
        let top_invalid = vcgtq_s16(top_diff, topleft_diff);
        let non_left = vbslq_s16(top_invalid, topleft, top);
        vbslq_s16(left_invalid, non_left, left)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn load4_pixels_i16<BD: BitDepth>(src: *const BD::Pixel) -> int16x4_t {
        if matches!(BD::BPC, BPC::BPC8) {
            vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(unsafe {
                load4_u8(src.cast())
            })))
        } else {
            vreinterpret_s16_u16(unsafe { vld1_u16(src.cast()) })
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn store4_pixels_i16<BD: BitDepth>(dst: *mut BD::Pixel, values: int16x4_t) {
        if matches!(BD::BPC, BPC::BPC8) {
            let values = vqmovun_s16(vcombine_s16(values, vdup_n_s16(0)));
            unsafe { store4_u8(dst.cast(), values) };
        } else {
            unsafe { vst1_u16(dst.cast(), vreinterpret_u16_s16(values)) };
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn smooth_v4_neon(top: int16x4_t, bottom: i16, weight: i16) -> int16x4_t {
        let top: int32x4_t = vmovl_s16(top);
        let values = vaddq_s32(
            vmulq_n_s32(top, i32::from(weight)),
            vdupq_n_s32(i32::from(bottom) * (256 - i32::from(weight)) + 128),
        );
        vqmovn_s32(vshrq_n_s32::<8>(values))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn smooth_h4_neon(left: i16, right: i16, weights: int16x4_t) -> int16x4_t {
        let weights: int32x4_t = vmovl_s16(weights);
        let values = vaddq_s32(
            vmulq_n_s32(weights, i32::from(left - right)),
            vdupq_n_s32(i32::from(right) * 256 + 128),
        );
        vqmovn_s32(vshrq_n_s32::<8>(values))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn smooth4_neon(
        top: int16x4_t,
        bottom: i16,
        left: i16,
        right: i16,
        weight_ver: i16,
        weights_hor: int16x4_t,
    ) -> int16x4_t {
        let top = vmulq_n_s32(vmovl_s16(top), i32::from(weight_ver));
        let left = vmulq_n_s32(vmovl_s16(weights_hor), i32::from(left - right));
        let values = vaddq_s32(
            vaddq_s32(top, left),
            vdupq_n_s32(
                i32::from(bottom) * (256 - i32::from(weight_ver)) + i32::from(right) * 256 + 256,
            ),
        );
        vqmovn_s32(vshrq_n_s32::<9>(values))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn filter_intra_4_neon(filter: &[i8], pixels: [i32; 7]) -> int32x4_t {
        const INDICES: [usize; 7] = [0, 8, 16, 24, 32, 40, 48];
        let mut sum = vdupq_n_s32(0);
        for (index, pixel) in pixels.into_iter().enumerate() {
            let offset = INDICES[index];
            let taps = [
                i32::from(filter[offset]),
                i32::from(filter[offset + FLT_INCR]),
                i32::from(filter[offset + 2 * FLT_INCR]),
                i32::from(filter[offset + 3 * FLT_INCR]),
            ];
            sum = vaddq_s32(
                sum,
                vmulq_s32(unsafe { vld1q_s32(taps.as_ptr()) }, vdupq_n_s32(pixel)),
            );
        }
        vshrq_n_s32::<4>(vaddq_s32(sum, vdupq_n_s32(8)))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn cfl_pred_4_neon(ac: int16x4_t, alpha: i32, dc: i32, bitdepth_max: i32) -> int16x4_t {
        let diff = vmulq_n_s32(vmovl_s16(ac), alpha);
        let magnitude = vshrq_n_s32::<6>(vaddq_s32(vabsq_s32(diff), vdupq_n_s32(32)));
        let diff = vbslq_s32(
            vcltq_s32(diff, vdupq_n_s32(0)),
            vnegq_s32(magnitude),
            magnitude,
        );
        let values = vminq_s32(
            vmaxq_s32(vaddq_s32(diff, vdupq_n_s32(dc)), vdupq_n_s32(0)),
            vdupq_n_s32(bitdepth_max),
        );
        vqmovn_s32(values)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn cfl_pred_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        width: usize,
        height: usize,
        dc: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bd: BD,
    ) {
        let bitdepth_max = bd.bitdepth_max().as_::<c_int>();
        for y in 0..height {
            let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
            for x in (0..width).step_by(4) {
                let ac = unsafe { vld1_s16(ac[y * width + x..].as_ptr()) };
                let values = unsafe { cfl_pred_4_neon(ac, alpha, dc, bitdepth_max) };
                unsafe { store4_pixels_i16::<BD>(row.add(x), values) };
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn load8_pixels_i16<BD: BitDepth>(src: *const BD::Pixel) -> int16x8_t {
        if matches!(BD::BPC, BPC::BPC8) {
            vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(src.cast()) }))
        } else {
            vreinterpretq_s16_u16(unsafe { vld1q_u16(src.cast()) })
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn pairwise_add4_neon(values: int16x8_t) -> int16x4_t {
        let sums = vaddq_s16(values, vrev32q_s16(values));
        vuzp_s16(vget_low_s16(sums), vget_high_s16(sums)).0
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn cfl_ac_neon<BD: BitDepth, const IS_SS_HOR: bool, const IS_SS_VER: bool>(
        ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
        y_src: Rav1dPictureDataComponentOffset,
        w_pad: c_int,
        h_pad: c_int,
        width: usize,
        height: usize,
    ) {
        let ac = &mut ac[..width * height];
        let [w_pad, h_pad] = [w_pad, h_pad].map(|pad| usize::try_from(pad).unwrap() * 4);
        assert!(w_pad < width);
        assert!(h_pad < height);
        let valid_width = width - w_pad;
        let valid_height = height - h_pad;
        let y_pxstride = y_src.pixel_stride::<BD>();
        let ac_ptr = ac.as_mut_ptr();

        for y in 0..valid_height {
            let src = y_src + (y as isize * y_pxstride << IS_SS_VER as u8);
            let src0 = src.as_ptr::<BD>();
            let src1 = (src + y_pxstride).as_ptr::<BD>();
            for x in (0..valid_width).step_by(4) {
                let values = if IS_SS_HOR {
                    let values =
                        unsafe { pairwise_add4_neon(load8_pixels_i16::<BD>(src0.add(x * 2))) };
                    if IS_SS_VER {
                        vshl_n_s16::<1>(vadd_s16(values, unsafe {
                            pairwise_add4_neon(load8_pixels_i16::<BD>(src1.add(x * 2)))
                        }))
                    } else {
                        vshl_n_s16::<2>(values)
                    }
                } else {
                    let values = unsafe { load4_pixels_i16::<BD>(src0.add(x)) };
                    if IS_SS_VER {
                        vshl_n_s16::<2>(vadd_s16(values, unsafe {
                            load4_pixels_i16::<BD>(src1.add(x))
                        }))
                    } else {
                        vshl_n_s16::<3>(values)
                    }
                };
                unsafe { vst1_s16(ac_ptr.add(y * width + x), values) };
            }

            let padded = vdup_n_s16(unsafe { *ac_ptr.add(y * width + valid_width - 1) });
            for x in (valid_width..width).step_by(4) {
                unsafe { vst1_s16(ac_ptr.add(y * width + x), padded) };
            }
        }

        for y in valid_height..height {
            for x in (0..width).step_by(4) {
                let values = unsafe { vld1_s16(ac_ptr.add((y - 1) * width + x)) };
                unsafe { vst1_s16(ac_ptr.add(y * width + x), values) };
            }
        }

        let mut sum_v = vdupq_n_s32(0);
        for x in (0..width * height).step_by(4) {
            sum_v = vaddq_s32(sum_v, vmovl_s16(unsafe { vld1_s16(ac_ptr.add(x)) }));
        }
        let mut sum = 1 << (width.trailing_zeros() + height.trailing_zeros()) >> 1;
        sum += vgetq_lane_s32::<0>(sum_v);
        sum += vgetq_lane_s32::<1>(sum_v);
        sum += vgetq_lane_s32::<2>(sum_v);
        sum += vgetq_lane_s32::<3>(sum_v);
        let sum = (sum >> (width.trailing_zeros() + height.trailing_zeros())) as i16;
        let sum = vdup_n_s16(sum);
        for x in (0..width * height).step_by(4) {
            let values = vsub_s16(unsafe { vld1_s16(ac_ptr.add(x)) }, sum);
            unsafe { vst1_s16(ac_ptr.add(x), values) };
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn pal_indices_neon(packed: uint8x8_t) -> uint8x8_t {
        vzip_u8(vand_u8(packed, vdup_n_u8(7)), vshr_n_u8::<4>(packed)).0
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn pal_pred_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        pal: &[BD::Pixel; 8],
        idx: &[u8],
        width: usize,
        height: usize,
    ) {
        if matches!(BD::BPC, BPC::BPC8) {
            let pal = unsafe { vld1_u8(pal.as_ptr().cast()) };
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u8>();
                let idx = idx[y * width / 2..].as_ptr();
                for x in (0..width).step_by(8) {
                    let indices = unsafe { pal_indices_neon(load4_u8(idx.add(x / 2))) };
                    let pixels = vtbl1_u8(pal, indices);
                    if x + 8 <= width {
                        unsafe { vst1_u8(row.add(x), pixels) };
                    } else {
                        unsafe { store4_u8(row.add(x), pixels) };
                    }
                }
            }
        } else {
            let pal = vreinterpretq_u8_u16(unsafe { vld1q_u16(pal.as_ptr().cast()) });
            let pal = vuzp_u8(vget_low_u8(pal), vget_high_u8(pal));
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u16>();
                let idx = idx[y * width / 2..].as_ptr();
                for x in (0..width).step_by(8) {
                    let indices = unsafe { pal_indices_neon(load4_u8(idx.add(x / 2))) };
                    let lo = vtbl1_u8(pal.0, indices);
                    let hi = vtbl1_u8(pal.1, indices);
                    let pixels = vzip_u8(lo, hi);
                    unsafe { vst1_u16(row.add(x), vreinterpret_u16_u8(pixels.0)) };
                    if x + 8 <= width {
                        unsafe { vst1_u16(row.add(x + 4), vreinterpret_u16_u8(pixels.1)) };
                    }
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn interpolate4_neon(first: int16x4_t, second: int16x4_t, frac: i32) -> int16x4_t {
        let first = vmovl_s16(first);
        let second = vmovl_s16(second);
        let values = vaddq_s32(
            vaddq_s32(vmulq_n_s32(first, 64 - frac), vmulq_n_s32(second, frac)),
            vdupq_n_s32(32),
        );
        vqmovn_s32(vshrq_n_s32::<6>(values))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_z1_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_in_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        bd: BD,
    ) {
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = (angle >> 10) != 0;
        angle &= 511;
        let mut dx = dav1d_dr_intra_derivative[(angle >> 1) as usize] as c_int;
        let mut top_out = [0.into(); 64 + 64];
        let upsample_above = if enable_intra_edge_filter {
            get_upsample(width + height, 90 - angle, is_sm)
        } else {
            false
        };
        let (top, max_base_x) = if upsample_above {
            upsample_edge::<BD>(
                &mut top_out,
                width + height,
                topleft_in,
                topleft_in_off + 1,
                -1,
                width + cmp::min(width, height),
                bd,
            );
            dx <<= 1;
            (top_out.as_slice(), 2 * (width + height) - 2)
        } else {
            let filter_strength = if enable_intra_edge_filter {
                get_filter_strength(width + height, 90 - angle, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                filter_edge::<BD>(
                    &mut top_out,
                    width + height,
                    0,
                    width + height,
                    topleft_in,
                    topleft_in_off + 1,
                    -1,
                    width + cmp::min(width, height),
                    filter_strength,
                );
                (top_out.as_slice(), width + height - 1)
            } else {
                (
                    &topleft_in[topleft_in_off + 1..],
                    width + cmp::min(width, height) - 1,
                )
            }
        };
        let width = width as usize;
        let max_base_x = max_base_x as usize;
        let base_inc = 1 + upsample_above as usize;
        for y in 0..height as usize {
            let xpos = (y + 1) * dx as usize;
            let frac = (xpos & 0x3e) as c_int;
            let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
            let mut x = 0;
            while x + 4 <= width {
                let base = (xpos >> 6) + base_inc * x;
                if base + base_inc * 3 >= max_base_x {
                    break;
                }
                let first: [i16; 4] =
                    core::array::from_fn(|lane| top[base + base_inc * lane].as_::<i16>());
                let second: [i16; 4] =
                    core::array::from_fn(|lane| top[base + base_inc * lane + 1].as_::<i16>());
                let values = unsafe {
                    interpolate4_neon(vld1_s16(first.as_ptr()), vld1_s16(second.as_ptr()), frac)
                };
                unsafe { store4_pixels_i16::<BD>(row.add(x), values) };
                x += 4;
            }
            while x < width {
                let base = (xpos >> 6) + base_inc * x;
                if base < max_base_x {
                    let value = top[base].as_::<c_int>() * (64 - frac)
                        + top[base + 1].as_::<c_int>() * frac;
                    unsafe { row.add(x).write(((value + 32) >> 6).as_::<BD::Pixel>()) };
                    x += 1;
                } else {
                    unsafe {
                        BD::pixel_set(
                            slice::from_raw_parts_mut(row.add(x), width - x),
                            top[max_base_x],
                            width - x,
                        )
                    };
                    break;
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_z3_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_in_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        bd: BD,
    ) {
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        let mut dy = dav1d_dr_intra_derivative[(270 - angle >> 1) as usize] as usize;
        let mut left_out = [0.into(); 64 + 64];
        let upsample_left =
            enable_intra_edge_filter != 0 && get_upsample(width + height, angle - 180, is_sm);
        let (left, left_off, max_base_y) = if upsample_left {
            upsample_edge::<BD>(
                &mut left_out,
                width + height,
                topleft_in,
                topleft_in_off - (width + height) as usize,
                cmp::max(width - height, 0),
                width + height + 1,
                bd,
            );
            dy <<= 1;
            (
                left_out.as_slice(),
                2 * (width + height) as usize - 2,
                2 * (width + height) - 2,
            )
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, angle - 180, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                filter_edge::<BD>(
                    &mut left_out,
                    width + height,
                    0,
                    width + height,
                    topleft_in,
                    topleft_in_off - (width + height) as usize,
                    cmp::max(width - height, 0),
                    width + height + 1,
                    filter_strength,
                );
                (
                    left_out.as_slice(),
                    (width + height - 1) as usize,
                    width + height - 1,
                )
            } else {
                (
                    topleft_in.as_slice(),
                    topleft_in_off - 1,
                    height + cmp::min(width, height) - 1,
                )
            }
        };
        let base_inc = 1 + upsample_left as usize;
        let width = width as usize;
        let height = height as usize;
        let max_base_y = max_base_y as usize;
        for x in 0..width {
            let ypos = dy * (x + 1);
            let frac = (ypos & 0x3e) as c_int;
            let mut y = 0;
            while y + 4 <= height {
                let base = (ypos >> 6) + base_inc * y;
                if base + base_inc * 3 >= max_base_y {
                    break;
                }
                let first: [i16; 4] = core::array::from_fn(|lane| {
                    left[left_off - (base + base_inc * lane)].as_::<i16>()
                });
                let second: [i16; 4] = core::array::from_fn(|lane| {
                    left[left_off - (base + base_inc * lane + 1)].as_::<i16>()
                });
                let values = unsafe {
                    interpolate4_neon(vld1_s16(first.as_ptr()), vld1_s16(second.as_ptr()), frac)
                };
                let mut values_out = [0i16; 4];
                unsafe { vst1_s16(values_out.as_mut_ptr(), values) };
                for (lane, value) in values_out.into_iter().enumerate() {
                    *(dst + (y as isize + lane as isize) * dst.pixel_stride::<BD>() + x)
                        .index_mut::<BD>() = value.as_::<c_int>().as_::<BD::Pixel>();
                }
                y += 4;
            }
            while y < height {
                let base = (ypos >> 6) + base_inc * y;
                if base < max_base_y {
                    let value = left[left_off - base].as_::<c_int>() * (64 - frac)
                        + left[left_off - (base + 1)].as_::<c_int>() * frac;
                    *(dst + y as isize * dst.pixel_stride::<BD>() + x).index_mut::<BD>() =
                        ((value + 32) >> 6).as_::<BD::Pixel>();
                    y += 1;
                } else {
                    for yy in y..height {
                        *(dst + yy as isize * dst.pixel_stride::<BD>() + x).index_mut::<BD>() =
                            left[left_off - max_base_y];
                    }
                    break;
                }
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_z2_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_in_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bd: BD,
    ) {
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        let mut dy = dav1d_dr_intra_derivative[((angle - 90) >> 1) as usize] as c_int;
        let mut dx = dav1d_dr_intra_derivative[((180 - angle) >> 1) as usize] as c_int;
        let upsample_left =
            enable_intra_edge_filter != 0 && get_upsample(width + height, 180 - angle, is_sm);
        let upsample_above =
            enable_intra_edge_filter != 0 && get_upsample(width + height, angle - 90, is_sm);
        let mut edge = [0.into(); 64 + 64 + 1];
        let topleft = 64;
        if upsample_above {
            upsample_edge::<BD>(
                &mut edge[topleft..],
                width + 1,
                topleft_in,
                topleft_in_off,
                0,
                width + 1,
                bd,
            );
            dx <<= 1;
        } else {
            let strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, angle - 90, is_sm)
            } else {
                0
            };
            if strength != 0 {
                filter_edge::<BD>(
                    &mut edge[topleft + 1..],
                    width,
                    0,
                    max_width,
                    topleft_in,
                    topleft_in_off + 1,
                    -1,
                    width,
                    strength,
                );
            } else {
                let width = width as usize;
                BD::pixel_copy(
                    &mut edge[topleft + 1..][..width],
                    &topleft_in[topleft_in_off + 1..][..width],
                    width,
                );
            }
        }
        if upsample_left {
            upsample_edge::<BD>(
                &mut edge[topleft - height as usize * 2..],
                height + 1,
                topleft_in,
                topleft_in_off - height as usize,
                0,
                height + 1,
                bd,
            );
            dy <<= 1;
        } else {
            let strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, 180 - angle, is_sm)
            } else {
                0
            };
            if strength != 0 {
                filter_edge::<BD>(
                    &mut edge[topleft - height as usize..],
                    height,
                    height - max_height,
                    height,
                    topleft_in,
                    topleft_in_off - height as usize,
                    0,
                    height + 1,
                    strength,
                );
            } else {
                let height = height as usize;
                BD::pixel_copy(
                    &mut edge[topleft - height..][..height],
                    &topleft_in[topleft_in_off - height..][..height],
                    height,
                );
            }
        }
        edge[topleft] = topleft_in[topleft_in_off];
        let base_inc_x = 1 + upsample_above as usize;
        let left = topleft - (1 + upsample_left as usize);
        let width = width as usize;
        for y in 0..height as usize {
            let xpos = (1 + (upsample_above as c_int) << 6) - dx * (y + 1) as c_int;
            let base_x_start = xpos >> 6;
            let frac_x = xpos & 0x3e;
            let row = (dst + y as isize * dst.pixel_stride::<BD>()).as_mut_ptr::<BD>();
            let mut x = 0;
            while x < width {
                let base_x = base_x_start + (base_inc_x * x) as c_int;
                if base_x >= 0 && x + 4 <= width {
                    let first: [i16; 4] = core::array::from_fn(|lane| {
                        edge[topleft + base_x as usize + base_inc_x * lane].as_::<i16>()
                    });
                    let second: [i16; 4] = core::array::from_fn(|lane| {
                        edge[topleft + base_x as usize + base_inc_x * lane + 1].as_::<i16>()
                    });
                    let values = unsafe {
                        interpolate4_neon(
                            vld1_s16(first.as_ptr()),
                            vld1_s16(second.as_ptr()),
                            frac_x,
                        )
                    };
                    unsafe { store4_pixels_i16::<BD>(row.add(x), values) };
                    x += 4;
                    continue;
                }
                let ypos = (y << (6 + upsample_left as usize)) as c_int - dy * (x + 1) as c_int;
                let value = if base_x >= 0 {
                    edge[topleft + base_x as usize].as_::<c_int>() * (64 - frac_x)
                        + edge[topleft + base_x as usize + 1].as_::<c_int>() * frac_x
                } else {
                    let base_y = ypos >> 6;
                    let frac_y = ypos & 0x3e;
                    edge[left.wrapping_add_signed(-base_y as isize)].as_::<c_int>() * (64 - frac_y)
                        + edge[left.wrapping_add_signed(-(base_y + 1) as isize)].as_::<c_int>()
                            * frac_y
                };
                unsafe { row.add(x).write(((value + 32) >> 6).as_::<BD::Pixel>()) };
                x += 1;
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_filter_neon<BD: BitDepth>(
        mut dst: Rav1dPictureDataComponentOffset,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: usize,
        height: usize,
        filt_idx: usize,
    ) {
        let filter = &dav1d_filter_intra_taps[filt_idx & 511];
        let stride = dst.pixel_stride::<BD>();
        let mut top = &topleft_in[topleft_off + 1..][..width];
        let mut top_guard;

        for y in (0..height).step_by(2) {
            let mut topleft = topleft_in[topleft_off - y];
            for x in (0..width).step_by(4) {
                let p0 = topleft;
                let [p1, p2, p3, p4] = top[x..][..4].try_into().unwrap();
                let (p5, p6) = if x == 0 {
                    let left = &topleft_in[topleft_off - y - 2..][..2];
                    (left[1], left[0])
                } else {
                    let left = dst + (x - 1);
                    (*left.index::<BD>(), *(left + stride).index::<BD>())
                };
                let pixels = [p0, p1, p2, p3, p4, p5, p6].map(|pixel| pixel.as_::<i32>());
                let mut ptr = dst + x;
                let mut taps = filter.0.as_slice();

                for _ in 0..2 {
                    let values = unsafe { filter_intra_4_neon(taps, pixels) };
                    let values = vqmovn_s32(values);
                    unsafe { store4_pixels_i16::<BD>(ptr.as_mut_ptr::<BD>(), values) };
                    ptr += stride;
                    taps = &taps[4 * FLT_INCR..];
                }
                topleft = p4;
            }
            dst += stride;
            top_guard = dst.slice::<BD>(width);
            top = &*top_guard;
            dst += stride;
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_smooth_v_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        tl: &[BD::Pixel; SCRATCH_EDGE_LEN],
        off: usize,
        width: usize,
        height: usize,
    ) {
        let weights = &dav1d_sm_weights.0[height..][..height];
        let bottom = tl[off - height].as_::<c_int>() as i16;
        for y in 0..height {
            let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
            for x in (0..width).step_by(4) {
                let top = unsafe { load4_pixels_i16::<BD>(tl[off + 1 + x..].as_ptr()) };
                let values = unsafe { smooth_v4_neon(top, bottom, weights[y] as i16) };
                unsafe { store4_pixels_i16::<BD>(row.add(x), values) };
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_smooth_h_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        tl: &[BD::Pixel; SCRATCH_EDGE_LEN],
        off: usize,
        width: usize,
        height: usize,
    ) {
        let weights = &dav1d_sm_weights.0[width..][..width];
        let right = tl[off + width].as_::<c_int>() as i16;
        for y in 0..height {
            let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
            let left = tl[off - 1 - y].as_::<c_int>() as i16;
            for x in (0..width).step_by(4) {
                let weights = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(unsafe {
                    load4_u8(weights[x..].as_ptr())
                })));
                let values = unsafe { smooth_h4_neon(left, right, weights) };
                unsafe { store4_pixels_i16::<BD>(row.add(x), values) };
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_smooth_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        tl: &[BD::Pixel; SCRATCH_EDGE_LEN],
        off: usize,
        width: usize,
        height: usize,
    ) {
        let weights_hor = &dav1d_sm_weights.0[width..][..width];
        let weights_ver = &dav1d_sm_weights.0[height..][..height];
        let right = tl[off + width].as_::<c_int>() as i16;
        let bottom = tl[off - height].as_::<c_int>() as i16;
        for y in 0..height {
            let row = (dst + (y as isize * dst.pixel_stride::<BD>())).as_mut_ptr::<BD>();
            let left = tl[off - 1 - y].as_::<c_int>() as i16;
            for x in (0..width).step_by(4) {
                let top = unsafe { load4_pixels_i16::<BD>(tl[off + 1 + x..].as_ptr()) };
                let weights = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(unsafe {
                    load4_u8(weights_hor[x..].as_ptr())
                })));
                let values = unsafe {
                    smooth4_neon(top, bottom, left, right, weights_ver[y] as i16, weights)
                };
                unsafe { store4_pixels_i16::<BD>(row.add(x), values) };
            }
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn ipred_paeth_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: usize,
        height: usize,
    ) {
        let top_left = topleft[topleft_off].as_::<c_int>() as i16;
        if matches!(BD::BPC, BPC::BPC8) {
            let top = topleft[topleft_off + 1..].as_ptr().cast::<u8>();
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u8>();
                let left = topleft[topleft_off - (y + 1)].as_::<c_int>() as i16;
                let mut x = 0;
                while x + 8 <= width {
                    let top_values =
                        vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(top.add(x)) }));
                    let values = unsafe { paeth_pixels_neon(top_values, left, top_left) };
                    unsafe { vst1_u8(row.add(x), vqmovun_s16(values)) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    let top_values =
                        vreinterpretq_s16_u16(vmovl_u8(unsafe { load4_u8(top.add(x)) }));
                    let values = unsafe { paeth_pixels_neon(top_values, left, top_left) };
                    unsafe { store4_u8(row.add(x), vqmovun_s16(values)) };
                }
            }
        } else {
            let top = topleft[topleft_off + 1..].as_ptr().cast::<u16>();
            for y in 0..height {
                let row = (dst + (y as isize * dst.pixel_stride::<BD>()))
                    .as_mut_ptr::<BD>()
                    .cast::<u16>();
                let left = topleft[topleft_off - (y + 1)].as_::<c_int>() as i16;
                let mut x = 0;
                while x + 8 <= width {
                    let top_values = vreinterpretq_s16_u16(unsafe { vld1q_u16(top.add(x)) });
                    let values = unsafe { paeth_pixels_neon(top_values, left, top_left) };
                    unsafe { vst1q_u16(row.add(x), vreinterpretq_u16_s16(values)) };
                    x += 8;
                }
                if x != width {
                    debug_assert_eq!(width - x, 4);
                    let top_values = vcombine_s16(
                        vreinterpret_s16_u16(unsafe { vld1_u16(top.add(x)) }),
                        vdup_n_s16(0),
                    );
                    let values = unsafe { paeth_pixels_neon(top_values, left, top_left) };
                    let values: int16x4_t = vget_low_s16(values);
                    unsafe { vst1_u16(row.add(x), vreinterpret_u16_s16(values)) };
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_dc_neon_erased<BD: BitDepth, const DC_GEN: u8>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dc_gen = DcGen::from_repr(DC_GEN).unwrap();
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        let dc = dc_gen.call::<BD>(topleft, topleft_off, width, height) as c_int;
        unsafe { splat_dc_neon::<BD>(dst, width as usize, height as usize, dc) };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_dc_128_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        _topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bitdepth_max: c_int,
        _topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let bd = BD::from_c(bitdepth_max);
        let dc = bd.bitdepth_max().as_::<c_int>() + 1 >> 1;
        unsafe { splat_dc_neon::<BD>(dst, width as usize, height as usize, dc) };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_v_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        unsafe { ipred_v_neon::<BD>(dst, topleft, topleft_off, width as usize, height as usize) };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_h_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        unsafe { ipred_h_neon::<BD>(dst, topleft, topleft_off, width as usize, height as usize) };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_paeth_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        _a: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        unsafe {
            ipred_paeth_neon::<BD>(dst, topleft, topleft_off, width as usize, height as usize)
        };
    }

    macro_rules! smooth_erased {
        ($name:ident, $function:ident) => {
            #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
            #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
            pub(super) unsafe extern "C" fn $name<BD: BitDepth>(
                _dst_ptr: *mut DynPixel,
                _stride: ptrdiff_t,
                topleft: *const DynPixel,
                width: c_int,
                height: c_int,
                _a: c_int,
                _max_width: c_int,
                _max_height: c_int,
                _bitdepth_max: c_int,
                topleft_off: usize,
                dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                let dst = unsafe { FFISafe::from_with_offset(dst) };
                let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
                unsafe {
                    $function::<BD>(dst, topleft, topleft_off, width as usize, height as usize)
                };
            }
        };
    }
    smooth_erased!(ipred_smooth_v_neon_erased, ipred_smooth_v_neon);
    smooth_erased!(ipred_smooth_h_neon_erased, ipred_smooth_h_neon);
    smooth_erased!(ipred_smooth_neon_erased, ipred_smooth_neon);

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_filter_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        filt_idx: c_int,
        _max_width: c_int,
        _max_height: c_int,
        _bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        unsafe {
            ipred_filter_neon::<BD>(
                dst,
                topleft_in,
                topleft_off,
                width as usize / 4 * 4,
                height as usize,
                filt_idx as usize,
            )
        };
    }

    /// # Safety
    ///
    /// Must be called by [`cfl_pred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_cfl_neon_erased<BD: BitDepth, const DC_GEN: u8>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dc_gen = DcGen::from_repr(DC_GEN).unwrap();
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
        let bd = BD::from_c(bitdepth_max);
        let dc = dc_gen.call::<BD>(topleft, topleft_off, width, height) as c_int;
        unsafe { cfl_pred_neon::<BD>(dst, width as usize, height as usize, dc, ac, alpha, bd) };
    }

    /// # Safety
    ///
    /// Must be called by [`cfl_pred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_cfl_128_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        _topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        ac: &[i16; SCRATCH_AC_TXTP_LEN],
        alpha: c_int,
        bitdepth_max: c_int,
        _topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let bd = BD::from_c(bitdepth_max);
        let dc = bd.bitdepth_max().as_::<c_int>() + 1 >> 1;
        unsafe { cfl_pred_neon::<BD>(dst, width as usize, height as usize, dc, ac, alpha, bd) };
    }

    /// # Safety
    ///
    /// Must be called by [`cfl_ac::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn cfl_ac_neon_erased<
        BD: BitDepth,
        const IS_SS_HOR: bool,
        const IS_SS_VER: bool,
    >(
        ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
        _y_ptr: *const DynPixel,
        _stride: ptrdiff_t,
        w_pad: c_int,
        h_pad: c_int,
        cw: c_int,
        ch: c_int,
        y: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let y = unsafe { FFISafe::from_with_offset(y) };
        unsafe {
            cfl_ac_neon::<BD, IS_SS_HOR, IS_SS_VER>(ac, y, w_pad, h_pad, cw as usize, ch as usize)
        };
    }

    /// # Safety
    ///
    /// Must be called by [`pal_pred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn pal_pred_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        pal: *const [DynPixel; 8],
        idx: *const u8,
        width: c_int,
        height: c_int,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let pal = unsafe { &*pal.cast::<[BD::Pixel; 8]>() };
        let [width, height] = [width, height].map(|it| it as usize);
        let idx = unsafe { slice::from_raw_parts(idx, width * height / 2) };
        unsafe { pal_pred_neon::<BD>(dst, pal, idx, width, height) };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_z1_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        angle: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        unsafe {
            ipred_z1_neon::<BD>(
                dst,
                topleft_in,
                topleft_off,
                width,
                height,
                angle,
                BD::from_c(bitdepth_max),
            )
        };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_z3_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        angle: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        unsafe {
            ipred_z3_neon::<BD>(
                dst,
                topleft_in,
                topleft_off,
                width,
                height,
                angle,
                BD::from_c(bitdepth_max),
            )
        };
    }

    /// # Safety
    ///
    /// Must be called by [`angular_ipred::Fn::call`].
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe extern "C" fn ipred_z2_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        unsafe {
            ipred_z2_neon::<BD>(
                dst,
                topleft_in,
                topleft_off,
                width,
                height,
                angle,
                max_width,
                max_height,
                BD::from_c(bitdepth_max),
            )
        };
    }

    #[cfg(test)]
    mod tests {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::vst1q_s32;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::vst1q_s32;

        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        #[test]
        fn axis_predictors_neon_match_scalar_8bpc() {
            const STRIDE: usize = 64;
            const OFFSET: usize = 128;
            let mut topleft = [0u8; SCRATCH_EDGE_LEN];
            for x in 0..64 {
                topleft[OFFSET + 1 + x] = (x as u8).wrapping_mul(29).wrapping_add(7);
                topleft[OFFSET - 1 - x] = (x as u8).wrapping_mul(17).wrapping_add(11);
            }

            for width in [4usize, 8, 16, 32, 64] {
                let height = width;
                #[repr(align(64))]
                struct Aligned([u8; STRIDE * STRIDE]);
                let mut pixels = Aligned([0; STRIDE * STRIDE]);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut pixels.0, STRIDE);
                    unsafe {
                        splat_dc_neon::<BitDepth8>(
                            dst.with_offset::<BitDepth8>(),
                            width,
                            height,
                            173,
                        )
                    };
                }
                for row in pixels.0.chunks_exact(STRIDE).take(height) {
                    assert!(row[..width].iter().all(|&pixel| pixel == 173));
                }

                pixels.0.fill(0);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut pixels.0, STRIDE);
                    unsafe {
                        ipred_v_neon::<BitDepth8>(
                            dst.with_offset::<BitDepth8>(),
                            &topleft,
                            OFFSET,
                            width,
                            height,
                        )
                    };
                }
                for row in pixels.0.chunks_exact(STRIDE).take(height) {
                    assert_eq!(&row[..width], &topleft[OFFSET + 1..][..width]);
                }

                pixels.0.fill(0);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut pixels.0, STRIDE);
                    unsafe {
                        ipred_h_neon::<BitDepth8>(
                            dst.with_offset::<BitDepth8>(),
                            &topleft,
                            OFFSET,
                            width,
                            height,
                        )
                    };
                }
                for (y, row) in pixels.0.chunks_exact(STRIDE).take(height).enumerate() {
                    assert!(row[..width]
                        .iter()
                        .all(|&pixel| pixel == topleft[OFFSET - 1 - y]));
                }

                pixels.0.fill(0);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut pixels.0, STRIDE);
                    unsafe {
                        ipred_paeth_neon::<BitDepth8>(
                            dst.with_offset::<BitDepth8>(),
                            &topleft,
                            OFFSET,
                            width,
                            height,
                        )
                    };
                }
                for (y, row) in pixels.0.chunks_exact(STRIDE).take(height).enumerate() {
                    let left = i32::from(topleft[OFFSET - 1 - y]);
                    let top_left = i32::from(topleft[OFFSET]);
                    for (x, &pixel) in row[..width].iter().enumerate() {
                        let top = i32::from(topleft[OFFSET + 1 + x]);
                        let base = left + top - top_left;
                        let expected = if (left - base).abs() <= (top - base).abs()
                            && (left - base).abs() <= (top_left - base).abs()
                        {
                            left
                        } else if (top - base).abs() <= (top_left - base).abs() {
                            top
                        } else {
                            top_left
                        } as u8;
                        assert_eq!(pixel, expected);
                    }
                }
            }
        }

        #[test]
        fn axis_predictors_neon_match_scalar_16bpc() {
            const STRIDE: usize = 64;
            const OFFSET: usize = 128;
            let mut topleft = [0u16; SCRATCH_EDGE_LEN];
            for x in 0..64 {
                topleft[OFFSET + 1 + x] = (x as u16 * 97 + 211) & 1023;
                topleft[OFFSET - 1 - x] = (x as u16 * 61 + 173) & 1023;
            }

            for width in [4usize, 8, 16, 32, 64] {
                let height = width;
                #[repr(align(64))]
                struct Aligned([u16; STRIDE * STRIDE]);
                let mut pixels = Aligned([0; STRIDE * STRIDE]);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut pixels.0, STRIDE);
                    unsafe {
                        splat_dc_neon::<BitDepth16>(
                            dst.with_offset::<BitDepth16>(),
                            width,
                            height,
                            683,
                        )
                    };
                }
                for row in pixels.0.chunks_exact(STRIDE).take(height) {
                    assert!(row[..width].iter().all(|&pixel| pixel == 683));
                }

                pixels.0.fill(0);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut pixels.0, STRIDE);
                    unsafe {
                        ipred_v_neon::<BitDepth16>(
                            dst.with_offset::<BitDepth16>(),
                            &topleft,
                            OFFSET,
                            width,
                            height,
                        )
                    };
                }
                for row in pixels.0.chunks_exact(STRIDE).take(height) {
                    assert_eq!(&row[..width], &topleft[OFFSET + 1..][..width]);
                }

                pixels.0.fill(0);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut pixels.0, STRIDE);
                    unsafe {
                        ipred_h_neon::<BitDepth16>(
                            dst.with_offset::<BitDepth16>(),
                            &topleft,
                            OFFSET,
                            width,
                            height,
                        )
                    };
                }
                for (y, row) in pixels.0.chunks_exact(STRIDE).take(height).enumerate() {
                    assert!(row[..width]
                        .iter()
                        .all(|&pixel| pixel == topleft[OFFSET - 1 - y]));
                }

                pixels.0.fill(0);
                {
                    let dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut pixels.0, STRIDE);
                    unsafe {
                        ipred_paeth_neon::<BitDepth16>(
                            dst.with_offset::<BitDepth16>(),
                            &topleft,
                            OFFSET,
                            width,
                            height,
                        )
                    };
                }
                for (y, row) in pixels.0.chunks_exact(STRIDE).take(height).enumerate() {
                    let left = i32::from(topleft[OFFSET - 1 - y]);
                    let top_left = i32::from(topleft[OFFSET]);
                    for (x, &pixel) in row[..width].iter().enumerate() {
                        let top = i32::from(topleft[OFFSET + 1 + x]);
                        let base = left + top - top_left;
                        let expected = if (left - base).abs() <= (top - base).abs()
                            && (left - base).abs() <= (top_left - base).abs()
                        {
                            left
                        } else if (top - base).abs() <= (top_left - base).abs() {
                            top
                        } else {
                            top_left
                        } as u16;
                        assert_eq!(pixel, expected);
                    }
                }
            }
        }

        #[test]
        fn smooth_neon_matches_scalar_formula() {
            let top = [17u16, 301, 777, 1023];
            let weights = [0u8, 64, 127, 255];
            let (bottom, left, right, vertical_weight) = (931i16, 511i16, 777i16, 93i16);
            let mut got = [0u16; 4];
            unsafe {
                let top = vreinterpret_s16_u16(vld1_u16(top.as_ptr()));
                let weights =
                    vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(load4_u8(weights.as_ptr()))));
                let values = smooth4_neon(top, bottom, left, right, vertical_weight, weights);
                vst1_u16(got.as_mut_ptr(), vreinterpret_u16_s16(values));
            }
            let expected = core::array::from_fn(|i| {
                ((i32::from(top[i]) * i32::from(vertical_weight)
                    + i32::from(bottom) * (256 - i32::from(vertical_weight))
                    + i32::from(left) * i32::from(weights[i])
                    + i32::from(right) * (256 - i32::from(weights[i]))
                    + 256)
                    >> 9) as u16
            });
            assert_eq!(got, expected);
        }

        #[test]
        fn filter_intra_4_neon_matches_scalar_formula() {
            let pixels = [17i32, 31, 53, 71, 97, 127, 149];
            for filter in &dav1d_filter_intra_taps {
                let actual = unsafe {
                    let result = filter_intra_4_neon(filter.0.as_slice(), pixels);
                    let mut actual = [0i32; 4];
                    vst1q_s32(actual.as_mut_ptr(), result);
                    actual
                };
                let expected = std::array::from_fn(|output| {
                    (filter_fn(&filter.0.as_slice()[output * FLT_INCR..], pixels) + 8) >> 4
                });
                assert_eq!(actual, expected);
            }
        }

        fn filter_intra_neon_matches_scalar<BD: BitDepth>() {
            const STRIDE: usize = 64;
            const OFFSET: usize = 128;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let mut topleft = [0u16.as_::<BD::Pixel>(); SCRATCH_EDGE_LEN];
            for x in 0..64 {
                topleft[OFFSET + 1 + x] = (((x * 97 + 211) & 1023) as u16).as_::<BD::Pixel>();
                topleft[OFFSET - 1 - x] = (((x * 61 + 173) & 1023) as u16).as_::<BD::Pixel>();
            }

            for filt_idx in 0..dav1d_filter_intra_taps.len() {
                let mut expected = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
                let mut actual = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
                let expected_component =
                    Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected.0, STRIDE);
                let actual_component =
                    Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual.0, STRIDE);
                let expected_dst = expected_component.with_offset::<BD>();
                let actual_dst = actual_component.with_offset::<BD>();
                let bd = BD::from_c((1 << 10) - 1);
                ipred_filter_rust(
                    expected_dst,
                    &topleft,
                    OFFSET,
                    64,
                    64,
                    filt_idx as c_int,
                    64,
                    64,
                    bd,
                );
                unsafe {
                    ipred_filter_neon::<BD>(actual_dst, &topleft, OFFSET, 64, 64, filt_idx as usize)
                };
                assert!(actual.0 == expected.0, "filter index {filt_idx}");
            }
        }

        #[test]
        fn filter_intra_neon_matches_scalar_8bpc() {
            filter_intra_neon_matches_scalar::<BitDepth8>();
        }

        #[test]
        fn filter_intra_neon_matches_scalar_16bpc() {
            filter_intra_neon_matches_scalar::<BitDepth16>();
        }

        #[test]
        fn cfl_pred_4_neon_matches_scalar_formula() {
            let ac = [-2048i16, -31, 33, 2047];
            for alpha in [-16, -7, -1, 0, 1, 9, 16] {
                let mut actual = [0u16; 4];
                unsafe {
                    let values = cfl_pred_4_neon(vld1_s16(ac.as_ptr()), alpha, 512, 1023);
                    vst1_u16(actual.as_mut_ptr(), vreinterpret_u16_s16(values));
                }
                let expected = ac.map(|ac| {
                    let diff = alpha * i32::from(ac);
                    (512 + apply_sign((diff.abs() + 32) >> 6, diff)).clamp(0, 1023) as u16
                });
                assert_eq!(actual, expected, "alpha={alpha}");
            }
        }

        fn cfl_pred_neon_matches_scalar<BD: BitDepth>() {
            const STRIDE: usize = 64;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let mut ac = [0i16; SCRATCH_AC_TXTP_LEN];
            for (i, value) in ac.iter_mut().enumerate() {
                *value = ((i * 173 % 8192) as i32 - 4096) as i16;
            }
            let bitdepth_max = match BD::BPC {
                BPC::BPC8 => 255,
                BPC::BPC16 => 1023,
            };
            let bd = BD::from_c(bitdepth_max);

            for alpha in [-16, -3, 0, 11, 16] {
                let mut expected = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
                let mut actual = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
                let expected_component =
                    Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected.0, STRIDE);
                let actual_component =
                    Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual.0, STRIDE);
                cfl_pred(
                    expected_component.with_offset::<BD>(),
                    32,
                    32,
                    bitdepth_max / 2,
                    &ac,
                    alpha,
                    bd,
                );
                unsafe {
                    cfl_pred_neon::<BD>(
                        actual_component.with_offset::<BD>(),
                        32,
                        32,
                        bitdepth_max / 2,
                        &ac,
                        alpha,
                        bd,
                    )
                };
                assert!(actual.0 == expected.0, "alpha={alpha}");
            }
        }

        #[test]
        fn cfl_pred_neon_matches_scalar_8bpc() {
            cfl_pred_neon_matches_scalar::<BitDepth8>();
        }

        #[test]
        fn cfl_pred_neon_matches_scalar_16bpc() {
            cfl_pred_neon_matches_scalar::<BitDepth16>();
        }

        fn cfl_ac_neon_matches_scalar<
            BD: BitDepth,
            const IS_SS_HOR: bool,
            const IS_SS_VER: bool,
        >() {
            const STRIDE: usize = 64;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let mut source = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            for (i, pixel) in source.0.iter_mut().enumerate() {
                *pixel = (((i * 71 + 29) & 255) as u16).as_::<BD::Pixel>();
            }
            let source_component = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut source.0, STRIDE);
            let source = source_component.with_offset::<BD>();
            for (width, height, w_pad, h_pad) in
                [(4, 4, 0, 0), (8, 16, 1, 2), (16, 8, 2, 1), (32, 32, 1, 1)]
            {
                let mut expected = [0i16; SCRATCH_AC_TXTP_LEN];
                let mut actual = [0i16; SCRATCH_AC_TXTP_LEN];
                cfl_ac_rust::<BD>(
                    &mut expected,
                    source,
                    w_pad,
                    h_pad,
                    width,
                    height,
                    IS_SS_HOR,
                    IS_SS_VER,
                );
                unsafe {
                    cfl_ac_neon::<BD, IS_SS_HOR, IS_SS_VER>(
                        &mut actual,
                        source,
                        w_pad,
                        h_pad,
                        width,
                        height,
                    )
                };
                assert_eq!(&actual[..width * height], &expected[..width * height]);
            }
        }

        #[test]
        fn cfl_ac_neon_matches_scalar_8bpc() {
            cfl_ac_neon_matches_scalar::<BitDepth8, true, true>();
            cfl_ac_neon_matches_scalar::<BitDepth8, true, false>();
            cfl_ac_neon_matches_scalar::<BitDepth8, false, false>();
        }

        #[test]
        fn cfl_ac_neon_matches_scalar_16bpc() {
            cfl_ac_neon_matches_scalar::<BitDepth16, true, true>();
            cfl_ac_neon_matches_scalar::<BitDepth16, true, false>();
            cfl_ac_neon_matches_scalar::<BitDepth16, false, false>();
        }

        fn pal_pred_neon_matches_scalar<BD: BitDepth>() {
            const STRIDE: usize = 64;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let pal = core::array::from_fn(|i| (((i * 137 + 29) & 1023) as u16).as_::<BD::Pixel>());
            for width in [4usize, 8, 16, 32, 64] {
                let height = width;
                let idx: Vec<_> = (0..width * height / 2)
                    .map(|i| ((i & 7) | (((i * 5 + 3) & 7) << 4)) as u8)
                    .collect();
                let mut expected = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
                let mut actual = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
                let expected_component =
                    Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected.0, STRIDE);
                let actual_component =
                    Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual.0, STRIDE);
                pal_pred_rust::<BD>(
                    expected_component.with_offset::<BD>(),
                    &pal,
                    &idx,
                    width as c_int,
                    height as c_int,
                );
                unsafe {
                    pal_pred_neon::<BD>(
                        actual_component.with_offset::<BD>(),
                        &pal,
                        &idx,
                        width,
                        height,
                    )
                };
                assert!(actual.0 == expected.0, "width={width}");
            }
        }

        #[test]
        fn pal_pred_neon_matches_scalar_8bpc() {
            pal_pred_neon_matches_scalar::<BitDepth8>();
        }

        #[test]
        fn pal_pred_neon_matches_scalar_16bpc() {
            pal_pred_neon_matches_scalar::<BitDepth16>();
        }

        fn ipred_z1_neon_matches_scalar<BD: BitDepth>() {
            const STRIDE: usize = 64;
            const OFFSET: usize = 128;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let mut topleft = [0u16.as_::<BD::Pixel>(); SCRATCH_EDGE_LEN];
            for i in 0..64 {
                topleft[OFFSET + 1 + i] = (((i * 83 + 17) & 1023) as u16).as_::<BD::Pixel>();
                topleft[OFFSET - 1 - i] = (((i * 47 + 11) & 1023) as u16).as_::<BD::Pixel>();
            }
            let bitdepth_max = match BD::BPC {
                BPC::BPC8 => 255,
                BPC::BPC16 => 1023,
            };
            let bd = BD::from_c(bitdepth_max);
            let mut expected = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            let mut actual = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            let expected_component =
                Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected.0, STRIDE);
            let actual_component = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual.0, STRIDE);
            ipred_z1_rust(
                expected_component.with_offset::<BD>(),
                &topleft,
                OFFSET,
                32,
                32,
                30,
                32,
                32,
                bd,
            );
            unsafe {
                ipred_z1_neon(
                    actual_component.with_offset::<BD>(),
                    &topleft,
                    OFFSET,
                    32,
                    32,
                    30,
                    bd,
                )
            };
            assert!(actual.0 == expected.0);
        }

        #[test]
        fn ipred_z1_neon_matches_scalar_8bpc() {
            ipred_z1_neon_matches_scalar::<BitDepth8>();
        }

        #[test]
        fn ipred_z1_neon_matches_scalar_16bpc() {
            ipred_z1_neon_matches_scalar::<BitDepth16>();
        }

        fn ipred_z3_neon_matches_scalar<BD: BitDepth>() {
            const STRIDE: usize = 64;
            const OFFSET: usize = 128;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let mut topleft = [0u16.as_::<BD::Pixel>(); SCRATCH_EDGE_LEN];
            for i in 0..64 {
                topleft[OFFSET + 1 + i] = (((i * 83 + 17) & 1023) as u16).as_::<BD::Pixel>();
                topleft[OFFSET - 1 - i] = (((i * 47 + 11) & 1023) as u16).as_::<BD::Pixel>();
            }
            let bitdepth_max = match BD::BPC {
                BPC::BPC8 => 255,
                BPC::BPC16 => 1023,
            };
            let bd = BD::from_c(bitdepth_max);
            let mut expected = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            let mut actual = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            let expected_component =
                Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected.0, STRIDE);
            let actual_component = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual.0, STRIDE);
            ipred_z3_rust(
                expected_component.with_offset::<BD>(),
                &topleft,
                OFFSET,
                32,
                32,
                210,
                32,
                32,
                bd,
            );
            unsafe {
                ipred_z3_neon(
                    actual_component.with_offset::<BD>(),
                    &topleft,
                    OFFSET,
                    32,
                    32,
                    210,
                    bd,
                )
            };
            assert!(actual.0 == expected.0);
        }

        #[test]
        fn ipred_z3_neon_matches_scalar_8bpc() {
            ipred_z3_neon_matches_scalar::<BitDepth8>();
        }

        #[test]
        fn ipred_z3_neon_matches_scalar_16bpc() {
            ipred_z3_neon_matches_scalar::<BitDepth16>();
        }

        fn ipred_z2_neon_matches_scalar<BD: BitDepth>() {
            const STRIDE: usize = 64;
            const OFFSET: usize = 128;
            #[repr(align(64))]
            struct Aligned<T>(T);
            let mut topleft = [0u16.as_::<BD::Pixel>(); SCRATCH_EDGE_LEN];
            for i in 0..64 {
                topleft[OFFSET + 1 + i] = (((i * 83 + 17) & 1023) as u16).as_::<BD::Pixel>();
                topleft[OFFSET - 1 - i] = (((i * 47 + 11) & 1023) as u16).as_::<BD::Pixel>();
            }
            let bitdepth_max = match BD::BPC {
                BPC::BPC8 => 255,
                BPC::BPC16 => 1023,
            };
            let bd = BD::from_c(bitdepth_max);
            let mut expected = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            let mut actual = Aligned([0u16.as_::<BD::Pixel>(); STRIDE * STRIDE]);
            let expected_component =
                Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected.0, STRIDE);
            let actual_component = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual.0, STRIDE);
            ipred_z2_rust(
                expected_component.with_offset::<BD>(),
                &topleft,
                OFFSET,
                32,
                32,
                135,
                32,
                32,
                bd,
            );
            unsafe {
                ipred_z2_neon(
                    actual_component.with_offset::<BD>(),
                    &topleft,
                    OFFSET,
                    32,
                    32,
                    135,
                    32,
                    32,
                    bd,
                )
            };
            assert!(actual.0 == expected.0);
        }

        #[test]
        fn ipred_z2_neon_matches_scalar_8bpc() {
            ipred_z2_neon_matches_scalar::<BitDepth8>();
        }

        #[test]
        fn ipred_z2_neon_matches_scalar_16bpc() {
            ipred_z2_neon_matches_scalar::<BitDepth16>();
        }
    }
}

fn ipred_paeth_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tl: &[BD::Pixel; SCRATCH_EDGE_LEN],
    tl_off: usize,
    width: c_int,
    height: c_int,
) {
    let width = width as usize;
    let height = height as usize;

    let topleft = tl[tl_off].as_::<c_int>();
    for y in 0..height {
        let left = tl[tl_off - (y + 1)].as_::<c_int>();
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let top = tl[tl_off + 1 + x].as_::<c_int>();
            let base = left + top - topleft;
            let ldiff = (left - base).abs();
            let tdiff = (top - base).abs();
            let tldiff = (topleft - base).abs();

            dst[x] = (if ldiff <= tdiff && ldiff <= tldiff {
                left
            } else if tdiff <= tldiff {
                top
            } else {
                topleft
            })
            .as_::<BD::Pixel>();
        }
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_paeth_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    tl_ptr: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    _bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(tl_ptr, topleft_off) };
    ipred_paeth_rust::<BD>(dst, topleft, topleft_off, width, height)
}

fn ipred_smooth_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_off: usize,
    width: c_int,
    height: c_int,
) {
    let [width, height] = [width, height].map(|it| it as usize);

    let weights_hor = &dav1d_sm_weights.0[width..][..width];
    let weights_ver = &dav1d_sm_weights.0[height..][..height];
    let right = topleft[topleft_off + width].as_::<c_int>();
    let bottom = topleft[topleft_off - height].as_::<c_int>();

    for y in 0..height {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let pred = weights_ver[y] as c_int * topleft[topleft_off + 1 + x].as_::<c_int>()
                + (256 - weights_ver[y] as c_int) * bottom
                + weights_hor[x] as c_int * topleft[topleft_off - (1 + y)].as_::<c_int>()
                + (256 - weights_hor[x] as c_int) * right;
            dst[x] = (pred + 256 >> 9).as_::<BD::Pixel>();
        }
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_smooth_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    _bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    ipred_smooth_rust::<BD>(dst, topleft, topleft_off, width, height)
}

fn ipred_smooth_v_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_off: usize,
    width: c_int,
    height: c_int,
) {
    let [width, height] = [width, height].map(|it| it as usize);

    let weights_ver = &dav1d_sm_weights.0[height..][..height];
    let bottom = topleft[topleft_off - height].as_::<c_int>();

    for y in 0..height {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let pred = weights_ver[y] as c_int * topleft[topleft_off + 1 + x].as_::<c_int>()
                + (256 - weights_ver[y] as c_int) * bottom;
            dst[x] = (pred + 128 >> 8).as_::<BD::Pixel>();
        }
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_smooth_v_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    _bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    ipred_smooth_v_rust::<BD>(dst, topleft, topleft_off, width, height)
}

fn ipred_smooth_h_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_off: usize,
    width: c_int,
    height: c_int,
) {
    let [width, height] = [width, height].map(|it| it as usize);

    let weights_hor = &dav1d_sm_weights.0[width..][..width];
    let right = topleft[topleft_off + width].as_::<c_int>();

    for y in 0..height {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let pred = weights_hor[x] as c_int * topleft[topleft_off - (y + 1)].as_::<c_int>()
                + (256 - weights_hor[x] as c_int) * right;
            dst[x] = (pred + 128 >> 8).as_::<BD::Pixel>();
        }
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_smooth_h_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft: *const DynPixel,
    width: c_int,
    height: c_int,
    _a: c_int,
    _max_width: c_int,
    _max_height: c_int,
    _bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft, topleft_off) };
    ipred_smooth_h_rust::<BD>(dst, topleft, topleft_off, width, height)
}

#[inline(never)]
fn get_filter_strength(wh: c_int, angle: c_int, is_sm: bool) -> c_int {
    if is_sm {
        match (wh, angle) {
            (..=8, 64..) => 2,
            (..=8, 40..) => 1,
            (..=8, ..) => 0,
            (..=16, 48..) => 2,
            (..=16, 20..) => 1,
            (..=16, ..) => 0,
            (..=24, 4..) => 3,
            (..=24, ..) => 0,
            (.., _) => 3,
        }
    } else {
        match (wh, angle) {
            (..=8, 56..) => 1,
            (..=8, ..) => 0,
            (..=16, 40..) => 1,
            (..=16, ..) => 0,
            (..=24, 32..) => 3,
            (..=24, 16..) => 2,
            (..=24, 8..) => 1,
            (..=24, ..) => 0,
            (..=32, 32..) => 3,
            (..=32, 4..) => 2,
            (..=32, ..) => 1,
            (.., _) => 3,
        }
    }
}

#[inline(never)]
fn filter_edge<BD: BitDepth>(
    out: &mut [BD::Pixel],
    sz: c_int,
    lim_from: c_int,
    lim_to: c_int,
    r#in: &[BD::Pixel; SCRATCH_EDGE_LEN],
    in_off: usize,
    from: c_int,
    to: c_int,
    strength: c_int,
) {
    static KERNEL: [[u8; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];

    assert!(strength > 0);
    let mut i = 0;
    while i < cmp::min(sz, lim_from) {
        out[i as usize] = r#in[in_off + iclip(i, from, to - 1) as usize];
        i += 1;
    }
    while i < cmp::min(lim_to, sz) {
        let mut s = 0;
        for j in 0..5 {
            s += r#in[in_off.wrapping_add_signed(iclip(i - 2 + j, from, to - 1) as isize)]
                .as_::<c_int>()
                * KERNEL[(strength - 1) as usize][j as usize] as c_int;
        }
        out[i as usize] = (s + 8 >> 4).as_::<BD::Pixel>();
        i += 1;
    }
    while i < sz {
        out[i as usize] = r#in[in_off + iclip(i, from, to - 1) as usize];
        i += 1;
    }
}

#[inline]
fn get_upsample(wh: c_int, angle: c_int, is_sm: bool) -> bool {
    angle < 40 && wh <= (16 >> is_sm as u8)
}

#[inline(never)]
fn upsample_edge<BD: BitDepth>(
    out: &mut [BD::Pixel],
    hsz: c_int,
    r#in: &[BD::Pixel; SCRATCH_EDGE_LEN],
    in_off: usize,
    from: c_int,
    to: c_int,
    bd: BD,
) {
    static KERNEL: [i8; 4] = [-1, 9, 9, -1];
    for i in 0..hsz - 1 {
        out[(i * 2) as usize] = r#in[in_off + iclip(i, from, to - 1) as usize];
        let mut s = 0;
        for j in 0..4 {
            s += r#in[in_off.wrapping_add_signed(iclip(i + j - 1, from, to - 1) as isize)]
                .as_::<c_int>()
                * KERNEL[j as usize] as c_int;
        }
        out[(i * 2 + 1) as usize] =
            iclip(s + 8 >> 4, 0, bd.bitdepth_max().as_::<c_int>()).as_::<BD::Pixel>();
    }
    let i = hsz - 1;
    out[(i * 2) as usize] = r#in[in_off + iclip(i, from, to - 1) as usize];
}

fn ipred_z1_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_in_off: usize,
    width: c_int,
    height: c_int,
    mut angle: c_int,
    _max_width: c_int,
    _max_height: c_int,
    bd: BD,
) {
    let is_sm = (angle >> 9) & 1 != 0;
    let enable_intra_edge_filter = (angle >> 10) != 0;
    angle &= 511;
    assert!(angle < 90);
    let mut dx = dav1d_dr_intra_derivative[(angle >> 1) as usize] as c_int;
    let mut top_out = [0.into(); 64 + 64];
    let upsample_above = if enable_intra_edge_filter {
        get_upsample(width + height, 90 - angle, is_sm)
    } else {
        false
    };
    let (top, max_base_x) = if upsample_above {
        upsample_edge::<BD>(
            &mut top_out,
            width + height,
            topleft_in,
            topleft_in_off + 1,
            -1,
            width + cmp::min(width, height),
            bd,
        );
        dx <<= 1;

        (top_out.as_slice(), 2 * (width + height) - 2)
    } else {
        let filter_strength = if enable_intra_edge_filter {
            get_filter_strength(width + height, 90 - angle, is_sm)
        } else {
            0
        };
        if filter_strength != 0 {
            filter_edge::<BD>(
                &mut top_out,
                width + height,
                0,
                width + height,
                topleft_in,
                topleft_in_off + 1,
                -1,
                width + cmp::min(width, height),
                filter_strength,
            );
            (top_out.as_slice(), width + height - 1)
        } else {
            (
                &topleft_in[topleft_in_off + 1..],
                width + cmp::min(width, height) - 1,
            )
        }
    };
    let width = width as usize;
    let max_base_x = max_base_x as usize;
    let base_inc = 1 + upsample_above as usize;
    for y in 0..height {
        let xpos = (y + 1) * dx;
        let frac = xpos & 0x3e;

        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let base = (xpos >> 6) as usize + base_inc * x;
            if base < max_base_x {
                let v =
                    top[base].as_::<c_int>() * (64 - frac) + top[base + 1].as_::<c_int>() * frac;
                dst[x] = (v + 32 >> 6).as_::<BD::Pixel>();
            } else {
                BD::pixel_set(&mut dst[x..], top[max_base_x], width - x);
                break;
            }
        }
    }
}

fn ipred_z2_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_in_off: usize,
    width: c_int,
    height: c_int,
    mut angle: c_int,
    max_width: c_int,
    max_height: c_int,
    bd: BD,
) {
    let is_sm = (angle >> 9) & 1 != 0;
    let enable_intra_edge_filter = angle >> 10;
    angle &= 511;
    assert!(angle > 90 && angle < 180);
    let mut dy = dav1d_dr_intra_derivative[(angle - 90 >> 1) as usize] as c_int;
    let mut dx = dav1d_dr_intra_derivative[(180 - angle >> 1) as usize] as c_int;
    let upsample_left = if enable_intra_edge_filter != 0 {
        get_upsample(width + height, 180 - angle, is_sm)
    } else {
        false
    };
    let upsample_above = if enable_intra_edge_filter != 0 {
        get_upsample(width + height, angle - 90, is_sm)
    } else {
        false
    };
    let mut edge = [0.into(); 64 + 64 + 1];
    let topleft = 64;

    if upsample_above {
        upsample_edge::<BD>(
            &mut edge[topleft..],
            width + 1,
            topleft_in,
            topleft_in_off,
            0,
            width + 1,
            bd,
        );
        dx <<= 1;
    } else {
        let filter_strength = if enable_intra_edge_filter != 0 {
            get_filter_strength(width + height, angle - 90, is_sm)
        } else {
            0
        };
        if filter_strength != 0 {
            filter_edge::<BD>(
                &mut edge[topleft + 1..],
                width,
                0,
                max_width,
                topleft_in,
                topleft_in_off + 1,
                -1,
                width,
                filter_strength,
            );
        } else {
            let width = width as usize;
            BD::pixel_copy(
                &mut edge[topleft + 1..][..width],
                &topleft_in[topleft_in_off + 1..][..width],
                width,
            );
        }
    }
    if upsample_left {
        upsample_edge::<BD>(
            &mut edge[topleft - height as usize * 2..],
            height + 1,
            topleft_in,
            topleft_in_off - height as usize,
            0,
            height + 1,
            bd,
        );
        dy <<= 1;
    } else {
        let filter_strength_0 = if enable_intra_edge_filter != 0 {
            get_filter_strength(width + height, 180 - angle, is_sm)
        } else {
            0
        };
        if filter_strength_0 != 0 {
            filter_edge::<BD>(
                &mut edge[topleft - height as usize..],
                height,
                height - max_height,
                height,
                topleft_in,
                topleft_in_off - height as usize,
                0,
                height + 1,
                filter_strength_0,
            );
        } else {
            let height = height as usize;
            BD::pixel_copy(
                &mut edge[topleft - height..][..height],
                &topleft_in[topleft_in_off - height..][..height],
                height,
            );
        }
    }
    edge[topleft] = topleft_in[topleft_in_off];

    let base_inc_x = 1 + upsample_above as usize;
    let left = topleft - (1 + upsample_left as usize);
    let width = width as usize;
    for y in 0..height {
        let xpos = (1 + (upsample_above as c_int) << 6) - (dx * (y + 1));
        let base_x = xpos >> 6;
        let frac_x = xpos & 0x3e;

        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(width);
        for x in 0..width {
            let ypos = (y << 6 + upsample_left as c_int) - (dy * (x + 1) as c_int);
            let base_x = base_x + (base_inc_x * x) as c_int;
            let v = if base_x >= 0 {
                edge[topleft + base_x as usize].as_::<c_int>() * (64 - frac_x)
                    + edge[topleft + base_x as usize + 1].as_::<c_int>() * frac_x
            } else {
                let base_y = ypos >> 6;
                assert!(base_y >= -(1 + upsample_left as c_int));
                let frac_y = ypos & 0x3e;
                edge[left.wrapping_add_signed(-base_y as isize)].as_::<c_int>() * (64 - frac_y)
                    + edge[left.wrapping_add_signed(-(base_y + 1) as isize)].as_::<c_int>() * frac_y
            };
            dst[x] = (v + 32 >> 6).as_::<BD::Pixel>();
        }
    }
}

fn ipred_z3_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_in_off: usize,
    width: c_int,
    height: c_int,
    mut angle: c_int,
    _max_width: c_int,
    _max_height: c_int,
    bd: BD,
) {
    let is_sm = (angle >> 9) & 1 != 0;
    let enable_intra_edge_filter = angle >> 10;
    angle &= 511;
    assert!(angle > 180);
    let mut dy = dav1d_dr_intra_derivative[(270 - angle >> 1) as usize] as usize;
    let mut left_out = [0.into(); 64 + 64];
    let left;
    let left_off;
    let max_base_y;
    let upsample_left = if enable_intra_edge_filter != 0 {
        get_upsample(width + height, angle - 180, is_sm)
    } else {
        false
    };
    if upsample_left {
        upsample_edge::<BD>(
            &mut left_out,
            width + height,
            topleft_in,
            topleft_in_off - (width + height) as usize,
            cmp::max(width - height, 0),
            width + height + 1,
            bd,
        );
        left = left_out.as_slice();
        left_off = 2 * (width + height) as usize - 2;
        max_base_y = 2 * (width + height) - 2;
        dy <<= 1;
    } else {
        let filter_strength = if enable_intra_edge_filter != 0 {
            get_filter_strength(width + height, angle - 180, is_sm)
        } else {
            0
        };

        if filter_strength != 0 {
            filter_edge::<BD>(
                &mut left_out,
                width + height,
                0,
                width + height,
                topleft_in,
                topleft_in_off - (width + height) as usize,
                cmp::max(width - height, 0),
                width + height + 1,
                filter_strength,
            );
            left = left_out.as_slice();
            left_off = (width + height - 1) as usize;
            max_base_y = width + height - 1;
        } else {
            left = topleft_in.as_slice();
            left_off = topleft_in_off - 1;
            max_base_y = height + cmp::min(width, height) - 1;
        }
    }
    let base_inc = 1 + upsample_left as usize;
    let width = width as usize;
    let height = height as usize;
    let max_base_y = max_base_y as usize;
    for x in 0..width {
        let ypos = dy * (x + 1);
        let frac = (ypos & 0x3e) as i32;

        for y in 0..height {
            let base = (ypos >> 6) + base_inc * y;
            if base < max_base_y {
                let v = left[left_off - base].as_::<i32>() * (64 - frac)
                    + left[left_off - (base + 1)].as_::<i32>() * frac;
                *(dst + y as isize * dst.pixel_stride::<BD>() + x).index_mut::<BD>() =
                    (v + 32 >> 6).as_::<BD::Pixel>();
            } else {
                for y in y..height {
                    *(dst + y as isize * dst.pixel_stride::<BD>() + x).index_mut::<BD>() =
                        left[left_off - max_base_y];
                }
                break;
            }
        }
    }
}

/// # Safety
///
/// Must be called by [`angular_ipred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn ipred_z_c_erased<BD: BitDepth, const Z: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft_in: *const DynPixel,
    width: c_int,
    height: c_int,
    angle: c_int,
    max_width: c_int,
    max_height: c_int,
    bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
    let bd = BD::from_c(bitdepth_max);
    [ipred_z1_rust, ipred_z2_rust, ipred_z3_rust][Z - 1](
        dst,
        topleft_in,
        topleft_off,
        width,
        height,
        angle,
        max_width,
        max_height,
        bd,
    )
}

fn ipred_filter_rust<BD: BitDepth>(
    mut dst: Rav1dPictureDataComponentOffset,
    topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
    topleft_off: usize,
    width: c_int,
    height: c_int,
    filt_idx: c_int,
    _max_width: c_int,
    _max_height: c_int,
    bd: BD,
) {
    let width = width as usize / 4 * 4; // To elide bounds checks.
    let height = height as usize;
    let filt_idx = filt_idx as usize;
    let stride = dst.pixel_stride::<BD>();
    let filt_idx = filt_idx & 511;

    let filter = &dav1d_filter_intra_taps[filt_idx];
    let mut top = &topleft_in[topleft_off + 1..][..width];
    let mut top_guard;
    for y in (0..height).step_by(2) {
        let topleft_off = topleft_off - y;
        let mut topleft = topleft_in[topleft_off];
        for x in (0..width).step_by(4) {
            let p0 = topleft;
            let [p1, p2, p3, p4] = top[x..][..4].try_into().unwrap();
            let p5;
            let p6;
            if x == 0 {
                let left = &topleft_in[topleft_off - 1 - 1..][..2];
                p5 = left[1];
                p6 = left[0];
            } else {
                let left = dst + (x - 1);
                p5 = *left.index::<BD>();
                p6 = *(left + stride).index::<BD>();
            }
            let p = [p0, p1, p2, p3, p4, p5, p6].map(|p| p.as_::<i32>());
            let mut ptr = dst + x;
            let mut flt_ptr = filter.0.as_slice();

            for _yy in 0..2 {
                let ptr_slice = &mut *ptr.slice_mut::<BD>(4);
                for xx in ptr_slice {
                    let acc = filter_fn(flt_ptr, p);
                    *xx = bd.iclip_pixel(acc + 8 >> 4);
                    flt_ptr = &flt_ptr[FLT_INCR..];
                }
                ptr += stride;
            }
            topleft = p4;
        }
        dst += stride;
        top_guard = dst.slice::<BD>(width);
        top = &*top_guard;
        dst += stride;
    }
}

unsafe extern "C" fn ipred_filter_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    topleft_in: *const DynPixel,
    width: c_int,
    height: c_int,
    filt_idx: c_int,
    max_width: c_int,
    max_height: c_int,
    bitdepth_max: c_int,
    topleft_off: usize,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `angular_ipred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn angular_ipred::Fn::call` makes `topleft` `topleft_off` from the beginning of the array.
    let topleft = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
    let bd = BD::from_c(bitdepth_max);
    ipred_filter_rust(
        dst,
        topleft,
        topleft_off,
        width,
        height,
        filt_idx,
        max_width,
        max_height,
        bd,
    )
}

#[inline(never)]
fn cfl_ac_rust<BD: BitDepth>(
    ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
    y_src: Rav1dPictureDataComponentOffset,
    w_pad: c_int,
    h_pad: c_int,
    width: usize,
    height: usize,
    is_ss_hor: bool,
    is_ss_ver: bool,
) {
    let ac = &mut ac[..width * height];
    let [w_pad, h_pad] = [w_pad, h_pad].map(|pad| usize::try_from(pad).unwrap() * 4);
    assert!(w_pad < width);
    assert!(h_pad < height);
    let [ss_hor, ss_ver] = [is_ss_hor, is_ss_ver].map(|is_ss| is_ss as u8);
    let y_pxstride = y_src.pixel_stride::<BD>();

    for y in 0..height - h_pad {
        let y_src = y_src + (y as isize * y_pxstride << ss_ver);
        let aci = y * width;
        let y_src = |i: isize| (*(y_src + i).index::<BD>()).as_::<i32>();
        for x in 0..width - w_pad {
            let sx = (x << ss_hor) as isize;
            let mut ac_sum = y_src(sx);
            if is_ss_hor {
                ac_sum += y_src(sx + 1);
            }
            if is_ss_ver {
                ac_sum += y_src(sx + y_pxstride);
                if is_ss_hor {
                    ac_sum += y_src(sx + y_pxstride + 1);
                }
            }
            ac[aci + x] = (ac_sum << 1 + !is_ss_ver as u8 + !is_ss_hor as u8) as i16;
        }
        for x in width - w_pad..width {
            ac[aci + x] = ac[aci + x - 1];
        }
    }
    for y in height - h_pad..height {
        let aci = y * width;
        let (src, dst) = ac.split_at_mut(aci);
        dst[..width].copy_from_slice(&src[src.len() - width..]);
    }

    let log2sz = width.trailing_zeros() + height.trailing_zeros();
    let mut sum = 1 << log2sz >> 1;
    for y in 0..height {
        let aci = y * width;
        for x in 0..width {
            sum += ac[aci + x] as i32;
        }
    }
    let sum = (sum >> log2sz) as i16;

    // subtract DC
    for y in 0..height {
        let aci = y * width;
        for x in 0..width {
            ac[aci + x] -= sum;
        }
    }
}

/// # Safety
///
/// Must be called by [`cfl_ac::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn cfl_ac_c_erased<BD: BitDepth, const IS_SS_HOR: bool, const IS_SS_VER: bool>(
    ac: &mut [i16; SCRATCH_AC_TXTP_LEN],
    _y_ptr: *const DynPixel,
    _stride: ptrdiff_t,
    w_pad: c_int,
    h_pad: c_int,
    cw: c_int,
    ch: c_int,
    y: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cfl_ac::Fn::call`.
    let y = unsafe { FFISafe::from_with_offset(y) };
    let cw = cw as usize;
    let ch = ch as usize;
    cfl_ac_rust::<BD>(ac, y, w_pad, h_pad, cw, ch, IS_SS_HOR, IS_SS_VER);
}

fn pal_pred_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    pal: &[BD::Pixel; 8],
    idx: &[u8],
    w: c_int,
    h: c_int,
) {
    let w = w as usize;
    let h = h as usize;
    let idx = &idx[..w * h / 2];

    let mut j = 0;
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        for x in (0..w).step_by(2) {
            let i = idx[j];
            j += 1;
            assert!((i & 0x88) == 0);
            let dst = &mut *(dst + x).slice_mut::<BD>(2);
            dst[0] = pal[(i & 7) as usize];
            dst[1] = pal[(i >> 4) as usize];
        }
    }
}

/// # Safety
///
/// Must be called by [`pal_pred::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn pal_pred_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    pal: *const [DynPixel; 8],
    idx: *const u8,
    w: c_int,
    h: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `FFISafe::new(dst)` in `pal_pred::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Undoing dyn cast in `pal_pred::Fn::call`.
    let pal = unsafe { &*pal.cast() };
    // SAFETY: Length sliced in `pal_pred::Fn::call`.
    let idx = unsafe { slice::from_raw_parts(idx, (w * h) as usize / 2) };
    pal_pred_rust::<BD>(dst, pal, idx, w, h)
}

#[cfg(all(feature = "asm", target_arch = "aarch64"))]
mod neon {
    use to_method::To;

    use super::*;
    #[cfg(feature = "bitdepth_16")]
    use crate::include::common::bitdepth::BitDepth16;
    #[cfg(feature = "bitdepth_8")]
    use crate::include::common::bitdepth::BitDepth8;

    wrap_fn_ptr!(unsafe extern "C" fn z13_fill(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        topleft: *const DynPixel,
        width: c_int,
        height: c_int,
        dxy: c_int,
        max_base_xy: c_int,
    ) -> ());

    impl z13_fill::Fn {
        pub fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            stride: ptrdiff_t,
            topleft: &[BD::Pixel],
            width: c_int,
            height: c_int,
            dxy: c_int,
            max_base_xy: c_int,
        ) {
            let dst = dst.cast();
            let topleft = topleft.as_ptr().cast();
            // SAFETY: We're assuming the asm is actually correct and safe.
            unsafe { self.get()(dst, stride, topleft, width, height, dxy, max_base_xy) }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn z2_fill(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        top: *const DynPixel,
        left: *const DynPixel,
        width: c_int,
        height: c_int,
        dx: c_int,
        dy: c_int,
    ) -> ());

    impl z2_fill::Fn {
        pub fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            stride: ptrdiff_t,
            top: &[BD::Pixel],
            left: &[BD::Pixel],
            width: c_int,
            height: c_int,
            dx: c_int,
            dy: c_int,
        ) {
            let dst = dst.cast();
            let top = top.as_ptr().cast();
            let left = left.as_ptr().cast();
            // SAFETY: We're assuming the asm is actually correct and safe.
            unsafe { self.get()(dst, stride, top, left, width, height, dx, dy) }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn z1_upsample_edge(
        out: *mut DynPixel,
        hsz: c_int,
        in_0: *const DynPixel,
        end: c_int,
        _bitdepth_max: c_int,
    ) -> ());

    impl z1_upsample_edge::Fn {
        pub fn call<BD: BitDepth>(
            &self,
            out: &mut [BD::Pixel],
            hsz: c_int,
            in_0: &[BD::Pixel],
            end: c_int,
            bd: BD,
        ) {
            let out = out.as_mut_ptr().cast();
            let in_0 = in_0.as_ptr().cast();
            let bd = bd.into_c();
            // SAFETY: We're assuming the asm is actually correct and safe.
            unsafe { self.get()(out, hsz, in_0, end, bd) }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn z1_filter_edge(
        out: *mut DynPixel,
        sz: c_int,
        in_0: *const DynPixel,
        end: c_int,
        strength: c_int,
    ) -> ());

    impl z1_filter_edge::Fn {
        pub fn call<BD: BitDepth>(
            &self,
            out: &mut [BD::Pixel],
            sz: c_int,
            in_0: &[BD::Pixel],
            end: c_int,
            strength: c_int,
        ) {
            let out = out.as_mut_ptr().cast();
            let in_0 = in_0.as_ptr().cast();
            // SAFETY: We're assuming the asm is actually correct and safe.
            unsafe { self.get()(out, sz, in_0, end, strength) }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn z2_upsample_edge(
        out: *mut DynPixel,
        hsz: c_int,
        in_0: *const DynPixel,
        _bitdepth_max: c_int,
    ) -> ());

    impl z2_upsample_edge::Fn {
        pub fn call<BD: BitDepth>(
            &self,
            out: &mut [BD::Pixel],
            hsz: c_int,
            in_0: &[BD::Pixel],
            bd: BD,
        ) {
            let out = out.as_mut_ptr().cast();
            let in_0 = in_0.as_ptr().cast();
            let bd = bd.into_c();
            // SAFETY: We're assuming the asm is actually correct and safe.
            unsafe { self.get()(out, hsz, in_0, bd) }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn reverse(
        dst: *mut DynPixel,
        src: *const DynPixel,
        n: c_int,
    ) -> ());

    impl reverse::Fn {
        pub fn call<BD: BitDepth>(&self, dst: &mut [BD::Pixel], src: &[BD::Pixel], n: c_int) {
            let dst = dst.as_mut_ptr().cast();
            let src = src.as_ptr().cast();
            // SAFETY: We're assuming the asm is actually correct and safe.
            unsafe { self.get()(dst, src, n) }
        }
    }

    fn rav1d_ipred_pixel_set_neon<BD: BitDepth>(out: &mut [BD::Pixel], px: BD::Pixel, n: c_int) {
        // `pixel_set` takes a `px: BD::Pixel`.
        // Since it's not behind a ptr, we can't make it a `DynPixel`
        // and call it uniformly with `bd_fn!`.

        extern "C" {
            #[cfg(feature = "bitdepth_8")]
            fn dav1d_ipred_pixel_set_8bpc_neon(
                out: *mut DynPixel,
                px: <BitDepth8 as BitDepth>::Pixel,
                n: c_int,
            );

            #[cfg(feature = "bitdepth_16")]
            fn dav1d_ipred_pixel_set_16bpc_neon(
                out: *mut DynPixel,
                px: <BitDepth16 as BitDepth>::Pixel,
                n: c_int,
            );
        }

        let out = out.as_mut_ptr().cast();
        match BD::BPC {
            BPC::BPC8 => {
                // Really a no-op cast, but it's difficult to do it properly with generics.
                let px = px.to::<u16>() as <BitDepth8 as BitDepth>::Pixel;
                // SAFETY: We're assuming the asm is actually correct and safe.
                unsafe { dav1d_ipred_pixel_set_8bpc_neon(out, px, n) }
            }
            BPC::BPC16 => {
                let px = px.into();
                // SAFETY: We're assuming the asm is actually correct and safe.
                unsafe { dav1d_ipred_pixel_set_16bpc_neon(out, px, n) }
            }
        }
    }

    fn ipred_z1_neon<BD: BitDepth>(
        dst: *mut BD::Pixel,
        stride: ptrdiff_t,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bd: BD,
    ) {
        let topleft_in = &topleft_in[topleft_off..];
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        let mut dx = dav1d_dr_intra_derivative[(angle >> 1) as usize] as c_int;
        const TOP_OUT_SIZE: usize = 64 + 64 + (64 + 15) * 2 + 16;
        let mut top_out = [0.into(); TOP_OUT_SIZE];
        let max_base_x;
        let upsample_above = if enable_intra_edge_filter != 0 {
            get_upsample(width + height, 90 - angle, is_sm)
        } else {
            false
        };
        if upsample_above {
            bd_fn!(z1_upsample_edge::decl_fn, BD, ipred_z1_upsample_edge, neon).call(
                &mut top_out,
                width + height,
                topleft_in,
                width + cmp::min(width, height),
                bd,
            );
            max_base_x = 2 * (width + height) - 2;
            dx <<= 1;
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, 90 - angle, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                bd_fn!(z1_filter_edge::decl_fn, BD, ipred_z1_filter_edge, neon).call::<BD>(
                    &mut top_out,
                    width + height,
                    topleft_in,
                    width + cmp::min(width, height),
                    filter_strength,
                );
                max_base_x = width + height - 1;
            } else {
                max_base_x = width + cmp::min(width, height) - 1;
                let len = max_base_x as usize + 1;
                top_out[..len].copy_from_slice(&topleft_in[1..][..len]);
            }
        }
        let base_inc = 1 + upsample_above as c_int;
        let pad_pixels = width + 15;
        let px = top_out[max_base_x as usize];
        rav1d_ipred_pixel_set_neon::<BD>(
            &mut top_out[max_base_x as usize + 1..],
            px,
            pad_pixels * base_inc,
        );
        if upsample_above {
            bd_fn!(z13_fill::decl_fn, BD, ipred_z1_fill2, neon)
                .call::<BD>(dst, stride, &top_out, width, height, dx, max_base_x);
        } else {
            bd_fn!(z13_fill::decl_fn, BD, ipred_z1_fill1, neon)
                .call::<BD>(dst, stride, &top_out, width, height, dx, max_base_x);
        };
    }

    fn ipred_z2_neon<BD: BitDepth>(
        dst: *mut BD::Pixel,
        stride: ptrdiff_t,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bd: BD,
    ) {
        let topleft_in = &topleft_in[topleft_off..];
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        assert!(angle > 90 && angle < 180);
        let mut dy = dav1d_dr_intra_derivative[((angle - 90) >> 1) as usize] as c_int;
        let mut dx = dav1d_dr_intra_derivative[((180 - angle) >> 1) as usize] as c_int;
        let mut buf = [0.to::<BD::Pixel>(); 3 * (64 + 1)]; // NOTE: C code doesn't initialize

        // The asm can underread below the start of top[] and left[]; to avoid
        // surprising behaviour, make sure this is within the allocated stack space.
        let left_offset = 2 * (64 + 1);
        let top_offset = 1 * (64 + 1);
        let flipped_offset = 0 * (64 + 1);

        let upsample_left = if enable_intra_edge_filter != 0 {
            get_upsample(width + height, 180 - angle, is_sm)
        } else {
            false
        };
        let upsample_above = if enable_intra_edge_filter != 0 {
            get_upsample(width + height, angle - 90, is_sm)
        } else {
            false
        };

        if upsample_above {
            bd_fn!(z2_upsample_edge::decl_fn, BD, ipred_z2_upsample_edge, neon).call(
                &mut buf[top_offset..],
                width,
                topleft_in,
                bd,
            );
            dx <<= 1;
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, angle - 90, is_sm)
            } else {
                0
            };

            if filter_strength != 0 {
                bd_fn!(z1_filter_edge::decl_fn, BD, ipred_z1_filter_edge, neon).call::<BD>(
                    &mut buf[1 + top_offset..],
                    cmp::min(max_width, width),
                    topleft_in,
                    width,
                    filter_strength,
                );

                if max_width < width {
                    let len = (width - max_width) as usize;
                    buf[top_offset + 1 + max_width as usize..][..len]
                        .copy_from_slice(&topleft_in[1 + max_width as usize..][..len]);
                }
            } else {
                BD::pixel_copy(
                    &mut buf[1 + top_offset..],
                    &topleft_in[1..][..width as usize],
                    width as usize,
                );
            }
        }

        if upsample_left {
            buf[flipped_offset] = topleft_in[0];
            bd_fn!(reverse::decl_fn, BD, ipred_reverse, neon).call::<BD>(
                &mut buf[1 + flipped_offset..],
                topleft_in,
                height,
            );
            let (src, dst) = buf.split_at_mut(left_offset);
            bd_fn!(z2_upsample_edge::decl_fn, BD, ipred_z2_upsample_edge, neon).call(
                dst,
                height,
                &src[flipped_offset..],
                bd,
            );
            dy <<= 1;
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, 180 - angle, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                buf[flipped_offset] = topleft_in[0];
                bd_fn!(reverse::decl_fn, BD, ipred_reverse, neon).call::<BD>(
                    &mut buf[1 + flipped_offset..],
                    topleft_in,
                    height,
                );
                let (src, dst) = buf.split_at_mut(1 + left_offset);
                bd_fn!(z1_filter_edge::decl_fn, BD, ipred_z1_filter_edge, neon).call::<BD>(
                    dst,
                    cmp::min(max_height, height),
                    &src[flipped_offset..],
                    height,
                    filter_strength,
                );
                if max_height < height {
                    let len = (height - max_height) as usize;
                    let (src, dst) = buf[1 + max_height as usize..].split_at_mut(left_offset);
                    dst[..len].copy_from_slice(&src[flipped_offset..][..len]);
                }
            } else {
                bd_fn!(reverse::decl_fn, BD, ipred_reverse, neon).call::<BD>(
                    &mut buf[left_offset + 1..],
                    topleft_in,
                    height,
                );
            }
        }
        buf[top_offset] = topleft_in[0];
        buf[left_offset] = topleft_in[0];

        assert!(!(upsample_above && upsample_left));

        if !upsample_above && !upsample_left {
            bd_fn!(z2_fill::decl_fn, BD, ipred_z2_fill1, neon).call::<BD>(
                dst,
                stride,
                &buf[top_offset..],
                &buf[left_offset..],
                width,
                height,
                dx,
                dy,
            );
        } else if upsample_above {
            bd_fn!(z2_fill::decl_fn, BD, ipred_z2_fill2, neon).call::<BD>(
                dst,
                stride,
                &buf[top_offset..],
                &buf[left_offset..],
                width,
                height,
                dx,
                dy,
            );
        } else {
            bd_fn!(z2_fill::decl_fn, BD, ipred_z2_fill3, neon).call::<BD>(
                dst,
                stride,
                &buf[top_offset..],
                &buf[left_offset..],
                width,
                height,
                dx,
                dy,
            );
        };
    }

    fn ipred_z3_neon<BD: BitDepth>(
        dst: *mut BD::Pixel,
        stride: ptrdiff_t,
        topleft_in: &[BD::Pixel; SCRATCH_EDGE_LEN],
        topleft_off: usize,
        width: c_int,
        height: c_int,
        mut angle: c_int,
        _max_width: c_int,
        _max_height: c_int,
        bd: BD,
    ) {
        let topleft_in = &topleft_in[topleft_off..];
        let is_sm = (angle >> 9) & 1 != 0;
        let enable_intra_edge_filter = angle >> 10;
        angle &= 511;
        assert!(angle > 180);
        let mut dy = dav1d_dr_intra_derivative[(270 - angle >> 1) as usize] as c_int;
        let mut flipped = [0.into(); 64 + 64 + 16];
        let mut left_out = [0.into(); 64 + 64 + (64 + 15) * 2];
        let max_base_y;
        let upsample_left = if enable_intra_edge_filter != 0 {
            get_upsample(width + height, angle - 180, is_sm)
        } else {
            false
        };
        if upsample_left {
            flipped[0] = topleft_in[0];
            bd_fn!(reverse::decl_fn, BD, ipred_reverse, neon).call::<BD>(
                &mut flipped[1..],
                topleft_in,
                height + cmp::max(width, height),
            );
            bd_fn!(z1_upsample_edge::decl_fn, BD, ipred_z1_upsample_edge, neon).call(
                &mut left_out,
                width + height,
                &flipped,
                height + cmp::min(width, height),
                bd,
            );
            max_base_y = 2 * (width + height) - 2;
            dy <<= 1;
        } else {
            let filter_strength = if enable_intra_edge_filter != 0 {
                get_filter_strength(width + height, angle - 180, is_sm)
            } else {
                0
            };
            if filter_strength != 0 {
                flipped[0] = topleft_in[0];
                bd_fn!(reverse::decl_fn, BD, ipred_reverse, neon).call::<BD>(
                    &mut flipped[1..],
                    topleft_in,
                    height + cmp::max(width, height),
                );
                bd_fn!(z1_filter_edge::decl_fn, BD, ipred_z1_filter_edge, neon).call::<BD>(
                    &mut left_out,
                    width + height,
                    &flipped,
                    height + cmp::min(width, height),
                    filter_strength,
                );
                max_base_y = width + height - 1;
            } else {
                bd_fn!(reverse::decl_fn, BD, ipred_reverse, neon).call::<BD>(
                    &mut left_out,
                    topleft_in,
                    height + cmp::min(width, height),
                );
                max_base_y = height + cmp::min(width, height) - 1;
            }
        }
        let base_inc = 1 + upsample_left as c_int;
        let pad_pixels = cmp::max(64 - max_base_y - 1, height + 15);
        let px = left_out[max_base_y as usize];
        rav1d_ipred_pixel_set_neon::<BD>(
            &mut left_out[max_base_y as usize + 1..],
            px,
            pad_pixels * base_inc,
        );
        if upsample_left {
            bd_fn!(z13_fill::decl_fn, BD, ipred_z3_fill2, neon)
                .call::<BD>(dst, stride, &left_out, width, height, dy, max_base_y);
        } else {
            bd_fn!(z13_fill::decl_fn, BD, ipred_z3_fill1, neon)
                .call::<BD>(dst, stride, &left_out, width, height, dy, max_base_y);
        };
    }

    /// # Safety
    ///
    /// Must be called from [`angular_ipred::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn ipred_z_neon_erased<BD: BitDepth, const Z: usize>(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        topleft_in: *const DynPixel,
        width: c_int,
        height: c_int,
        angle: c_int,
        max_width: c_int,
        max_height: c_int,
        bitdepth_max: c_int,
        topleft_off: usize,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = dst.cast();
        // SAFETY: Reconstructed from args passed by `angular_ipred::Fn::call`.
        let topleft_in = unsafe { reconstruct_topleft::<BD>(topleft_in, topleft_off) };
        let bd = BD::from_c(bitdepth_max);
        [ipred_z1_neon, ipred_z2_neon, ipred_z3_neon][Z - 1](
            dst,
            stride,
            topleft_in,
            topleft_off,
            width,
            height,
            angle,
            max_width,
            max_height,
            bd,
        )
    }
}

impl Rav1dIntraPredDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        Self {
            intra_pred: {
                let mut a = [DefaultValue::DEFAULT; N_IMPL_INTRA_PRED_MODES];
                a[DC_PRED as usize] =
                    angular_ipred::Fn::new(ipred_dc_c_erased::<BD, { DcGen::TopLeft as u8 }>);
                a[DC_128_PRED as usize] = angular_ipred::Fn::new(ipred_dc_128_c_erased::<BD>);
                a[TOP_DC_PRED as usize] =
                    angular_ipred::Fn::new(ipred_dc_c_erased::<BD, { DcGen::Top as u8 }>);
                a[LEFT_DC_PRED as usize] =
                    angular_ipred::Fn::new(ipred_dc_c_erased::<BD, { DcGen::Left as u8 }>);
                a[HOR_PRED as usize] = angular_ipred::Fn::new(ipred_h_c_erased::<BD>);
                a[VERT_PRED as usize] = angular_ipred::Fn::new(ipred_v_c_erased::<BD>);
                a[PAETH_PRED as usize] = angular_ipred::Fn::new(ipred_paeth_c_erased::<BD>);
                a[SMOOTH_PRED as usize] = angular_ipred::Fn::new(ipred_smooth_c_erased::<BD>);
                a[SMOOTH_V_PRED as usize] = angular_ipred::Fn::new(ipred_smooth_v_c_erased::<BD>);
                a[SMOOTH_H_PRED as usize] = angular_ipred::Fn::new(ipred_smooth_h_c_erased::<BD>);
                a[Z1_PRED as usize] = angular_ipred::Fn::new(ipred_z_c_erased::<BD, 1>);
                a[Z2_PRED as usize] = angular_ipred::Fn::new(ipred_z_c_erased::<BD, 2>);
                a[Z3_PRED as usize] = angular_ipred::Fn::new(ipred_z_c_erased::<BD, 3>);
                a[FILTER_PRED as usize] = angular_ipred::Fn::new(ipred_filter_c_erased::<BD>);
                a
            },
            cfl_ac: enum_map!(Rav1dPixelLayoutSubSampled => cfl_ac::Fn; match key {
                I420 => cfl_ac::Fn::new(cfl_ac_c_erased::<BD, true, true>),
                I422 => cfl_ac::Fn::new(cfl_ac_c_erased::<BD, true, false>),
                I444 => cfl_ac::Fn::new(cfl_ac_c_erased::<BD, false, false>),
            }),
            cfl_pred: {
                // Not all elements are initialized with fns,
                // so we default initialize first so that there is no uninitialized memory.
                // The defaults just call `unimplemented!()`,
                // which shouldn't slow down the other code paths at all.
                let mut a = [DefaultValue::DEFAULT; 6];
                a[DC_PRED as usize] =
                    cfl_pred::Fn::new(ipred_cfl_c_erased::<BD, { DcGen::TopLeft as u8 }>);
                a[DC_128_PRED as usize] = cfl_pred::Fn::new(ipred_cfl_128_c_erased::<BD>);
                a[TOP_DC_PRED as usize] =
                    cfl_pred::Fn::new(ipred_cfl_c_erased::<BD, { DcGen::Top as u8 }>);
                a[LEFT_DC_PRED as usize] =
                    cfl_pred::Fn::new(ipred_cfl_c_erased::<BD, { DcGen::Left as u8 }>);
                a
            },
            pal_pred: pal_pred::Fn::new(pal_pred_c_erased::<BD>),
        }
    }

    #[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
    #[allow(dead_code)]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.intra_pred[DC_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_dc, ssse3);
        self.intra_pred[DC_128_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_128, ssse3);
        self.intra_pred[TOP_DC_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_top, ssse3);
        self.intra_pred[LEFT_DC_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_left, ssse3);
        self.intra_pred[HOR_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_h, ssse3);
        self.intra_pred[VERT_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_v, ssse3);
        self.intra_pred[PAETH_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_paeth, ssse3);
        self.intra_pred[SMOOTH_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth, ssse3);
        self.intra_pred[SMOOTH_H_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_h, ssse3);
        self.intra_pred[SMOOTH_V_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_v, ssse3);
        self.intra_pred[Z1_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_z1, ssse3);
        self.intra_pred[Z2_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_z2, ssse3);
        self.intra_pred[Z3_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_z3, ssse3);
        self.intra_pred[FILTER_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_filter, ssse3);

        self.cfl_pred[DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl, ssse3);
        self.cfl_pred[DC_128_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_128, ssse3);
        self.cfl_pred[TOP_DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_top, ssse3);
        self.cfl_pred[LEFT_DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_left, ssse3);

        self.cfl_ac = enum_map!(Rav1dPixelLayoutSubSampled => cfl_ac::Fn; match key {
            I420 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_420, ssse3),
            I422 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_422, ssse3),
            I444 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_444, ssse3),
        });

        self.pal_pred = bd_fn!(pal_pred::decl_fn, BD, pal_pred, ssse3);

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.intra_pred[DC_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_dc, avx2);
            self.intra_pred[DC_128_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_128, avx2);
            self.intra_pred[TOP_DC_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_top, avx2);
            self.intra_pred[LEFT_DC_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_left, avx2);
            self.intra_pred[HOR_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_h, avx2);
            self.intra_pred[VERT_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_v, avx2);
            self.intra_pred[PAETH_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_paeth, avx2);
            self.intra_pred[SMOOTH_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth, avx2);
            self.intra_pred[SMOOTH_H_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_h, avx2);
            self.intra_pred[SMOOTH_V_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_v, avx2);
            self.intra_pred[Z1_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_z1, avx2);
            self.intra_pred[Z2_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_z2, avx2);
            self.intra_pred[Z3_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_z3, avx2);
            self.intra_pred[FILTER_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_filter, avx2);

            self.cfl_pred[DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl, avx2);
            self.cfl_pred[DC_128_PRED as usize] =
                bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_128, avx2);
            self.cfl_pred[TOP_DC_PRED as usize] =
                bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_top, avx2);
            self.cfl_pred[LEFT_DC_PRED as usize] =
                bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_left, avx2);

            self.cfl_ac = enum_map!(Rav1dPixelLayoutSubSampled => cfl_ac::Fn; match key {
                I420 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_420, avx2),
                I422 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_422, avx2),
                I444 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_444, avx2),
            });

            self.pal_pred = bd_fn!(pal_pred::decl_fn, BD, pal_pred, avx2);

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            if let BPC::BPC8 = BD::BPC {
                self.intra_pred[DC_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_dc, avx512icl);
                self.intra_pred[DC_128_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_dc_128, avx512icl);
                self.intra_pred[TOP_DC_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_dc_top, avx512icl);
                self.intra_pred[LEFT_DC_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_dc_left, avx512icl);
                self.intra_pred[HOR_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_h, avx512icl);
                self.intra_pred[VERT_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_v, avx512icl);
                self.intra_pred[Z2_PRED as usize] =
                    bpc_fn!(angular_ipred::decl_fn, 8 bpc, ipred_z2, avx512icl);
            }

            self.intra_pred[PAETH_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_paeth, avx512icl);
            self.intra_pred[SMOOTH_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth, avx512icl);
            self.intra_pred[SMOOTH_H_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_h, avx512icl);
            self.intra_pred[SMOOTH_V_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_v, avx512icl);
            self.intra_pred[Z1_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_z1, avx512icl);
            self.intra_pred[Z2_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_z2, avx512icl);
            self.intra_pred[Z3_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_z3, avx512icl);
            self.intra_pred[FILTER_PRED as usize] =
                bd_fn!(angular_ipred::decl_fn, BD, ipred_filter, avx512icl);

            self.pal_pred = bd_fn!(pal_pred::decl_fn, BD, pal_pred, avx512icl);
        }

        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.intra_pred[DC_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_dc, neon);
        self.intra_pred[DC_128_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_128, neon);
        self.intra_pred[TOP_DC_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_top, neon);
        self.intra_pred[LEFT_DC_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_dc_left, neon);
        self.intra_pred[HOR_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_h, neon);
        self.intra_pred[VERT_PRED as usize] = bd_fn!(angular_ipred::decl_fn, BD, ipred_v, neon);
        self.intra_pred[PAETH_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_paeth, neon);
        self.intra_pred[SMOOTH_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth, neon);
        self.intra_pred[SMOOTH_V_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_v, neon);
        self.intra_pred[SMOOTH_H_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_smooth_h, neon);
        #[cfg(target_arch = "aarch64")]
        {
            use self::neon::ipred_z_neon_erased;

            self.intra_pred[Z1_PRED as usize] =
                angular_ipred::Fn::new(ipred_z_neon_erased::<BD, 1>);
            self.intra_pred[Z2_PRED as usize] =
                angular_ipred::Fn::new(ipred_z_neon_erased::<BD, 2>);
            self.intra_pred[Z3_PRED as usize] =
                angular_ipred::Fn::new(ipred_z_neon_erased::<BD, 3>);
        }
        self.intra_pred[FILTER_PRED as usize] =
            bd_fn!(angular_ipred::decl_fn, BD, ipred_filter, neon);

        self.cfl_pred[DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl, neon);
        self.cfl_pred[DC_128_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_128, neon);
        self.cfl_pred[TOP_DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_top, neon);
        self.cfl_pred[LEFT_DC_PRED as usize] = bd_fn!(cfl_pred::decl_fn, BD, ipred_cfl_left, neon);

        self.cfl_ac = enum_map!(Rav1dPixelLayoutSubSampled => cfl_ac::Fn; match key {
            I420 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_420, neon),
            I422 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_422, neon),
            I444 => bd_fn!(cfl_ac::decl_fn, BD, ipred_cfl_ac_444, neon),
        });

        self.pal_pred = bd_fn!(pal_pred::decl_fn, BD, pal_pred, neon);

        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::NEON) {
            self.intra_pred[DC_PRED as usize] = angular_ipred::Fn::new(
                neon_intrinsics::ipred_dc_neon_erased::<BD, { DcGen::TopLeft as u8 }>,
            );
            self.intra_pred[DC_128_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_dc_128_neon_erased::<BD>);
            self.intra_pred[TOP_DC_PRED as usize] = angular_ipred::Fn::new(
                neon_intrinsics::ipred_dc_neon_erased::<BD, { DcGen::Top as u8 }>,
            );
            self.intra_pred[LEFT_DC_PRED as usize] = angular_ipred::Fn::new(
                neon_intrinsics::ipred_dc_neon_erased::<BD, { DcGen::Left as u8 }>,
            );
            self.intra_pred[HOR_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_h_neon_erased::<BD>);
            self.intra_pred[VERT_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_v_neon_erased::<BD>);
            self.intra_pred[PAETH_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_paeth_neon_erased::<BD>);
            self.intra_pred[SMOOTH_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_smooth_neon_erased::<BD>);
            self.intra_pred[SMOOTH_H_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_smooth_h_neon_erased::<BD>);
            self.intra_pred[SMOOTH_V_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_smooth_v_neon_erased::<BD>);
            self.intra_pred[FILTER_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_filter_neon_erased::<BD>);
            self.cfl_pred[DC_PRED as usize] = cfl_pred::Fn::new(
                neon_intrinsics::ipred_cfl_neon_erased::<BD, { DcGen::TopLeft as u8 }>,
            );
            self.cfl_pred[DC_128_PRED as usize] =
                cfl_pred::Fn::new(neon_intrinsics::ipred_cfl_128_neon_erased::<BD>);
            self.cfl_pred[TOP_DC_PRED as usize] = cfl_pred::Fn::new(
                neon_intrinsics::ipred_cfl_neon_erased::<BD, { DcGen::Top as u8 }>,
            );
            self.cfl_pred[LEFT_DC_PRED as usize] = cfl_pred::Fn::new(
                neon_intrinsics::ipred_cfl_neon_erased::<BD, { DcGen::Left as u8 }>,
            );
            self.cfl_ac = enum_map!(Rav1dPixelLayoutSubSampled => cfl_ac::Fn; match key {
                I420 => cfl_ac::Fn::new(neon_intrinsics::cfl_ac_neon_erased::<BD, true, true>),
                I422 => cfl_ac::Fn::new(neon_intrinsics::cfl_ac_neon_erased::<BD, true, false>),
                I444 => cfl_ac::Fn::new(neon_intrinsics::cfl_ac_neon_erased::<BD, false, false>),
            });
            self.pal_pred = pal_pred::Fn::new(neon_intrinsics::pal_pred_neon_erased::<BD>);
            self.intra_pred[Z1_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_z1_neon_erased::<BD>);
            self.intra_pred[Z2_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_z2_neon_erased::<BD>);
            self.intra_pred[Z3_PRED as usize] =
                angular_ipred::Fn::new(neon_intrinsics::ipred_z3_neon_erased::<BD>);
        }
        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_x86_64<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::SSE2) {
            self.intra_pred[PAETH_PRED as usize] = match BD::BPC {
                BPC::BPC8 => angular_ipred::Fn::new(sse2::ipred_paeth_8bpc_sse2_erased::<BD>),
                BPC::BPC16 => angular_ipred::Fn::new(sse2::ipred_paeth_16bpc_sse2_erased::<BD>),
            };
            self.intra_pred[SMOOTH_V_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_smooth_v_sse2_erased::<BD>);
            self.intra_pred[SMOOTH_H_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_smooth_h_sse2_erased::<BD>);
            self.intra_pred[SMOOTH_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_smooth_sse2_erased::<BD>);
            self.intra_pred[Z1_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_z_sse2_erased::<BD, 1>);
            self.intra_pred[Z2_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_z_sse2_erased::<BD, 2>);
            self.intra_pred[Z3_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_z_sse2_erased::<BD, 3>);
            self.cfl_pred[DC_PRED as usize] =
                cfl_pred::Fn::new(sse2::ipred_cfl_sse2_erased::<BD, { DcGen::TopLeft as u8 }>);
            self.cfl_pred[DC_128_PRED as usize] =
                cfl_pred::Fn::new(sse2::ipred_cfl_128_sse2_erased::<BD>);
            self.cfl_pred[TOP_DC_PRED as usize] =
                cfl_pred::Fn::new(sse2::ipred_cfl_sse2_erased::<BD, { DcGen::Top as u8 }>);
            self.cfl_pred[LEFT_DC_PRED as usize] =
                cfl_pred::Fn::new(sse2::ipred_cfl_sse2_erased::<BD, { DcGen::Left as u8 }>);
            self.cfl_ac = enum_map!(Rav1dPixelLayoutSubSampled => cfl_ac::Fn; match key {
                I420 => cfl_ac::Fn::new(sse2::cfl_ac_sse2_erased::<BD, true, true>),
                I422 => cfl_ac::Fn::new(sse2::cfl_ac_sse2_erased::<BD, true, false>),
                I444 => cfl_ac::Fn::new(sse2::cfl_ac_sse2_erased::<BD, false, false>),
            });
            self.intra_pred[FILTER_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_filter_sse2_erased::<BD>);
        }
        if flags.contains(CpuFlags::SSSE3) {
            self.intra_pred[DC_PRED as usize] = angular_ipred::Fn::new(
                sse2::ipred_dc_ssse3_erased::<BD, { DcGen::TopLeft as u8 }>,
            );
            self.intra_pred[DC_128_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_dc_128_ssse3_erased::<BD>);
            self.intra_pred[TOP_DC_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_dc_ssse3_erased::<BD, { DcGen::Top as u8 }>);
            self.intra_pred[LEFT_DC_PRED as usize] = angular_ipred::Fn::new(
                sse2::ipred_dc_ssse3_erased::<BD, { DcGen::Left as u8 }>,
            );
            self.intra_pred[HOR_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_h_ssse3_erased::<BD>);
            self.intra_pred[VERT_PRED as usize] =
                angular_ipred::Fn::new(sse2::ipred_v_ssse3_erased::<BD>);
            self.pal_pred = pal_pred::Fn::new(sse2::pal_pred_ssse3_erased::<BD>);
        }
        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags) -> Self {
        #[cfg(feature = "asm")]
        {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                #[cfg(all(
                    feature = "rust_simd",
                    any(target_arch = "x86", target_arch = "x86_64")
                ))]
                return self.init_rust_simd_x86_64::<BD>(flags);
                #[cfg(not(all(
                    feature = "rust_simd",
                    any(target_arch = "x86", target_arch = "x86_64")
                )))]
                return self;
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                let context = self.init_arm::<BD>(flags);
                #[cfg(feature = "rust_simd")]
                {
                    return context.init_rust_simd_arm::<BD>(flags);
                }
                #[cfg(not(feature = "rust_simd"))]
                {
                    return context;
                }
            }
        }

        #[cfg(all(
            not(feature = "asm"),
            feature = "rust_simd",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        return self.init_rust_simd_x86_64::<BD>(flags);

        #[cfg(all(
            not(feature = "asm"),
            feature = "rust_simd",
            any(target_arch = "arm", target_arch = "aarch64")
        ))]
        return self.init_rust_simd_arm::<BD>(flags);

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
