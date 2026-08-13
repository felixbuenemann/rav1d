use std::num::NonZeroUsize;
use std::{cmp, slice};

use strum::EnumCount;

use crate::cpu::CpuFlags;
use crate::enum_map::DefaultValue;
use crate::ffi_safe::FFISafe;
#[cfg(all(
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
use crate::include::common::bitdepth::bd_fn;
#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
use crate::include::common::bitdepth::bpc_fn;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynCoef, DynPixel};
use crate::include::common::intops::iclip;
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
#[cfg(not(all(feature = "asm", target_feature = "neon")))]
use crate::itx_1d::rav1d_inv_wht4_1d_c;
use crate::itx_1d::{
    rav1d_inv_adst16_1d_c, rav1d_inv_adst4_1d_c, rav1d_inv_adst8_1d_c, rav1d_inv_dct16_1d_c,
    rav1d_inv_dct32_1d_c, rav1d_inv_dct4_1d_c, rav1d_inv_dct64_1d_c, rav1d_inv_dct8_1d_c,
    rav1d_inv_flipadst16_1d_c, rav1d_inv_flipadst4_1d_c, rav1d_inv_flipadst8_1d_c,
    rav1d_inv_identity16_1d_c, rav1d_inv_identity32_1d_c, rav1d_inv_identity4_1d_c,
    rav1d_inv_identity8_1d_c,
};
use crate::levels::{
    TxfmSize, TxfmType, ADST_ADST, ADST_DCT, ADST_FLIPADST, DCT_ADST, DCT_DCT, DCT_FLIPADST,
    FLIPADST_ADST, FLIPADST_DCT, FLIPADST_FLIPADST, H_ADST, H_DCT, H_FLIPADST, IDTX,
    N_TX_TYPES_PLUS_LL, V_ADST, V_DCT, V_FLIPADST, WHT_WHT,
};
use crate::strided::Strided as _;
use crate::wrap_fn_ptr::wrap_fn_ptr;

pub type Itx1dFn = fn(c: &mut [i32], stride: NonZeroUsize, min: i32, max: i32);

#[inline(never)]
fn inv_txfm_add<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    coeff: &mut [BD::Coef],
    eob: i32,
    w: usize,
    h: usize,
    shift: u8,
    first_1d_fn: Itx1dFn,
    second_1d_fn: Itx1dFn,
    has_dc_only: bool,
    bd: BD,
) {
    let bitdepth_max = bd.bitdepth_max().as_::<i32>();

    assert!(w >= 4 && w <= 64);
    assert!(h >= 4 && h <= 64);
    assert!(eob >= 0);

    let is_rect2 = w * 2 == h || h * 2 == w;
    let rnd = 1 << shift >> 1;

    if eob < has_dc_only as i32 {
        let mut dc = coeff[0].as_::<i32>();
        coeff[0] = 0.as_();
        if is_rect2 {
            dc = dc * 181 + 128 >> 8;
        }
        dc = dc * 181 + 128 >> 8;
        dc = dc + rnd >> shift;
        dc = dc * 181 + 128 + 2048 >> 12;
        for y in 0..h {
            let dst = dst + (y as isize * dst.pixel_stride::<BD>());
            let dst = &mut *dst.slice_mut::<BD>(w);
            for x in 0..w {
                dst[x] = bd.iclip_pixel(dst[x].as_::<i32>() + dc);
            }
        }
        return;
    }

    let sh = cmp::min(h, 32);
    let sw = cmp::min(w, 32);

    let coeff = &mut coeff[..sh * sw];

    let row_clip_min;
    let col_clip_min;
    if BD::BITDEPTH == 8 {
        row_clip_min = i16::MIN as i32;
        col_clip_min = i16::MIN as i32;
    } else {
        row_clip_min = (!bitdepth_max) << 7;
        col_clip_min = (!bitdepth_max) << 5;
    }
    let row_clip_max = !row_clip_min;
    let col_clip_max = !col_clip_min;

    let mut tmp = [0; 64 * 64];
    let mut c = &mut tmp[..];
    for y in 0..sh {
        if is_rect2 {
            for x in 0..sw {
                c[x] = coeff[y + x * sh].as_::<i32>() * 181 + 128 >> 8;
            }
        } else {
            for x in 0..sw {
                c[x] = coeff[y + x * sh].as_();
            }
        }
        first_1d_fn(c, 1.try_into().unwrap(), row_clip_min, row_clip_max);
        c = &mut c[w..];
    }

    coeff.fill(0.into());
    for i in 0..w * sh {
        tmp[i] = iclip(tmp[i] + rnd >> shift, col_clip_min, col_clip_max);
    }

    for x in 0..w {
        second_1d_fn(
            &mut tmp[x..],
            w.try_into().unwrap(),
            col_clip_min,
            col_clip_max,
        );
    }

    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = bd.iclip_pixel(dst[x].as_::<i32>() + (tmp[y * w + x] + 8 >> 4));
        }
    }
}

fn inv_txfm_add_rust<const W: usize, const H: usize, const TYPE: TxfmType, BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    coeff: &mut [BD::Coef],
    eob: i32,
    bd: BD,
) {
    let shift = match (W, H) {
        (4, 4) => 0,
        (4, 8) => 0,
        (4, 16) => 1,
        (8, 4) => 0,
        (8, 8) => 1,
        (8, 16) => 1,
        (8, 32) => 2,
        (16, 4) => 1,
        (16, 8) => 1,
        (16, 16) => 2,
        (16, 32) => 1,
        (16, 64) => 2,
        (32, 8) => 2,
        (32, 16) => 1,
        (32, 32) => 2,
        (32, 64) => 1,
        (64, 16) => 2,
        (64, 32) => 1,
        (64, 64) => 2,
        _ => unreachable!(),
    };
    let has_dc_only = TYPE == DCT_DCT;

    enum Type {
        Identity,
        Dct,
        Adst,
        FlipAdst,
    }
    use Type::*;
    // For some reason, this is flipped.
    let (second, first) = match TYPE {
        IDTX => (Identity, Identity),
        DCT_DCT => (Dct, Dct),
        ADST_DCT => (Adst, Dct),
        FLIPADST_DCT => (FlipAdst, Dct),
        H_DCT => (Identity, Dct),
        DCT_ADST => (Dct, Adst),
        ADST_ADST => (Adst, Adst),
        FLIPADST_ADST => (FlipAdst, Adst),
        DCT_FLIPADST => (Dct, FlipAdst),
        ADST_FLIPADST => (Adst, FlipAdst),
        FLIPADST_FLIPADST => (FlipAdst, FlipAdst),
        V_DCT => (Dct, Identity),
        H_ADST => (Identity, Adst),
        H_FLIPADST => (Identity, FlipAdst),
        V_ADST => (Adst, Identity),
        V_FLIPADST => (FlipAdst, Identity),

        #[cfg(not(all(feature = "asm", target_feature = "neon")))]
        WHT_WHT if (W, H) == (4, 4) => return inv_txfm_add_wht_wht_4x4_rust(dst, coeff, bd),

        _ => unreachable!(),
    };

    fn resolve_1d_fn(r#type: Type, n: usize) -> Itx1dFn {
        match (r#type, n) {
            (Identity, 4) => rav1d_inv_identity4_1d_c,
            (Identity, 8) => rav1d_inv_identity8_1d_c,
            (Identity, 16) => rav1d_inv_identity16_1d_c,
            (Identity, 32) => rav1d_inv_identity32_1d_c,
            (Dct, 4) => rav1d_inv_dct4_1d_c,
            (Dct, 8) => rav1d_inv_dct8_1d_c,
            (Dct, 16) => rav1d_inv_dct16_1d_c,
            (Dct, 32) => rav1d_inv_dct32_1d_c,
            (Dct, 64) => rav1d_inv_dct64_1d_c,
            (Adst, 4) => rav1d_inv_adst4_1d_c,
            (Adst, 8) => rav1d_inv_adst8_1d_c,
            (Adst, 16) => rav1d_inv_adst16_1d_c,
            (FlipAdst, 4) => rav1d_inv_flipadst4_1d_c,
            (FlipAdst, 8) => rav1d_inv_flipadst8_1d_c,
            (FlipAdst, 16) => rav1d_inv_flipadst16_1d_c,
            _ => unreachable!(),
        }
    }

    let first_1d_fn = resolve_1d_fn(first, W);
    let second_1d_fn = resolve_1d_fn(second, H);

    inv_txfm_add(
        dst,
        coeff,
        eob,
        W,
        H,
        shift,
        first_1d_fn,
        second_1d_fn,
        has_dc_only,
        bd,
    )
}

/// # Safety
///
/// Must be called by [`itxfm::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn inv_txfm_add_c_erased<
    const W: usize,
    const H: usize,
    const TYPE: TxfmType,
    BD: BitDepth,
>(
    _dst_ptr: *mut DynPixel,
    _stride: isize,
    coeff: *mut DynCoef,
    eob: i32,
    bitdepth_max: i32,
    coeff_len: u16,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: `fn itxfm::Fn::call` passes `coeff.len()` as `coeff_len`.
    let coeff = unsafe { slice::from_raw_parts_mut(coeff.cast(), coeff_len.into()) };
    let bd = BD::from_c(bitdepth_max);
    inv_txfm_add_rust::<W, H, TYPE, BD>(dst, coeff, eob, bd)
}

wrap_fn_ptr!(unsafe extern "C" fn itxfm(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    coeff: *mut DynCoef,
    eob: i32,
    bitdepth_max: i32,
    _coeff_len: u16,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl itxfm::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        coeff: &mut [BD::Coef],
        eob: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let coeff_len = coeff.len() as u16;
        let coeff = coeff.as_mut_ptr().cast();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn inv_txfm_add_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, coeff, eob, bd, coeff_len, dst) }
    }
}

pub struct Rav1dInvTxfmDSPContext {
    pub itxfm_add: [[itxfm::Fn; N_TX_TYPES_PLUS_LL]; TxfmSize::COUNT],
}

#[cfg(not(all(feature = "asm", target_feature = "neon")))]
fn inv_txfm_add_wht_wht_4x4_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    coeff: &mut [BD::Coef],
    bd: BD,
) {
    const H: usize = 4;
    const W: usize = 4;

    let coeff = &mut coeff[..W * H];

    let mut tmp = [0; W * H];
    let mut c = &mut tmp[..];
    for y in 0..H {
        for x in 0..W {
            c[x] = coeff[y + x * H].as_::<i32>() >> 2;
        }
        rav1d_inv_wht4_1d_c(c, 1.try_into().unwrap());
        c = &mut c[W..];
    }
    coeff.fill(0.into());

    for x in 0..W {
        rav1d_inv_wht4_1d_c(&mut tmp[x..], H.try_into().unwrap());
    }

    for y in 0..H {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(W);
        for x in 0..W {
            dst[x] = bd.iclip_pixel(dst[x].as_::<i32>() + tmp[y * W + x]);
        }
    }
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod sse2 {
    use super::*;
    use crate::x86_intrinsics::{
        __m128i, _mm_add_epi16, _mm_add_epi32, _mm_loadl_epi64, _mm_loadu_si128, _mm_max_epi16,
        _mm_min_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_setzero_si128,
        _mm_slli_epi32, _mm_srai_epi32, _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi32,
        _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
        _mm_unpacklo_epi8,
    };

    #[target_feature(enable = "sse2")]
    unsafe fn identity_1d_sse2<const N: usize>(values: __m128i) -> __m128i {
        match N {
            4 => {
                let scaled = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_add_epi32(
                            _mm_add_epi32(
                                _mm_slli_epi32::<10>(values),
                                _mm_slli_epi32::<9>(values),
                            ),
                            _mm_slli_epi32::<7>(values),
                        ),
                        _mm_slli_epi32::<5>(values),
                    ),
                    values,
                );
                _mm_add_epi32(
                    values,
                    _mm_srai_epi32::<12>(_mm_add_epi32(scaled, _mm_set1_epi32(2048))),
                )
            }
            8 => _mm_slli_epi32::<1>(values),
            16 => {
                let scaled = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_add_epi32(
                            _mm_add_epi32(
                                _mm_slli_epi32::<10>(values),
                                _mm_slli_epi32::<9>(values),
                            ),
                            _mm_slli_epi32::<7>(values),
                        ),
                        _mm_slli_epi32::<5>(values),
                    ),
                    values,
                );
                _mm_add_epi32(
                    _mm_slli_epi32::<1>(values),
                    _mm_srai_epi32::<11>(_mm_add_epi32(scaled, _mm_set1_epi32(1024))),
                )
            }
            32 => _mm_slli_epi32::<2>(values),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn add_dc_8bpc_sse2<const W: usize, const H: usize>(
        dst: Rav1dPictureDataComponentOffset,
        dc_value: i32,
    ) {
        let dc = _mm_set1_epi16(dc_value as i16);
        let zero = _mm_setzero_si128();
        let max = _mm_set1_epi16(255);
        for y in 0..H {
            let row = dst + (y as isize * dst.stride());
            let row = row.as_mut_ptr::<crate::include::common::bitdepth::BitDepth8>();
            let mut x = 0;
            while x + 8 <= W {
                // SAFETY: The 8-bit transform row has eight readable and writable pixels.
                let pixels = unsafe { _mm_loadl_epi64(row.add(x).cast::<__m128i>()) };
                let pixels = _mm_unpacklo_epi8(pixels, zero);
                let pixels = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(pixels, dc), zero), max);
                let pixels = _mm_packus_epi16(pixels, zero);
                // SAFETY: The 8-bit transform row has eight writable pixels.
                unsafe { _mm_storel_epi64(row.add(x).cast::<__m128i>(), pixels) };
                x += 8;
            }
            while x < W {
                // SAFETY: `x < W` is a row-local destination store.
                unsafe {
                    row.add(x)
                        .write((i32::from(*row.add(x)) + dc_value).clamp(0, 255) as u8)
                };
                x += 1;
            }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn add_dc_16bpc_sse2<const W: usize, const H: usize>(
        dst: Rav1dPictureDataComponentOffset,
        dc_value: i32,
        bitdepth_max: i32,
    ) {
        let dc = _mm_set1_epi16(dc_value as i16);
        let zero = _mm_setzero_si128();
        let max = _mm_set1_epi16(bitdepth_max as i16);
        for y in 0..H {
            let row = dst
                + (y as isize * dst.pixel_stride::<crate::include::common::bitdepth::BitDepth16>());
            let row = row.as_mut_ptr::<crate::include::common::bitdepth::BitDepth16>();
            let mut x = 0;
            while x + 8 <= W {
                // SAFETY: The 16-bit transform row has eight readable and writable pixels.
                let pixels = unsafe { _mm_loadu_si128(row.add(x).cast::<__m128i>()) };
                let pixels = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(pixels, dc), zero), max);
                // SAFETY: The 16-bit transform row has eight writable pixels.
                unsafe { _mm_storeu_si128(row.add(x).cast::<__m128i>(), pixels) };
                x += 8;
            }
            while x < W {
                // SAFETY: `x < W` is a row-local destination store.
                unsafe {
                    row.add(x)
                        .write((i32::from(*row.add(x)) + dc_value).clamp(0, bitdepth_max) as u16)
                };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_sse2_erased<
        const W: usize,
        const H: usize,
        BD: BitDepth,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `fn itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let bd = BD::from_c(bitdepth_max);
        if eob >= 1 {
            inv_txfm_add_rust::<W, H, DCT_DCT, BD>(dst, coeff, eob, bd);
            return;
        }

        let shift = match (W, H) {
            (4, 4) | (4, 8) | (8, 4) => 0,
            (4, 16) | (8, 8) | (8, 16) | (16, 4) | (16, 8) | (16, 32) | (32, 16) => 1,
            (8, 32)
            | (16, 16)
            | (32, 8)
            | (32, 32)
            | (16, 64)
            | (32, 64)
            | (64, 16)
            | (64, 32)
            | (64, 64) => 2,
            _ => unreachable!(),
        };
        let mut dc = coeff[0].as_::<i32>();
        coeff[0] = 0.into();
        if W * 2 == H || H * 2 == W {
            dc = dc * 181 + 128 >> 8;
        }
        dc = dc * 181 + 128 >> 8;
        dc = dc + ((1 << shift) >> 1) >> shift;
        dc = dc * 181 + 128 + 2048 >> 12;
        let dc_max = i16::MAX as i32
            - if BD::BITDEPTH == 8 {
                u8::MAX as i32
            } else {
                bitdepth_max
            };
        if (i16::MIN as i32..=dc_max).contains(&dc) {
            if BD::BITDEPTH == 8 {
                // SAFETY: This branch is restricted to the 8-bit pixel representation.
                unsafe { add_dc_8bpc_sse2::<W, H>(dst, dc) };
            } else {
                // SAFETY: This branch is restricted to the 16-bit pixel representation.
                unsafe { add_dc_16bpc_sse2::<W, H>(dst, dc, bitdepth_max) };
            }
        } else {
            for y in 0..H {
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(W);
                for pixel in row {
                    *pixel = bd.iclip_pixel((*pixel).as_::<i32>() + dc);
                }
            }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn inv_txfm_add_idtx_sse2<const W: usize, const H: usize, BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        coeff: &mut [BD::Coef],
        bd: BD,
    ) {
        let shift = match (W, H) {
            (4, 4) | (4, 8) | (8, 4) => 0,
            (4, 16) | (8, 8) | (8, 16) | (16, 4) | (16, 8) | (16, 32) | (32, 16) => 1,
            (8, 32) | (32, 8) | (16, 16) | (32, 32) => 2,
            _ => unreachable!(),
        };
        let bitdepth_max = bd.bitdepth_max().as_::<i32>();
        let is_rect2 = W * 2 == H || H * 2 == W;
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;
        let mut tmp = [0i32; 32 * 32];

        for y in 0..H {
            for x in 0..W {
                let value = coeff[y + x * H].as_::<i32>();
                tmp[y * W + x] = if is_rect2 {
                    value * 181 + 128 >> 8
                } else {
                    value
                };
            }
            for x in (0..W).step_by(4) {
                // SAFETY: Each transform row contains a four-lane block at this offset.
                let values =
                    unsafe { _mm_loadu_si128(tmp[y * W + x..].as_ptr().cast::<__m128i>()) };
                // SAFETY: The dispatch checks SSE2 before calling this implementation.
                let values = unsafe { identity_1d_sse2::<W>(values) };
                // SAFETY: Each transform row contains a four-lane block at this offset.
                unsafe {
                    _mm_storeu_si128(tmp[y * W + x..].as_mut_ptr().cast::<__m128i>(), values)
                };
            }
        }
        coeff[..W * H].fill(0.into());

        let rnd = 1 << shift >> 1;
        for value in &mut tmp[..W * H] {
            *value = iclip(*value + rnd >> shift, col_clip_min, col_clip_max);
        }

        for x in 0..W {
            for y in (0..H).step_by(4) {
                let values: [i32; 4] = core::array::from_fn(|lane| tmp[(y + lane) * W + x]);
                // SAFETY: The local array contains exactly four i32 lanes.
                let values = unsafe { _mm_loadu_si128(values.as_ptr().cast::<__m128i>()) };
                // SAFETY: The dispatch checks SSE2 before calling this implementation.
                let values = unsafe { identity_1d_sse2::<H>(values) };
                let mut values_out = [0i32; 4];
                // SAFETY: The local result contains exactly four i32 lanes.
                unsafe { _mm_storeu_si128(values_out.as_mut_ptr().cast::<__m128i>(), values) };
                for (lane, value) in values_out.into_iter().enumerate() {
                    tmp[(y + lane) * W + x] = value;
                }
            }
        }

        for y in 0..H {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(W);
            for (dst, value) in row.iter_mut().zip(&tmp[y * W..][..W]) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (*value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_sse2_erased<
        const W: usize,
        const H: usize,
        BD: BitDepth,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `fn itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let bd = BD::from_c(bitdepth_max);
        // SAFETY: The dispatch checks SSE2 before calling this implementation.
        unsafe { inv_txfm_add_idtx_sse2::<W, H, BD>(dst, coeff, bd) };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn wht4_sse2(values: __m128i) -> __m128i {
        let in0 = crate::x86_intrinsics::_mm_shuffle_epi32::<0x00>(values);
        let in1 = crate::x86_intrinsics::_mm_shuffle_epi32::<0x55>(values);
        let in2 = crate::x86_intrinsics::_mm_shuffle_epi32::<0xaa>(values);
        let in3 = crate::x86_intrinsics::_mm_shuffle_epi32::<0xff>(values);
        let t0 = _mm_add_epi32(in0, in1);
        let t2 = _mm_sub_epi32(in2, in3);
        let t4 = _mm_srai_epi32::<1>(_mm_sub_epi32(t0, t2));
        let t3 = _mm_sub_epi32(t4, in3);
        let t1 = _mm_sub_epi32(t4, in1);
        let out0 = _mm_sub_epi32(t0, t3);
        let out1 = t3;
        let out2 = t1;
        let out3 = _mm_add_epi32(t2, t1);
        let out01 = _mm_unpacklo_epi32(out0, out1);
        let out23 = _mm_unpacklo_epi32(out2, out3);
        _mm_unpacklo_epi64(out01, out23)
    }

    #[target_feature(enable = "sse2")]
    unsafe fn transpose_4x4_sse2(rows: [__m128i; 4]) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(rows[0], rows[1]);
        let t1 = _mm_unpackhi_epi32(rows[0], rows[1]);
        let t2 = _mm_unpacklo_epi32(rows[2], rows[3]);
        let t3 = _mm_unpackhi_epi32(rows[2], rows[3]);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn inv_txfm_add_wht_wht_4x4_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..16];
        let bd = BD::from_c(bitdepth_max);

        let rows: [[i32; 4]; 4] =
            std::array::from_fn(|y| std::array::from_fn(|x| coeff[y + x * 4].as_::<i32>() >> 2));
        // SAFETY: Each row has exactly four i32 values.
        let rows = unsafe { rows.map(|row| _mm_loadu_si128(row.as_ptr().cast::<__m128i>())) };
        let rows = rows.map(|row| unsafe { wht4_sse2(row) });
        let rows = unsafe { transpose_4x4_sse2(rows) };
        let rows = rows.map(|row| unsafe { wht4_sse2(row) });
        let rows = unsafe { transpose_4x4_sse2(rows) };
        let mut values = [[0i32; 4]; 4];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { _mm_storeu_si128(values.as_mut_ptr().cast::<__m128i>(), row) };
        }
        coeff.fill(0.into());

        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + value);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        #[test]
        fn wht4_sse2_matches_scalar_formula() {
            for values in [[0, 1, -2, 3], [17, -13, 29, -31], [4096, 123, -456, 789]] {
                // SAFETY: The input and result arrays each contain four i32 lanes.
                let actual = unsafe {
                    let values_v = _mm_loadu_si128(values.as_ptr().cast::<__m128i>());
                    let result = wht4_sse2(values_v);
                    let mut actual = [0i32; 4];
                    _mm_storeu_si128(actual.as_mut_ptr().cast::<__m128i>(), result);
                    actual
                };
                let [in0, in1, in2, in3] = values;
                let t0 = in0 + in1;
                let t2 = in2 - in3;
                let t4 = (t0 - t2) >> 1;
                let t3 = t4 - in3;
                let t1 = t4 - in1;
                assert_eq!(actual, [t0 - t3, t3, t1, t2 + t1]);
            }
        }

        #[test]
        fn identity_1d_sse2_matches_scalar_formula() {
            let values = [-4096i32, -17, 511, 4095];
            for n in [4, 8, 16, 32] {
                // SAFETY: The helper accepts and returns four i32 lanes.
                let got = unsafe {
                    let values = _mm_loadu_si128(values.as_ptr().cast::<__m128i>());
                    let values = match n {
                        4 => identity_1d_sse2::<4>(values),
                        8 => identity_1d_sse2::<8>(values),
                        16 => identity_1d_sse2::<16>(values),
                        32 => identity_1d_sse2::<32>(values),
                        _ => unreachable!(),
                    };
                    let mut got = [0i32; 4];
                    _mm_storeu_si128(got.as_mut_ptr().cast::<__m128i>(), values);
                    got
                };
                let expected = values.map(|value| match n {
                    4 => value + (value * 1697 + 2048 >> 12),
                    8 => value * 2,
                    16 => value * 2 + (value * 1697 + 1024 >> 11),
                    32 => value * 4,
                    _ => unreachable!(),
                });
                assert_eq!(got, expected, "n={n}");
            }
        }

        #[test]
        fn idtx_sse2_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned([u8; 1024]);

            fn check<const W: usize, const H: usize>() {
                let mut scalar_pixels = Aligned(core::array::from_fn(|i| 96 + (i % 32) as u8));
                let mut simd_pixels = Aligned(scalar_pixels.0);
                let scalar_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
                let simd_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd_pixels.0, W);
                let coeff: [i16; 1024] =
                    core::array::from_fn(|i| ((i as i32 * 83 + 17) % 31 - 15) as i16);
                let mut scalar_coeff = coeff;
                let mut simd_coeff = coeff;
                let bd = BitDepth8::new(());

                inv_txfm_add_rust::<W, H, IDTX, BitDepth8>(
                    scalar_dst.with_offset::<BitDepth8>(),
                    &mut scalar_coeff,
                    1,
                    bd,
                );
                itxfm::Fn::new(inv_txfm_add_idtx_sse2_erased::<W, H, BitDepth8>).call::<BitDepth8>(
                    simd_dst.with_offset::<BitDepth8>(),
                    &mut simd_coeff,
                    1,
                    bd,
                );

                assert_eq!(scalar_pixels.0, simd_pixels.0, "{W}x{H}");
                assert_eq!(scalar_coeff, simd_coeff, "{W}x{H}");
            }

            check::<4, 4>();
            check::<4, 8>();
            check::<4, 16>();
            check::<8, 4>();
            check::<8, 8>();
            check::<8, 16>();
            check::<8, 32>();
            check::<16, 4>();
            check::<16, 8>();
            check::<16, 16>();
            check::<16, 32>();
            check::<32, 8>();
            check::<32, 16>();
            check::<32, 32>();

            #[repr(align(64))]
            struct Aligned16([u16; 1024]);

            fn check_16bpc<const W: usize, const H: usize>(bitdepth_max: u16) {
                let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 384 + (i % 128) as u16));
                let mut simd_pixels = Aligned16(scalar_pixels.0);
                let scalar_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
                let simd_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd_pixels.0, W);
                let coeff: [i32; 1024] = core::array::from_fn(|i| (i as i32 * 1237 + 89) % 31 - 15);
                let mut scalar_coeff = coeff;
                let mut simd_coeff = coeff;
                let bd = BitDepth16::new(bitdepth_max);

                inv_txfm_add_rust::<W, H, IDTX, BitDepth16>(
                    scalar_dst.with_offset::<BitDepth16>(),
                    &mut scalar_coeff,
                    1,
                    bd,
                );
                itxfm::Fn::new(inv_txfm_add_idtx_sse2_erased::<W, H, BitDepth16>)
                    .call::<BitDepth16>(
                        simd_dst.with_offset::<BitDepth16>(),
                        &mut simd_coeff,
                        1,
                        bd,
                    );

                assert_eq!(
                    scalar_pixels.0, simd_pixels.0,
                    "{W}x{H}, bpc={bitdepth_max}"
                );
                assert_eq!(scalar_coeff, simd_coeff, "{W}x{H}, bpc={bitdepth_max}");
            }

            for bitdepth_max in [1023, 4095] {
                check_16bpc::<4, 4>(bitdepth_max);
                check_16bpc::<4, 8>(bitdepth_max);
                check_16bpc::<4, 16>(bitdepth_max);
                check_16bpc::<8, 4>(bitdepth_max);
                check_16bpc::<8, 8>(bitdepth_max);
                check_16bpc::<8, 16>(bitdepth_max);
                check_16bpc::<8, 32>(bitdepth_max);
                check_16bpc::<16, 4>(bitdepth_max);
                check_16bpc::<16, 8>(bitdepth_max);
                check_16bpc::<16, 16>(bitdepth_max);
                check_16bpc::<16, 32>(bitdepth_max);
                check_16bpc::<32, 8>(bitdepth_max);
                check_16bpc::<32, 16>(bitdepth_max);
                check_16bpc::<32, 32>(bitdepth_max);
            }
        }

        #[test]
        fn dct_dc_16bpc_sse2_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned([u16; 1024]);

            fn check<const W: usize, const H: usize>(bitdepth_max: u16, dc: i32) {
                let mut scalar_pixels = Aligned(core::array::from_fn(|i| {
                    (i as u16 * 37 + 13) & bitdepth_max
                }));
                let mut simd_pixels = Aligned(scalar_pixels.0);
                let scalar_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
                let simd_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd_pixels.0, W);
                let mut scalar_coeff = [0i32; 1024];
                scalar_coeff[0] = dc;
                let mut simd_coeff = scalar_coeff;
                let bd = BitDepth16::new(bitdepth_max);

                inv_txfm_add_rust::<W, H, DCT_DCT, BitDepth16>(
                    scalar_dst.with_offset::<BitDepth16>(),
                    &mut scalar_coeff,
                    0,
                    bd,
                );
                itxfm::Fn::new(inv_txfm_add_dct_dct_sse2_erased::<W, H, BitDepth16>)
                    .call::<BitDepth16>(
                        simd_dst.with_offset::<BitDepth16>(),
                        &mut simd_coeff,
                        0,
                        bd,
                    );

                assert_eq!(scalar_pixels.0, simd_pixels.0, "{W}x{H}, dc={dc}");
                assert_eq!(scalar_coeff, simd_coeff, "{W}x{H}, dc={dc}");
            }

            for bitdepth_max in [1023, 4095] {
                for dc in [-1_000_000, -1_024, 1_024, 1_000_000] {
                    check::<4, 4>(bitdepth_max, dc);
                    check::<8, 8>(bitdepth_max, dc);
                    check::<16, 32>(bitdepth_max, dc);
                }
            }
        }
    }
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(feature = "rust_simd", target_arch = "aarch64"))]
mod neon {
    use std::arch::aarch64::{
        int32x4_t, vaddq_s16, vaddq_s32, vcombine_s32, vdupq_laneq_s32, vdupq_n_s16, vdupq_n_s32,
        vget_high_s32, vget_low_s32, vgetq_lane_s32, vld1_u16, vld1_u8, vld1q_s32, vmaxq_s16,
        vmaxq_s32, vminq_s16, vminq_s32, vmovl_u16, vmovl_u8, vmulq_n_s32, vqmovun_s16,
        vqmovun_s32, vreinterpretq_s16_u16, vreinterpretq_s32_u32, vsetq_lane_s32, vshrq_n_s32,
        vst1_u16, vst1_u8, vst1q_s32, vsubq_s32, vtrnq_s32,
    };

    use super::*;

    #[target_feature(enable = "neon")]
    unsafe fn add_dc_8bpc_neon<const W: usize, const H: usize>(
        dst: Rav1dPictureDataComponentOffset,
        dc_value: i32,
    ) {
        let dc = vdupq_n_s16(dc_value as i16);
        let zero = vdupq_n_s16(0);
        let max = vdupq_n_s16(255);
        for y in 0..H {
            let row = dst + (y as isize * dst.stride());
            let row = row.as_mut_ptr::<crate::include::common::bitdepth::BitDepth8>();
            let mut x = 0;
            while x + 8 <= W {
                // SAFETY: The 8-bit transform row has eight readable pixels.
                let pixels = unsafe { vld1_u8(row.add(x)) };
                let pixels = vreinterpretq_s16_u16(vmovl_u8(pixels));
                let pixels = vminq_s16(vmaxq_s16(vaddq_s16(pixels, dc), zero), max);
                let pixels = vqmovun_s16(pixels);
                // SAFETY: The 8-bit transform row has eight writable pixels.
                unsafe { vst1_u8(row.add(x), pixels) };
                x += 8;
            }
            while x < W {
                // SAFETY: `x < W` is a row-local destination store.
                unsafe {
                    row.add(x)
                        .write((i32::from(*row.add(x)) + dc_value).clamp(0, 255) as u8)
                };
                x += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn add_dc_16bpc_neon<const W: usize, const H: usize>(
        dst: Rav1dPictureDataComponentOffset,
        dc_value: i32,
        bitdepth_max: i32,
    ) {
        let dc = vdupq_n_s32(dc_value);
        let zero = vdupq_n_s32(0);
        let max = vdupq_n_s32(bitdepth_max);
        for y in 0..H {
            let row = dst
                + (y as isize * dst.pixel_stride::<crate::include::common::bitdepth::BitDepth16>());
            let row = row.as_mut_ptr::<crate::include::common::bitdepth::BitDepth16>();
            let mut x = 0;
            while x + 4 <= W {
                // SAFETY: The 16-bit transform row has four readable pixels.
                let pixels = unsafe { vld1_u16(row.add(x)) };
                let pixels = vreinterpretq_s32_u32(vmovl_u16(pixels));
                let pixels = vminq_s32(vmaxq_s32(vaddq_s32(pixels, dc), zero), max);
                let pixels = vqmovun_s32(pixels);
                // SAFETY: The 16-bit transform row has four writable pixels.
                unsafe { vst1_u16(row.add(x), pixels) };
                x += 4;
            }
            while x < W {
                // SAFETY: `x < W` is a row-local destination store.
                unsafe {
                    row.add(x)
                        .write((i32::from(*row.add(x)) + dc_value).clamp(0, bitdepth_max) as u16)
                };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_8bpc_neon_erased<
        const W: usize,
        const H: usize,
        BD: BitDepth,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `fn itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let bd = BD::from_c(bitdepth_max);
        if eob >= 1 || BD::BITDEPTH != 8 {
            inv_txfm_add_rust::<W, H, DCT_DCT, BD>(dst, coeff, eob, bd);
            return;
        }

        let shift = match (W, H) {
            (4, 4) | (4, 8) | (8, 4) => 0,
            (4, 16) | (8, 8) | (8, 16) | (16, 4) | (16, 8) | (16, 32) | (32, 16) => 1,
            (8, 32)
            | (16, 16)
            | (32, 8)
            | (32, 32)
            | (16, 64)
            | (32, 64)
            | (64, 16)
            | (64, 32)
            | (64, 64) => 2,
            _ => unreachable!(),
        };
        let mut dc = coeff[0].as_::<i32>();
        coeff[0] = 0.into();
        if W * 2 == H || H * 2 == W {
            dc = dc * 181 + 128 >> 8;
        }
        dc = dc * 181 + 128 >> 8;
        dc = dc + ((1 << shift) >> 1) >> shift;
        dc = dc * 181 + 128 + 2048 >> 12;
        if (i16::MIN as i32..=i16::MAX as i32 - u8::MAX as i32).contains(&dc) {
            // SAFETY: This branch is restricted to the 8-bit pixel representation.
            unsafe { add_dc_8bpc_neon::<W, H>(dst, dc) };
        } else {
            for y in 0..H {
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(W);
                for pixel in row {
                    *pixel = bd.iclip_pixel((*pixel).as_::<i32>() + dc);
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_16bpc_neon_erased<
        const W: usize,
        const H: usize,
        BD: BitDepth,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `fn itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let bd = BD::from_c(bitdepth_max);
        if eob >= 1 || BD::BITDEPTH != 16 {
            inv_txfm_add_rust::<W, H, DCT_DCT, BD>(dst, coeff, eob, bd);
            return;
        }

        let shift = match (W, H) {
            (4, 4) | (4, 8) | (8, 4) => 0,
            (4, 16) | (8, 8) | (8, 16) | (16, 4) | (16, 8) | (16, 32) | (32, 16) => 1,
            (8, 32)
            | (16, 16)
            | (32, 8)
            | (32, 32)
            | (16, 64)
            | (32, 64)
            | (64, 16)
            | (64, 32)
            | (64, 64) => 2,
            _ => unreachable!(),
        };
        let mut dc = coeff[0].as_::<i32>();
        coeff[0] = 0.into();
        if W * 2 == H || H * 2 == W {
            dc = dc * 181 + 128 >> 8;
        }
        dc = dc * 181 + 128 >> 8;
        dc = dc + ((1 << shift) >> 1) >> shift;
        dc = dc * 181 + 128 + 2048 >> 12;
        // SAFETY: This branch is restricted to the 16-bit pixel representation.
        unsafe { add_dc_16bpc_neon::<W, H>(dst, dc, bitdepth_max) };
    }

    #[target_feature(enable = "neon")]
    unsafe fn wht4_neon(values: int32x4_t) -> int32x4_t {
        let in0 = vdupq_laneq_s32::<0>(values);
        let in1 = vdupq_laneq_s32::<1>(values);
        let in2 = vdupq_laneq_s32::<2>(values);
        let in3 = vdupq_laneq_s32::<3>(values);
        let t0 = vaddq_s32(in0, in1);
        let t2 = vsubq_s32(in2, in3);
        let t4 = vshrq_n_s32::<1>(vsubq_s32(t0, t2));
        let t3 = vsubq_s32(t4, in3);
        let t1 = vsubq_s32(t4, in1);
        let mut out = vsetq_lane_s32::<0>(vgetq_lane_s32::<0>(vsubq_s32(t0, t3)), values);
        out = vsetq_lane_s32::<1>(vgetq_lane_s32::<0>(t3), out);
        out = vsetq_lane_s32::<2>(vgetq_lane_s32::<0>(t1), out);
        vsetq_lane_s32::<3>(vgetq_lane_s32::<0>(vaddq_s32(t2, t1)), out)
    }

    #[target_feature(enable = "neon")]
    unsafe fn transpose_4x4_neon(rows: [int32x4_t; 4]) -> [int32x4_t; 4] {
        let ab = vtrnq_s32(rows[0], rows[1]);
        let cd = vtrnq_s32(rows[2], rows[3]);
        [
            vcombine_s32(vget_low_s32(ab.0), vget_low_s32(cd.0)),
            vcombine_s32(vget_low_s32(ab.1), vget_low_s32(cd.1)),
            vcombine_s32(vget_high_s32(ab.0), vget_high_s32(cd.0)),
            vcombine_s32(vget_high_s32(ab.1), vget_high_s32(cd.1)),
        ]
    }

    #[target_feature(enable = "neon")]
    unsafe fn identity4_neon(values: int32x4_t) -> int32x4_t {
        let scaled = vaddq_s32(vmulq_n_s32(values, 1697), vdupq_n_s32(2048));
        vaddq_s32(values, vshrq_n_s32::<12>(scaled))
    }

    #[target_feature(enable = "neon")]
    unsafe fn identity16_neon(values: int32x4_t) -> int32x4_t {
        let scaled = vaddq_s32(vmulq_n_s32(values, 1697), vdupq_n_s32(1024));
        vaddq_s32(vaddq_s32(values, values), vshrq_n_s32::<11>(scaled))
    }

    #[target_feature(enable = "neon")]
    unsafe fn adst4_neon(values: int32x4_t) -> int32x4_t {
        let in0 = vdupq_laneq_s32::<0>(values);
        let in1 = vdupq_laneq_s32::<1>(values);
        let in2 = vdupq_laneq_s32::<2>(values);
        let in3 = vdupq_laneq_s32::<3>(values);
        let round = vdupq_n_s32(2048);

        let out0 = vaddq_s32(
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(
                    vaddq_s32(vmulq_n_s32(in0, 1321), vmulq_n_s32(in1, -752)),
                    vaddq_s32(vmulq_n_s32(in2, -293), vmulq_n_s32(in3, -1614)),
                ),
                round,
            )),
            vaddq_s32(vaddq_s32(in1, in2), in3),
        );
        let out1 = vaddq_s32(
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(
                    vaddq_s32(vmulq_n_s32(in0, -1614), vmulq_n_s32(in1, -752)),
                    vaddq_s32(vmulq_n_s32(in2, -1321), vmulq_n_s32(in3, 293)),
                ),
                round,
            )),
            vaddq_s32(vsubq_s32(in0, in3), in1),
        );
        let out2 = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vaddq_s32(vsubq_s32(in0, in2), in3), 209),
            vdupq_n_s32(128),
        ));
        let out3 = vaddq_s32(
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(
                    vaddq_s32(vmulq_n_s32(in0, -293), vmulq_n_s32(in1, 752)),
                    vaddq_s32(vmulq_n_s32(in2, -1614), vmulq_n_s32(in3, -1321)),
                ),
                round,
            )),
            vsubq_s32(vaddq_s32(in0, in2), in1),
        );

        let mut out = vsetq_lane_s32::<0>(vgetq_lane_s32::<0>(out0), values);
        out = vsetq_lane_s32::<1>(vgetq_lane_s32::<0>(out1), out);
        out = vsetq_lane_s32::<2>(vgetq_lane_s32::<0>(out2), out);
        vsetq_lane_s32::<3>(vgetq_lane_s32::<0>(out3), out)
    }

    #[target_feature(enable = "neon")]
    unsafe fn dct8_neon(
        [in0, in1, in2, in3, in4, in5, in6, in7]: [int32x4_t; 8],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 8] {
        let round8 = vdupq_n_s32(128);
        let round11 = vdupq_n_s32(1024);
        let round12 = vdupq_n_s32(2048);
        let clip = |value| vminq_s32(vmaxq_s32(value, min), max);
        let scale8 = |value| vshrq_n_s32::<8>(vaddq_s32(vmulq_n_s32(value, 181), round8));
        let mul_add12 = |a, a_mul, b, b_mul| {
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(a, a_mul), vmulq_n_s32(b, b_mul)),
                round12,
            ))
        };

        let t0 = scale8(vaddq_s32(in0, in4));
        let t1 = scale8(vsubq_s32(in0, in4));
        let t2 = vsubq_s32(mul_add12(in2, 1567, in6, 312), in6);
        let t3 = vaddq_s32(mul_add12(in2, -312, in6, 1567), in2);
        let even0 = clip(vaddq_s32(t0, t3));
        let even1 = clip(vaddq_s32(t1, t2));
        let even2 = clip(vsubq_s32(t1, t2));
        let even3 = clip(vsubq_s32(t0, t3));

        let t4a = vsubq_s32(mul_add12(in1, 799, in7, 79), in7);
        let t5a = vshrq_n_s32::<11>(vaddq_s32(
            vsubq_s32(vmulq_n_s32(in5, 1703), vmulq_n_s32(in3, 1138)),
            round11,
        ));
        let t6a = vshrq_n_s32::<11>(vaddq_s32(
            vaddq_s32(vmulq_n_s32(in5, 1138), vmulq_n_s32(in3, 1703)),
            round11,
        ));
        let t7a = vaddq_s32(mul_add12(in1, -79, in7, 799), in1);
        let t4 = clip(vaddq_s32(t4a, t5a));
        let t5 = clip(vsubq_s32(t4a, t5a));
        let t7 = clip(vaddq_s32(t7a, t6a));
        let t6 = clip(vsubq_s32(t7a, t6a));
        let odd1 = scale8(vaddq_s32(t6, t5));
        let odd2 = scale8(vsubq_s32(t6, t5));

        [
            clip(vaddq_s32(even0, t7)),
            clip(vaddq_s32(even1, odd1)),
            clip(vaddq_s32(even2, odd2)),
            clip(vaddq_s32(even3, t4)),
            clip(vsubq_s32(even3, t4)),
            clip(vsubq_s32(even2, odd2)),
            clip(vsubq_s32(even1, odd1)),
            clip(vsubq_s32(even0, t7)),
        ]
    }

    #[target_feature(enable = "neon")]
    unsafe fn adst8_neon(
        [in0, in1, in2, in3, in4, in5, in6, in7]: [int32x4_t; 8],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 8] {
        let round12 = vdupq_n_s32(2048);
        let round11 = vdupq_n_s32(1024);
        let round8 = vdupq_n_s32(128);
        let zero = vdupq_n_s32(0);
        let clip = |value| vminq_s32(vmaxq_s32(value, min), max);
        let mul_add_round12 = |a, a_mul, b, b_mul| {
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(a, a_mul), vmulq_n_s32(b, b_mul)),
                round12,
            ))
        };

        let t0a = vaddq_s32(mul_add_round12(in7, -20, in0, 401), in7);
        let t1a = vsubq_s32(mul_add_round12(in7, 401, in0, 20), in0);
        let t2a = vaddq_s32(mul_add_round12(in5, -484, in2, 1931), in5);
        let t3a = vsubq_s32(mul_add_round12(in5, 1931, in2, 484), in2);
        let mut t4a = vshrq_n_s32::<11>(vaddq_s32(
            vaddq_s32(vmulq_n_s32(in3, 1299), vmulq_n_s32(in4, 1583)),
            round11,
        ));
        let mut t5a = vshrq_n_s32::<11>(vaddq_s32(
            vsubq_s32(vmulq_n_s32(in3, 1583), vmulq_n_s32(in4, 1299)),
            round11,
        ));
        let mut t6a = vaddq_s32(mul_add_round12(in1, 1189, in6, -176), in6);
        let mut t7a = vaddq_s32(mul_add_round12(in1, -176, in6, -1189), in1);

        let t0 = clip(vaddq_s32(t0a, t4a));
        let t1 = clip(vaddq_s32(t1a, t5a));
        let mut t2 = clip(vaddq_s32(t2a, t6a));
        let mut t3 = clip(vaddq_s32(t3a, t7a));
        let t4 = clip(vsubq_s32(t0a, t4a));
        let t5 = clip(vsubq_s32(t1a, t5a));
        let mut t6 = clip(vsubq_s32(t2a, t6a));
        let mut t7 = clip(vsubq_s32(t3a, t7a));

        t4a = vaddq_s32(mul_add_round12(t4, -312, t5, 1567), t4);
        t5a = vsubq_s32(mul_add_round12(t4, 1567, t5, 312), t5);
        t6a = vaddq_s32(mul_add_round12(t7, -312, t6, -1567), t7);
        t7a = vaddq_s32(mul_add_round12(t7, 1567, t6, -312), t6);

        let out0 = clip(vaddq_s32(t0, t2));
        let out7 = vsubq_s32(zero, clip(vaddq_s32(t1, t3)));
        t2 = clip(vsubq_s32(t0, t2));
        t3 = clip(vsubq_s32(t1, t3));
        let out1 = vsubq_s32(zero, clip(vaddq_s32(t4a, t6a)));
        let out6 = clip(vaddq_s32(t5a, t7a));
        t6 = clip(vsubq_s32(t4a, t6a));
        t7 = clip(vsubq_s32(t5a, t7a));

        let scale = |value| vshrq_n_s32::<8>(vaddq_s32(vmulq_n_s32(value, 181), round8));
        let out3 = vsubq_s32(zero, scale(vaddq_s32(t2, t3)));
        let out4 = scale(vsubq_s32(t2, t3));
        let out2 = scale(vaddq_s32(t6, t7));
        let out5 = vsubq_s32(zero, scale(vsubq_s32(t6, t7)));

        [out0, out1, out2, out3, out4, out5, out6, out7]
    }

    #[target_feature(enable = "neon")]
    unsafe fn adst8_with_flip_neon(
        values: [int32x4_t; 8],
        flip: bool,
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 8] {
        let values = unsafe { adst8_neon(values, min, max) };
        if flip {
            [
                values[7], values[6], values[5], values[4], values[3], values[2], values[1],
                values[0],
            ]
        } else {
            values
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn dct16_neon(
        [
            in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10, in11, in12, in13, in14,
            in15,
        ]: [int32x4_t; 16],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 16] {
        let round8 = vdupq_n_s32(128);
        let round11 = vdupq_n_s32(1024);
        let round12 = vdupq_n_s32(2048);
        let clip = |value| vminq_s32(vmaxq_s32(value, min), max);
        let scale8 = |value| vshrq_n_s32::<8>(vaddq_s32(vmulq_n_s32(value, 181), round8));
        let mul_add12 = |a, a_mul, b, b_mul| {
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(a, a_mul), vmulq_n_s32(b, b_mul)),
                round12,
            ))
        };

        let [t0, t1, t2, t3, t4, t5, t6, t7] =
            unsafe { dct8_neon([in0, in2, in4, in6, in8, in10, in12, in14], min, max) };
        let t8a = vsubq_s32(mul_add12(in1, 401, in15, 20), in15);
        let t9a = vshrq_n_s32::<11>(vaddq_s32(
            vsubq_s32(vmulq_n_s32(in9, 1583), vmulq_n_s32(in7, 1299)),
            round11,
        ));
        let t10a = vsubq_s32(mul_add12(in5, 1931, in11, 484), in11);
        let t11a = vaddq_s32(mul_add12(in13, -176, in3, -1189), in13);
        let t12a = vaddq_s32(mul_add12(in13, 1189, in3, -176), in3);
        let t13a = vaddq_s32(mul_add12(in5, -484, in11, 1931), in5);
        let t14a = vshrq_n_s32::<11>(vaddq_s32(
            vaddq_s32(vmulq_n_s32(in9, 1299), vmulq_n_s32(in7, 1583)),
            round11,
        ));
        let t15a = vaddq_s32(mul_add12(in1, -20, in15, 401), in1);

        let t8 = clip(vaddq_s32(t8a, t9a));
        let mut t9 = clip(vsubq_s32(t8a, t9a));
        let mut t10 = clip(vsubq_s32(t11a, t10a));
        let mut t11 = clip(vaddq_s32(t11a, t10a));
        let mut t12 = clip(vaddq_s32(t12a, t13a));
        let mut t13 = clip(vsubq_s32(t12a, t13a));
        let mut t14 = clip(vsubq_s32(t15a, t14a));
        let t15 = clip(vaddq_s32(t15a, t14a));

        let t9a = vsubq_s32(mul_add12(t14, 1567, t9, 312), t9);
        let t14a = vaddq_s32(mul_add12(t14, -312, t9, 1567), t14);
        let t10a = vsubq_s32(mul_add12(t13, 312, t10, -1567), t13);
        let t13a = vsubq_s32(mul_add12(t13, 1567, t10, 312), t10);
        let t8a = clip(vaddq_s32(t8, t11));
        t9 = clip(vaddq_s32(t9a, t10a));
        t10 = clip(vsubq_s32(t9a, t10a));
        let t11a = clip(vsubq_s32(t8, t11));
        let t12a = clip(vsubq_s32(t15, t12));
        t13 = clip(vsubq_s32(t14a, t13a));
        t14 = clip(vaddq_s32(t14a, t13a));
        let t15a = clip(vaddq_s32(t15, t12));

        let t10a = scale8(vsubq_s32(t13, t10));
        let t13a = scale8(vaddq_s32(t13, t10));
        t11 = scale8(vsubq_s32(t12a, t11a));
        t12 = scale8(vaddq_s32(t12a, t11a));

        [
            clip(vaddq_s32(t0, t15a)),
            clip(vaddq_s32(t1, t14)),
            clip(vaddq_s32(t2, t13a)),
            clip(vaddq_s32(t3, t12)),
            clip(vaddq_s32(t4, t11)),
            clip(vaddq_s32(t5, t10a)),
            clip(vaddq_s32(t6, t9)),
            clip(vaddq_s32(t7, t8a)),
            clip(vsubq_s32(t7, t8a)),
            clip(vsubq_s32(t6, t9)),
            clip(vsubq_s32(t5, t10a)),
            clip(vsubq_s32(t4, t11)),
            clip(vsubq_s32(t3, t12)),
            clip(vsubq_s32(t2, t13a)),
            clip(vsubq_s32(t1, t14)),
            clip(vsubq_s32(t0, t15a)),
        ]
    }

    #[target_feature(enable = "neon")]
    unsafe fn dct32_neon(
        values: [int32x4_t; 32],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 32] {
        let round11 = vdupq_n_s32(1024);
        let round12 = vdupq_n_s32(2048);
        let clip = |v| vminq_s32(vmaxq_s32(v, min), max);
        let ma12 = |a, am, b, bm| {
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(a, am), vmulq_n_s32(b, bm)),
                round12,
            ))
        };
        let ma11 = |a, am, b, bm| {
            vshrq_n_s32::<11>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(a, am), vmulq_n_s32(b, bm)),
                round11,
            ))
        };
        let [in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10, in11, in12, in13, in14, in15, in16, in17, in18, in19, in20, in21, in22, in23, in24, in25, in26, in27, in28, in29, in30, in31] =
            values;
        let even = unsafe {
            dct16_neon(
                [
                    in0, in2, in4, in6, in8, in10, in12, in14, in16, in18, in20, in22, in24, in26,
                    in28, in30,
                ],
                min,
                max,
            )
        };
        let t16a = vsubq_s32(ma12(in1, 201, in31, 5), in31);
        let t17a = vaddq_s32(ma12(in17, -1061, in15, -2751), in17);
        let t18a = vsubq_s32(ma12(in9, 1751, in23, 393), in23);
        let t19a = vaddq_s32(ma12(in25, -239, in7, -1380), in25);
        let t20a = vsubq_s32(ma12(in5, 995, in27, 123), in27);
        let t21a = vaddq_s32(ma12(in21, -583, in11, -2106), in21);
        let t22a = ma11(in13, 1220, in19, -1645);
        let t23a = vaddq_s32(ma12(in29, -44, in3, -601), in29);
        let t24a = vaddq_s32(ma12(in29, 601, in3, -44), in3);
        let t25a = ma11(in13, 1645, in19, 1220);
        let t26a = vaddq_s32(ma12(in21, 2106, in11, -583), in11);
        let t27a = vaddq_s32(ma12(in5, -123, in27, 995), in5);
        let t28a = vaddq_s32(ma12(in25, 1380, in7, -239), in7);
        let t29a = vaddq_s32(ma12(in9, -393, in23, 1751), in9);
        let t30a = vaddq_s32(ma12(in17, 2751, in15, -1061), in15);
        let t31a = vaddq_s32(ma12(in1, -5, in31, 201), in1);
        let mut t16 = clip(vaddq_s32(t16a, t17a));
        let mut t17 = clip(vsubq_s32(t16a, t17a));
        let mut t18 = clip(vsubq_s32(t19a, t18a));
        let mut t19 = clip(vaddq_s32(t19a, t18a));
        let mut t20 = clip(vaddq_s32(t20a, t21a));
        let mut t21 = clip(vsubq_s32(t20a, t21a));
        let mut t22 = clip(vsubq_s32(t23a, t22a));
        let mut t23 = clip(vaddq_s32(t23a, t22a));
        let mut t24 = clip(vaddq_s32(t24a, t25a));
        let mut t25 = clip(vsubq_s32(t24a, t25a));
        let mut t26 = clip(vsubq_s32(t27a, t26a));
        let mut t27 = clip(vaddq_s32(t27a, t26a));
        let mut t28 = clip(vaddq_s32(t28a, t29a));
        let mut t29 = clip(vsubq_s32(t28a, t29a));
        let mut t30 = clip(vsubq_s32(t31a, t30a));
        let mut t31 = clip(vaddq_s32(t31a, t30a));
        let t17a = vsubq_s32(ma12(t30, 799, t17, 79), t17);
        let t30a = vaddq_s32(ma12(t30, -79, t17, 799), t30);
        let t18a = vsubq_s32(ma12(t29, 79, t18, -799), t29);
        let t29a = vsubq_s32(ma12(t29, 799, t18, 79), t18);
        let t21a = ma11(t26, 1703, t21, -1138);
        let t26a = ma11(t26, 1138, t21, 1703);
        let t22a = ma11(t25, -1138, t22, -1703);
        let t25a = ma11(t25, 1703, t22, -1138);
        let t16a = clip(vaddq_s32(t16, t19));
        t17 = clip(vaddq_s32(t17a, t18a));
        t18 = clip(vsubq_s32(t17a, t18a));
        let t19a = clip(vsubq_s32(t16, t19));
        let t20a = clip(vsubq_s32(t23, t20));
        t21 = clip(vsubq_s32(t22a, t21a));
        t22 = clip(vaddq_s32(t22a, t21a));
        let t23a = clip(vaddq_s32(t23, t20));
        let t24a = clip(vaddq_s32(t24, t27));
        t25 = clip(vaddq_s32(t25a, t26a));
        t26 = clip(vsubq_s32(t25a, t26a));
        let t27a = clip(vsubq_s32(t24, t27));
        let t28a = clip(vsubq_s32(t31, t28));
        t29 = clip(vsubq_s32(t30a, t29a));
        t30 = clip(vaddq_s32(t30a, t29a));
        let t31a = clip(vaddq_s32(t31, t28));
        let t18a = vsubq_s32(ma12(t29, 1567, t18, 312), t18);
        let t29a = vaddq_s32(ma12(t29, -312, t18, 1567), t29);
        t19 = vsubq_s32(ma12(t28a, 1567, t19a, 312), t19a);
        t28 = vaddq_s32(ma12(t28a, -312, t19a, 1567), t28a);
        t20 = vsubq_s32(ma12(t27a, 312, t20a, -1567), t27a);
        t27 = vsubq_s32(ma12(t27a, 1567, t20a, 312), t20a);
        let t21a = vsubq_s32(ma12(t26, 312, t21, -1567), t26);
        let t26a = vsubq_s32(ma12(t26, 1567, t21, 312), t21);
        t16 = clip(vaddq_s32(t16a, t23a));
        let t17a = clip(vaddq_s32(t17, t22));
        t18 = clip(vaddq_s32(t18a, t21a));
        let t19a = clip(vaddq_s32(t19, t20));
        let t20a = clip(vsubq_s32(t19, t20));
        t21 = clip(vsubq_s32(t18a, t21a));
        let t22a = clip(vsubq_s32(t17, t22));
        t23 = clip(vsubq_s32(t16a, t23a));
        t24 = clip(vsubq_s32(t31a, t24a));
        let t25a = clip(vsubq_s32(t30, t25));
        t26 = clip(vsubq_s32(t29a, t26a));
        let t27a = clip(vsubq_s32(t28, t27));
        let t28a = clip(vaddq_s32(t28, t27));
        t29 = clip(vaddq_s32(t29a, t26a));
        let t30a = clip(vaddq_s32(t30, t25));
        t31 = clip(vaddq_s32(t31a, t24a));
        t20 = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vsubq_s32(t27a, t20a), 181),
            vdupq_n_s32(128),
        ));
        t27 = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vaddq_s32(t27a, t20a), 181),
            vdupq_n_s32(128),
        ));
        let t21a = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vsubq_s32(t26, t21), 181),
            vdupq_n_s32(128),
        ));
        let t26a = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vaddq_s32(t26, t21), 181),
            vdupq_n_s32(128),
        ));
        t22 = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vsubq_s32(t25a, t22a), 181),
            vdupq_n_s32(128),
        ));
        t25 = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vaddq_s32(t25a, t22a), 181),
            vdupq_n_s32(128),
        ));
        let t23a = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vsubq_s32(t24, t23), 181),
            vdupq_n_s32(128),
        ));
        let t24a = vshrq_n_s32::<8>(vaddq_s32(
            vmulq_n_s32(vaddq_s32(t24, t23), 181),
            vdupq_n_s32(128),
        ));
        [
            clip(vaddq_s32(even[0], t31)),
            clip(vaddq_s32(even[1], t30a)),
            clip(vaddq_s32(even[2], t29)),
            clip(vaddq_s32(even[3], t28a)),
            clip(vaddq_s32(even[4], t27)),
            clip(vaddq_s32(even[5], t26a)),
            clip(vaddq_s32(even[6], t25)),
            clip(vaddq_s32(even[7], t24a)),
            clip(vaddq_s32(even[8], t23a)),
            clip(vaddq_s32(even[9], t22)),
            clip(vaddq_s32(even[10], t21a)),
            clip(vaddq_s32(even[11], t20)),
            clip(vaddq_s32(even[12], t19a)),
            clip(vaddq_s32(even[13], t18)),
            clip(vaddq_s32(even[14], t17a)),
            clip(vaddq_s32(even[15], t16)),
            clip(vsubq_s32(even[15], t16)),
            clip(vsubq_s32(even[14], t17a)),
            clip(vsubq_s32(even[13], t18)),
            clip(vsubq_s32(even[12], t19a)),
            clip(vsubq_s32(even[11], t20)),
            clip(vsubq_s32(even[10], t21a)),
            clip(vsubq_s32(even[9], t22)),
            clip(vsubq_s32(even[8], t23a)),
            clip(vsubq_s32(even[7], t24a)),
            clip(vsubq_s32(even[6], t25)),
            clip(vsubq_s32(even[5], t26a)),
            clip(vsubq_s32(even[4], t27)),
            clip(vsubq_s32(even[3], t28a)),
            clip(vsubq_s32(even[2], t29)),
            clip(vsubq_s32(even[1], t30a)),
            clip(vsubq_s32(even[0], t31)),
        ]
    }

    #[target_feature(enable = "neon")]
    unsafe fn adst16_neon(
        [
            in0, in1, in2, in3, in4, in5, in6, in7, in8, in9, in10, in11, in12, in13, in14,
            in15,
        ]: [int32x4_t; 16],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 16] {
        let round12 = vdupq_n_s32(2048);
        let round11 = vdupq_n_s32(1024);
        let round8 = vdupq_n_s32(128);
        let zero = vdupq_n_s32(0);
        let clip = |value| vminq_s32(vmaxq_s32(value, min), max);
        let mul_add12 = |a, a_mul, b, b_mul| {
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(a, a_mul), vmulq_n_s32(b, b_mul)),
                round12,
            ))
        };

        let mut t0 = vaddq_s32(mul_add12(in15, -5, in0, 201), in15);
        let mut t1 = vsubq_s32(mul_add12(in15, 201, in0, 5), in0);
        let mut t2 = vaddq_s32(mul_add12(in13, -123, in2, 995), in13);
        let mut t3 = vsubq_s32(mul_add12(in13, 995, in2, 123), in2);
        let mut t4 = vaddq_s32(mul_add12(in11, -393, in4, 1751), in11);
        let mut t5 = vsubq_s32(mul_add12(in11, 1751, in4, 393), in4);
        let mut t6 = vshrq_n_s32::<11>(vaddq_s32(
            vaddq_s32(vmulq_n_s32(in9, 1645), vmulq_n_s32(in6, 1220)),
            round11,
        ));
        let mut t7 = vshrq_n_s32::<11>(vaddq_s32(
            vsubq_s32(vmulq_n_s32(in9, 1220), vmulq_n_s32(in6, 1645)),
            round11,
        ));
        let mut t8 = vaddq_s32(mul_add12(in7, 2751, in8, -1061), in8);
        let mut t9 = vaddq_s32(mul_add12(in7, -1061, in8, -2751), in7);
        let mut t10 = vaddq_s32(mul_add12(in5, 2106, in10, -583), in10);
        let mut t11 = vaddq_s32(mul_add12(in5, -583, in10, -2106), in5);
        let mut t12 = vaddq_s32(mul_add12(in3, 1380, in12, -239), in12);
        let mut t13 = vaddq_s32(mul_add12(in3, -239, in12, -1380), in3);
        let mut t14 = vaddq_s32(mul_add12(in1, 601, in14, -44), in14);
        let mut t15 = vaddq_s32(mul_add12(in1, -44, in14, -601), in1);

        let t0a = clip(vaddq_s32(t0, t8));
        let t1a = clip(vaddq_s32(t1, t9));
        let mut t2a = clip(vaddq_s32(t2, t10));
        let mut t3a = clip(vaddq_s32(t3, t11));
        let mut t4a = clip(vaddq_s32(t4, t12));
        let mut t5a = clip(vaddq_s32(t5, t13));
        let mut t6a = clip(vaddq_s32(t6, t14));
        let mut t7a = clip(vaddq_s32(t7, t15));
        let mut t8a = clip(vsubq_s32(t0, t8));
        let mut t9a = clip(vsubq_s32(t1, t9));
        let mut t10a = clip(vsubq_s32(t2, t10));
        let mut t11a = clip(vsubq_s32(t3, t11));
        let mut t12a = clip(vsubq_s32(t4, t12));
        let mut t13a = clip(vsubq_s32(t5, t13));
        let mut t14a = clip(vsubq_s32(t6, t14));
        let mut t15a = clip(vsubq_s32(t7, t15));

        t8 = vaddq_s32(mul_add12(t8a, -79, t9a, 799), t8a);
        t9 = vsubq_s32(mul_add12(t8a, 799, t9a, 79), t9a);
        t10 = vaddq_s32(mul_add12(t10a, 2276, t11a, -690), t11a);
        t11 = vaddq_s32(mul_add12(t10a, -690, t11a, -2276), t10a);
        t12 = vaddq_s32(mul_add12(t13a, -79, t12a, -799), t13a);
        t13 = vaddq_s32(mul_add12(t13a, 799, t12a, -79), t12a);
        t14 = vsubq_s32(mul_add12(t15a, 2276, t14a, 690), t14a);
        t15 = vaddq_s32(mul_add12(t15a, -690, t14a, 2276), t15a);

        t0 = clip(vaddq_s32(t0a, t4a));
        t1 = clip(vaddq_s32(t1a, t5a));
        t2 = clip(vaddq_s32(t2a, t6a));
        t3 = clip(vaddq_s32(t3a, t7a));
        t4 = clip(vsubq_s32(t0a, t4a));
        t5 = clip(vsubq_s32(t1a, t5a));
        t6 = clip(vsubq_s32(t2a, t6a));
        t7 = clip(vsubq_s32(t3a, t7a));
        t8a = clip(vaddq_s32(t8, t12));
        t9a = clip(vaddq_s32(t9, t13));
        t10a = clip(vaddq_s32(t10, t14));
        t11a = clip(vaddq_s32(t11, t15));
        t12a = clip(vsubq_s32(t8, t12));
        t13a = clip(vsubq_s32(t9, t13));
        t14a = clip(vsubq_s32(t10, t14));
        t15a = clip(vsubq_s32(t11, t15));

        t4a = vaddq_s32(mul_add12(t4, -312, t5, 1567), t4);
        t5a = vsubq_s32(mul_add12(t4, 1567, t5, 312), t5);
        t6a = vaddq_s32(mul_add12(t7, -312, t6, -1567), t7);
        t7a = vaddq_s32(mul_add12(t7, 1567, t6, -312), t6);
        t12 = vaddq_s32(mul_add12(t12a, -312, t13a, 1567), t12a);
        t13 = vsubq_s32(mul_add12(t12a, 1567, t13a, 312), t13a);
        t14 = vaddq_s32(mul_add12(t15a, -312, t14a, -1567), t15a);
        t15 = vaddq_s32(mul_add12(t15a, 1567, t14a, -312), t14a);

        let out0 = clip(vaddq_s32(t0, t2));
        let out15 = vsubq_s32(zero, clip(vaddq_s32(t1, t3)));
        t2a = clip(vsubq_s32(t0, t2));
        t3a = clip(vsubq_s32(t1, t3));
        let out3 = vsubq_s32(zero, clip(vaddq_s32(t4a, t6a)));
        let out12 = clip(vaddq_s32(t5a, t7a));
        t6 = clip(vsubq_s32(t4a, t6a));
        t7 = clip(vsubq_s32(t5a, t7a));
        let out1 = vsubq_s32(zero, clip(vaddq_s32(t8a, t10a)));
        let out14 = clip(vaddq_s32(t9a, t11a));
        t10 = clip(vsubq_s32(t8a, t10a));
        t11 = clip(vsubq_s32(t9a, t11a));
        let out2 = clip(vaddq_s32(t12, t14));
        let out13 = vsubq_s32(zero, clip(vaddq_s32(t13, t15)));
        t14a = clip(vsubq_s32(t12, t14));
        t15a = clip(vsubq_s32(t13, t15));
        let scale = |value| vshrq_n_s32::<8>(vaddq_s32(vmulq_n_s32(value, 181), round8));
        [
            out0,
            out1,
            out2,
            out3,
            scale(vaddq_s32(t6, t7)),
            vsubq_s32(zero, scale(vaddq_s32(t14a, t15a))),
            scale(vaddq_s32(t10, t11)),
            vsubq_s32(zero, scale(vaddq_s32(t2a, t3a))),
            scale(vsubq_s32(t2a, t3a)),
            vsubq_s32(zero, scale(vsubq_s32(t10, t11))),
            scale(vsubq_s32(t14a, t15a)),
            vsubq_s32(zero, scale(vsubq_s32(t6, t7))),
            out12,
            out13,
            out14,
            out15,
        ]
    }

    #[target_feature(enable = "neon")]
    unsafe fn adst4_with_flip_neon(values: int32x4_t, flip: bool) -> int32x4_t {
        let values = unsafe { adst4_neon(values) };
        if !flip {
            return values;
        }
        let mut out = vsetq_lane_s32::<0>(vgetq_lane_s32::<3>(values), values);
        out = vsetq_lane_s32::<1>(vgetq_lane_s32::<2>(values), out);
        out = vsetq_lane_s32::<2>(vgetq_lane_s32::<1>(values), out);
        vsetq_lane_s32::<3>(vgetq_lane_s32::<0>(values), out)
    }

    #[target_feature(enable = "neon")]
    unsafe fn dct4_neon(values: int32x4_t, min: int32x4_t, max: int32x4_t) -> int32x4_t {
        let in0 = vdupq_laneq_s32::<0>(values);
        let in1 = vdupq_laneq_s32::<1>(values);
        let in2 = vdupq_laneq_s32::<2>(values);
        let in3 = vdupq_laneq_s32::<3>(values);
        let round8 = vdupq_n_s32(128);
        let round12 = vdupq_n_s32(2048);
        let clip = |value| vminq_s32(vmaxq_s32(value, min), max);
        let scale8 = |value| vshrq_n_s32::<8>(vaddq_s32(vmulq_n_s32(value, 181), round8));

        let t0 = scale8(vaddq_s32(in0, in2));
        let t1 = scale8(vsubq_s32(in0, in2));
        let t2 = vsubq_s32(
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(in1, 1567), vmulq_n_s32(in3, 312)),
                round12,
            )),
            in3,
        );
        let t3 = vaddq_s32(
            vshrq_n_s32::<12>(vaddq_s32(
                vaddq_s32(vmulq_n_s32(in1, -312), vmulq_n_s32(in3, 1567)),
                round12,
            )),
            in1,
        );

        let mut out = vsetq_lane_s32::<0>(vgetq_lane_s32::<0>(clip(vaddq_s32(t0, t3))), values);
        out = vsetq_lane_s32::<1>(vgetq_lane_s32::<0>(clip(vaddq_s32(t1, t2))), out);
        out = vsetq_lane_s32::<2>(vgetq_lane_s32::<0>(clip(vsubq_s32(t1, t2))), out);
        vsetq_lane_s32::<3>(vgetq_lane_s32::<0>(clip(vsubq_s32(t0, t3))), out)
    }

    #[target_feature(enable = "neon")]
    unsafe fn itx4_neon<const KIND: u8>(
        values: int32x4_t,
        min: int32x4_t,
        max: int32x4_t,
    ) -> int32x4_t {
        match KIND {
            0 => unsafe { identity4_neon(values) },
            1 => unsafe { adst4_with_flip_neon(values, false) },
            2 => unsafe { adst4_with_flip_neon(values, true) },
            3 => unsafe { dct4_neon(values, min, max) },
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn itx8_neon<const KIND: u8>(
        values: [int32x4_t; 8],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 8] {
        match KIND {
            0 => values.map(|value| vaddq_s32(value, value)),
            1 => unsafe { adst8_with_flip_neon(values, false, min, max) },
            2 => unsafe { adst8_with_flip_neon(values, true, min, max) },
            3 => unsafe { dct8_neon(values, min, max) },
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn itx16_neon<const KIND: u8>(
        values: [int32x4_t; 16],
        min: int32x4_t,
        max: int32x4_t,
    ) -> [int32x4_t; 16] {
        match KIND {
            0 => values.map(|value| unsafe { identity16_neon(value) }),
            1 => unsafe { adst16_neon(values, min, max) },
            2 => {
                let mut values = unsafe { adst16_neon(values, min, max) };
                values.reverse();
                values
            }
            3 => unsafe { dct16_neon(values, min, max) },
            _ => unreachable!(),
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_8x32_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(2);
        let mut tmp = [[0i32; 8]; 32];
        for batch in 0..8 {
            let values: [int32x4_t; 8] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] =
                    core::array::from_fn(|y| coeff[batch * 4 + y + x * 32].as_::<i32>());
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { dct8_neon(values, row_min, row_max) };
            let values = values.map(|v| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<2>(vaddq_s32(v, round)), col_min),
                    col_max,
                )
            });
            let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
            let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
            for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
                unsafe {
                    vst1q_s32(tmp[batch * 4 + y][..4].as_mut_ptr(), left);
                    vst1q_s32(tmp[batch * 4 + y][4..].as_mut_ptr(), right);
                }
            }
        }
        coeff.fill(0.into());
        for block in 0..2 {
            let values: [int32x4_t; 32] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { dct32_neon(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(8);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_32x8_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(2);
        let mut tmp = [[0i32; 32]; 8];
        for batch in 0..2 {
            let values: [int32x4_t; 32] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] =
                    core::array::from_fn(|y| coeff[batch * 4 + y + x * 8].as_::<i32>());
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { dct32_neon(values, row_min, row_max) };
            let values = values.map(|v| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<2>(vaddq_s32(v, round)), col_min),
                    col_max,
                )
            });
            for block in 0..8 {
                let rows = unsafe {
                    transpose_4x4_neon([
                        values[block * 4],
                        values[block * 4 + 1],
                        values[block * 4 + 2],
                        values[block * 4 + 3],
                    ])
                };
                for (y, row) in rows.into_iter().enumerate() {
                    unsafe { vst1q_s32(tmp[batch * 4 + y][block * 4..].as_mut_ptr(), row) }
                }
            }
        }
        coeff.fill(0.into());
        for block in 0..8 {
            let values: [int32x4_t; 8] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { dct8_neon(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(32);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_16x32_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..512];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(1);
        let mut tmp = [[0i32; 16]; 32];
        for batch in 0..8 {
            let values: [int32x4_t; 16] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] = core::array::from_fn(|y| {
                    coeff[batch * 4 + y + x * 32].as_::<i32>() * 181 + 128 >> 8
                });
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { dct16_neon(values, row_min, row_max) };
            let values = values.map(|v| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(v, round)), col_min),
                    col_max,
                )
            });
            for block in 0..4 {
                let rows = unsafe {
                    transpose_4x4_neon([
                        values[block * 4],
                        values[block * 4 + 1],
                        values[block * 4 + 2],
                        values[block * 4 + 3],
                    ])
                };
                for (y, row) in rows.into_iter().enumerate() {
                    unsafe { vst1q_s32(tmp[batch * 4 + y][block * 4..].as_mut_ptr(), row) }
                }
            }
        }
        coeff.fill(0.into());
        for block in 0..4 {
            let values: [int32x4_t; 32] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { dct32_neon(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(16);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_32x16_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..512];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(1);
        let mut tmp = [[0i32; 32]; 16];
        for batch in 0..4 {
            let values: [int32x4_t; 32] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] = core::array::from_fn(|y| {
                    coeff[batch * 4 + y + x * 16].as_::<i32>() * 181 + 128 >> 8
                });
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { dct32_neon(values, row_min, row_max) };
            let values = values.map(|v| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(v, round)), col_min),
                    col_max,
                )
            });
            for block in 0..8 {
                let rows = unsafe {
                    transpose_4x4_neon([
                        values[block * 4],
                        values[block * 4 + 1],
                        values[block * 4 + 2],
                        values[block * 4 + 3],
                    ])
                };
                for (y, row) in rows.into_iter().enumerate() {
                    unsafe { vst1q_s32(tmp[batch * 4 + y][block * 4..].as_mut_ptr(), row) }
                }
            }
        }
        coeff.fill(0.into());
        for block in 0..8 {
            let values: [int32x4_t; 16] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { dct16_neon(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(32);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx16x16_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(2);
        let mut tmp = [[0i32; 16]; 16];
        for batch in 0..4 {
            let values: [int32x4_t; 16] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] =
                    core::array::from_fn(|y| coeff[batch * 4 + y + x * 16].as_::<i32>());
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { itx16_neon::<FIRST_KIND>(values, row_min, row_max) };
            let values = values.map(|v| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<2>(vaddq_s32(v, round)), col_min),
                    col_max,
                )
            });
            for block in 0..4 {
                let rows = unsafe {
                    transpose_4x4_neon([
                        values[block * 4],
                        values[block * 4 + 1],
                        values[block * 4 + 2],
                        values[block * 4 + 3],
                    ])
                };
                for (y, row) in rows.into_iter().enumerate() {
                    unsafe { vst1q_s32(tmp[batch * 4 + y][block * 4..].as_mut_ptr(), row) }
                }
            }
        }
        coeff.fill(0.into());
        for block in 0..4 {
            let values: [int32x4_t; 16] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { itx16_neon::<SECOND_KIND>(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(16);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_4x4_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..16];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>()));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|row| unsafe { identity4_neon(row) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        coeff.fill(0.into());

        rows = unsafe { transpose_4x4_neon(rows) };
        rows = rows.map(|row| unsafe { identity4_neon(row) });
        rows = unsafe { transpose_4x4_neon(rows) };
        let mut values = [[0i32; 4]; 4];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }

        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_adst_4x4_neon_erased<
        BD: BitDepth,
        const FIRST_FLIP: bool,
        const SECOND_FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..16];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>()));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|row| unsafe { adst4_with_flip_neon(row, FIRST_FLIP) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        coeff.fill(0.into());

        rows = unsafe { transpose_4x4_neon(rows) };
        rows = rows.map(|row| unsafe { adst4_with_flip_neon(row, SECOND_FLIP) });
        rows = unsafe { transpose_4x4_neon(rows) };
        let mut values = [[0i32; 4]; 4];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }

        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx4_4x4_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..16];
        let bd = BD::from_c(bitdepth_max);
        let row_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 7
        };
        let row_clip_max = !row_clip_min;
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>()));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        rows = rows.map(|row| unsafe { itx4_neon::<FIRST_KIND>(row, row_min, row_max) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        coeff.fill(0.into());

        rows = unsafe { transpose_4x4_neon(rows) };
        rows = rows.map(|row| unsafe { itx4_neon::<SECOND_KIND>(row, col_min, col_max) });
        rows = unsafe { transpose_4x4_neon(rows) };
        let mut values = [[0i32; 4]; 4];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }

        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_4x8_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|row| unsafe { identity4_neon(row) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        // The vertical identity-8 transform is a lane-wise multiply by two.
        rows = rows.map(|row| vaddq_s32(row, row));
        coeff.fill(0.into());

        let mut values = [[0i32; 4]; 8];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }
        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx4x8_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| unsafe { itx4_neon::<FIRST_KIND>(row, row_min, row_max) });
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        rows = unsafe { itx8_neon::<SECOND_KIND>(rows, col_min, col_max) };
        coeff.fill(0.into());

        for (y, value) in rows.into_iter().enumerate() {
            let mut values = [0i32; 4];
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), value) };
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_4x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|row| unsafe { adst4_with_flip_neon(row, FLIP) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        // The vertical identity-8 transform is a lane-wise multiply by two.
        rows = rows.map(|row| vaddq_s32(row, row));
        coeff.fill(0.into());

        let mut values = [[0i32; 4]; 8];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }
        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_4x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|value| unsafe { identity4_neon(value) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        rows = unsafe { adst8_with_flip_neon(rows, FLIP, col_min, col_max) };
        coeff.fill(0.into());

        for (y, value) in rows.into_iter().enumerate() {
            let mut values = [0i32; 4];
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), value) };
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_4x16_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 16] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>()));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|row| unsafe { identity4_neon(row) });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        // 4x16 has the intermediate one-bit rounding shift required by AV1.
        let round = vdupq_n_s32(1);
        rows = rows.map(|row| vshrq_n_s32::<1>(vaddq_s32(row, round)));
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        rows = rows.map(|row| unsafe { identity16_neon(row) });
        coeff.fill(0.into());

        let mut values = [[0i32; 4]; 16];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }
        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_4x16_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 16] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>()));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|value| unsafe { identity4_neon(value) });
        let round = vdupq_n_s32(1);
        rows = rows.map(|value| vshrq_n_s32::<1>(vaddq_s32(value, round)));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        rows = unsafe { adst16_neon(rows, col_min, col_max) };
        if FLIP {
            rows.reverse();
        }
        coeff.fill(0.into());

        for (y, value) in rows.into_iter().enumerate() {
            let mut values = [0i32; 4];
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), value) };
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_4x16_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 4]; 16] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>()));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        rows = rows.map(|row| unsafe { adst4_with_flip_neon(row, FLIP) });
        // 4x16 has the intermediate one-bit rounding shift required by AV1.
        let round = vdupq_n_s32(1);
        rows = rows.map(|row| vshrq_n_s32::<1>(vaddq_s32(row, round)));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        rows = rows.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        rows = rows.map(|row| unsafe { identity16_neon(row) });
        coeff.fill(0.into());

        let mut values = [[0i32; 4]; 16];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }
        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_4x16_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let rows: [[i32; 4]; 16] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>()));
        // SAFETY: Each row has four i32 lanes.
        let mut rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        rows = rows.map(|row| unsafe { dct4_neon(row, row_min, row_max) });
        // AV1's 4x16 rectangular transform has a one-bit intermediate round.
        let round = vdupq_n_s32(1);
        rows = rows.map(|row| {
            vminq_s32(
                vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(row, round)), col_min),
                col_max,
            )
        });
        rows = unsafe { dct16_neon(rows, col_min, col_max) };
        coeff.fill(0.into());

        for (y, row) in rows.into_iter().enumerate() {
            let mut values = [0i32; 4];
            // SAFETY: `values` has four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
            let dst = dst + (y as isize * dst.pixel_stride::<BD>());
            let dst = &mut *dst.slice_mut::<BD>(4);
            for (dst, value) in dst.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_8x4_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 4] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        // The horizontal identity-8 transform is a lane-wise multiply by two.
        left = left.map(|row| vaddq_s32(row, row));
        right = right.map(|row| vaddq_s32(row, row));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        left = left.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        right = right.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        left = unsafe { transpose_4x4_neon(left) };
        right = unsafe { transpose_4x4_neon(right) };
        left = left.map(|column| unsafe { identity4_neon(column) });
        right = right.map(|column| unsafe { identity4_neon(column) });
        left = unsafe { transpose_4x4_neon(left) };
        right = unsafe { transpose_4x4_neon(right) };
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx8x4_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 4] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>() * 181 + 128 >> 8)
        });
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let left = unsafe { transpose_4x4_neon(rows.map(|row| vld1q_s32(row[..4].as_ptr()))) };
        let right = unsafe { transpose_4x4_neon(rows.map(|row| vld1q_s32(row[4..].as_ptr()))) };
        let mut values = unsafe {
            itx8_neon::<FIRST_KIND>(
                [
                    left[0], left[1], left[2], left[3], right[0], right[1], right[2], right[3],
                ],
                row_min,
                row_max,
            )
        };
        values = values.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        values = values.map(|value| unsafe { itx4_neon::<SECOND_KIND>(value, col_min, col_max) });
        let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
        let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination chunk has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx8x8_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(1);
        let mut tmp = [[0i32; 8]; 8];

        for batch in 0..2 {
            let rows: [[i32; 8]; 4] = core::array::from_fn(|y| {
                core::array::from_fn(|x| coeff[batch * 4 + y + x * 8].as_::<i32>())
            });
            let left = unsafe { transpose_4x4_neon(rows.map(|row| vld1q_s32(row[..4].as_ptr()))) };
            let right = unsafe { transpose_4x4_neon(rows.map(|row| vld1q_s32(row[4..].as_ptr()))) };
            let values = unsafe {
                itx8_neon::<FIRST_KIND>(
                    [
                        left[0], left[1], left[2], left[3], right[0], right[1], right[2], right[3],
                    ],
                    row_min,
                    row_max,
                )
            };
            let values = values.map(|value| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(value, round)), col_min),
                    col_max,
                )
            });
            let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
            let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
            for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
                // SAFETY: Each temporary row has two writable groups of four i32 lanes.
                unsafe {
                    vst1q_s32(tmp[batch * 4 + y][..4].as_mut_ptr(), left);
                    vst1q_s32(tmp[batch * 4 + y][4..].as_mut_ptr(), right);
                }
            }
        }
        coeff.fill(0.into());

        for block in 0..2 {
            let values =
                unsafe { core::array::from_fn(|y| vld1q_s32(tmp[y][block * 4..].as_ptr())) };
            let values = unsafe { itx8_neon::<SECOND_KIND>(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                // SAFETY: `output` has exactly four writable i32 lanes.
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(8);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_8x4_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 4] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>() * 181 + 128 >> 8)
        });
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        left = unsafe { transpose_4x4_neon(left) };
        right = unsafe { transpose_4x4_neon(right) };
        let mut values = unsafe {
            adst8_with_flip_neon(
                [
                    left[0], left[1], left[2], left[3], right[0], right[1], right[2], right[3],
                ],
                FLIP,
                row_min,
                row_max,
            )
        };
        values = values.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        let mut left = [values[0], values[1], values[2], values[3]];
        let mut right = [values[4], values[5], values[6], values[7]];
        left = left.map(|value| unsafe { identity4_neon(value) });
        right = right.map(|value| unsafe { identity4_neon(value) });
        left = unsafe { transpose_4x4_neon(left) };
        right = unsafe { transpose_4x4_neon(right) };
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination chunk has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_8x4_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..32];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 4] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        // The horizontal identity-8 transform is a lane-wise multiply by two.
        left = left.map(|row| vaddq_s32(row, row));
        right = right.map(|row| vaddq_s32(row, row));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        left = left.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        right = right.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        left = unsafe { transpose_4x4_neon(left) };
        right = unsafe { transpose_4x4_neon(right) };
        left = left.map(|column| unsafe { adst4_with_flip_neon(column, FLIP) });
        right = right.map(|column| unsafe { adst4_with_flip_neon(column, FLIP) });
        left = unsafe { transpose_4x4_neon(left) };
        right = unsafe { transpose_4x4_neon(right) };
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_16x4_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 16]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>()));
        let mut groups = rows.map(|row| unsafe {
            [
                vld1q_s32(row[..4].as_ptr()),
                vld1q_s32(row[4..8].as_ptr()),
                vld1q_s32(row[8..12].as_ptr()),
                vld1q_s32(row[12..].as_ptr()),
            ]
        });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(1);
        for group in &mut groups {
            *group = group.map(|row| unsafe { identity16_neon(row) });
            *group = group.map(|row| vshrq_n_s32::<1>(vaddq_s32(row, round)));
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
            *group = unsafe { transpose_4x4_neon(*group) };
            *group = group.map(|column| unsafe { identity4_neon(column) });
            *group = unsafe { transpose_4x4_neon(*group) };
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 16];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(16);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_16x4_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 16]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>()));
        let blocks: [[int32x4_t; 4]; 4] = rows.map(|row| unsafe {
            [
                vld1q_s32(row[..4].as_ptr()),
                vld1q_s32(row[4..8].as_ptr()),
                vld1q_s32(row[8..12].as_ptr()),
                vld1q_s32(row[12..].as_ptr()),
            ]
        });
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(1);
        let values: [[int32x4_t; 4]; 4] = core::array::from_fn(|block| unsafe {
            transpose_4x4_neon([
                blocks[0][block],
                blocks[1][block],
                blocks[2][block],
                blocks[3][block],
            ])
        });
        let values: [int32x4_t; 16] = core::array::from_fn(|i| values[i / 4][i % 4]);
        let mut values = unsafe { adst16_neon(values, row_min, row_max) };
        values = values.map(|value| vshrq_n_s32::<1>(vaddq_s32(value, round)));
        values = values.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        values = values.map(|value| unsafe { identity4_neon(value) });
        if FLIP {
            values.reverse();
        }
        coeff.fill(0.into());

        for y in 0..4 {
            let blocks: [int32x4_t; 4] = core::array::from_fn(|block| unsafe {
                transpose_4x4_neon([
                    values[block * 4],
                    values[block * 4 + 1],
                    values[block * 4 + 2],
                    values[block * 4 + 3],
                ])[y]
            });
            let mut out = [0i32; 16];
            for (value, out) in blocks.into_iter().zip(out.chunks_exact_mut(4)) {
                // SAFETY: Each output chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(out.as_mut_ptr(), value) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(16);
            for (dst, value) in row.iter_mut().zip(out) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_16x4_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 16]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>()));
        let mut groups = rows.map(|row| unsafe {
            [
                vld1q_s32(row[..4].as_ptr()),
                vld1q_s32(row[4..8].as_ptr()),
                vld1q_s32(row[8..12].as_ptr()),
                vld1q_s32(row[12..].as_ptr()),
            ]
        });
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(1);
        for group in &mut groups {
            *group = group.map(|row| unsafe { identity16_neon(row) });
            *group = group.map(|row| vshrq_n_s32::<1>(vaddq_s32(row, round)));
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        }
        for x in 0..4 {
            let mut columns = [groups[0][x], groups[1][x], groups[2][x], groups[3][x]];
            columns = unsafe { transpose_4x4_neon(columns) };
            columns = columns.map(|column| unsafe { adst4_with_flip_neon(column, FLIP) });
            columns = unsafe { transpose_4x4_neon(columns) };
            for y in 0..4 {
                groups[y][x] = columns[y];
            }
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 16];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(16);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_dct_dct_16x4_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let columns: [int32x4_t; 16] = core::array::from_fn(|x| {
            let lanes: [i32; 4] = core::array::from_fn(|y| coeff[y + x * 4].as_::<i32>());
            // SAFETY: `lanes` has four readable i32 lanes.
            unsafe { vld1q_s32(lanes.as_ptr()) }
        });
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let mut columns = unsafe { dct16_neon(columns, row_min, row_max) };
        // AV1's 16x4 rectangular transform has a one-bit intermediate round.
        let round = vdupq_n_s32(1);
        columns = columns.map(|column| {
            let column = vminq_s32(
                vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(column, round)), col_min),
                col_max,
            );
            // SAFETY: `column` contains the four rows for this output column.
            unsafe { dct4_neon(column, col_min, col_max) }
        });
        coeff.fill(0.into());

        let mut values = [[0i32; 16]; 4];
        for (x, column) in columns.into_iter().enumerate() {
            let mut lanes = [0i32; 4];
            // SAFETY: `lanes` has four writable i32 lanes.
            unsafe { vst1q_s32(lanes.as_mut_ptr(), column) };
            for (row, value) in values.iter_mut().zip(lanes) {
                row[x] = value;
            }
        }
        for (y, values) in values.into_iter().enumerate() {
            let dst = dst + (y as isize * dst.pixel_stride::<BD>());
            let dst = &mut *dst.slice_mut::<BD>(16);
            for (dst, value) in dst.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_8x8_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 8] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>()));
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        let round = vdupq_n_s32(1);
        left = left.map(|row| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(row, row), round)));
        right = right.map(|row| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(row, row), round)));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        left = left.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        right = right.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        // The vertical identity-8 transform is a lane-wise multiply by two.
        left = left.map(|row| vaddq_s32(row, row));
        right = right.map(|row| vaddq_s32(row, row));
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_8x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 8] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>()));
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(1);
        let mut groups: [[int32x4_t; 8]; 2] = core::array::from_fn(|group| unsafe {
            core::array::from_fn(|x| {
                let lanes = [
                    rows[group * 4][x],
                    rows[group * 4 + 1][x],
                    rows[group * 4 + 2][x],
                    rows[group * 4 + 3][x],
                ];
                vld1q_s32(lanes.as_ptr())
            })
        });
        for group in &mut groups {
            *group = unsafe { adst8_with_flip_neon(*group, FLIP, row_min, row_max) };
            *group = group.map(|value| vshrq_n_s32::<1>(vaddq_s32(value, round)));
            *group = group.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
            // The vertical identity-8 transform is a lane-wise multiply by two.
            *group = group.map(|value| vaddq_s32(value, value));
        }
        coeff.fill(0.into());

        for (group, values) in groups.into_iter().enumerate() {
            let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
            let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
            for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
                let mut values = [0i32; 8];
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe {
                    vst1q_s32(values[..4].as_mut_ptr(), left);
                    vst1q_s32(values[4..].as_mut_ptr(), right);
                }
                let row = dst + ((group * 4 + y) as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(8);
                for (dst, value) in row.iter_mut().zip(values) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_8x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..64];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 8] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>()));
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        let round = vdupq_n_s32(1);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        // Horizontal identity-8, followed by the transform's one-bit rounding shift.
        left = left.map(|value| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(value, value), round)));
        right = right.map(|value| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(value, value), round)));
        left = left.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        right = right.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        left = unsafe { adst8_with_flip_neon(left, FLIP, col_min, col_max) };
        right = unsafe { adst8_with_flip_neon(right, FLIP, col_min, col_max) };
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination chunk has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_8x16_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 16] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        let round = vdupq_n_s32(1);
        left = left.map(|row| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(row, row), round)));
        right = right.map(|row| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(row, row), round)));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        left = left.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        right = right.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        left = left.map(|row| unsafe { identity16_neon(row) });
        right = right.map(|row| unsafe { identity16_neon(row) });
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx8x16_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(1);
        let mut tmp = [[0i32; 8]; 16];

        for batch in 0..4 {
            let values: [int32x4_t; 8] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] = core::array::from_fn(|y| {
                    coeff[batch * 4 + y + x * 16].as_::<i32>() * 181 + 128 >> 8
                });
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { itx8_neon::<FIRST_KIND>(values, row_min, row_max) };
            let values = values.map(|value| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(value, round)), col_min),
                    col_max,
                )
            });
            let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
            let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
            for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
                unsafe {
                    vst1q_s32(tmp[batch * 4 + y][..4].as_mut_ptr(), left);
                    vst1q_s32(tmp[batch * 4 + y][4..].as_mut_ptr(), right);
                }
            }
        }
        coeff.fill(0.into());

        for block in 0..2 {
            let values: [int32x4_t; 16] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { itx16_neon::<SECOND_KIND>(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(8);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_8x16_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 16] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        let round = vdupq_n_s32(1);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        left = left.map(|value| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(value, value), round)));
        right = right.map(|value| vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(value, value), round)));
        left = left.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        right = right.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        left = unsafe { adst16_neon(left, col_min, col_max) };
        right = unsafe { adst16_neon(right, col_min, col_max) };
        if FLIP {
            left.reverse();
            right.reverse();
        }
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination chunk has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_8x16_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 16] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>() * 181 + 128 >> 8)
        });
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(1);
        let mut groups: [[int32x4_t; 8]; 4] = core::array::from_fn(|group| unsafe {
            core::array::from_fn(|x| {
                let lanes = [
                    rows[group * 4][x],
                    rows[group * 4 + 1][x],
                    rows[group * 4 + 2][x],
                    rows[group * 4 + 3][x],
                ];
                vld1q_s32(lanes.as_ptr())
            })
        });
        for group in &mut groups {
            *group = unsafe { adst8_with_flip_neon(*group, FLIP, row_min, row_max) };
            *group = group.map(|value| vshrq_n_s32::<1>(vaddq_s32(value, round)));
            *group = group.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
            *group = group.map(|value| unsafe { identity16_neon(value) });
        }
        coeff.fill(0.into());

        for (group, values) in groups.into_iter().enumerate() {
            let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
            let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
            for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
                let mut values = [0i32; 8];
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe {
                    vst1q_s32(values[..4].as_mut_ptr(), left);
                    vst1q_s32(values[4..].as_mut_ptr(), right);
                }
                let row = dst + ((group * 4 + y) as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(8);
                for (dst, value) in row.iter_mut().zip(values) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_16x8_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 16]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut groups = rows.map(|row| unsafe {
            [
                vld1q_s32(row[..4].as_ptr()),
                vld1q_s32(row[4..8].as_ptr()),
                vld1q_s32(row[8..12].as_ptr()),
                vld1q_s32(row[12..].as_ptr()),
            ]
        });
        let round = vdupq_n_s32(1);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            *group = group.map(|row| unsafe { identity16_neon(row) });
            *group = group.map(|row| vshrq_n_s32::<1>(vaddq_s32(row, round)));
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
            *group = group.map(|row| vaddq_s32(row, row));
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 16];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(16);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_itx16x8_neon_erased<
        BD: BitDepth,
        const FIRST_KIND: u8,
        const SECOND_KIND: u8,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(1);
        let mut tmp = [[0i32; 16]; 8];

        for batch in 0..2 {
            let values: [int32x4_t; 16] = core::array::from_fn(|x| unsafe {
                let lanes: [i32; 4] = core::array::from_fn(|y| {
                    coeff[batch * 4 + y + x * 8].as_::<i32>() * 181 + 128 >> 8
                });
                vld1q_s32(lanes.as_ptr())
            });
            let values = unsafe { itx16_neon::<FIRST_KIND>(values, row_min, row_max) };
            let values = values.map(|value| {
                vminq_s32(
                    vmaxq_s32(vshrq_n_s32::<1>(vaddq_s32(value, round)), col_min),
                    col_max,
                )
            });
            for block in 0..4 {
                let rows = unsafe {
                    transpose_4x4_neon([
                        values[block * 4],
                        values[block * 4 + 1],
                        values[block * 4 + 2],
                        values[block * 4 + 3],
                    ])
                };
                for (y, row) in rows.into_iter().enumerate() {
                    unsafe { vst1q_s32(tmp[batch * 4 + y][block * 4..].as_mut_ptr(), row) };
                }
            }
        }
        coeff.fill(0.into());

        for block in 0..4 {
            let values: [int32x4_t; 8] =
                core::array::from_fn(|y| unsafe { vld1q_s32(tmp[y][block * 4..].as_ptr()) });
            let values = unsafe { itx8_neon::<SECOND_KIND>(values, col_min, col_max) };
            for (y, value) in values.into_iter().enumerate() {
                let mut output = [0i32; 4];
                unsafe { vst1q_s32(output.as_mut_ptr(), value) };
                let row = dst + (y as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(16);
                for (dst, value) in row[block * 4..][..4].iter_mut().zip(output) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_16x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let rows: [[i32; 16]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(!row_clip_min);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(!col_clip_min);
        let round = vdupq_n_s32(1);
        let mut batches: [[int32x4_t; 16]; 2] = core::array::from_fn(|batch| {
            let blocks: [[int32x4_t; 4]; 4] = core::array::from_fn(|y| unsafe {
                core::array::from_fn(|block| {
                    vld1q_s32(rows[batch * 4 + y][block * 4..][..4].as_ptr())
                })
            });
            let values: [[int32x4_t; 4]; 4] = core::array::from_fn(|block| unsafe {
                transpose_4x4_neon([
                    blocks[0][block],
                    blocks[1][block],
                    blocks[2][block],
                    blocks[3][block],
                ])
            });
            core::array::from_fn(|i| values[i / 4][i % 4])
        });
        for batch in &mut batches {
            *batch = unsafe { adst16_neon(*batch, row_min, row_max) };
            *batch = batch.map(|value| vshrq_n_s32::<1>(vaddq_s32(value, round)));
            *batch = batch.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
            *batch = batch.map(|value| vaddq_s32(value, value));
            if FLIP {
                batch.reverse();
            }
        }
        coeff.fill(0.into());
        for batch_y in 0..2 {
            for y in 0..4 {
                let mut out = [0i32; 16];
                for block in 0..4 {
                    let values = unsafe {
                        transpose_4x4_neon([
                            batches[batch_y][block * 4],
                            batches[batch_y][block * 4 + 1],
                            batches[batch_y][block * 4 + 2],
                            batches[batch_y][block * 4 + 3],
                        ])
                    };
                    unsafe { vst1q_s32(out[block * 4..].as_mut_ptr(), values[y]) };
                }
                let row = dst + ((batch_y * 4 + y) as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(16);
                for (dst, value) in row.iter_mut().zip(out) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_16x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..128];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 16]; 8] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut groups = rows.map(|row| unsafe {
            [
                vld1q_s32(row[..4].as_ptr()),
                vld1q_s32(row[4..8].as_ptr()),
                vld1q_s32(row[8..12].as_ptr()),
                vld1q_s32(row[12..].as_ptr()),
            ]
        });
        let round = vdupq_n_s32(1);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            *group = group.map(|value| unsafe { identity16_neon(value) });
            *group = group.map(|value| vshrq_n_s32::<1>(vaddq_s32(value, round)));
            *group = group.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        }
        for x in 0..4 {
            let values = core::array::from_fn(|y| groups[y][x]);
            let values = unsafe { adst8_with_flip_neon(values, FLIP, col_min, col_max) };
            for y in 0..8 {
                groups[y][x] = values[y];
            }
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 16];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(16);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_8x32_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 32] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 32].as_::<i32>()));
        let mut left = unsafe { rows.map(|row| vld1q_s32(row[..4].as_ptr())) };
        let mut right = unsafe { rows.map(|row| vld1q_s32(row[4..].as_ptr())) };
        let round = vdupq_n_s32(2);
        left = left.map(|row| vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(row, row), round)));
        right = right.map(|row| vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(row, row), round)));
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        left = left.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        right = right.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
        left = left.map(|row| vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row)));
        right = right.map(|row| vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row)));
        coeff.fill(0.into());

        for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
            let mut values = [0i32; 8];
            // SAFETY: Each destination has exactly four writable i32 lanes.
            unsafe {
                vst1q_s32(values[..4].as_mut_ptr(), left);
                vst1q_s32(values[4..].as_mut_ptr(), right);
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(8);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_h_adst_8x32_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let (row_clip_min, col_clip_min) = if BD::BITDEPTH == 8 {
            (i16::MIN as i32, i16::MIN as i32)
        } else {
            ((!bitdepth_max) << 7, (!bitdepth_max) << 5)
        };
        let row_clip_max = !row_clip_min;
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 8]; 32] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 32].as_::<i32>()));
        let row_min = vdupq_n_s32(row_clip_min);
        let row_max = vdupq_n_s32(row_clip_max);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        let round = vdupq_n_s32(2);
        let mut groups: [[int32x4_t; 8]; 8] = core::array::from_fn(|group| unsafe {
            core::array::from_fn(|x| {
                let lanes = [
                    rows[group * 4][x],
                    rows[group * 4 + 1][x],
                    rows[group * 4 + 2][x],
                    rows[group * 4 + 3][x],
                ];
                vld1q_s32(lanes.as_ptr())
            })
        });
        for group in &mut groups {
            *group = unsafe { adst8_with_flip_neon(*group, FLIP, row_min, row_max) };
            *group = group.map(|value| vshrq_n_s32::<2>(vaddq_s32(value, round)));
            *group = group.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
            *group = group.map(|value| vaddq_s32(vaddq_s32(value, value), vaddq_s32(value, value)));
        }
        coeff.fill(0.into());

        for (group, values) in groups.into_iter().enumerate() {
            let left = unsafe { transpose_4x4_neon([values[0], values[1], values[2], values[3]]) };
            let right = unsafe { transpose_4x4_neon([values[4], values[5], values[6], values[7]]) };
            for (y, (left, right)) in left.into_iter().zip(right).enumerate() {
                let mut values = [0i32; 8];
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe {
                    vst1q_s32(values[..4].as_mut_ptr(), left);
                    vst1q_s32(values[4..].as_mut_ptr(), right);
                }
                let row = dst + ((group * 4 + y) as isize * dst.pixel_stride::<BD>());
                let row = &mut *row.slice_mut::<BD>(8);
                for (dst, value) in row.iter_mut().zip(values) {
                    *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_32x8_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 32]; 8] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>()));
        let mut groups: [[int32x4_t; 8]; 8] = rows
            .map(|row| unsafe { core::array::from_fn(|i| vld1q_s32(row[i * 4..][..4].as_ptr())) });
        let round = vdupq_n_s32(2);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            // Horizontal identity-32, followed by the transform's two-bit rounding shift.
            *group = group.map(|row| {
                let scaled = vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row));
                vshrq_n_s32::<2>(vaddq_s32(scaled, round))
            });
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
            // The vertical identity-8 transform is a lane-wise multiply by two.
            *group = group.map(|row| vaddq_s32(row, row));
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 32];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(32);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_v_adst_32x8_neon_erased<
        BD: BitDepth,
        const FLIP: bool,
    >(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..256];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 32]; 8] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 8].as_::<i32>()));
        let mut groups: [[int32x4_t; 8]; 8] = rows
            .map(|row| unsafe { core::array::from_fn(|i| vld1q_s32(row[i * 4..][..4].as_ptr())) });
        let round = vdupq_n_s32(2);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            *group = group.map(|value| {
                let scaled = vaddq_s32(vaddq_s32(value, value), vaddq_s32(value, value));
                vshrq_n_s32::<2>(vaddq_s32(scaled, round))
            });
            *group = group.map(|value| vminq_s32(vmaxq_s32(value, col_min), col_max));
        }
        for x in 0..8 {
            let values = core::array::from_fn(|y| groups[y][x]);
            let values = unsafe { adst8_with_flip_neon(values, FLIP, col_min, col_max) };
            for y in 0..8 {
                groups[y][x] = values[y];
            }
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 32];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(32);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_16x32_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..512];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 16]; 32] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 32].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut groups: [[int32x4_t; 4]; 32] = rows
            .map(|row| unsafe { core::array::from_fn(|i| vld1q_s32(row[i * 4..][..4].as_ptr())) });
        let round = vdupq_n_s32(1);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            *group = group.map(|row| unsafe { identity16_neon(row) });
            *group = group.map(|row| vshrq_n_s32::<1>(vaddq_s32(row, round)));
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
            // The vertical identity-32 transform is a lane-wise multiply by four.
            *group = group.map(|row| vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row)));
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 16];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(16);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_32x16_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..512];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 32]; 16] = core::array::from_fn(|y| {
            core::array::from_fn(|x| coeff[y + x * 16].as_::<i32>() * 181 + 128 >> 8)
        });
        let mut groups: [[int32x4_t; 8]; 16] = rows
            .map(|row| unsafe { core::array::from_fn(|i| vld1q_s32(row[i * 4..][..4].as_ptr())) });
        let round = vdupq_n_s32(1);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            *group = group.map(|row| {
                let scaled = vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row));
                vshrq_n_s32::<1>(vaddq_s32(scaled, round))
            });
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
            *group = group.map(|row| unsafe { identity16_neon(row) });
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 32];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(32);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_idtx_32x32_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..1024];
        let bd = BD::from_c(bitdepth_max);
        let col_clip_min = if BD::BITDEPTH == 8 {
            i16::MIN as i32
        } else {
            (!bitdepth_max) << 5
        };
        let col_clip_max = !col_clip_min;

        let rows: [[i32; 32]; 32] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 32].as_::<i32>()));
        let mut groups: [[int32x4_t; 8]; 32] = rows
            .map(|row| unsafe { core::array::from_fn(|i| vld1q_s32(row[i * 4..][..4].as_ptr())) });
        let round = vdupq_n_s32(2);
        let col_min = vdupq_n_s32(col_clip_min);
        let col_max = vdupq_n_s32(col_clip_max);
        for group in &mut groups {
            *group = group.map(|row| {
                let scaled = vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row));
                vshrq_n_s32::<2>(vaddq_s32(scaled, round))
            });
            *group = group.map(|row| vminq_s32(vmaxq_s32(row, col_min), col_max));
            *group = group.map(|row| vaddq_s32(vaddq_s32(row, row), vaddq_s32(row, row)));
        }
        coeff.fill(0.into());

        for (y, groups) in groups.into_iter().enumerate() {
            let mut values = [0i32; 32];
            for (group, values) in groups.into_iter().zip(values.chunks_exact_mut(4)) {
                // SAFETY: Each destination chunk has exactly four writable i32 lanes.
                unsafe { vst1q_s32(values.as_mut_ptr(), group) };
            }
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(32);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + (value + 8 >> 4));
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`itxfm::Fn::call`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe extern "C" fn inv_txfm_add_wht_wht_4x4_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _stride: isize,
        coeff: *mut DynCoef,
        _eob: i32,
        bitdepth_max: i32,
        coeff_len: u16,
        dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `itxfm::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        // SAFETY: `itxfm::Fn::call` passes the actual coefficient length.
        let coeff =
            unsafe { slice::from_raw_parts_mut(coeff.cast::<BD::Coef>(), coeff_len.into()) };
        let coeff = &mut coeff[..16];
        let bd = BD::from_c(bitdepth_max);

        let rows: [[i32; 4]; 4] =
            core::array::from_fn(|y| core::array::from_fn(|x| coeff[y + x * 4].as_::<i32>() >> 2));
        // SAFETY: Every input row contains exactly four i32 lanes.
        let rows = unsafe { rows.map(|row| vld1q_s32(row.as_ptr())) };
        let rows = rows.map(|row| unsafe { wht4_neon(row) });
        let rows = unsafe { transpose_4x4_neon(rows) };
        let rows = rows.map(|row| unsafe { wht4_neon(row) });
        let rows = unsafe { transpose_4x4_neon(rows) };
        let mut values = [[0i32; 4]; 4];
        for (row, values) in rows.into_iter().zip(&mut values) {
            // SAFETY: `values` has exactly four writable i32 lanes.
            unsafe { vst1q_s32(values.as_mut_ptr(), row) };
        }
        coeff.fill(0.into());

        for (y, values) in values.into_iter().enumerate() {
            let row = dst + (y as isize * dst.pixel_stride::<BD>());
            let row = &mut *row.slice_mut::<BD>(4);
            for (dst, value) in row.iter_mut().zip(values) {
                *dst = bd.iclip_pixel((*dst).as_::<i32>() + value);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        #[test]
        fn dct_dc_8bpc_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned([u8; 1024]);

            fn check<const W: usize, const H: usize>(dc: i16) {
                let mut scalar_pixels =
                    Aligned(core::array::from_fn(|i| (i as u8).wrapping_mul(37)));
                let mut neon_pixels = Aligned(scalar_pixels.0);
                let scalar_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, W);
                let neon_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, W);
                let mut scalar_coeff = [0i16; 1024];
                scalar_coeff[0] = dc;
                let mut neon_coeff = scalar_coeff;
                let bd = BitDepth8::new(());

                inv_txfm_add_rust::<W, H, DCT_DCT, BitDepth8>(
                    scalar_dst.with_offset::<BitDepth8>(),
                    &mut scalar_coeff,
                    0,
                    bd,
                );
                itxfm::Fn::new(inv_txfm_add_dct_dct_8bpc_neon_erased::<W, H, BitDepth8>)
                    .call::<BitDepth8>(neon_dst.with_offset::<BitDepth8>(), &mut neon_coeff, 0, bd);

                assert_eq!(scalar_pixels.0, neon_pixels.0, "{W}x{H}, dc={dc}");
                assert_eq!(scalar_coeff, neon_coeff, "{W}x{H}, dc={dc}");
            }

            for dc in [-30_000, -1_024, 1_024, 30_000] {
                check::<4, 4>(dc);
                check::<8, 8>(dc);
                check::<16, 32>(dc);
            }
        }

        #[test]
        fn dct_dc_16bpc_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned([u16; 1024]);

            fn check<const W: usize, const H: usize>(bitdepth_max: u16, dc: i32) {
                let mut scalar_pixels = Aligned(core::array::from_fn(|i| {
                    (i as u16 * 37 + 13) & bitdepth_max
                }));
                let mut neon_pixels = Aligned(scalar_pixels.0);
                let scalar_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, W);
                let neon_dst =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, W);
                let mut scalar_coeff = [0i32; 1024];
                scalar_coeff[0] = dc;
                let mut neon_coeff = scalar_coeff;
                let bd = BitDepth16::new(bitdepth_max);

                inv_txfm_add_rust::<W, H, DCT_DCT, BitDepth16>(
                    scalar_dst.with_offset::<BitDepth16>(),
                    &mut scalar_coeff,
                    0,
                    bd,
                );
                itxfm::Fn::new(inv_txfm_add_dct_dct_16bpc_neon_erased::<W, H, BitDepth16>)
                    .call::<BitDepth16>(
                        neon_dst.with_offset::<BitDepth16>(),
                        &mut neon_coeff,
                        0,
                        bd,
                    );

                assert_eq!(scalar_pixels.0, neon_pixels.0, "{W}x{H}, dc={dc}");
                assert_eq!(scalar_coeff, neon_coeff, "{W}x{H}, dc={dc}");
            }

            for bitdepth_max in [1023, 4095] {
                for dc in [-1_000_000, -1_024, 1_024, 1_000_000] {
                    check::<4, 4>(bitdepth_max, dc);
                    check::<8, 8>(bitdepth_max, dc);
                    check::<16, 32>(bitdepth_max, dc);
                }
            }
        }

        #[cfg(not(feature = "asm"))]
        #[test]
        fn wht4_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 64]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
            let coeff: [i16; 16] =
                core::array::from_fn(|i| ((i as i32 * 83 + 17) % 31 - 15) as i16);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_wht_wht_4x4_rust::<BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_wht_wht_4x4_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 64]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 4);
            let coeff: [i32; 16] = core::array::from_fn(|i| (i as i32 * 631 + 29) % 127 - 63);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_wht_wht_4x4_rust::<BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_wht_wht_4x4_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn dct8_neon_matches_scalar_transform() {
            let cases = [
                [0, 1, -2, 3, -4, 5, -6, 7],
                [-183, 297, -421, 569, -613, 761, -887, 997],
                [2048, -3072, 4096, -5120, 6144, -7168, 8192, -9216],
                [
                    32_000, -32_000, 31_000, -31_000, 30_000, -30_000, 29_000, -29_000,
                ],
            ];
            let values = unsafe {
                core::array::from_fn(|i| {
                    let lanes = [cases[0][i], cases[1][i], cases[2][i], cases[3][i]];
                    vld1q_s32(lanes.as_ptr())
                })
            };
            let min = unsafe { vdupq_n_s32(i16::MIN as i32) };
            let max = unsafe { vdupq_n_s32(i16::MAX as i32) };
            let values = unsafe { dct8_neon(values, min, max) };
            let mut actual = [[0i32; 8]; 4];
            for (i, value) in values.into_iter().enumerate() {
                let mut lanes = [0i32; 4];
                // SAFETY: `lanes` has exactly four writable i32 lanes.
                unsafe { vst1q_s32(lanes.as_mut_ptr(), value) };
                for (actual, lane) in actual.iter_mut().zip(lanes) {
                    actual[i] = lane;
                }
            }
            for (actual, mut expected) in actual.into_iter().zip(cases) {
                rav1d_inv_dct8_1d_c(
                    &mut expected,
                    1.try_into().unwrap(),
                    i16::MIN as i32,
                    i16::MAX as i32,
                );
                assert_eq!(actual, expected);
            }
        }

        #[test]
        fn adst8_neon_matches_scalar_transform() {
            let cases = [
                [0, 1, -2, 3, -4, 5, -6, 7],
                [-183, 297, -421, 569, -613, 761, -887, 997],
                [2048, -3072, 4096, -5120, 6144, -7168, 8192, -9216],
                [
                    32_000, -32_000, 31_000, -31_000, 30_000, -30_000, 29_000, -29_000,
                ],
            ];
            let values = unsafe {
                core::array::from_fn(|i| {
                    let lanes = [cases[0][i], cases[1][i], cases[2][i], cases[3][i]];
                    vld1q_s32(lanes.as_ptr())
                })
            };
            let min = unsafe { vdupq_n_s32(i16::MIN as i32) };
            let max = unsafe { vdupq_n_s32(i16::MAX as i32) };

            for flip in [false, true] {
                let values = unsafe { adst8_with_flip_neon(values, flip, min, max) };
                let mut actual = [[0i32; 8]; 4];
                for (i, value) in values.into_iter().enumerate() {
                    // SAFETY: `lanes` has exactly four writable i32 lanes.
                    let mut lanes = [0i32; 4];
                    unsafe { vst1q_s32(lanes.as_mut_ptr(), value) };
                    for (actual, lane) in actual.iter_mut().zip(lanes) {
                        actual[i] = lane;
                    }
                }
                for (actual, mut expected) in actual.into_iter().zip(cases) {
                    if flip {
                        rav1d_inv_flipadst8_1d_c(
                            &mut expected,
                            1.try_into().unwrap(),
                            i16::MIN as i32,
                            i16::MAX as i32,
                        );
                    } else {
                        rav1d_inv_adst8_1d_c(
                            &mut expected,
                            1.try_into().unwrap(),
                            i16::MIN as i32,
                            i16::MAX as i32,
                        );
                    }
                    assert_eq!(actual, expected, "flip={flip}");
                }
            }
        }

        #[test]
        fn dct16_neon_matches_scalar_transform() {
            let cases: [[i32; 16]; 4] = core::array::from_fn(|lane| {
                core::array::from_fn(|i| match lane {
                    0 => i as i32 * 17 - 127,
                    1 => i as i32 * 113 - 901,
                    2 => i as i32 * 701 - 5_255,
                    _ => i as i32 * 4_001 - 30_007,
                })
            });
            let values = unsafe {
                core::array::from_fn(|i| {
                    let lanes = [cases[0][i], cases[1][i], cases[2][i], cases[3][i]];
                    vld1q_s32(lanes.as_ptr())
                })
            };
            let min = unsafe { vdupq_n_s32(i16::MIN as i32) };
            let max = unsafe { vdupq_n_s32(i16::MAX as i32) };
            let values = unsafe { dct16_neon(values, min, max) };
            let mut actual = [[0i32; 16]; 4];
            for (i, value) in values.into_iter().enumerate() {
                let mut lanes = [0i32; 4];
                // SAFETY: `lanes` has exactly four writable i32 lanes.
                unsafe { vst1q_s32(lanes.as_mut_ptr(), value) };
                for (actual, lane) in actual.iter_mut().zip(lanes) {
                    actual[i] = lane;
                }
            }
            for (actual, mut expected) in actual.into_iter().zip(cases) {
                rav1d_inv_dct16_1d_c(
                    &mut expected,
                    1.try_into().unwrap(),
                    i16::MIN as i32,
                    i16::MAX as i32,
                );
                assert_eq!(actual, expected);
            }
        }

        #[test]
        fn dct32_neon_matches_scalar_transform() {
            let cases: [[i32; 32]; 4] = core::array::from_fn(|lane| {
                core::array::from_fn(|i| match lane {
                    0 => i as i32 * 17 - 255,
                    1 => i as i32 * 113 - 1_799,
                    2 => i as i32 * 701 - 10_511,
                    _ => i as i32 * 2_001 - 30_007,
                })
            });
            let values = unsafe {
                core::array::from_fn(|i| {
                    let lanes = [cases[0][i], cases[1][i], cases[2][i], cases[3][i]];
                    vld1q_s32(lanes.as_ptr())
                })
            };
            let min = unsafe { vdupq_n_s32(i16::MIN as i32) };
            let max = unsafe { vdupq_n_s32(i16::MAX as i32) };
            let values = unsafe { dct32_neon(values, min, max) };
            let mut actual = [[0i32; 32]; 4];
            for (i, value) in values.into_iter().enumerate() {
                let mut lanes = [0i32; 4];
                // SAFETY: `lanes` has exactly four writable i32 lanes.
                unsafe { vst1q_s32(lanes.as_mut_ptr(), value) };
                for (actual, lane) in actual.iter_mut().zip(lanes) {
                    actual[i] = lane;
                }
            }
            for (actual, mut expected) in actual.into_iter().zip(cases) {
                rav1d_inv_dct32_1d_c(
                    &mut expected,
                    1.try_into().unwrap(),
                    i16::MIN as i32,
                    i16::MAX as i32,
                );
                assert_eq!(actual, expected);
            }
        }

        #[test]
        fn dct8x32_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 256] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<8, 32, DCT_DCT, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_dct_dct_8x32_neon_erased::<$bd_ty>).call::<$bd_ty>(
                        neon_dst.with_offset::<$bd_ty>(),
                        &mut neon_coeff,
                        1,
                        bd,
                    );
                    assert_eq!(scalar_pixels.0, neon_pixels.0);
                    assert_eq!(scalar_coeff, neon_coeff);
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15360)
            );
        }

        #[test]
        fn dct32x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 32);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 32);
                    let coeff: [$coef_ty; 256] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<32, 8, DCT_DCT, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_dct_dct_32x8_neon_erased::<$bd_ty>).call::<$bd_ty>(
                        neon_dst.with_offset::<$bd_ty>(),
                        &mut neon_coeff,
                        1,
                        bd,
                    );
                    assert_eq!(scalar_pixels.0, neon_pixels.0);
                    assert_eq!(scalar_coeff, neon_coeff);
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15360)
            );
        }

        #[test]
        fn dct16x32_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 512] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<16, 32, DCT_DCT, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_dct_dct_16x32_neon_erased::<$bd_ty>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0);
                    assert_eq!(scalar_coeff, neon_coeff);
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15360)
            );
        }

        #[test]
        fn dct32x16_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 32);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 32);
                    let coeff: [$coef_ty; 512] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<32, 16, DCT_DCT, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_dct_dct_32x16_neon_erased::<$bd_ty>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0);
                    assert_eq!(scalar_coeff, neon_coeff);
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15360)
            );
        }

        #[test]
        fn itx16x16_neon_matches_scalar_transform() {
            macro_rules! check_bpc {
                ($type:expr, $first:literal, $second:literal, $bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 256] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<16, 16, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx16x16_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, "type={}", $type as u8);
                    assert_eq!(scalar_coeff, neon_coeff, "type={}", $type as u8);
                }};
            }
            macro_rules! check {
                ($type:expr, $first:literal, $second:literal) => {{
                    check_bpc!(
                        $type,
                        $first,
                        $second,
                        BitDepth8,
                        u8,
                        i16,
                        BitDepth8::new(()),
                        core::array::from_fn(|i| 64 + (i % 128) as u8),
                        core::array::from_fn(|i| (i as i16 * 13) - 1536)
                    );
                    check_bpc!(
                        $type,
                        $first,
                        $second,
                        BitDepth16,
                        u16,
                        i32,
                        BitDepth16::new(1023),
                        core::array::from_fn(|i| 768 + i as u16),
                        core::array::from_fn(|i| (i as i32 * 131) - 15360)
                    );
                }};
            }
            check!(DCT_DCT, 3, 3);
            check!(IDTX, 0, 0);
            check!(FLIPADST_DCT, 3, 2);
            check!(ADST_DCT, 3, 1);
            check!(H_DCT, 3, 0);
            check!(DCT_ADST, 1, 3);
            check!(ADST_ADST, 1, 1);
            check!(FLIPADST_ADST, 1, 2);
            check!(DCT_FLIPADST, 2, 3);
            check!(ADST_FLIPADST, 2, 1);
            check!(FLIPADST_FLIPADST, 2, 2);
            check!(V_DCT, 0, 3);
        }

        #[test]
        fn adst16_neon_matches_scalar_transform() {
            let cases: [[i32; 16]; 4] = core::array::from_fn(|lane| {
                core::array::from_fn(|i| match lane {
                    0 => i as i32 * 17 - 127,
                    1 => i as i32 * 113 - 901,
                    2 => i as i32 * 701 - 5_255,
                    _ => i as i32 * 4_001 - 30_007,
                })
            });
            let values = unsafe {
                core::array::from_fn(|i| {
                    let lanes = [cases[0][i], cases[1][i], cases[2][i], cases[3][i]];
                    vld1q_s32(lanes.as_ptr())
                })
            };
            let min = unsafe { vdupq_n_s32(i16::MIN as i32) };
            let max = unsafe { vdupq_n_s32(i16::MAX as i32) };
            let values = unsafe { adst16_neon(values, min, max) };
            let mut actual = [[0i32; 16]; 4];
            for (i, value) in values.into_iter().enumerate() {
                let mut lanes = [0i32; 4];
                // SAFETY: `lanes` has exactly four writable i32 lanes.
                unsafe { vst1q_s32(lanes.as_mut_ptr(), value) };
                for (actual, lane) in actual.iter_mut().zip(lanes) {
                    actual[i] = lane;
                }
            }
            for (actual, mut expected) in actual.into_iter().zip(cases) {
                rav1d_inv_adst16_1d_c(
                    &mut expected,
                    1.try_into().unwrap(),
                    i16::MIN as i32,
                    i16::MAX as i32,
                );
                assert_eq!(actual, expected);
            }
        }

        #[test]
        fn adst4x4_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 64]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
            let coeff: [i16; 16] = core::array::from_fn(|i| (i as i16 * 13) - 96);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<4, 4, ADST_ADST, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_adst_4x4_neon_erased::<BitDepth8, false, false>)
                .call::<BitDepth8>(neon_dst.with_offset::<BitDepth8>(), &mut neon_coeff, 1, bd8);
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 64]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 4);
            let coeff: [i32; 16] = core::array::from_fn(|i| (i as i32 * 131) - 960);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<4, 4, ADST_ADST, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_adst_4x4_neon_erased::<BitDepth16, false, false>)
                .call::<BitDepth16>(
                    neon_dst.with_offset::<BitDepth16>(),
                    &mut neon_coeff,
                    1,
                    bd16,
                );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn flipadst4x4_neon_matches_scalar_transform() {
            macro_rules! check8 {
                ($type:expr, $first_flip:expr, $second_flip:expr) => {{
                    #[repr(align(64))]
                    struct Aligned8([u8; 64]);
                    let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
                    let mut neon_pixels = Aligned8(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
                    let coeff: [i16; 16] = core::array::from_fn(|i| (i as i16 * 13) - 96);
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = BitDepth8::new(());

                    inv_txfm_add_rust::<4, 4, $type, BitDepth8>(
                        scalar_dst.with_offset::<BitDepth8>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(
                        inv_txfm_add_adst_4x4_neon_erased::<BitDepth8, $first_flip, $second_flip>,
                    )
                    .call::<BitDepth8>(
                        neon_dst.with_offset::<BitDepth8>(),
                        &mut neon_coeff,
                        1,
                        bd,
                    );
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check8!(ADST_FLIPADST, true, false);
            check8!(FLIPADST_ADST, false, true);
            check8!(FLIPADST_FLIPADST, true, true);
        }

        #[test]
        fn identity_adst4x4_neon_matches_scalar_transform() {
            macro_rules! check8 {
                ($type:expr, $first_kind:expr, $second_kind:expr) => {{
                    #[repr(align(64))]
                    struct Aligned8([u8; 64]);
                    let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
                    let mut neon_pixels = Aligned8(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
                    let coeff: [i16; 16] = core::array::from_fn(|i| (i as i16 * 13) - 96);
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = BitDepth8::new(());

                    inv_txfm_add_rust::<4, 4, $type, BitDepth8>(
                        scalar_dst.with_offset::<BitDepth8>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(
                        inv_txfm_add_itx4_4x4_neon_erased::<BitDepth8, $first_kind, $second_kind>,
                    )
                    .call::<BitDepth8>(
                        neon_dst.with_offset::<BitDepth8>(),
                        &mut neon_coeff,
                        1,
                        bd,
                    );
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check8!(H_ADST, 1, 0);
            check8!(H_FLIPADST, 2, 0);
            check8!(V_ADST, 0, 1);
            check8!(V_FLIPADST, 0, 2);
        }

        #[test]
        fn dct4x4_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $first:expr, $second:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 64]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 4);
                    let coeff: [$coef_ty; 16] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<4, 4, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx4_4x4_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            macro_rules! check_all {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr $(,)?) => {
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_ADST, 1, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, ADST_DCT, 3, 1, $pixels, $coeff);
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        DCT_FLIPADST,
                        2,
                        3,
                        $pixels,
                        $coeff
                    );
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        FLIPADST_DCT,
                        3,
                        2,
                        $pixels,
                        $coeff
                    );
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, H_DCT, 3, 0, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, V_DCT, 0, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_DCT, 3, 3, $pixels, $coeff);
                };
            }

            check_all!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 96),
            );
            check_all!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 960),
            );
        }

        #[test]
        fn dct4x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $first:expr, $second:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 4);
                    let coeff: [$coef_ty; 32] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<4, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx4x8_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            macro_rules! check_all {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr $(,)?) => {
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_ADST, 1, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, ADST_DCT, 3, 1, $pixels, $coeff);
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        DCT_FLIPADST,
                        2,
                        3,
                        $pixels,
                        $coeff
                    );
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        FLIPADST_DCT,
                        3,
                        2,
                        $pixels,
                        $coeff
                    );
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, H_DCT, 3, 0, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, V_DCT, 0, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_DCT, 3, 3, $pixels, $coeff);
                };
            }

            check_all!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check_all!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
        }

        #[test]
        fn dct4x16_and_dct16x4_neon_match_scalar_transform() {
            macro_rules! check {
                ($w:literal, $h:literal, $fn:ident, $bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, $w);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, $w);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<$w, $h, DCT_DCT, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new($fn::<$bd_ty>).call::<$bd_ty>(
                        neon_dst.with_offset::<$bd_ty>(),
                        &mut neon_coeff,
                        1,
                        bd,
                    );
                    assert_eq!(scalar_pixels.0, neon_pixels.0, "{}x{}", $w, $h);
                    assert_eq!(scalar_coeff, neon_coeff, "{}x{}", $w, $h);
                }};
            }

            check!(
                4,
                16,
                inv_txfm_add_dct_dct_4x16_neon_erased,
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                16,
                4,
                inv_txfm_add_dct_dct_16x4_neon_erased,
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                4,
                16,
                inv_txfm_add_dct_dct_4x16_neon_erased,
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
            check!(
                16,
                4,
                inv_txfm_add_dct_dct_16x4_neon_erased,
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
        }

        #[test]
        fn dct8x4_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $first:expr, $second:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 32] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 4, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx8x4_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            macro_rules! check_all {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr $(,)?) => {
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_ADST, 1, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, ADST_DCT, 3, 1, $pixels, $coeff);
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        DCT_FLIPADST,
                        2,
                        3,
                        $pixels,
                        $coeff
                    );
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        FLIPADST_DCT,
                        3,
                        2,
                        $pixels,
                        $coeff
                    );
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, H_DCT, 3, 0, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, V_DCT, 0, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_DCT, 3, 3, $pixels, $coeff);
                };
            }

            check_all!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check_all!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
        }

        #[test]
        fn dct8x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $first:expr, $second:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx8x8_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            macro_rules! check_all {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr $(,)?) => {
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_ADST, 1, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, ADST_DCT, 3, 1, $pixels, $coeff);
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        DCT_FLIPADST,
                        2,
                        3,
                        $pixels,
                        $coeff
                    );
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        FLIPADST_DCT,
                        3,
                        2,
                        $pixels,
                        $coeff
                    );
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, H_DCT, 3, 0, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, V_DCT, 0, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_DCT, 3, 3, $pixels, $coeff);
                };
            }

            check_all!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check_all!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
        }

        #[test]
        fn dct8x16_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $first:expr, $second:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 128] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 16, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx8x16_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            macro_rules! check_all {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr $(,)?) => {
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_ADST, 1, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, ADST_DCT, 3, 1, $pixels, $coeff);
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        DCT_FLIPADST,
                        2,
                        3,
                        $pixels,
                        $coeff
                    );
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        FLIPADST_DCT,
                        3,
                        2,
                        $pixels,
                        $coeff
                    );
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, H_DCT, 3, 0, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, V_DCT, 0, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_DCT, 3, 3, $pixels, $coeff);
                };
            }

            check_all!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768),
            );
            check_all!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680),
            );
        }

        #[test]
        fn dct16x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $first:expr, $second:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 128] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<16, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_itx16x8_neon_erased::<$bd_ty, $first, $second>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0);
                    assert_eq!(scalar_coeff, neon_coeff);
                }};
            }
            macro_rules! check_all {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $pixels:expr, $coeff:expr) => {
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_ADST, 1, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, ADST_DCT, 3, 1, $pixels, $coeff);
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        DCT_FLIPADST,
                        2,
                        3,
                        $pixels,
                        $coeff
                    );
                    check!(
                        $bd_ty,
                        $pixel_ty,
                        $coef_ty,
                        $bd,
                        FLIPADST_DCT,
                        3,
                        2,
                        $pixels,
                        $coeff
                    );
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, H_DCT, 3, 0, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, V_DCT, 0, 3, $pixels, $coeff);
                    check!($bd_ty, $pixel_ty, $coef_ty, $bd, DCT_DCT, 3, 3, $pixels, $coeff);
                };
            }
            check_all!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768)
            );
            check_all!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680)
            );
        }

        #[test]
        fn idtx4_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 64]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
            let coeff: [i16; 16] = core::array::from_fn(|i| (i as i16 * 13) - 96);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<4, 4, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_4x4_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 64]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 4);
            let coeff: [i32; 16] = core::array::from_fn(|i| (i as i32 * 131) - 960);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<4, 4, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_4x4_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn idtx4x8_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 128]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
            let coeff: [i16; 32] = core::array::from_fn(|i| (i as i16 * 13) - 192);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<4, 8, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_4x8_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 128]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 4);
            let coeff: [i32; 32] = core::array::from_fn(|i| (i as i32 * 131) - 1920);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<4, 8, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_4x8_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn horizontal_adst4x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 4);
                    let coeff: [$coef_ty; 32] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<4, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_4x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
        }

        #[test]
        fn vertical_adst4x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 4);
                    let coeff: [$coef_ty; 32] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<4, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_4x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
        }

        #[test]
        fn idtx4x16_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 128]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 4);
            let coeff: [i16; 64] = core::array::from_fn(|i| (i as i16 * 13) - 384);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<4, 16, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_4x16_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 128]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 4);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 4);
            let coeff: [i32; 64] = core::array::from_fn(|i| (i as i32 * 131) - 3840);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<4, 16, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_4x16_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn vertical_adst4x16_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 4);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<4, 16, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_4x16_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384)
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840)
            );
        }

        #[test]
        fn horizontal_adst4x16_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 4);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 4);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<4, 16, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_4x16_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
        }

        #[test]
        fn idtx8x4_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 128]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 8);
            let coeff: [i16; 32] = core::array::from_fn(|i| (i as i16 * 13) - 192);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<8, 4, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x4_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 128]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 8);
            let coeff: [i32; 32] = core::array::from_fn(|i| (i as i32 * 131) - 1920);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<8, 4, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x4_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn horizontal_adst8x4_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 32] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 4, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_8x4_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
        }

        #[test]
        fn vertical_adst8x4_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 32] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 4, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_8x4_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 192),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 1920),
            );
        }

        #[test]
        fn idtx16x4_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 128]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 16);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 16);
            let coeff: [i16; 64] = core::array::from_fn(|i| (i as i16 * 13) - 384);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<16, 4, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_16x4_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 128]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 16);
            let neon_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 16);
            let coeff: [i32; 64] = core::array::from_fn(|i| (i as i32 * 131) - 3840);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<16, 4, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_16x4_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn horizontal_adst16x4_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<16, 4, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_16x4_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384)
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840)
            );
        }

        #[test]
        fn vertical_adst16x4_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<16, 4, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_16x4_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
        }

        #[test]
        fn idtx8x8_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 128]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 96 + i as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 8);
            let coeff: [i16; 64] = core::array::from_fn(|i| (i as i16 * 13) - 384);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<8, 8, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x8_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 128]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 8);
            let coeff: [i32; 64] = core::array::from_fn(|i| (i as i32 * 131) - 3840);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<8, 8, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x8_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn horizontal_adst8x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_8x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
        }

        #[test]
        fn vertical_adst8x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 128]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 64] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_8x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 96 + i as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 384),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 3840),
            );
        }

        #[test]
        fn idtx8x16_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 256]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 8);
            let coeff: [i16; 128] = core::array::from_fn(|i| (i as i16 * 13) - 768);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<8, 16, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x16_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 256]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 8);
            let coeff: [i32; 128] = core::array::from_fn(|i| (i as i32 * 131) - 7680);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<8, 16, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x16_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn vertical_adst8x16_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 128] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 16, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_8x16_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768)
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680)
            );
        }

        #[test]
        fn horizontal_adst8x16_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 128] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 16, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_8x16_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680),
            );
        }

        #[test]
        fn idtx16x8_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 256]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 16);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 16);
            let coeff: [i16; 128] = core::array::from_fn(|i| (i as i16 * 13) - 768);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<16, 8, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_16x8_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 256]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 16);
            let neon_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 16);
            let coeff: [i32; 128] = core::array::from_fn(|i| (i as i32 * 131) - 7680);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<16, 8, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_16x8_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn horizontal_adst16x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 128] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;
                    inv_txfm_add_rust::<16, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_16x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768)
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680)
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680)
            );
        }

        #[test]
        fn idtx8x32_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 512]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 8);
            let coeff: [i16; 256] = core::array::from_fn(|i| (i as i16 * 13) - 1536);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<8, 32, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x32_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 512]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 8);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 8);
            let coeff: [i32; 256] = core::array::from_fn(|i| (i as i32 * 131) - 15360);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<8, 32, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_8x32_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn horizontal_adst8x32_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 8);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 8);
                    let coeff: [$coef_ty; 256] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<8, 32, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_h_adst_8x32_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_ADST,
                false,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15_360),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                H_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15_360),
            );
        }

        #[test]
        fn idtx32x8_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 512]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 32);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 32);
            let coeff: [i16; 256] = core::array::from_fn(|i| (i as i16 * 13) - 1536);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<32, 8, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_32x8_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 512]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 32);
            let neon_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 32);
            let coeff: [i32; 256] = core::array::from_fn(|i| (i as i32 * 131) - 15360);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<32, 8, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_32x8_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn vertical_adst16x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 256]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 16);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 16);
                    let coeff: [$coef_ty; 128] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<16, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_16x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 768),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 7680),
            );
        }

        #[test]
        fn idtx16x32_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 1024]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 16);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 16);
            let coeff: [i16; 512] = core::array::from_fn(|i| (i as i16 * 13) - 3072);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<16, 32, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_16x32_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 1024]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 16);
            let neon_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 16);
            let coeff: [i32; 512] = core::array::from_fn(|i| (i as i32 * 131) - 30720);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<16, 32, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_16x32_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn vertical_adst32x8_neon_matches_scalar_transform() {
            macro_rules! check {
                ($bd_ty:ty, $pixel_ty:ty, $coef_ty:ty, $bd:expr, $type:expr, $flip:expr, $pixels:expr, $coeff:expr $(,)?) => {{
                    #[repr(align(64))]
                    struct Aligned([$pixel_ty; 512]);
                    let mut scalar_pixels = Aligned($pixels);
                    let mut neon_pixels = Aligned(scalar_pixels.0);
                    let scalar_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut scalar_pixels.0, 32);
                    let neon_dst =
                        Rav1dPictureDataComponent::wrap_buf::<$bd_ty>(&mut neon_pixels.0, 32);
                    let coeff: [$coef_ty; 256] = $coeff;
                    let mut scalar_coeff = coeff;
                    let mut neon_coeff = coeff;
                    let bd = $bd;

                    inv_txfm_add_rust::<32, 8, $type, $bd_ty>(
                        scalar_dst.with_offset::<$bd_ty>(),
                        &mut scalar_coeff,
                        1,
                        bd,
                    );
                    itxfm::Fn::new(inv_txfm_add_v_adst_32x8_neon_erased::<$bd_ty, $flip>)
                        .call::<$bd_ty>(neon_dst.with_offset::<$bd_ty>(), &mut neon_coeff, 1, bd);
                    assert_eq!(scalar_pixels.0, neon_pixels.0, stringify!($type));
                    assert_eq!(scalar_coeff, neon_coeff, stringify!($type));
                }};
            }

            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_ADST,
                false,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536),
            );
            check!(
                BitDepth8,
                u8,
                i16,
                BitDepth8::new(()),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 64 + (i % 128) as u8),
                core::array::from_fn(|i| (i as i16 * 13) - 1536),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_ADST,
                false,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15_360),
            );
            check!(
                BitDepth16,
                u16,
                i32,
                BitDepth16::new(1023),
                V_FLIPADST,
                true,
                core::array::from_fn(|i| 768 + i as u16),
                core::array::from_fn(|i| (i as i32 * 131) - 15_360),
            );
        }

        #[test]
        fn idtx32x16_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 1024]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 32);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 32);
            let coeff: [i16; 512] = core::array::from_fn(|i| (i as i16 * 13) - 3072);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<32, 16, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_32x16_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 1024]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 32);
            let neon_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 32);
            let coeff: [i32; 512] = core::array::from_fn(|i| (i as i32 * 131) - 30720);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<32, 16, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_32x16_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }

        #[test]
        fn idtx32x32_neon_matches_scalar_transform() {
            #[repr(align(64))]
            struct Aligned8([u8; 1024]);
            let mut scalar_pixels = Aligned8(core::array::from_fn(|i| 64 + (i % 128) as u8));
            let mut neon_pixels = Aligned8(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 32);
            let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 32);
            let coeff: [i16; 1024] = core::array::from_fn(|i| (i as i16 * 13) - 6144);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd8 = BitDepth8::new(());

            inv_txfm_add_rust::<32, 32, IDTX, BitDepth8>(
                scalar_dst.with_offset::<BitDepth8>(),
                &mut scalar_coeff,
                1,
                bd8,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_32x32_neon_erased::<BitDepth8>).call::<BitDepth8>(
                neon_dst.with_offset::<BitDepth8>(),
                &mut neon_coeff,
                1,
                bd8,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);

            #[repr(align(64))]
            struct Aligned16([u16; 1024]);
            let mut scalar_pixels = Aligned16(core::array::from_fn(|i| 768 + i as u16));
            let mut neon_pixels = Aligned16(scalar_pixels.0);
            let scalar_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 32);
            let neon_dst =
                Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 32);
            let coeff: [i32; 1024] = core::array::from_fn(|i| (i as i32 * 131) - 61440);
            let mut scalar_coeff = coeff;
            let mut neon_coeff = coeff;
            let bd16 = BitDepth16::new(1023);

            inv_txfm_add_rust::<32, 32, IDTX, BitDepth16>(
                scalar_dst.with_offset::<BitDepth16>(),
                &mut scalar_coeff,
                1,
                bd16,
            );
            itxfm::Fn::new(inv_txfm_add_idtx_32x32_neon_erased::<BitDepth16>).call::<BitDepth16>(
                neon_dst.with_offset::<BitDepth16>(),
                &mut neon_coeff,
                1,
                bd16,
            );
            assert_eq!(scalar_pixels.0, neon_pixels.0);
            assert_eq!(scalar_coeff, neon_coeff);
        }
    }
}

#[cfg(all(
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
macro_rules! assign_itx_fn {
    ($c:ident, $BD:ty, $w:literal, $h:literal, $type:ident, $type_enum:ident, $ext:ident) => {{
        use paste::paste;

        let tx = TxfmSize::from_wh($w, $h) as usize;

        paste! {
            $c.itxfm_add[tx][$type_enum as usize]
                = bd_fn!(itxfm::decl_fn, BD, [< inv_txfm_add_ $type _ $w x $h >], $ext);
        }
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
macro_rules! assign_itx_bpc_fn {
    ($c:ident, $w:literal, $h:literal, $type:ident, $type_enum:ident, $bpc:literal bpc, $ext:ident) => {{
        use paste::paste;

        let tx = TxfmSize::from_wh($w, $h) as usize;

        paste! {
            $c.itxfm_add[tx][$type_enum as usize]
                = bpc_fn!(itxfm::decl_fn, $bpc bpc, [< inv_txfm_add_ $type _ $w x $h >], $ext);
        }
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
macro_rules! assign_itx1_bpc_fn {
    ($c:ident, $w:literal, $h:literal, $bpc:literal bpc, $ext:ident) => {{
        assign_itx_bpc_fn!($c, $w, $h, dct_dct, DCT_DCT, $bpc bpc, $ext)
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
macro_rules! assign_itx1_fn {
    ($c:ident, $BD:ty, $w:literal, $h:literal, $ext:ident) => {{
        assign_itx_fn!($c, BD, $w, $h, dct_dct, DCT_DCT, $ext)
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
macro_rules! assign_itx2_bpc_fn {
    ($c:ident, $w:literal, $h:literal, $bpc:literal bpc, $ext:ident) => {{
        assign_itx1_bpc_fn!($c, $w, $h, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, identity_identity, IDTX, $bpc bpc, $ext)
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
macro_rules! assign_itx2_fn {
    ($c:ident, $BD:ty, $w:literal, $h:literal, $ext:ident) => {{
        assign_itx1_fn!($c, BD, $w, $h, $ext);
        assign_itx_fn!($c, BD, $w, $h, identity_identity, IDTX, $ext)
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
macro_rules! assign_itx12_bpc_fn {
    ($c:ident, $w:literal, $h:literal, $bpc:literal bpc, $ext:ident) => {{
        assign_itx2_bpc_fn!($c, $w, $h, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, dct_adst, ADST_DCT, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, dct_flipadst, FLIPADST_DCT, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, dct_identity, H_DCT, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, adst_dct, DCT_ADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, adst_adst, ADST_ADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, adst_flipadst, FLIPADST_ADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, flipadst_dct, DCT_FLIPADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, flipadst_adst, ADST_FLIPADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, flipadst_flipadst, FLIPADST_FLIPADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, identity_dct, V_DCT, $bpc bpc, $ext);
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
macro_rules! assign_itx12_fn {
    ($c:ident, $BD:ty, $w:literal, $h:literal, $ext:ident) => {{
        assign_itx2_fn!($c, BD, $w, $h, $ext);
        assign_itx_fn!($c, BD, $w, $h, dct_flipadst, FLIPADST_DCT, $ext);
        assign_itx_fn!($c, BD, $w, $h, dct_adst, ADST_DCT, $ext);
        assign_itx_fn!($c, BD, $w, $h, dct_identity, H_DCT, $ext);
        assign_itx_fn!($c, BD, $w, $h, adst_dct, DCT_ADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, adst_adst, ADST_ADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, adst_flipadst, FLIPADST_ADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, flipadst_dct, DCT_FLIPADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, flipadst_adst, ADST_FLIPADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, flipadst_flipadst, FLIPADST_FLIPADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, identity_dct, V_DCT, $ext);
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
macro_rules! assign_itx16_bpc_fn {
    ($c:ident, $w:literal, $h:literal, $bpc:literal bpc, $ext:ident) => {{
        assign_itx12_bpc_fn!($c, $w, $h, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, adst_identity, H_ADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, flipadst_identity, H_FLIPADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, identity_adst, V_ADST, $bpc bpc, $ext);
        assign_itx_bpc_fn!($c, $w, $h, identity_flipadst, V_FLIPADST, $bpc bpc, $ext);
    }};
}

#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
macro_rules! assign_itx16_fn {
    ($c:ident, $BD:ty, $w:literal, $h:literal, $ext:ident) => {{
        assign_itx12_fn!($c, BD, $w, $h, $ext);
        assign_itx_fn!($c, BD, $w, $h, adst_identity, H_ADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, flipadst_identity, H_FLIPADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, identity_adst, V_ADST, $ext);
        assign_itx_fn!($c, BD, $w, $h, identity_flipadst, V_FLIPADST, $ext);
    }};
}

impl Rav1dInvTxfmDSPContext {
    const fn assign<const W: usize, const H: usize, BD: BitDepth>(mut self) -> Self {
        let tx = TxfmSize::from_wh(W, H) as usize;

        macro_rules! assign {
            ($type:expr) => {{
                self.itxfm_add[tx][$type as usize] =
                    itxfm::Fn::new(inv_txfm_add_c_erased::<W, H, $type, BD>);
            }};
        }

        let max_wh = if W > H { W } else { H };

        let assign84 = W * H <= 8 * 16;
        let assign16 = assign84 || (W == 16 && H == 16);
        let assign32 = assign16 || max_wh == 32;
        let assign64 = assign32 || max_wh == 64;

        if assign84 {
            assign!(H_FLIPADST);
            assign!(V_FLIPADST);
            assign!(H_ADST);
            assign!(V_ADST);
        }
        if assign16 {
            assign!(DCT_ADST);
            assign!(ADST_DCT);
            assign!(ADST_ADST);
            assign!(ADST_FLIPADST);
            assign!(FLIPADST_ADST);
            assign!(DCT_FLIPADST);
            assign!(FLIPADST_DCT);
            assign!(FLIPADST_FLIPADST);
            assign!(H_DCT);
            assign!(V_DCT);
        }
        if assign32 {
            assign!(IDTX);
        }
        if assign64 {
            assign!(DCT_DCT);
        }

        if W == 4 && H == 4 {
            assign!(WHT_WHT);
        }

        self
    }

    pub const fn default<BD: BitDepth>() -> Self {
        let mut c = Self {
            itxfm_add: [[itxfm::Fn::DEFAULT; N_TX_TYPES_PLUS_LL]; TxfmSize::COUNT],
        };

        c = c.assign::<4, 4, BD>();
        c = c.assign::<4, 8, BD>();
        c = c.assign::<4, 16, BD>();
        c = c.assign::<8, 4, BD>();
        c = c.assign::<8, 8, BD>();
        c = c.assign::<8, 16, BD>();
        c = c.assign::<8, 32, BD>();
        c = c.assign::<16, 4, BD>();
        c = c.assign::<16, 8, BD>();
        c = c.assign::<16, 16, BD>();
        c = c.assign::<16, 32, BD>();
        c = c.assign::<16, 64, BD>();
        c = c.assign::<32, 8, BD>();
        c = c.assign::<32, 16, BD>();
        c = c.assign::<32, 32, BD>();
        c = c.assign::<32, 64, BD>();
        c = c.assign::<64, 16, BD>();
        c = c.assign::<64, 32, BD>();
        c = c.assign::<64, 64, BD>();

        c
    }

    #[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
    #[allow(dead_code)]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags, bpc: u8) -> Self {
        if !flags.contains(CpuFlags::SSE2) {
            return self;
        }

        assign_itx_fn!(self, BD, 4, 4, wht_wht, WHT_WHT, sse2);

        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        if BD::BITDEPTH == 8 {
            assign_itx16_bpc_fn!(self,  4,  4, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self,  4,  8, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self,  8,  4, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self,  8,  8, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self,  4, 16, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self, 16,  4, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self,  8, 16, 8 bpc, ssse3);
            assign_itx16_bpc_fn!(self, 16,  8, 8 bpc, ssse3);
            assign_itx12_bpc_fn!(self, 16, 16, 8 bpc, ssse3);
            assign_itx2_bpc_fn! (self,  8, 32, 8 bpc, ssse3);
            assign_itx2_bpc_fn! (self, 32,  8, 8 bpc, ssse3);
            assign_itx2_bpc_fn! (self, 16, 32, 8 bpc, ssse3);
            assign_itx2_bpc_fn! (self, 32, 16, 8 bpc, ssse3);
            assign_itx2_bpc_fn! (self, 32, 32, 8 bpc, ssse3);
            assign_itx1_bpc_fn! (self, 16, 64, 8 bpc, ssse3);
            assign_itx1_bpc_fn! (self, 32, 64, 8 bpc, ssse3);
            assign_itx1_bpc_fn! (self, 64, 16, 8 bpc, ssse3);
            assign_itx1_bpc_fn! (self, 64, 32, 8 bpc, ssse3);
            assign_itx1_bpc_fn! (self, 64, 64, 8 bpc, ssse3);
        }

        if !flags.contains(CpuFlags::SSE41) {
            return self;
        }

        if BD::BITDEPTH == 16 {
            if bpc == 10 {
                assign_itx16_bpc_fn!(self,  4,  4, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self,  4,  8, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self,  4, 16, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self,  8,  4, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self,  8,  8, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self,  8, 16, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self, 16,  4, 16 bpc, sse4);
                assign_itx16_bpc_fn!(self, 16,  8, 16 bpc, sse4);
                assign_itx12_bpc_fn!(self, 16, 16, 16 bpc, sse4);
                assign_itx2_bpc_fn! (self,  8, 32, 16 bpc, sse4);
                assign_itx2_bpc_fn! (self, 16, 32, 16 bpc, sse4);
                assign_itx2_bpc_fn! (self, 32,  8, 16 bpc, sse4);
                assign_itx2_bpc_fn! (self, 32, 16, 16 bpc, sse4);
                assign_itx2_bpc_fn! (self, 32, 32, 16 bpc, sse4);
                assign_itx1_bpc_fn! (self, 16, 64, 16 bpc, sse4);
                assign_itx1_bpc_fn! (self, 32, 64, 16 bpc, sse4);
                assign_itx1_bpc_fn! (self, 64, 16, 16 bpc, sse4);
                assign_itx1_bpc_fn! (self, 64, 32, 16 bpc, sse4);
                assign_itx1_bpc_fn! (self, 64, 64, 16 bpc, sse4);
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            assign_itx_fn!(self, BD, 4, 4, wht_wht, WHT_WHT, avx2);

            if BD::BITDEPTH == 8 {
                assign_itx16_bpc_fn!(self,  4,  4, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self,  4,  8, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self,  4, 16, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self,  8,  4, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self,  8,  8, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self,  8, 16, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self, 16,  4, 8 bpc, avx2);
                assign_itx16_bpc_fn!(self, 16,  8, 8 bpc, avx2);
                assign_itx12_bpc_fn!(self, 16, 16, 8 bpc, avx2);
                assign_itx2_bpc_fn! (self,  8, 32, 8 bpc, avx2);
                assign_itx2_bpc_fn! (self, 16, 32, 8 bpc, avx2);
                assign_itx2_bpc_fn! (self, 32,  8, 8 bpc, avx2);
                assign_itx2_bpc_fn! (self, 32, 16, 8 bpc, avx2);
                assign_itx2_bpc_fn! (self, 32, 32, 8 bpc, avx2);
                assign_itx1_bpc_fn! (self, 16, 64, 8 bpc, avx2);
                assign_itx1_bpc_fn! (self, 32, 64, 8 bpc, avx2);
                assign_itx1_bpc_fn! (self, 64, 16, 8 bpc, avx2);
                assign_itx1_bpc_fn! (self, 64, 32, 8 bpc, avx2);
                assign_itx1_bpc_fn! (self, 64, 64, 8 bpc, avx2);
            } else {
                if bpc == 10 {
                    assign_itx16_bpc_fn!(self,  4,  4, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  4,  8, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  4, 16, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  8,  4, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  8,  8, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  8, 16, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self, 16,  4, 10 bpc, avx2);
                    assign_itx16_bpc_fn!(self, 16,  8, 10 bpc, avx2);
                    assign_itx12_bpc_fn!(self, 16, 16, 10 bpc, avx2);
                    assign_itx2_bpc_fn! (self,  8, 32, 10 bpc, avx2);
                    assign_itx2_bpc_fn! (self, 16, 32, 10 bpc, avx2);
                    assign_itx2_bpc_fn! (self, 32,  8, 10 bpc, avx2);
                    assign_itx2_bpc_fn! (self, 32, 16, 10 bpc, avx2);
                    assign_itx2_bpc_fn! (self, 32, 32, 10 bpc, avx2);
                    assign_itx1_bpc_fn! (self, 16, 64, 10 bpc, avx2);
                    assign_itx1_bpc_fn! (self, 32, 64, 10 bpc, avx2);
                    assign_itx1_bpc_fn! (self, 64, 16, 10 bpc, avx2);
                    assign_itx1_bpc_fn! (self, 64, 32, 10 bpc, avx2);
                    assign_itx1_bpc_fn! (self, 64, 64, 10 bpc, avx2);
                } else {
                    assign_itx16_bpc_fn!(self,  4,  4, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  4,  8, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  4, 16, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  8,  4, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  8,  8, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self,  8, 16, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self, 16,  4, 12 bpc, avx2);
                    assign_itx16_bpc_fn!(self, 16,  8, 12 bpc, avx2);
                    assign_itx12_bpc_fn!(self, 16, 16, 12 bpc, avx2);
                    assign_itx2_bpc_fn! (self,  8, 32, 12 bpc, avx2);
                    assign_itx2_bpc_fn! (self, 32,  8, 12 bpc, avx2);
                    assign_itx_bpc_fn!  (self, 16, 32, identity_identity, IDTX, 12 bpc, avx2);
                    assign_itx_bpc_fn!  (self, 32, 16, identity_identity, IDTX, 12 bpc, avx2);
                    assign_itx_bpc_fn!  (self, 32, 32, identity_identity, IDTX, 12 bpc, avx2);
                }
            }

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            if BD::BITDEPTH == 8 {
                assign_itx16_bpc_fn!(self,  4,  4, 8 bpc, avx512icl); // no wht
                assign_itx16_bpc_fn!(self,  4,  8, 8 bpc, avx512icl);
                assign_itx16_bpc_fn!(self,  4, 16, 8 bpc, avx512icl);
                assign_itx16_bpc_fn!(self,  8,  4, 8 bpc, avx512icl);
                assign_itx16_bpc_fn!(self,  8,  8, 8 bpc, avx512icl);
                assign_itx16_bpc_fn!(self,  8, 16, 8 bpc, avx512icl);
                assign_itx16_bpc_fn!(self, 16,  4, 8 bpc, avx512icl);
                assign_itx16_bpc_fn!(self, 16,  8, 8 bpc, avx512icl);
                assign_itx12_bpc_fn!(self, 16, 16, 8 bpc, avx512icl);
                assign_itx2_bpc_fn! (self,  8, 32, 8 bpc, avx512icl);
                assign_itx2_bpc_fn! (self, 16, 32, 8 bpc, avx512icl);
                assign_itx2_bpc_fn! (self, 32,  8, 8 bpc, avx512icl);
                assign_itx2_bpc_fn! (self, 32, 16, 8 bpc, avx512icl);
                assign_itx2_bpc_fn! (self, 32, 32, 8 bpc, avx512icl);
                assign_itx1_bpc_fn! (self, 16, 64, 8 bpc, avx512icl);
                assign_itx1_bpc_fn! (self, 32, 64, 8 bpc, avx512icl);
                assign_itx1_bpc_fn! (self, 64, 16, 8 bpc, avx512icl);
                assign_itx1_bpc_fn! (self, 64, 32, 8 bpc, avx512icl);
                assign_itx1_bpc_fn! (self, 64, 64, 8 bpc, avx512icl);
            } else {
                if bpc == 10 {
                    assign_itx16_bpc_fn!(self,  8,  8, 10 bpc, avx512icl);
                    assign_itx16_bpc_fn!(self,  8, 16, 10 bpc, avx512icl);
                    assign_itx16_bpc_fn!(self, 16,  8, 10 bpc, avx512icl);
                    assign_itx12_bpc_fn!(self, 16, 16, 10 bpc, avx512icl);
                    assign_itx2_bpc_fn! (self,  8, 32, 10 bpc, avx512icl);
                    assign_itx2_bpc_fn! (self, 16, 32, 10 bpc, avx512icl);
                    assign_itx2_bpc_fn! (self, 32,  8, 10 bpc, avx512icl);
                    assign_itx2_bpc_fn! (self, 32, 16, 10 bpc, avx512icl);
                    assign_itx2_bpc_fn! (self, 32, 32, 10 bpc, avx512icl);
                    assign_itx1_bpc_fn! (self, 16, 64, 10 bpc, avx512icl);
                    assign_itx1_bpc_fn! (self, 32, 64, 10 bpc, avx512icl);
                    assign_itx1_bpc_fn! (self, 64, 16, 10 bpc, avx512icl);
                    assign_itx1_bpc_fn! (self, 64, 32, 10 bpc, avx512icl);
                    assign_itx1_bpc_fn! (self, 64, 64, 10 bpc, avx512icl);
                }
            }
        }

        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags, bpc: u8) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        assign_itx_fn!(self, BD, 4, 4, wht_wht, WHT_WHT, neon);

        if BD::BITDEPTH == 16 && bpc != 10 {
            return self;
        }

        #[rustfmt::skip]
        const fn assign<BD: BitDepth>(mut c: Rav1dInvTxfmDSPContext) -> Rav1dInvTxfmDSPContext {
            assign_itx16_fn!(c, BD,  4,  4, neon);
            assign_itx16_fn!(c, BD,  4,  8, neon);
            assign_itx16_fn!(c, BD,  4, 16, neon);
            assign_itx16_fn!(c, BD,  8,  4, neon);
            assign_itx16_fn!(c, BD,  8,  8, neon);
            assign_itx16_fn!(c, BD,  8, 16, neon);
            assign_itx16_fn!(c, BD, 16,  4, neon);
            assign_itx16_fn!(c, BD, 16,  8, neon);
            assign_itx12_fn!(c, BD, 16, 16, neon);
            assign_itx2_fn! (c, BD,  8, 32, neon);
            assign_itx2_fn! (c, BD, 16, 32, neon);
            assign_itx2_fn! (c, BD, 32,  8, neon);
            assign_itx2_fn! (c, BD, 32, 16, neon);
            assign_itx2_fn! (c, BD, 32, 32, neon);
            assign_itx1_fn! (c, BD, 16, 64, neon);
            assign_itx1_fn! (c, BD, 32, 64, neon);
            assign_itx1_fn! (c, BD, 64, 16, neon);
            assign_itx1_fn! (c, BD, 64, 32, neon);
            assign_itx1_fn! (c, BD, 64, 64, neon);

            c
        }

        assign::<BD>(self)
    }

    #[cfg(all(feature = "rust_simd", target_arch = "aarch64"))]
    #[inline(always)]
    const fn init_rust_simd_aarch64<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::NEON) {
            macro_rules! assign_dct_dct {
                ($w:literal, $h:literal) => {{
                    let tx = TxfmSize::from_wh($w, $h) as usize;
                    self.itxfm_add[tx][DCT_DCT as usize] = if BD::BITDEPTH == 8 {
                        itxfm::Fn::new(neon::inv_txfm_add_dct_dct_8bpc_neon_erased::<$w, $h, BD>)
                    } else {
                        itxfm::Fn::new(neon::inv_txfm_add_dct_dct_16bpc_neon_erased::<$w, $h, BD>)
                    };
                }};
            }

            let tx = TxfmSize::S4x4 as usize;
            self.itxfm_add[tx][WHT_WHT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_wht_wht_4x4_neon_erased::<BD>);
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_4x4_neon_erased::<BD>);
            self.itxfm_add[tx][ADST_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_adst_4x4_neon_erased::<BD, false, false>);
            self.itxfm_add[tx][ADST_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_adst_4x4_neon_erased::<BD, true, false>);
            self.itxfm_add[tx][FLIPADST_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_adst_4x4_neon_erased::<BD, false, true>);
            self.itxfm_add[tx][FLIPADST_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_adst_4x4_neon_erased::<BD, true, true>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 1, 0>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 2, 0>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 0, 1>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 0, 2>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 0, 3>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4_4x4_neon_erased::<BD, 3, 3>);
            let tx = TxfmSize::from_wh(4, 8) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_4x8_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 0, 3>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx4x8_neon_erased::<BD, 3, 3>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_4x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_4x8_neon_erased::<BD, true>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_4x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_4x8_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(4, 16) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_4x16_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_4x16_neon_erased::<BD>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_4x16_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_4x16_neon_erased::<BD, true>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_4x16_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_4x16_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(8, 4) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_8x4_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 0, 3>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x4_neon_erased::<BD, 3, 3>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x4_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x4_neon_erased::<BD, true>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_8x4_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_8x4_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(8, 8) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_8x8_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 0, 3>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x8_neon_erased::<BD, 3, 3>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x8_neon_erased::<BD, true>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_8x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_8x8_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(8, 16) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_8x16_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 0, 3>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx8x16_neon_erased::<BD, 3, 3>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x16_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x16_neon_erased::<BD, true>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_8x16_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_8x16_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(8, 32) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_8x32_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_8x32_neon_erased::<BD>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x32_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_8x32_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(32, 8) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_32x8_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_32x8_neon_erased::<BD>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_32x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_32x8_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(32, 16) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_32x16_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_32x16_neon_erased::<BD>);
            let tx = TxfmSize::from_wh(32, 32) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_32x32_neon_erased::<BD>);
            let tx = TxfmSize::from_wh(16, 4) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_16x4_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_16x4_neon_erased::<BD>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_16x4_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_16x4_neon_erased::<BD, true>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_16x4_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_16x4_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(16, 8) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_16x8_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 0, 3>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x8_neon_erased::<BD, 3, 3>);
            self.itxfm_add[tx][V_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_16x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][V_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_v_adst_16x8_neon_erased::<BD, true>);
            self.itxfm_add[tx][H_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_16x8_neon_erased::<BD, false>);
            self.itxfm_add[tx][H_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_h_adst_16x8_neon_erased::<BD, true>);
            let tx = TxfmSize::from_wh(16, 16) as usize;
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 3, 3>);
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 0, 0>);
            self.itxfm_add[tx][FLIPADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 3, 2>);
            self.itxfm_add[tx][ADST_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 3, 1>);
            self.itxfm_add[tx][H_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 3, 0>);
            self.itxfm_add[tx][DCT_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 1, 3>);
            self.itxfm_add[tx][ADST_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 1, 1>);
            self.itxfm_add[tx][FLIPADST_ADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 1, 2>);
            self.itxfm_add[tx][DCT_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 2, 3>);
            self.itxfm_add[tx][ADST_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 2, 1>);
            self.itxfm_add[tx][FLIPADST_FLIPADST as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 2, 2>);
            self.itxfm_add[tx][V_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_itx16x16_neon_erased::<BD, 0, 3>);
            let tx = TxfmSize::from_wh(16, 32) as usize;
            self.itxfm_add[tx][IDTX as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_idtx_16x32_neon_erased::<BD>);
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_16x32_neon_erased::<BD>);
            assign_dct_dct!(32, 32);
            let tx = TxfmSize::from_wh(16, 64) as usize;
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_64_neon_erased::<16, 64, BD>);
            let tx = TxfmSize::from_wh(32, 64) as usize;
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_64_neon_erased::<32, 64, BD>);
            let tx = TxfmSize::from_wh(64, 16) as usize;
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_64_neon_erased::<64, 16, BD>);
            let tx = TxfmSize::from_wh(64, 32) as usize;
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_64_neon_erased::<64, 32, BD>);
            let tx = TxfmSize::from_wh(64, 64) as usize;
            self.itxfm_add[tx][DCT_DCT as usize] =
                itxfm::Fn::new(neon::inv_txfm_add_dct_dct_64_neon_erased::<64, 64, BD>);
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
            macro_rules! assign_idtx {
                ($w:literal, $h:literal) => {{
                    let tx = TxfmSize::from_wh($w, $h) as usize;
                    self.itxfm_add[tx][IDTX as usize] =
                        itxfm::Fn::new(sse2::inv_txfm_add_idtx_sse2_erased::<$w, $h, BD>);
                }};
            }
            macro_rules! assign_dct_dct {
                ($w:literal, $h:literal) => {{
                    let tx = TxfmSize::from_wh($w, $h) as usize;
                    self.itxfm_add[tx][DCT_DCT as usize] =
                        itxfm::Fn::new(sse2::inv_txfm_add_dct_dct_sse2_erased::<$w, $h, BD>);
                }};
            }

            let tx = TxfmSize::S4x4 as usize;
            self.itxfm_add[tx][WHT_WHT as usize] =
                itxfm::Fn::new(sse2::inv_txfm_add_wht_wht_4x4_sse2_erased::<BD>);
            assign_idtx!(4, 4);
            assign_idtx!(4, 8);
            assign_idtx!(4, 16);
            assign_idtx!(8, 4);
            assign_idtx!(8, 8);
            assign_idtx!(8, 16);
            assign_idtx!(8, 32);
            assign_idtx!(16, 4);
            assign_idtx!(16, 8);
            assign_idtx!(16, 16);
            assign_idtx!(16, 32);
            assign_idtx!(32, 8);
            assign_idtx!(32, 16);
            assign_idtx!(32, 32);
            assign_dct_dct!(4, 4);
            assign_dct_dct!(4, 8);
            assign_dct_dct!(4, 16);
            assign_dct_dct!(8, 4);
            assign_dct_dct!(8, 8);
            assign_dct_dct!(8, 16);
            assign_dct_dct!(8, 32);
            assign_dct_dct!(16, 4);
            assign_dct_dct!(16, 8);
            assign_dct_dct!(16, 16);
            assign_dct_dct!(16, 32);
            assign_dct_dct!(16, 64);
            assign_dct_dct!(32, 8);
            assign_dct_dct!(32, 16);
            assign_dct_dct!(32, 32);
            assign_dct_dct!(32, 64);
            assign_dct_dct!(64, 16);
            assign_dct_dct!(64, 32);
            assign_dct_dct!(64, 64);
        }
        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags, bpc: u8) -> Self {
        let _ = bpc;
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
                let context = self.init_arm::<BD>(flags, bpc);
                #[cfg(all(feature = "rust_simd", target_arch = "aarch64"))]
                {
                    return context.init_rust_simd_aarch64::<BD>(flags);
                }
                #[allow(unreachable_code)] // Unreachable when Rust SIMD is enabled on AArch64.
                return context;
            }
        }

        #[cfg(all(not(feature = "asm"), feature = "rust_simd", target_arch = "aarch64"))]
        {
            return self.init_rust_simd_aarch64::<BD>(flags);
        }

        #[cfg(all(not(feature = "asm"), feature = "rust_simd", target_arch = "x86_64"))]
        {
            let _ = bpc;
            return self.init_rust_simd_x86_64::<BD>(flags);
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
