#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_int;
use std::{cmp, iter, mem, ptr, slice};

use to_method::To;

use crate::align::AlignedVec64;
use crate::cpu::CpuFlags;
use crate::enum_map::{enum_map, enum_map_ty, DefaultValue};
use crate::ffi_safe::FFISafe;
#[cfg(all(
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
use crate::include::common::bitdepth::bd_fn;
#[cfg(all(
    feature = "asm",
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::include::common::bitdepth::bpc_fn;
#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
use crate::include::common::bitdepth::BPC;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynPixel};
use crate::include::common::intops::{clip, iclip};
use crate::include::dav1d::headers::{Rav1dFilterMode, Rav1dPixelLayoutSubSampled};
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponent,
    Rav1dPictureDataComponentOffset,
};
use crate::internal::{
    COMPINTER_LEN, EMU_EDGE_LEN, SCRATCH_INTER_INTRA_BUF_LEN, SCRATCH_LAP_LEN, SEG_MASK_LEN,
};
use crate::levels::Filter2d;
use crate::pic_or_buf::PicOrBuf;
use crate::strided::Strided as _;
use crate::tables::{
    dav1d_mc_subpel_filters, dav1d_mc_warp_filter, dav1d_obmc_masks, dav1d_resize_filter,
};
use crate::with_offset::WithOffset;
use crate::wrap_fn_ptr::wrap_fn_ptr;

#[inline(never)]
fn put_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        let src = src + y as isize * src.pixel_stride::<BD>();
        let dst = dst + y as isize * dst.pixel_stride::<BD>();
        let src = &*src.slice::<BD>(w);
        let dst = &mut *dst.slice_mut::<BD>(w);
        BD::pixel_copy(dst, src, w);
    }
}

#[inline(never)]
fn prep_rust<BD: BitDepth>(
    tmp: &mut [i16],
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    for y in 0..h {
        let src = src + y as isize * src.pixel_stride::<BD>();
        let src = &*src.slice::<BD>(w);
        let tmp = &mut tmp[y * w..][..w];
        for x in 0..w {
            tmp[x] = BD::sub_prep_bias(src[x].as_::<i32>() << intermediate_bits)
        }
    }
}

#[derive(Clone, Copy)]
struct FilterResult {
    pixel: i32,
}

impl FilterResult {
    pub fn get(&self) -> i16 {
        self.pixel as i16
    }

    pub fn apply(&self, f: impl Fn(i32) -> i32) -> Self {
        let pixel = f(self.pixel);
        Self { pixel }
    }

    pub fn rnd(&self, sh: u8) -> Self {
        self.apply(|px| (px + ((1 << sh) >> 1)) >> sh)
    }

    pub fn rnd2(&self, sh: u8, rnd: u8) -> Self {
        self.apply(|px| (px + (rnd as i32)) >> sh)
    }

    pub fn clip<BD: BitDepth>(&self, bd: BD) -> BD::Pixel {
        bd.iclip_pixel(self.pixel)
    }

    pub fn sub_prep_bias<BD: BitDepth>(&self) -> i16 {
        BD::sub_prep_bias(self.pixel)
    }
}

const MID_STRIDE: usize = 128;

fn filter_8tap_mid(mid: &[[i16; MID_STRIDE]], x: usize, f: &[i8; 8]) -> FilterResult {
    let pixel = (0..f.len()).map(|y| f[y] as i32 * mid[y][x] as i32).sum();
    FilterResult { pixel }
}

fn filter_8tap<BD: BitDepth>(
    src: Rav1dPictureDataComponentOffset,
    x: usize,
    f: &[i8; 8],
    stride: isize,
) -> FilterResult {
    let pixel = (0..f.len())
        .map(|y| {
            let px = *(src + x + (y as isize - 3) * stride).index::<BD>();
            f[y] as i32 * px.to::<i32>()
        })
        .sum();
    FilterResult { pixel }
}

fn get_filter(m: usize, d: usize, filter_type: Rav1dFilterMode) -> Option<&'static [i8; 8]> {
    let m = m.checked_sub(1)?;
    let i = if d > 4 {
        filter_type as u8
    } else {
        3 + (filter_type as u8 & 1)
    };
    Some(&dav1d_mc_subpel_filters[i as usize][m])
}

#[inline(never)]
fn put_8tap_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    (h_filter_type, v_filter_type): (Rav1dFilterMode, Rav1dFilterMode),
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let intermediate_rnd = 32 + (1 << 6 - intermediate_bits >> 1);

    let fh = get_filter(mx, w, h_filter_type);
    let fv = get_filter(my, h, v_filter_type);

    if let Some(fh) = fh {
        if let Some(fv) = fv {
            let tmp_h = h + 7;
            let mut mid = [[0i16; MID_STRIDE]; 135]; // Default::default()

            for y in 0..tmp_h {
                let src = src + (y as isize - 3) * src.pixel_stride::<BD>();
                for x in 0..w {
                    mid[y][x] = filter_8tap::<BD>(src, x, fh, 1)
                        .rnd(6 - intermediate_bits)
                        .get();
                }
            }

            for y in 0..h {
                let dst = dst + y as isize * dst.pixel_stride::<BD>();
                let dst = &mut *dst.slice_mut::<BD>(w);
                for x in 0..w {
                    dst[x] = filter_8tap_mid(&mid[y..], x, fv)
                        .rnd(6 + intermediate_bits)
                        .clip(bd);
                }
            }
        } else {
            for y in 0..h {
                let src = src + y as isize * src.pixel_stride::<BD>();
                let dst = dst + y as isize * dst.pixel_stride::<BD>();
                let dst = &mut *dst.slice_mut::<BD>(w);
                for x in 0..w {
                    dst[x] = filter_8tap::<BD>(src, x, fh, 1)
                        .rnd2(6, intermediate_rnd)
                        .clip(bd);
                }
            }
        }
    } else if let Some(fv) = fv {
        for y in 0..h {
            let src = src + y as isize * src.pixel_stride::<BD>();
            let dst = dst + y as isize * dst.pixel_stride::<BD>();
            let dst = &mut *dst.slice_mut::<BD>(w);
            for x in 0..w {
                dst[x] = filter_8tap::<BD>(src, x, fv, src.pixel_stride::<BD>())
                    .rnd(6)
                    .clip(bd);
            }
        }
    } else {
        put_rust::<BD>(dst, src, w, h);
    }
}

#[inline(never)]
fn put_8tap_scaled_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    mut my: usize,
    dx: usize,
    dy: usize,
    (h_filter_type, v_filter_type): (Rav1dFilterMode, Rav1dFilterMode),
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let intermediate_rnd = (1 << intermediate_bits) >> 1;
    let tmp_h = ((h - 1) * dy + my >> 10) + 8;
    let mut mid = [[0i16; MID_STRIDE]; 256 + 7]; // Default::default()

    for y in 0..tmp_h {
        let src = src + (y as isize - 3) * src.pixel_stride::<BD>();
        let mut imx = mx;
        let mut ioff = 0;

        for x in 0..w {
            let fh = get_filter(imx >> 6, w, h_filter_type);
            mid[y][x] = match fh {
                Some(fh) => filter_8tap::<BD>(src, ioff, fh, 1)
                    .rnd(6 - intermediate_bits)
                    .get(),
                None => (*(src + ioff).index::<BD>()).as_::<i16>() << intermediate_bits,
            };
            imx += dx;
            ioff += imx >> 10;
            imx &= 0x3ff;
        }
    }
    let mut mid = &mut mid[..];
    for y in 0..h {
        let fv = get_filter(my >> 6, h, v_filter_type);

        let dst = dst + y as isize * dst.pixel_stride::<BD>();
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = match fv {
                Some(fv) => filter_8tap_mid(mid, x, fv)
                    .rnd(6 + intermediate_bits)
                    .clip(bd),
                None => {
                    bd.iclip_pixel((i32::from(mid[3][x]) + intermediate_rnd) >> intermediate_bits)
                }
            };
        }

        my += dy;
        mid = &mut mid[(my >> 10)..];
        my &= 0x3ff;
    }
}

#[inline(never)]
fn prep_8tap_rust<BD: BitDepth>(
    tmp: &mut [i16],
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    (h_filter_type, v_filter_type): (Rav1dFilterMode, Rav1dFilterMode),
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let fh = get_filter(mx, w, h_filter_type);
    let fv = get_filter(my, h, v_filter_type);

    if let Some(fh) = fh {
        if let Some(fv) = fv {
            let tmp_h = h + 7;
            let mut mid = [[0i16; MID_STRIDE]; 135]; // Default::default()

            for y in 0..tmp_h {
                let src = src + (y as isize - 3) * src.pixel_stride::<BD>();
                for x in 0..w {
                    mid[y][x] = filter_8tap::<BD>(src, x, fh, 1)
                        .rnd(6 - intermediate_bits)
                        .get();
                }
            }

            for y in 0..h {
                let tmp = &mut tmp[y * w..][..w];
                for x in 0..w {
                    tmp[x] = filter_8tap_mid(&mid[y..], x, fv)
                        .rnd(6)
                        .sub_prep_bias::<BD>();
                }
            }
        } else {
            for y in 0..h {
                let src = src + y as isize * src.pixel_stride::<BD>();
                let tmp = &mut tmp[y * w..][..w];
                for x in 0..w {
                    tmp[x] = filter_8tap::<BD>(src, x, fh, 1)
                        .rnd(6 - intermediate_bits)
                        .sub_prep_bias::<BD>();
                }
            }
        }
    } else if let Some(fv) = fv {
        for y in 0..h {
            let src = src + y as isize * src.pixel_stride::<BD>();
            let tmp = &mut tmp[y * w..][..w];
            for x in 0..w {
                tmp[x] = filter_8tap::<BD>(src, x, fv, src.pixel_stride::<BD>())
                    .rnd(6 - intermediate_bits)
                    .sub_prep_bias::<BD>()
            }
        }
    } else {
        prep_rust(tmp, src, w, h, bd);
    };
}

#[inline(never)]
fn prep_8tap_scaled_rust<BD: BitDepth>(
    tmp: &mut [i16],
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    mut my: usize,
    dx: usize,
    dy: usize,
    (h_filter_type, v_filter_type): (Rav1dFilterMode, Rav1dFilterMode),
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let tmp_h = ((h - 1) * dy + my >> 10) + 8;
    let mut mid = [[0i16; MID_STRIDE]; 256 + 7]; // Default::default()

    for y in 0..tmp_h {
        let src = src + (y as isize - 3) * src.pixel_stride::<BD>();
        let mut imx = mx;
        let mut ioff = 0;
        for x in 0..w {
            let fh = get_filter(imx >> 6, w, h_filter_type);
            mid[y][x] = match fh {
                Some(fh) => filter_8tap::<BD>(src, ioff, fh, 1)
                    .rnd(6 - intermediate_bits)
                    .get(),
                None => (*(src + ioff).index::<BD>()).as_::<i16>() << intermediate_bits,
            };
            imx += dx;
            ioff += imx >> 10;
            imx &= 0x3ff;
        }
    }

    let mut mid = &mut mid[..];
    for y in 0..h {
        let tmp = &mut tmp[y * w..][..w];
        let fv = get_filter(my >> 6, h, v_filter_type);
        for x in 0..w {
            tmp[x] = match fv {
                Some(fv) => filter_8tap_mid(mid, x, fv).rnd(6),
                None => FilterResult {
                    pixel: mid[3][x].into(),
                },
            }
            .sub_prep_bias::<BD>()
        }
        my += dy;
        mid = &mut mid[(my >> 10)..];
        my &= 0x3ff;
    }
}

fn filter_bilin_mid(mid: &[[i16; MID_STRIDE]], x: usize, mxy: usize) -> FilterResult {
    let x0 = mid[0][x] as i32;
    let x1 = mid[1][x] as i32;
    let pixel = 16 * x0 + mxy as i32 * (x1 - x0);
    FilterResult { pixel }
}

fn filter_bilin<BD: BitDepth>(
    src: Rav1dPictureDataComponentOffset,
    x: usize,
    mxy: usize,
    stride: isize,
) -> FilterResult {
    let src = |y: isize, x: usize| -> i32 { (*(src + x + y * stride).index::<BD>()).to::<i32>() };
    let x0 = src(0, x);
    let x1 = src(1, x);
    let pixel = 16 * x0 + mxy as i32 * (x1 - x0);
    FilterResult { pixel }
}

fn put_bilin_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let intermediate_rnd = (1 << intermediate_bits) >> 1;

    if mx != 0 {
        if my != 0 {
            let mut mid = [[0i16; MID_STRIDE]; 129]; // Default::default()
            let tmp_h = h + 1;

            for y in 0..tmp_h {
                let src = src + y as isize * src.pixel_stride::<BD>();
                for x in 0..w {
                    mid[y][x] = filter_bilin::<BD>(src, x, mx, 1)
                        .rnd(4 - intermediate_bits)
                        .get();
                }
            }
            for y in 0..h {
                let dst = dst + y as isize * dst.pixel_stride::<BD>();
                let dst = &mut *dst.slice_mut::<BD>(w);
                for x in 0..w {
                    dst[x] = filter_bilin_mid(&mid[y..], x, my)
                        .rnd(4 + intermediate_bits)
                        .clip(bd)
                }
            }
        } else {
            for y in 0..h {
                let src = src + y as isize * src.pixel_stride::<BD>();
                let dst = dst + y as isize * dst.pixel_stride::<BD>();
                let dst = &mut *dst.slice_mut::<BD>(w);
                for x in 0..w {
                    dst[x] = filter_bilin::<BD>(src, x, mx, 1)
                        .rnd(4 - intermediate_bits)
                        .apply(|px| (px + intermediate_rnd) >> intermediate_bits)
                        .clip(bd);
                }
            }
        }
    } else if my != 0 {
        for y in 0..h {
            let src = src + y as isize * src.pixel_stride::<BD>();
            let dst = dst + y as isize * dst.pixel_stride::<BD>();
            let dst = &mut *dst.slice_mut::<BD>(w);
            for x in 0..w {
                dst[x] = filter_bilin::<BD>(src, x, my, src.pixel_stride::<BD>())
                    .rnd(4)
                    .clip(bd)
            }
        }
    } else {
        put_rust::<BD>(dst, src, w, h);
    };
}

fn put_bilin_scaled_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    mut my: usize,
    dx: usize,
    dy: usize,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let tmp_h = ((h - 1) * dy + my >> 10) + 2;
    let mut mid = [[0i16; MID_STRIDE]; 256 + 1];

    for y in 0..tmp_h {
        let src = src + y as isize * src.pixel_stride::<BD>();
        let mut imx = mx;
        let mut ioff = 0;

        for x in 0..w {
            mid[y][x] = filter_bilin::<BD>(src, ioff, imx >> 6, 1)
                .rnd(4 - intermediate_bits)
                .get();
            imx += dx;
            ioff += imx >> 10;
            imx &= 0x3ff;
        }
    }
    let mut mid = &mut mid[..];
    for y in 0..h {
        let dst = dst + y as isize * dst.pixel_stride::<BD>();
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = filter_bilin_mid(mid, x, my >> 6)
                .rnd(4 + intermediate_bits)
                .clip(bd)
        }

        my += dy;
        mid = &mut mid[(my >> 10)..];
        my &= 0x3ff;
    }
}

fn prep_bilin_rust<BD: BitDepth>(
    tmp: &mut [i16],
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    if mx != 0 {
        if my != 0 {
            let mut mid = [[0i16; MID_STRIDE]; 129];
            let tmp_h = h + 1;

            for y in 0..tmp_h {
                let src = src + y as isize * src.pixel_stride::<BD>();
                for x in 0..w {
                    mid[y][x] = filter_bilin::<BD>(src, x, mx, 1)
                        .rnd(4 - intermediate_bits)
                        .get();
                }
            }
            for y in 0..h {
                let tmp = &mut tmp[y * w..][..w];
                for x in 0..w {
                    tmp[x] = filter_bilin_mid(&mid[y..], x, my)
                        .rnd(4)
                        .sub_prep_bias::<BD>()
                }
            }
        } else {
            for y in 0..h {
                let src = src + y as isize * src.pixel_stride::<BD>();
                let tmp = &mut tmp[y * w..][..w];
                for x in 0..w {
                    tmp[x] = filter_bilin::<BD>(src, x, mx, 1)
                        .rnd(4 - intermediate_bits)
                        .sub_prep_bias::<BD>()
                }
            }
        }
    } else if my != 0 {
        for y in 0..h {
            let src = src + y as isize * src.pixel_stride::<BD>();
            let tmp = &mut tmp[y * w..][..w];
            for x in 0..w {
                tmp[x] = filter_bilin::<BD>(src, x, my, src.pixel_stride::<BD>())
                    .rnd(4 - intermediate_bits)
                    .sub_prep_bias::<BD>()
            }
        }
    } else {
        prep_rust(tmp, src, w, h, bd);
    };
}

fn prep_bilin_scaled_rust<BD: BitDepth>(
    tmp: &mut [i16],
    src: Rav1dPictureDataComponentOffset,
    w: usize,
    h: usize,
    mx: usize,
    mut my: usize,
    dx: usize,
    dy: usize,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let tmp_h = ((h - 1) * dy + my >> 10) + 2;
    let mut mid = [[0i16; MID_STRIDE]; 256 + 1];

    for y in 0..tmp_h {
        let src = src + y as isize * src.pixel_stride::<BD>();
        let mut imx = mx;
        let mut ioff = 0;

        for x in 0..w {
            mid[y][x] = filter_bilin::<BD>(src, ioff, imx >> 6, 1)
                .rnd(4 - intermediate_bits)
                .get();
            imx += dx;
            ioff += imx >> 10;
            imx &= 0x3ff;
        }
    }
    let mut mid = &mut mid[..];
    for y in 0..h {
        let tmp = &mut tmp[y * w..][..w];
        for x in 0..w {
            tmp[x] = filter_bilin_mid(mid, x, my >> 6)
                .rnd(4)
                .sub_prep_bias::<BD>()
        }

        my += dy;
        mid = &mut mid[(my >> 10)..];
        my &= 0x3ff;
    }
}

fn avg_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: usize,
    h: usize,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let sh = intermediate_bits + 1;
    let rnd = (1 << intermediate_bits) + i32::from(BD::PREP_BIAS) * 2;
    let tmp1 = &tmp1[..w * h];
    let tmp2 = &tmp2[..w * h];
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = bd.iclip_pixel(
                ((tmp1[y * w + x] as i32 + tmp2[y * w + x] as i32 + rnd) >> sh).to::<i32>(),
            );
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod sse2 {
    use std::ffi::c_int;

    use super::{
        dav1d_mc_subpel_filters, dav1d_mc_warp_filter, dav1d_obmc_masks, dav1d_resize_filter,
        get_filter, iclip,
        AlignedVec64, AsPrimitive, BitDepth, DynPixel, FFISafe,
        FFISafeRav1dPictureDataComponentOffset, Filter2d, PicOrBuf, Rav1dPictureDataComponent,
        Rav1dFilterMode, WithOffset, COMPINTER_LEN, EMU_EDGE_LEN, MID_STRIDE, SCRATCH_INTER_INTRA_BUF_LEN,
        SCRATCH_LAP_LEN, SEG_MASK_LEN,
    };
    use crate::x86_intrinsics::{
        __m128i, _mm_abs_epi16, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32, _mm_adds_epu16,
        _mm_avg_epu16, _mm_avg_epu8,
        _mm_castpd_si128, _mm_castps_si128, _mm_castsi128_pd, _mm_castsi128_ps,
        _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_cvtsi32_si128, _mm_insert_epi16, _mm_loaddup_pd,
        _mm_hadd_epi16, _mm_hadd_epi32, _mm_loadh_pd, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_loadu_si32, _mm_madd_epi16,
        _mm_maddubs_epi16, _mm_max_epi16, _mm_min_epi16, _mm_mulhi_epi16, _mm_mulhrs_epi16,
        _mm_mullo_epi16, _mm_packs_epi32, _mm_packus_epi16,
        _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi8, _mm_setr_epi16, _mm_setr_epi8, _mm_setzero_si128,
        _mm_slli_epi16, _mm_srai_epi16, _mm_srai_epi32, _mm_shuffle_epi8, _mm_shuffle_pd,
        _mm_shuffle_ps, _mm_shufflehi_epi16,
        _mm_shufflelo_epi16, _mm_srli_epi16,
        _mm_srli_epi64, _mm_srli_si128, _mm_store_si128, _mm_storeh_pd, _mm_storel_epi64,
        _mm_storeu_si128,
        _mm_storeu_si32, _mm_sub_epi16, _mm_sub_epi32, _mm_sub_epi8, _mm_subs_epi16,
        _mm_subs_epu16, _mm_unpackhi_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi16,
        _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_unpacklo_epi8,
        _mm_xor_si128,
    };
    use crate::strided::Strided as _;

    #[target_feature(enable = "sse2")]
    unsafe fn load_2_u16_sse2(src: *const u16) -> __m128i {
        // SAFETY: the caller provides two readable u16 values.
        _mm_cvtsi32_si128(unsafe { std::ptr::read_unaligned(src.cast::<u32>()) as i32 })
    }

    #[target_feature(enable = "sse2")]
    unsafe fn store_2_u16_sse2(dst: *mut u16, pixels: __m128i) {
        // SAFETY: the caller provides two writable u16 values.
        unsafe {
            dst.cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(pixels) as u32)
        };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn dot_8_i16_sse2(samples: __m128i, filter: &[i8; 8]) -> i32 {
        let filter = _mm_setr_epi16(
            i16::from(filter[0]),
            i16::from(filter[1]),
            i16::from(filter[2]),
            i16::from(filter[3]),
            i16::from(filter[4]),
            i16::from(filter[5]),
            i16::from(filter[6]),
            i16::from(filter[7]),
        );
        let pairs = _mm_madd_epi16(samples, filter);
        let sums = _mm_add_epi32(pairs, _mm_srli_si128::<8>(pairs));
        _mm_cvtsi128_si32(_mm_add_epi32(sums, _mm_srli_si128::<4>(sums)))
    }

    /// # Safety
    ///
    /// Must be called by [`resize::Fn::call`].
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn resize_sse2_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _dst_stride: isize,
        _src_ptr: *const DynPixel,
        _src_stride: isize,
        dst_w: i32,
        h: i32,
        src_w: i32,
        dx: i32,
        mx0: i32,
        bitdepth_max: i32,
        src: FFISafeRav1dPictureDataComponentOffset,
        dst: WithOffset<*const FFISafe<PicOrBuf<AlignedVec64<u8>>>>,
    ) {
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `resize::Fn::call`.
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let dst = dst.map(|data| *data);
        // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `resize::Fn::call`.
        let src = unsafe { FFISafe::from_with_offset(src) };
        let dst_w = dst_w as usize;
        let h = h as usize;
        let src_w = src_w as usize;
        let bd = BD::from_c(bitdepth_max);
        let max = src_w as i32 - 1;

        for y in 0..h {
            let mut mx = mx0;
            let mut src_x = -4;
            let dst_row = dst + (y as isize * dst.pixel_stride::<BD>());
            let src_row = src + (y as isize * src.pixel_stride::<BD>());
            let src_row = &*src_row.slice::<BD>(src_w);
            let dst_row = match dst_row.data {
                PicOrBuf::Pic(pic) => &mut *pic.slice_mut::<BD, _>((dst_row.offset.., ..dst_w)),
                PicOrBuf::Buf(buf) => &mut *buf.mut_slice_as((dst_row.offset.., ..dst_w)),
            };

            for dst_x in 0..dst_w {
                let filter = &dav1d_resize_filter[(mx >> 8) as usize];
                let samples: [i16; 8] = core::array::from_fn(|tap| {
                    src_row[iclip(src_x + tap as i32, 0, max) as usize].as_::<i32>() as i16
                });
                // SAFETY: `samples` contains exactly eight 16-bit source pixels.
                let samples = unsafe { _mm_loadu_si128(samples.as_ptr().cast::<__m128i>()) };
                // SAFETY: The helper consumes exactly eight source/filter lanes.
                let sum = unsafe { dot_8_i16_sse2(samples, filter) };
                dst_row[dst_x] = bd.iclip_pixel((-sum + 64) >> 7);
                mx += dx;
                src_x += mx >> 14;
                mx &= 0x3fff;
            }
        }
    }

    #[inline]
    fn clip_u8(value: i32) -> u8 {
        value.clamp(0, 255) as u8
    }

    #[derive(Clone, Copy)]
    enum Mc8TapKernel {
        Four,
        Six,
        Eight,
    }

    impl Mc8TapKernel {
        #[inline]
        const fn pairs(self) -> usize {
            match self {
                Self::Four => 2,
                Self::Six => 3,
                Self::Eight => 4,
            }
        }

        #[inline]
        const fn filter_offset(self) -> usize {
            match self {
                Self::Four => 2,
                Self::Six => 1,
                Self::Eight => 0,
            }
        }

        #[inline]
        const fn source_offset(self) -> isize {
            1 - self.pairs() as isize
        }
    }

    #[inline]
    const fn mc_8tap_kernel(d: usize, use_8tap: bool) -> Mc8TapKernel {
        if d <= 4 {
            Mc8TapKernel::Four
        } else if use_8tap {
            Mc8TapKernel::Eight
        } else {
            Mc8TapKernel::Six
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_shuffle_a_ssse3() -> __m128i {
        // `subpel_h_shufA` from `mc_sse.asm`.
        _mm_setr_epi16(0x0100, 0x0302, 0x0201, 0x0403, 0x0302, 0x0504, 0x0403, 0x0605)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_shuffle_b_ssse3() -> __m128i {
        // `subpel_h_shufB` from `mc_sse.asm`.
        _mm_setr_epi16(0x0504, 0x0706, 0x0605, 0x0807, 0x0706, 0x0908, 0x0807, 0x0a09)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_shuffle_c_ssse3() -> __m128i {
        // `subpel_h_shufC` from `mc_sse.asm`.
        _mm_setr_epi16(0x0908, 0x0b0a, 0x0a09, 0x0c0b, 0x0b0a, 0x0d0c, 0x0c0b, 0x0e0d)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_shuffle_e_ssse3() -> __m128i {
        // `subpel_h_shufE` from `mc_sse.asm`.
        _mm_setr_epi16(0x0302, 0x0403, 0x0504, 0x0605, 0x0706, 0x0807, 0x0908, 0x0a09)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_shuffle_f_ssse3() -> __m128i {
        // `subpel_h_shufF` from `mc_sse.asm`.
        _mm_setr_epi16(0x0504, 0x0605, 0x0706, 0x0807, 0x0908, 0x0a09, 0x0b0a, 0x0c0b)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_byte_pair_ssse3(a: i8, b: i8) -> __m128i {
        _mm_set1_epi16((u16::from(a as u8) | (u16::from(b as u8) << 8)) as i16)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_i16_pair_ssse3(a: i8, b: i8) -> __m128i {
        _mm_setr_epi16(
            i16::from(a), i16::from(b), i16::from(a), i16::from(b),
            i16::from(a), i16::from(b), i16::from(a), i16::from(b),
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_load_lanes_ssse3(src: *const u8, lanes: usize) -> __m128i {
        match lanes {
            2 => _mm_cvtsi32_si128(unsafe { src.cast::<u16>().read_unaligned() as i32 }),
            4 => unsafe { _mm_loadu_si32(src.cast()) },
            8 => unsafe { _mm_loadl_epi64(src.cast()) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_store_lanes_ssse3(dst: *mut u8, lanes: usize, pixels: __m128i) {
        match lanes {
            2 => unsafe { dst.cast::<u16>().write_unaligned(_mm_cvtsi128_si32(pixels) as u16) },
            4 => unsafe { _mm_storeu_si32(dst.cast(), pixels) },
            8 => unsafe { _mm_storel_epi64(dst.cast(), pixels) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_store_prep_lanes_ssse3(dst: *mut i16, lanes: usize, values: __m128i) {
        match lanes {
            2 => unsafe { store_2_u16_sse2(dst.cast(), values) },
            4 => unsafe { _mm_storel_epi64(dst.cast(), values) },
            8 => unsafe { _mm_store_si128(dst.cast(), values) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_h_raw_ssse3(
        src: *const u8,
        kernel: Mc8TapKernel,
        filter: &[i8; 8],
    ) -> __m128i {
        match kernel {
            Mc8TapKernel::Four => {
                // `.h_w4`: `movq; pshufb subpel_h_shufA; pmaddubsw; phaddw`.
                let pixels = unsafe { _mm_loadl_epi64(src.offset(-1).cast()) };
                let coeffs = _mm_setr_epi16(
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                );
                let pairs = _mm_maddubs_epi16(
                    _mm_shuffle_epi8(pixels, unsafe { mc_8tap_shuffle_a_ssse3() }),
                    coeffs,
                );
                _mm_hadd_epi16(pairs, pairs)
            }
            Mc8TapKernel::Six => {
                // `PUT_6TAP_H`: `pshufb D/E/F; pmaddubsw; paddw`.
                let pixels = unsafe { _mm_loadu_si128(src.offset(-2).cast()) };
                let d = _mm_maddubs_epi16(
                    _mm_shuffle_epi8(pixels, unsafe { subpel_h_shuffle_d_8bpc_ssse3() }),
                    unsafe { mc_8tap_byte_pair_ssse3(filter[1], filter[2]) },
                );
                let e = _mm_maddubs_epi16(
                    _mm_shuffle_epi8(pixels, unsafe { mc_8tap_shuffle_e_ssse3() }),
                    unsafe { mc_8tap_byte_pair_ssse3(filter[3], filter[4]) },
                );
                let f = _mm_maddubs_epi16(
                    _mm_shuffle_epi8(pixels, unsafe { mc_8tap_shuffle_f_ssse3() }),
                    unsafe { mc_8tap_byte_pair_ssse3(filter[5], filter[6]) },
                );
                _mm_add_epi16(_mm_add_epi16(d, e), f)
            }
            Mc8TapKernel::Eight => {
                // `PUT_8TAP_H`: `pshufb A/B/C; pmaddubsw; paddw; phaddw`.
                let pixels = unsafe { _mm_loadu_si128(src.offset(-3).cast()) };
                let first = _mm_setr_epi16(
                    i16::from_le_bytes([filter[0] as u8, filter[1] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[0] as u8, filter[1] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[0] as u8, filter[1] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                    i16::from_le_bytes([filter[0] as u8, filter[1] as u8]),
                    i16::from_le_bytes([filter[2] as u8, filter[3] as u8]),
                );
                let last = _mm_setr_epi16(
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[6] as u8, filter[7] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[6] as u8, filter[7] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[6] as u8, filter[7] as u8]),
                    i16::from_le_bytes([filter[4] as u8, filter[5] as u8]),
                    i16::from_le_bytes([filter[6] as u8, filter[7] as u8]),
                );
                let a = _mm_shuffle_epi8(pixels, unsafe { mc_8tap_shuffle_a_ssse3() });
                let b = _mm_shuffle_epi8(pixels, unsafe { mc_8tap_shuffle_b_ssse3() });
                let c = _mm_shuffle_epi8(pixels, unsafe { mc_8tap_shuffle_c_ssse3() });
                let b0 = _mm_maddubs_epi16(b, first);
                let b4 = _mm_maddubs_epi16(b, last);
                let c4 = _mm_maddubs_epi16(c, last);
                let a0 = _mm_maddubs_epi16(a, first);
                _mm_hadd_epi16(_mm_add_epi16(a0, b4), _mm_add_epi16(c4, b0))
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_v_raw_ssse3(
        rows: &[__m128i; 8],
        kernel: Mc8TapKernel,
        filter: &[i8; 8],
    ) -> __m128i {
        let mut sum = _mm_setzero_si128();
        let offset = kernel.filter_offset();
        for pair in 0..kernel.pairs() {
            let values = _mm_maddubs_epi16(
                _mm_unpacklo_epi8(rows[pair * 2], rows[pair * 2 + 1]),
                unsafe { mc_8tap_byte_pair_ssse3(filter[offset + pair * 2], filter[offset + pair * 2 + 1]) },
            );
            sum = _mm_add_epi16(sum, values);
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_hv_raw_ssse3(
        rows: &[__m128i; 8],
        kernel: Mc8TapKernel,
        filter: &[i8; 8],
    ) -> (__m128i, __m128i) {
        let mut lo = _mm_setzero_si128();
        let mut hi = _mm_setzero_si128();
        let offset = kernel.filter_offset();
        for pair in 0..kernel.pairs() {
            let coeffs = unsafe {
                mc_8tap_i16_pair_ssse3(filter[offset + pair * 2], filter[offset + pair * 2 + 1])
            };
            lo = _mm_add_epi32(
                lo,
                _mm_madd_epi16(_mm_unpacklo_epi16(rows[pair * 2], rows[pair * 2 + 1]), coeffs),
            );
            hi = _mm_add_epi32(
                hi,
                _mm_madd_epi16(_mm_unpackhi_epi16(rows[pair * 2], rows[pair * 2 + 1]), coeffs),
            );
        }
        (lo, hi)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_prep_h_ssse3(raw: __m128i) -> __m128i {
        // `pmulhrsw pw_8192; psubw pw_8192` from `PREP_*_H`.
        _mm_sub_epi16(_mm_mulhrs_epi16(raw, _mm_set1_epi16(8192)), _mm_set1_epi16(8192))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_8tap_prep_v_ssse3(raw: __m128i) -> __m128i {
        // `pmulhrsw pw_8192; psubw pw_8192` from `prep_8tap_8bpc.v`.
        _mm_sub_epi16(_mm_mulhrs_epi16(raw, _mm_set1_epi16(8192)), _mm_set1_epi16(8192))
    }

    /// # Safety
    ///
    /// Direct SSSE3 translation of `put_{6,8}tap_8bpc` in `mc_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_8tap_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 16 && my < 16);
        let (h_filter, v_filter) = filter.hv();
        let fh = get_filter(mx, w, h_filter);
        let fv = get_filter(my, h, v_filter);
        let use_8tap = matches!(h_filter, Rav1dFilterMode::Sharp8Tap)
            || matches!(v_filter, Rav1dFilterMode::Sharp8Tap);

        if fh.is_none() && fv.is_none() {
            for y in 0..h {
                let src_row = unsafe { src.offset(y as isize * src_stride) };
                let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                for x in (0..w).step_by(8) {
                    let lanes = (w - x).min(8);
                    unsafe {
                        mc_8tap_store_lanes_ssse3(
                            dst_row.add(x),
                            lanes,
                            mc_8tap_load_lanes_ssse3(src_row.add(x), lanes),
                        )
                    };
                }
            }
            return;
        }

        if let Some(fh) = fh {
            if fv.is_none() {
                let kernel = mc_8tap_kernel(w, use_8tap);
                for y in 0..h {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(8) {
                        let lanes = (w - x).min(8);
                        let raw = unsafe { mc_8tap_h_raw_ssse3(src_row.add(x), kernel, fh) };
                        let pixels = _mm_packus_epi16(
                            _mm_srai_epi16::<6>(_mm_add_epi16(raw, _mm_set1_epi16(34))),
                            _mm_setzero_si128(),
                        );
                        unsafe { mc_8tap_store_lanes_ssse3(dst_row.add(x), lanes, pixels) };
                    }
                }
                return;
            }
        }

        if let Some(fv) = fv {
            if fh.is_none() {
                let kernel = mc_8tap_kernel(h, use_8tap);
                for y in 0..h {
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(8) {
                        let lanes = (w - x).min(8);
                        let mut rows = [_mm_setzero_si128(); 8];
                        for n in 0..kernel.pairs() * 2 {
                            let row = unsafe {
                                src.offset((y as isize + kernel.source_offset() + n as isize) * src_stride)
                                    .add(x)
                            };
                            rows[n] = unsafe { mc_8tap_load_lanes_ssse3(row, lanes) };
                        }
                        let raw = unsafe { mc_8tap_v_raw_ssse3(&rows, kernel, fv) };
                        let pixels = _mm_packus_epi16(
                            _mm_mulhrs_epi16(raw, _mm_set1_epi16(512)),
                            _mm_setzero_si128(),
                        );
                        unsafe { mc_8tap_store_lanes_ssse3(dst_row.add(x), lanes, pixels) };
                    }
                }
                return;
            }
        }

        let fh = fh.expect("horizontal filter exists");
        let fv = fv.expect("vertical filter exists");
        let h_kernel = mc_8tap_kernel(w, use_8tap);
        let v_kernel = mc_8tap_kernel(h, use_8tap);
        for y in 0..h {
            let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let mut rows = [_mm_setzero_si128(); 8];
                for n in 0..v_kernel.pairs() * 2 {
                    let row = unsafe {
                        src.offset((y as isize + v_kernel.source_offset() + n as isize) * src_stride)
                            .add(x)
                    };
                    rows[n] = unsafe { mc_8tap_h_raw_ssse3(row, h_kernel, fh) };
                }
                let (lo, hi) = unsafe { mc_8tap_hv_raw_ssse3(&rows, v_kernel, fv) };
                let pixels = _mm_packus_epi16(
                    _mm_packs_epi32(
                        _mm_srai_epi32::<10>(_mm_add_epi32(lo, _mm_set1_epi32(512))),
                        _mm_srai_epi32::<10>(_mm_add_epi32(hi, _mm_set1_epi32(512))),
                    ),
                    _mm_setzero_si128(),
                );
                unsafe { mc_8tap_store_lanes_ssse3(dst_row.add(x), lanes, pixels) };
            }
        }
    }

    /// # Safety
    ///
    /// Has the 8-bit 8-tap MC DSP raw-pointer contract.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_8tap_8bpc_ssse3<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(filter != Filter2d::Bilinear);
        unsafe {
            put_8tap_8bpc_ssse3_inner(
                dst.cast(), dst_stride, src.cast(), src_stride, w as usize, h as usize,
                mx as usize, my as usize, filter,
            )
        };
    }

    /// # Safety
    ///
    /// Direct SSSE3 translation of `prep_{6,8}tap_8bpc` in `mc_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_8tap_8bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 16 && my < 16);
        let (h_filter, v_filter) = filter.hv();
        let fh = get_filter(mx, w, h_filter);
        let fv = get_filter(my, h, v_filter);
        let use_8tap = matches!(h_filter, Rav1dFilterMode::Sharp8Tap)
            || matches!(v_filter, Rav1dFilterMode::Sharp8Tap);

        if fh.is_none() && fv.is_none() {
            for y in 0..h {
                let src_row = unsafe { src.offset(y as isize * src_stride) };
                for x in (0..w).step_by(8) {
                    let lanes = (w - x).min(8);
                    // `punpcklbw; psllw 4; psubw pw_8192` from the copy path.
                    let values = _mm_sub_epi16(
                        _mm_slli_epi16::<4>(_mm_unpacklo_epi8(
                            unsafe { mc_8tap_load_lanes_ssse3(src_row.add(x), lanes) },
                            _mm_setzero_si128(),
                        )),
                        _mm_set1_epi16(8192),
                    );
                    unsafe { mc_8tap_store_prep_lanes_ssse3(tmp.add(y * w + x), lanes, values) };
                }
            }
            return;
        }

        if let Some(fh) = fh {
            if fv.is_none() {
                let kernel = mc_8tap_kernel(w, use_8tap);
                for y in 0..h {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    for x in (0..w).step_by(8) {
                        let lanes = (w - x).min(8);
                        let values = unsafe {
                            mc_8tap_prep_h_ssse3(mc_8tap_h_raw_ssse3(src_row.add(x), kernel, fh))
                        };
                        unsafe { mc_8tap_store_prep_lanes_ssse3(tmp.add(y * w + x), lanes, values) };
                    }
                }
                return;
            }
        }

        if let Some(fv) = fv {
            if fh.is_none() {
                let kernel = mc_8tap_kernel(h, use_8tap);
                for y in 0..h {
                    for x in (0..w).step_by(8) {
                        let lanes = (w - x).min(8);
                        let mut rows = [_mm_setzero_si128(); 8];
                        for n in 0..kernel.pairs() * 2 {
                            let row = unsafe {
                                src.offset((y as isize + kernel.source_offset() + n as isize) * src_stride)
                                    .add(x)
                            };
                            rows[n] = unsafe { mc_8tap_load_lanes_ssse3(row, lanes) };
                        }
                        let values = unsafe { mc_8tap_prep_v_ssse3(mc_8tap_v_raw_ssse3(&rows, kernel, fv)) };
                        unsafe { mc_8tap_store_prep_lanes_ssse3(tmp.add(y * w + x), lanes, values) };
                    }
                }
                return;
            }
        }

        let fh = fh.expect("horizontal filter exists");
        let fv = fv.expect("vertical filter exists");
        let h_kernel = mc_8tap_kernel(w, use_8tap);
        let v_kernel = mc_8tap_kernel(h, use_8tap);
        for y in 0..h {
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let mut rows = [_mm_setzero_si128(); 8];
                for n in 0..v_kernel.pairs() * 2 {
                    let row = unsafe {
                        src.offset((y as isize + v_kernel.source_offset() + n as isize) * src_stride)
                            .add(x)
                    };
                    rows[n] = unsafe {
                        _mm_mulhrs_epi16(mc_8tap_h_raw_ssse3(row, h_kernel, fh), _mm_set1_epi16(8192))
                    };
                }
                let (lo, hi) = unsafe { mc_8tap_hv_raw_ssse3(&rows, v_kernel, fv) };
                let values = _mm_sub_epi16(
                    _mm_packs_epi32(
                        _mm_srai_epi32::<6>(_mm_add_epi32(lo, _mm_set1_epi32(32))),
                        _mm_srai_epi32::<6>(_mm_add_epi32(hi, _mm_set1_epi32(32))),
                    ),
                    _mm_set1_epi16(8192),
                );
                unsafe { mc_8tap_store_prep_lanes_ssse3(tmp.add(y * w + x), lanes, values) };
            }
        }
    }

    /// # Safety
    ///
    /// Has the 8-bit 8-tap prepared-MC DSP raw-pointer contract.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_8tap_8bpc_ssse3<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(filter != Filter2d::Bilinear);
        unsafe {
            prep_8tap_8bpc_ssse3_inner(
                tmp, src.cast(), src_stride, w as usize, h as usize, mx as usize, my as usize, filter,
            )
        };
    }

    #[inline]
    fn clip_u16(value: i32, bitdepth_max: u16) -> u16 {
        value.clamp(0, i32::from(bitdepth_max)) as u16
    }

    #[inline]
    fn round_8tap_h(value: i32, ib: u8) -> i32 {
        (value + (1 << (6 - ib - 1))) >> (6 - ib)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_shuffle_a_ssse3() -> __m128i {
        // `spel_h_shufA` from `mc16_sse.asm`: 01, 12, 23, 34.
        _mm_setr_epi16(0x0100, 0x0302, 0x0302, 0x0504, 0x0504, 0x0706, 0x0706, 0x0908)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_shuffle_b_ssse3() -> __m128i {
        // `spel_h_shufB` from `mc16_sse.asm`: 23, 34, 45, 56.
        _mm_setr_epi16(0x0504, 0x0706, 0x0706, 0x0908, 0x0908, 0x0b0a, 0x0b0a, 0x0d0c)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_coeff_pair_ssse3(a: i8, b: i8) -> __m128i {
        _mm_setr_epi16(
            i16::from(a), i16::from(b), i16::from(a), i16::from(b),
            i16::from(a), i16::from(b), i16::from(a), i16::from(b),
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_load_lanes_ssse3(src: *const u16, lanes: usize) -> __m128i {
        match lanes {
            2 => unsafe { load_2_u16_sse2(src) },
            4 => unsafe { _mm_loadl_epi64(src.cast()) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_store_lanes_ssse3(dst: *mut u16, lanes: usize, values: __m128i) {
        match lanes {
            2 => unsafe { store_2_u16_sse2(dst, values) },
            4 => unsafe { _mm_storel_epi64(dst.cast(), values) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_h_raw_ssse3(
        src: *const u16,
        kernel: Mc8TapKernel,
        filter: &[i8; 8],
    ) -> __m128i {
        let a = unsafe { mc_16tap_shuffle_a_ssse3() };
        let b = unsafe { mc_16tap_shuffle_b_ssse3() };
        let dot = |pixels: __m128i, shuffle: __m128i, c0: i8, c1: i8| unsafe {
            _mm_madd_epi16(
                _mm_shuffle_epi8(pixels, shuffle),
                mc_16tap_coeff_pair_ssse3(c0, c1),
            )
        };
        match kernel {
            Mc8TapKernel::Four => {
                let pixels = unsafe { _mm_loadu_si128(src.offset(-1).cast()) };
                _mm_add_epi32(dot(pixels, a, filter[2], filter[3]), dot(pixels, b, filter[4], filter[5]))
            }
            Mc8TapKernel::Six => {
                let first = unsafe { _mm_loadu_si128(src.offset(-2).cast()) };
                let last = unsafe { _mm_loadu_si128(src.add(2).cast()) };
                _mm_add_epi32(
                    _mm_add_epi32(dot(first, a, filter[1], filter[2]), dot(first, b, filter[3], filter[4])),
                    dot(last, a, filter[5], filter[6]),
                )
            }
            Mc8TapKernel::Eight => {
                let first = unsafe { _mm_loadu_si128(src.offset(-3).cast()) };
                let last = unsafe { _mm_loadu_si128(src.add(1).cast()) };
                _mm_add_epi32(
                    _mm_add_epi32(dot(first, a, filter[0], filter[1]), dot(first, b, filter[2], filter[3])),
                    _mm_add_epi32(dot(last, a, filter[4], filter[5]), dot(last, b, filter[6], filter[7])),
                )
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_v_raw_ssse3(
        rows: &[__m128i; 8],
        kernel: Mc8TapKernel,
        filter: &[i8; 8],
    ) -> __m128i {
        let mut sum = _mm_setzero_si128();
        let offset = kernel.filter_offset();
        for pair in 0..kernel.pairs() {
            sum = _mm_add_epi32(
                sum,
                _mm_madd_epi16(
                    _mm_unpacklo_epi16(rows[pair * 2], rows[pair * 2 + 1]),
                    unsafe { mc_16tap_coeff_pair_ssse3(filter[offset + pair * 2], filter[offset + pair * 2 + 1]) },
                ),
            );
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_mid_ssse3(raw: __m128i, ib: u8) -> __m128i {
        match ib {
            4 => _mm_packs_epi32(_mm_srai_epi32::<2>(_mm_add_epi32(raw, _mm_set1_epi32(2))), _mm_setzero_si128()),
            2 => _mm_packs_epi32(_mm_srai_epi32::<4>(_mm_add_epi32(raw, _mm_set1_epi32(8))), _mm_setzero_si128()),
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mc_16tap_clip_ssse3(values: __m128i, bitdepth_max: u16) -> __m128i {
        _mm_min_epi16(_mm_max_epi16(values, _mm_setzero_si128()), _mm_set1_epi16(bitdepth_max as i16))
    }

    /// Direct packed SSSE3 translation of unscaled 16-bit 6/8-tap MC in `mc16_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_8tap_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 16 && my < 16);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let (h_filter, v_filter) = filter.hv();
        let fh = get_filter(mx, w, h_filter);
        let fv = get_filter(my, h, v_filter);
        let use_8tap = matches!(h_filter, Rav1dFilterMode::Sharp8Tap)
            || matches!(v_filter, Rav1dFilterMode::Sharp8Tap);
        let row = |y: isize| unsafe { src.cast::<u8>().offset(y * src_stride).cast::<u16>() };

        if fh.is_none() && fv.is_none() {
            for y in 0..h {
                let dst_row = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
                for x in (0..w).step_by(4) {
                    let lanes = (w - x).min(4);
                    unsafe { mc_16tap_store_lanes_ssse3(dst_row.add(x), lanes, mc_16tap_load_lanes_ssse3(row(y as isize).add(x), lanes)) };
                }
            }
            return;
        }
        if let Some(fh) = fh {
            if fv.is_none() {
                let kernel = mc_8tap_kernel(w, use_8tap);
                let round = _mm_set1_epi32(32 + (1 << (6 - ib - 1)));
                for y in 0..h {
                    let dst_row = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
                    for x in (0..w).step_by(4) {
                        let lanes = (w - x).min(4);
                        let values = unsafe { mc_16tap_clip_ssse3(_mm_packs_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(mc_16tap_h_raw_ssse3(row(y as isize).add(x), kernel, fh), round)), _mm_setzero_si128()), bitdepth_max) };
                        unsafe { mc_16tap_store_lanes_ssse3(dst_row.add(x), lanes, values) };
                    }
                }
                return;
            }
        }
        if let Some(fv) = fv {
            if fh.is_none() {
                let kernel = mc_8tap_kernel(h, use_8tap);
                for y in 0..h {
                    let dst_row = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
                    for x in (0..w).step_by(4) {
                        let lanes = (w - x).min(4);
                        let mut rows = [_mm_setzero_si128(); 8];
                        for n in 0..kernel.pairs() * 2 {
                            rows[n] = unsafe { mc_16tap_load_lanes_ssse3(row(y as isize + kernel.source_offset() + n as isize).add(x), lanes) };
                        }
                        let values = unsafe { mc_16tap_clip_ssse3(_mm_packs_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(mc_16tap_v_raw_ssse3(&rows, kernel, fv), _mm_set1_epi32(32))), _mm_setzero_si128()), bitdepth_max) };
                        unsafe { mc_16tap_store_lanes_ssse3(dst_row.add(x), lanes, values) };
                    }
                }
                return;
            }
        }
        let fh = fh.expect("horizontal filter exists");
        let fv = fv.expect("vertical filter exists");
        let h_kernel = mc_8tap_kernel(w, use_8tap);
        let v_kernel = mc_8tap_kernel(h, use_8tap);
        for y in 0..h {
            let dst_row = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
            for x in (0..w).step_by(4) {
                let lanes = (w - x).min(4);
                let mut rows = [_mm_setzero_si128(); 8];
                for n in 0..v_kernel.pairs() * 2 {
                    rows[n] = unsafe { mc_16tap_mid_ssse3(mc_16tap_h_raw_ssse3(row(y as isize + v_kernel.source_offset() + n as isize).add(x), h_kernel, fh), ib) };
                }
                let values = unsafe {
                    let raw = mc_16tap_v_raw_ssse3(&rows, v_kernel, fv);
                    let pixels = match ib {
                        4 => _mm_srai_epi32::<10>(_mm_add_epi32(raw, _mm_set1_epi32(512))),
                        2 => _mm_srai_epi32::<8>(_mm_add_epi32(raw, _mm_set1_epi32(128))),
                        _ => unreachable!(),
                    };
                    mc_16tap_clip_ssse3(_mm_packs_epi32(pixels, _mm_setzero_si128()), bitdepth_max)
                };
                unsafe { mc_16tap_store_lanes_ssse3(dst_row.add(x), lanes, values) };
            }
        }
    }

    /// # Safety
    ///
    /// Direct packed SSSE3 translation of unscaled 16-bit prepared 6/8-tap MC.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_8tap_16bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 16 && my < 16);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let (h_filter, v_filter) = filter.hv();
        let fh = get_filter(mx, w, h_filter);
        let fv = get_filter(my, h, v_filter);
        let use_8tap = matches!(h_filter, Rav1dFilterMode::Sharp8Tap)
            || matches!(v_filter, Rav1dFilterMode::Sharp8Tap);
        let row = |y: isize| unsafe { src.cast::<u8>().offset(y * src_stride).cast::<u16>() };
        let prep = |values: __m128i| {
            _mm_sub_epi16(
                match ib { 4 => _mm_slli_epi16::<4>(values), 2 => _mm_slli_epi16::<2>(values), _ => unreachable!() },
                _mm_set1_epi16(8192),
            )
        };

        if fh.is_none() && fv.is_none() {
            for y in 0..h {
                for x in (0..w).step_by(4) {
                    let lanes = (w - x).min(4);
                    unsafe { mc_16tap_store_lanes_ssse3(tmp.add(y * w + x).cast(), lanes, prep(mc_16tap_load_lanes_ssse3(row(y as isize).add(x), lanes))) };
                }
            }
            return;
        }
        if let Some(fh) = fh {
            if fv.is_none() {
                let kernel = mc_8tap_kernel(w, use_8tap);
                for y in 0..h {
                    for x in (0..w).step_by(4) {
                        let lanes = (w - x).min(4);
                        unsafe { mc_16tap_store_lanes_ssse3(tmp.add(y * w + x).cast(), lanes, _mm_sub_epi16(mc_16tap_mid_ssse3(mc_16tap_h_raw_ssse3(row(y as isize).add(x), kernel, fh), ib), _mm_set1_epi16(8192))) };
                    }
                }
                return;
            }
        }
        if let Some(fv) = fv {
            if fh.is_none() {
                let kernel = mc_8tap_kernel(h, use_8tap);
                for y in 0..h {
                    for x in (0..w).step_by(4) {
                        let lanes = (w - x).min(4);
                        let mut rows = [_mm_setzero_si128(); 8];
                        for n in 0..kernel.pairs() * 2 {
                            rows[n] = unsafe { mc_16tap_load_lanes_ssse3(row(y as isize + kernel.source_offset() + n as isize).add(x), lanes) };
                        }
                        unsafe { mc_16tap_store_lanes_ssse3(tmp.add(y * w + x).cast(), lanes, _mm_sub_epi16(mc_16tap_mid_ssse3(mc_16tap_v_raw_ssse3(&rows, kernel, fv), ib), _mm_set1_epi16(8192))) };
                    }
                }
                return;
            }
        }
        let fh = fh.expect("horizontal filter exists");
        let fv = fv.expect("vertical filter exists");
        let h_kernel = mc_8tap_kernel(w, use_8tap);
        let v_kernel = mc_8tap_kernel(h, use_8tap);
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let lanes = (w - x).min(4);
                let mut rows = [_mm_setzero_si128(); 8];
                for n in 0..v_kernel.pairs() * 2 {
                    rows[n] = unsafe { mc_16tap_mid_ssse3(mc_16tap_h_raw_ssse3(row(y as isize + v_kernel.source_offset() + n as isize).add(x), h_kernel, fh), ib) };
                }
                unsafe { mc_16tap_store_lanes_ssse3(tmp.add(y * w + x).cast(), lanes, _mm_sub_epi16(_mm_packs_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(mc_16tap_v_raw_ssse3(&rows, v_kernel, fv), _mm_set1_epi32(32))), _mm_setzero_si128()), _mm_set1_epi16(8192))) };
            }
        }
    }

    /// # Safety
    ///
    /// Has the 16-bit 8-tap `mc` DSP raw-pointer contract.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_8tap_16bpc_ssse3<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(filter != Filter2d::Bilinear);
        unsafe {
            put_8tap_16bpc_ssse3_inner(
                dst.cast(), dst_stride, src.cast(), src_stride, w as usize, h as usize,
                mx as usize, my as usize, bitdepth_max as u16, filter,
            )
        };
    }

    /// # Safety
    ///
    /// Has the 16-bit 8-tap `mct` DSP raw-pointer contract.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_8tap_16bpc_ssse3<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(filter != Filter2d::Bilinear);
        unsafe {
            prep_8tap_16bpc_ssse3_inner(
                tmp, src.cast(), src_stride, w as usize, h as usize, mx as usize, my as usize,
                bitdepth_max as u16, filter,
            )
        };
    }

    // `BILIN_SCALED_FN` reaches the generic 8-tap scaler with the sixth filter bank.
    // Phase zero is synthesized by the assembly's `pcmpeqd`/`pand` selection.
    const BILIN_ZERO_FILTER: [i8; 8] = [0, 0, 0, 64, 0, 0, 0, 0];

    #[inline]
    fn scaled_bilin_filter(phase: usize) -> &'static [i8; 8] {
        assert!(phase < 16);
        if phase == 0 {
            &BILIN_ZERO_FILTER
        } else {
            &dav1d_mc_subpel_filters.0[5][phase - 1]
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_h_pair_ssse3(
        src: *const u8,
        offset0: usize,
        phase0: usize,
        offset1: usize,
        phase1: usize,
    ) -> __m128i {
        // `movq/movhps; pmaddubsw; phaddw; phaddw; pmulhrsw pw_8192`.
        let samples = unsafe {
            _mm_unpacklo_epi64(
                _mm_loadl_epi64(src.add(offset0).offset(-3).cast()),
                _mm_loadl_epi64(src.add(offset1).offset(-3).cast()),
            )
        };
        let coefficients = unsafe {
            _mm_unpacklo_epi64(
                _mm_loadl_epi64(scaled_bilin_filter(phase0).as_ptr().cast()),
                _mm_loadl_epi64(scaled_bilin_filter(phase1).as_ptr().cast()),
            )
        };
        let sums = _mm_maddubs_epi16(samples, coefficients);
        let sums = _mm_hadd_epi16(sums, sums);
        let sums = _mm_hadd_epi16(sums, sums);
        _mm_mulhrs_epi16(sums, _mm_set1_epi16(8192))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_h_8px_ssse3(
        src: *const u8,
        offsets: &[usize; MID_STRIDE],
        phases: &[usize; MID_STRIDE],
        x: usize,
        lanes: usize,
    ) -> __m128i {
        let pair01 = unsafe {
            scaled_bilin_h_pair_ssse3(src, offsets[x], phases[x], offsets[x + 1], phases[x + 1])
        };
        if lanes == 2 {
            return pair01;
        }
        let pair23 = unsafe {
            scaled_bilin_h_pair_ssse3(
                src,
                offsets[x + 2],
                phases[x + 2],
                offsets[x + 3],
                phases[x + 3],
            )
        };
        let values03 = _mm_unpacklo_epi32(pair01, pair23);
        if lanes == 4 {
            return values03;
        }
        let pair45 = unsafe {
            scaled_bilin_h_pair_ssse3(
                src,
                offsets[x + 4],
                phases[x + 4],
                offsets[x + 5],
                phases[x + 5],
            )
        };
        let pair67 = unsafe {
            scaled_bilin_h_pair_ssse3(
                src,
                offsets[x + 6],
                phases[x + 6],
                offsets[x + 7],
                phases[x + 7],
            )
        };
        _mm_unpacklo_epi64(values03, _mm_unpacklo_epi32(pair45, pair67))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_store_i16_ssse3(dst: *mut i16, lanes: usize, values: __m128i) {
        match lanes {
            2 => unsafe { store_2_u16_sse2(dst.cast(), values) },
            4 => unsafe { _mm_storel_epi64(dst.cast(), values) },
            8 => unsafe { _mm_storeu_si128(dst.cast(), values) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_store_u8_ssse3(dst: *mut u8, lanes: usize, values: __m128i) {
        match lanes {
            2 => unsafe {
                dst.cast::<u16>()
                    .write_unaligned(_mm_cvtsi128_si32(values) as u16)
            },
            4 => unsafe { _mm_storeu_si32(dst.cast(), values) },
            8 => unsafe { _mm_storel_epi64(dst.cast(), values) },
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_coeff_pair_ssse3(a: i8, b: i8) -> __m128i {
        _mm_setr_epi16(
            i16::from(a), i16::from(b), i16::from(a), i16::from(b),
            i16::from(a), i16::from(b), i16::from(a), i16::from(b),
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_v_raw_8px_ssse3(
        mid: &[[i16; MID_STRIDE]; 263],
        row: usize,
        x: usize,
        filter: &[i8; 8],
    ) -> (__m128i, __m128i) {
        // Four `pmaddwd` pairs in the generic scaled 8-tap vertical loop.
        let mut lo = _mm_setzero_si128();
        let mut hi = _mm_setzero_si128();
        for pair in 0..4 {
            let top = unsafe { _mm_loadu_si128(mid[row + pair * 2].as_ptr().add(x).cast()) };
            let bottom = unsafe { _mm_loadu_si128(mid[row + pair * 2 + 1].as_ptr().add(x).cast()) };
            let coefficients = unsafe {
                scaled_bilin_coeff_pair_ssse3(filter[pair * 2], filter[pair * 2 + 1])
            };
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(top, bottom), coefficients));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(top, bottom), coefficients));
        }
        (lo, hi)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_8bpc_mid_ssse3(
        mid: &mut [[i16; MID_STRIDE]; 263],
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        dx: usize,
        dy: usize,
    ) {
        let tmp_h = ((h - 1) * dy + my >> 10) + 8;
        assert!(tmp_h <= mid.len());
        let mut offsets = [0usize; MID_STRIDE];
        let mut phases = [0usize; MID_STRIDE];
        let mut imx = mx;
        let mut offset = 0usize;
        for x in 0..w {
            offsets[x] = offset;
            phases[x] = imx >> 6;
            imx += dx;
            offset += imx >> 10;
            imx &= 0x3ff;
        }
        for y in 0..tmp_h {
            let src_row = unsafe { src.offset((y as isize - 3) * src_stride) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let values = unsafe { scaled_bilin_h_8px_ssse3(src_row, &offsets, &phases, x, lanes) };
                unsafe { scaled_bilin_store_i16_ssse3(mid[y].as_mut_ptr().add(x), lanes, values) };
            }
        }
    }

    /// Direct SSSE3 translation of the `BILIN_SCALED_FN` 8-tap-scaled path in `mc_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_bilin_scaled_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe { scaled_bilin_8bpc_mid_ssse3(&mut mid, src, src_stride, w, h, mx, my, dx, dy) };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_bilin_filter(my >> 6);
            let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd pd_512; psrad 10; packssdw; packuswb`.
                let values = _mm_packs_epi32(
                    _mm_srai_epi32::<10>(_mm_add_epi32(lo, _mm_set1_epi32(512))),
                    _mm_srai_epi32::<10>(_mm_add_epi32(hi, _mm_set1_epi32(512))),
                );
                let pixels = _mm_packus_epi16(values, _mm_setzero_si128());
                unsafe { scaled_bilin_store_u8_ssse3(dst_row.add(x), lanes, pixels) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the 8-bit `mc_scaled` bilinear DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_bilin_scaled_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        unsafe {
            put_bilin_scaled_8bpc_ssse3_inner(
                dst.cast(), dst_stride, src.cast(), src_stride, w as usize, h as usize,
                mx as usize, my as usize, dx as usize, dy as usize,
            )
        };
    }

    /// Direct SSSE3 translation of the prepared `BILIN_SCALED_FN` path in `mc_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_bilin_scaled_8bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe { scaled_bilin_8bpc_mid_ssse3(&mut mid, src, src_stride, w, h, mx, my, dx, dy) };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_bilin_filter(my >> 6);
            let tmp_row = unsafe { tmp.add(y * w) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd pd_32; psrad 6; packssdw; psubw pw_8192`.
                let values = _mm_sub_epi16(
                    _mm_packs_epi32(
                        _mm_srai_epi32::<6>(_mm_add_epi32(lo, _mm_set1_epi32(32))),
                        _mm_srai_epi32::<6>(_mm_add_epi32(hi, _mm_set1_epi32(32))),
                    ),
                    _mm_set1_epi16(8192),
                );
                unsafe { scaled_bilin_store_i16_ssse3(tmp_row.add(x), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the 8-bit `mct_scaled` bilinear DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_bilin_scaled_8bpc_ssse3(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        unsafe {
            prep_bilin_scaled_8bpc_ssse3_inner(
                tmp, src.cast(), src_stride, w as usize, h as usize, mx as usize,
                my as usize, dx as usize, dy as usize,
            )
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_filter_i16_ssse3(filter: &[i8; 8]) -> __m128i {
        // The assembly expands the signed byte filter with `punpck*bw; psraw 8`.
        let bytes = unsafe { _mm_loadl_epi64(filter.as_ptr().cast()) };
        _mm_srai_epi16::<8>(_mm_unpacklo_epi8(bytes, bytes))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_h_pair_16bpc_ssse3(
        src: *const u16,
        offset0: usize,
        phase0: usize,
        offset1: usize,
        phase1: usize,
        bitdepth_max: u16,
    ) -> __m128i {
        // `movu; pmaddwd; phaddd; phaddd; paddd s_8tap_h_rnd; psrad s_8tap_h_sh`.
        let first = unsafe { _mm_loadu_si128(src.add(offset0).offset(-3).cast()) };
        let second = unsafe { _mm_loadu_si128(src.add(offset1).offset(-3).cast()) };
        let first = _mm_madd_epi16(
            first,
            unsafe { scaled_bilin_filter_i16_ssse3(scaled_bilin_filter(phase0)) },
        );
        let second = _mm_madd_epi16(
            second,
            unsafe { scaled_bilin_filter_i16_ssse3(scaled_bilin_filter(phase1)) },
        );
        let sums = _mm_hadd_epi32(first, second);
        let sums = _mm_hadd_epi32(sums, sums);
        let sums = if bitdepth_max == 1023 {
            _mm_srai_epi32::<2>(_mm_add_epi32(sums, _mm_set1_epi32(2)))
        } else {
            _mm_srai_epi32::<4>(_mm_add_epi32(sums, _mm_set1_epi32(8)))
        };
        _mm_packs_epi32(sums, sums)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_h_8px_16bpc_ssse3(
        src: *const u16,
        offsets: &[usize; MID_STRIDE],
        phases: &[usize; MID_STRIDE],
        x: usize,
        lanes: usize,
        bitdepth_max: u16,
    ) -> __m128i {
        let pair01 = unsafe {
            scaled_bilin_h_pair_16bpc_ssse3(
                src,
                offsets[x],
                phases[x],
                offsets[x + 1],
                phases[x + 1],
                bitdepth_max,
            )
        };
        if lanes == 2 {
            return pair01;
        }
        let pair23 = unsafe {
            scaled_bilin_h_pair_16bpc_ssse3(
                src,
                offsets[x + 2],
                phases[x + 2],
                offsets[x + 3],
                phases[x + 3],
                bitdepth_max,
            )
        };
        let values03 = _mm_unpacklo_epi32(pair01, pair23);
        if lanes == 4 {
            return values03;
        }
        let pair45 = unsafe {
            scaled_bilin_h_pair_16bpc_ssse3(
                src,
                offsets[x + 4],
                phases[x + 4],
                offsets[x + 5],
                phases[x + 5],
                bitdepth_max,
            )
        };
        let pair67 = unsafe {
            scaled_bilin_h_pair_16bpc_ssse3(
                src,
                offsets[x + 6],
                phases[x + 6],
                offsets[x + 7],
                phases[x + 7],
                bitdepth_max,
            )
        };
        _mm_unpacklo_epi64(values03, _mm_unpacklo_epi32(pair45, pair67))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_bilin_16bpc_mid_ssse3(
        mid: &mut [[i16; MID_STRIDE]; 263],
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
    ) {
        let tmp_h = ((h - 1) * dy + my >> 10) + 8;
        assert!(tmp_h <= mid.len());
        let mut offsets = [0usize; MID_STRIDE];
        let mut phases = [0usize; MID_STRIDE];
        let mut imx = mx;
        let mut offset = 0usize;
        for x in 0..w {
            offsets[x] = offset;
            phases[x] = imx >> 6;
            imx += dx;
            offset += imx >> 10;
            imx &= 0x3ff;
        }
        for y in 0..tmp_h {
            let src_row = unsafe {
                src.cast::<u8>()
                    .offset((y as isize - 3) * src_stride)
                    .cast::<u16>()
            };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let values = unsafe {
                    scaled_bilin_h_8px_16bpc_ssse3(
                        src_row,
                        &offsets,
                        &phases,
                        x,
                        lanes,
                        bitdepth_max,
                    )
                };
                unsafe { scaled_bilin_store_i16_ssse3(mid[y].as_mut_ptr().add(x), lanes, values) };
            }
        }
    }

    /// Direct SSSE3 translation of the `BILIN_SCALED_FN` 8-tap-scaled path in
    /// `mc16_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_bilin_scaled_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe {
            scaled_bilin_16bpc_mid_ssse3(
                &mut mid, src, src_stride, w, h, mx, my, dx, dy, bitdepth_max,
            )
        };
        let zero = _mm_setzero_si128();
        let max = _mm_set1_epi16(bitdepth_max as i16);
        let (round, shift) = if bitdepth_max == 1023 { (512, 10) } else { (128, 8) };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_bilin_filter(my >> 6);
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd put_s_8tap_v_rnd; psrad put_s_8tap_v_sh; packssdw; pmaxsw; pminsw`.
                let lo = _mm_add_epi32(lo, _mm_set1_epi32(round));
                let hi = _mm_add_epi32(hi, _mm_set1_epi32(round));
                let values = if shift == 10 {
                    _mm_packs_epi32(_mm_srai_epi32::<10>(lo), _mm_srai_epi32::<10>(hi))
                } else {
                    _mm_packs_epi32(_mm_srai_epi32::<8>(lo), _mm_srai_epi32::<8>(hi))
                };
                let values = _mm_min_epi16(_mm_max_epi16(values, zero), max);
                unsafe { scaled_bilin_store_i16_ssse3(dst_row.add(x).cast(), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_bilin_scaled_16bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            put_bilin_scaled_16bpc_ssse3_inner(
                dst.cast(), dst_stride, src.cast(), src_stride, w as usize, h as usize,
                mx as usize, my as usize, dx as usize, dy as usize, bitdepth_max as u16,
            )
        };
    }

    /// Direct SSSE3 translation of the prepared `BILIN_SCALED_FN` path in
    /// `mc16_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_bilin_scaled_16bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe {
            scaled_bilin_16bpc_mid_ssse3(
                &mut mid, src, src_stride, w, h, mx, my, dx, dy, bitdepth_max,
            )
        };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_bilin_filter(my >> 6);
            let tmp_row = unsafe { tmp.add(y * w) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd pd_m524256; psrad 6; packssdw`.
                let values = _mm_packs_epi32(
                    _mm_srai_epi32::<6>(_mm_add_epi32(lo, _mm_set1_epi32(-524_256))),
                    _mm_srai_epi32::<6>(_mm_add_epi32(hi, _mm_set1_epi32(-524_256))),
                );
                unsafe { scaled_bilin_store_i16_ssse3(tmp_row.add(x), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_bilin_scaled_16bpc_ssse3(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            prep_bilin_scaled_16bpc_ssse3_inner(
                tmp, src.cast(), src_stride, w as usize, h as usize, mx as usize,
                my as usize, dx as usize, dy as usize, bitdepth_max as u16,
            )
        };
    }

    #[inline]
    fn scaled_8tap_filter(phase: usize, dimension: usize, mode: Rav1dFilterMode) -> &'static [i8; 8] {
        get_filter(phase, dimension, mode).unwrap_or(&BILIN_ZERO_FILTER)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_8tap_h_pair_ssse3(
        src: *const u8,
        offset0: usize,
        filter0: &[i8; 8],
        offset1: usize,
        filter1: &[i8; 8],
    ) -> __m128i {
        // `movq/movhps; pmaddubsw; phaddw; phaddw; pmulhrsw pw_8192`.
        let samples = unsafe {
            _mm_unpacklo_epi64(
                _mm_loadl_epi64(src.add(offset0).offset(-3).cast()),
                _mm_loadl_epi64(src.add(offset1).offset(-3).cast()),
            )
        };
        let coefficients = unsafe {
            _mm_unpacklo_epi64(
                _mm_loadl_epi64(filter0.as_ptr().cast()),
                _mm_loadl_epi64(filter1.as_ptr().cast()),
            )
        };
        let sums = _mm_maddubs_epi16(samples, coefficients);
        let sums = _mm_hadd_epi16(sums, sums);
        let sums = _mm_hadd_epi16(sums, sums);
        _mm_mulhrs_epi16(sums, _mm_set1_epi16(8192))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_8tap_h_8px_ssse3(
        src: *const u8,
        offsets: &[usize; MID_STRIDE],
        phases: &[usize; MID_STRIDE],
        x: usize,
        lanes: usize,
        dimension: usize,
        mode: Rav1dFilterMode,
    ) -> __m128i {
        let pair01 = unsafe {
            scaled_8tap_h_pair_ssse3(
                src, offsets[x], scaled_8tap_filter(phases[x], dimension, mode), offsets[x + 1],
                scaled_8tap_filter(phases[x + 1], dimension, mode),
            )
        };
        if lanes == 2 {
            return pair01;
        }
        let pair23 = unsafe {
            scaled_8tap_h_pair_ssse3(
                src, offsets[x + 2], scaled_8tap_filter(phases[x + 2], dimension, mode),
                offsets[x + 3], scaled_8tap_filter(phases[x + 3], dimension, mode),
            )
        };
        let values03 = _mm_unpacklo_epi32(pair01, pair23);
        if lanes == 4 {
            return values03;
        }
        let pair45 = unsafe {
            scaled_8tap_h_pair_ssse3(
                src, offsets[x + 4], scaled_8tap_filter(phases[x + 4], dimension, mode),
                offsets[x + 5], scaled_8tap_filter(phases[x + 5], dimension, mode),
            )
        };
        let pair67 = unsafe {
            scaled_8tap_h_pair_ssse3(
                src, offsets[x + 6], scaled_8tap_filter(phases[x + 6], dimension, mode),
                offsets[x + 7], scaled_8tap_filter(phases[x + 7], dimension, mode),
            )
        };
        _mm_unpacklo_epi64(values03, _mm_unpacklo_epi32(pair45, pair67))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_scaled_8tap_8bpc_mid_ssse3(
        mid: &mut [[i16; MID_STRIDE]; 263],
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        dx: usize,
        dy: usize,
        filter: Filter2d,
    ) {
        let tmp_h = ((h - 1) * dy + my >> 10) + 8;
        assert!(tmp_h <= mid.len());
        let mut offsets = [0usize; MID_STRIDE];
        let mut phases = [0usize; MID_STRIDE];
        let mut imx = mx;
        let mut offset = 0usize;
        for x in 0..w {
            offsets[x] = offset;
            phases[x] = imx >> 6;
            imx += dx;
            offset += imx >> 10;
            imx &= 0x3ff;
        }
        for y in 0..tmp_h {
            let src_row = unsafe { src.offset((y as isize - 3) * src_stride) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let values = unsafe {
                    scaled_8tap_h_8px_ssse3(src_row, &offsets, &phases, x, lanes, w, filter.h())
                };
                unsafe { scaled_bilin_store_i16_ssse3(mid[y].as_mut_ptr().add(x), lanes, values) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_8tap_scaled_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        // SAFETY: caller provides the scaled 8-tap source contract.
        unsafe {
            prep_scaled_8tap_8bpc_mid_ssse3(&mut mid, src, src_stride, w, h, mx, my, dx, dy, filter)
        };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_8tap_filter(my >> 6, h, filter.v());
            let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd pd_512; psrad 10; packssdw; packuswb`.
                let values = _mm_packus_epi16(
                    _mm_packs_epi32(
                        _mm_srai_epi32::<10>(_mm_add_epi32(lo, _mm_set1_epi32(512))),
                        _mm_srai_epi32::<10>(_mm_add_epi32(hi, _mm_set1_epi32(512))),
                    ),
                    _mm_setzero_si128(),
                );
                unsafe { scaled_bilin_store_u8_ssse3(dst_row.add(x), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_8tap_scaled_8bpc_ssse3<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        // SAFETY: forwards the validated dimensions and the raw DSP contract.
        unsafe {
            put_8tap_scaled_8bpc_ssse3_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_8tap_scaled_8bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        // SAFETY: caller provides the scaled 8-tap source contract.
        unsafe {
            prep_scaled_8tap_8bpc_mid_ssse3(&mut mid, src, src_stride, w, h, mx, my, dx, dy, filter)
        };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_8tap_filter(my >> 6, h, filter.v());
            let tmp_row = unsafe { tmp.add(y * w) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd pd_32; psrad 6; packssdw; psubw pw_8192`.
                let values = _mm_sub_epi16(
                    _mm_packs_epi32(
                        _mm_srai_epi32::<6>(_mm_add_epi32(lo, _mm_set1_epi32(32))),
                        _mm_srai_epi32::<6>(_mm_add_epi32(hi, _mm_set1_epi32(32))),
                    ),
                    _mm_set1_epi16(8192),
                );
                unsafe { scaled_bilin_store_i16_ssse3(tmp_row.add(x), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_8tap_scaled_8bpc_ssse3<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        // SAFETY: forwards the validated dimensions and the raw DSP contract.
        unsafe {
            prep_8tap_scaled_8bpc_ssse3_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                filter,
            )
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_8tap_h_pair_16bpc_ssse3(
        src: *const u16,
        offset0: usize,
        filter0: &[i8; 8],
        offset1: usize,
        filter1: &[i8; 8],
        bitdepth_max: u16,
    ) -> __m128i {
        // `movu; pmaddwd; phaddd; phaddd; paddd s_8tap_h_rnd; psrad s_8tap_h_sh`.
        let first = unsafe { _mm_loadu_si128(src.add(offset0).offset(-3).cast()) };
        let second = unsafe { _mm_loadu_si128(src.add(offset1).offset(-3).cast()) };
        let first = _mm_madd_epi16(first, unsafe { scaled_bilin_filter_i16_ssse3(filter0) });
        let second = _mm_madd_epi16(second, unsafe { scaled_bilin_filter_i16_ssse3(filter1) });
        let sums = _mm_hadd_epi32(first, second);
        let sums = _mm_hadd_epi32(sums, sums);
        let sums = if bitdepth_max == 1023 {
            _mm_srai_epi32::<2>(_mm_add_epi32(sums, _mm_set1_epi32(2)))
        } else {
            _mm_srai_epi32::<4>(_mm_add_epi32(sums, _mm_set1_epi32(8)))
        };
        _mm_packs_epi32(sums, sums)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn scaled_8tap_h_8px_16bpc_ssse3(
        src: *const u16,
        offsets: &[usize; MID_STRIDE],
        phases: &[usize; MID_STRIDE],
        x: usize,
        lanes: usize,
        dimension: usize,
        mode: Rav1dFilterMode,
        bitdepth_max: u16,
    ) -> __m128i {
        let pair01 = unsafe {
            scaled_8tap_h_pair_16bpc_ssse3(
                src, offsets[x], scaled_8tap_filter(phases[x], dimension, mode), offsets[x + 1],
                scaled_8tap_filter(phases[x + 1], dimension, mode), bitdepth_max,
            )
        };
        if lanes == 2 {
            return pair01;
        }
        let pair23 = unsafe {
            scaled_8tap_h_pair_16bpc_ssse3(
                src, offsets[x + 2], scaled_8tap_filter(phases[x + 2], dimension, mode),
                offsets[x + 3], scaled_8tap_filter(phases[x + 3], dimension, mode), bitdepth_max,
            )
        };
        let values03 = _mm_unpacklo_epi32(pair01, pair23);
        if lanes == 4 {
            return values03;
        }
        let pair45 = unsafe {
            scaled_8tap_h_pair_16bpc_ssse3(
                src, offsets[x + 4], scaled_8tap_filter(phases[x + 4], dimension, mode),
                offsets[x + 5], scaled_8tap_filter(phases[x + 5], dimension, mode), bitdepth_max,
            )
        };
        let pair67 = unsafe {
            scaled_8tap_h_pair_16bpc_ssse3(
                src, offsets[x + 6], scaled_8tap_filter(phases[x + 6], dimension, mode),
                offsets[x + 7], scaled_8tap_filter(phases[x + 7], dimension, mode), bitdepth_max,
            )
        };
        _mm_unpacklo_epi64(values03, _mm_unpacklo_epi32(pair45, pair67))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_scaled_8tap_16bpc_mid_ssse3(
        mid: &mut [[i16; MID_STRIDE]; 263],
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        let tmp_h = ((h - 1) * dy + my >> 10) + 8;
        assert!(tmp_h <= mid.len());
        let mut offsets = [0usize; MID_STRIDE];
        let mut phases = [0usize; MID_STRIDE];
        let mut imx = mx;
        let mut offset = 0usize;
        for x in 0..w {
            offsets[x] = offset;
            phases[x] = imx >> 6;
            imx += dx;
            offset += imx >> 10;
            imx &= 0x3ff;
        }
        for y in 0..tmp_h {
            let src_row = unsafe {
                src.cast::<u8>()
                    .offset((y as isize - 3) * src_stride)
                    .cast::<u16>()
            };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let values = unsafe {
                    scaled_8tap_h_8px_16bpc_ssse3(
                        src_row, &offsets, &phases, x, lanes, w, filter.h(), bitdepth_max,
                    )
                };
                unsafe { scaled_bilin_store_i16_ssse3(mid[y].as_mut_ptr().add(x), lanes, values) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_8tap_scaled_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let mut mid = [[0i16; MID_STRIDE]; 263];
        // SAFETY: caller provides the scaled 8-tap source contract.
        unsafe {
            prep_scaled_8tap_16bpc_mid_ssse3(
                &mut mid,
                src,
                src_stride,
                w,
                h,
                mx,
                my,
                dx,
                dy,
                bitdepth_max,
                filter,
            )
        };
        let zero = _mm_setzero_si128();
        let max = _mm_set1_epi16(bitdepth_max as i16);
        let (round, shift) = if bitdepth_max == 1023 { (512, 10) } else { (128, 8) };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_8tap_filter(my >> 6, h, filter.v());
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd put_s_8tap_v_rnd; psrad put_s_8tap_v_sh; packssdw; pmaxsw; pminsw`.
                let lo = _mm_add_epi32(lo, _mm_set1_epi32(round));
                let hi = _mm_add_epi32(hi, _mm_set1_epi32(round));
                let values = if shift == 10 {
                    _mm_packs_epi32(_mm_srai_epi32::<10>(lo), _mm_srai_epi32::<10>(hi))
                } else {
                    _mm_packs_epi32(_mm_srai_epi32::<8>(lo), _mm_srai_epi32::<8>(hi))
                };
                let values = _mm_min_epi16(_mm_max_epi16(values, zero), max);
                unsafe { scaled_bilin_store_i16_ssse3(dst_row.add(x).cast(), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_8tap_scaled_16bpc_ssse3<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        // SAFETY: forwards the validated dimensions and the raw DSP contract.
        unsafe {
            put_8tap_scaled_16bpc_ssse3_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                bitdepth_max as u16,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_8tap_scaled_16bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && mx < 1024 && my < 1024);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let mut mid = [[0i16; MID_STRIDE]; 263];
        // SAFETY: caller provides the scaled 8-tap source contract.
        unsafe {
            prep_scaled_8tap_16bpc_mid_ssse3(
                &mut mid,
                src,
                src_stride,
                w,
                h,
                mx,
                my,
                dx,
                dy,
                bitdepth_max,
                filter,
            )
        };
        let mut row = 0usize;
        for y in 0..h {
            let filter = scaled_8tap_filter(my >> 6, h, filter.v());
            let tmp_row = unsafe { tmp.add(y * w) };
            for x in (0..w).step_by(8) {
                let lanes = (w - x).min(8);
                let (lo, hi) = unsafe { scaled_bilin_v_raw_8px_ssse3(&mid, row, x, filter) };
                // `paddd pd_m524256; psrad 6; packssdw`.
                let values = _mm_packs_epi32(
                    _mm_srai_epi32::<6>(_mm_add_epi32(lo, _mm_set1_epi32(-524_256))),
                    _mm_srai_epi32::<6>(_mm_add_epi32(hi, _mm_set1_epi32(-524_256))),
                );
                unsafe { scaled_bilin_store_i16_ssse3(tmp_row.add(x), lanes, values) };
            }
            my += dy;
            row += my >> 10;
            my &= 0x3ff;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_8tap_scaled_16bpc_ssse3<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        // SAFETY: forwards the validated dimensions and the raw DSP contract.
        unsafe {
            prep_8tap_scaled_16bpc_ssse3_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                bitdepth_max as u16,
                filter,
            )
        };
    }

    #[inline]
    fn warp_filter(phase: i32) -> &'static [i8; 8] {
        &dav1d_mc_warp_filter[(64 + ((phase + 512) >> 10)) as usize]
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_filter_pair_ssse3(phase0: i32, phase1: i32) -> __m128i {
        let first = warp_filter(phase0);
        let second = warp_filter(phase1);
        // `mc_warp_filter2`: even taps followed by odd taps, one eight-byte group per column.
        _mm_setr_epi8(
            first[0], first[2], first[4], first[6], first[1], first[3], first[5], first[7],
            second[0], second[2], second[4], second[6], second[1], second[3], second[5], second[7],
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_h_8px_ssse3(src: *const u8, phases: &[i32; 8]) -> __m128i {
        let samples = unsafe { _mm_loadu_si128(src.offset(-3).cast()) };
        let shuf_a = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 1, 3, 5, 7, 2, 4, 6, 8);
        let shuf_b = _mm_setr_epi8(4, 6, 8, 10, 5, 7, 9, 11, 5, 7, 9, 11, 6, 8, 10, 12);
        let shuf_c = _mm_setr_epi8(2, 4, 6, 8, 3, 5, 7, 9, 3, 5, 7, 9, 4, 6, 8, 10);
        let shuf_d = _mm_setr_epi8(6, 8, 10, 12, 7, 9, 11, 13, 7, 9, 11, 13, 8, 10, 12, 14);
        // `pshufb; pmaddubsw` for 0/1, 4/5, 2/3, and 6/7.
        let a = _mm_maddubs_epi16(
            _mm_shuffle_epi8(samples, shuf_a),
            unsafe { warp_filter_pair_ssse3(phases[0], phases[1]) },
        );
        let b = _mm_maddubs_epi16(
            _mm_shuffle_epi8(samples, shuf_b),
            unsafe { warp_filter_pair_ssse3(phases[4], phases[5]) },
        );
        let c = _mm_maddubs_epi16(
            _mm_shuffle_epi8(samples, shuf_c),
            unsafe { warp_filter_pair_ssse3(phases[2], phases[3]) },
        );
        let d = _mm_maddubs_epi16(
            _mm_shuffle_epi8(samples, shuf_d),
            unsafe { warp_filter_pair_ssse3(phases[6], phases[7]) },
        );
        // `phaddw; pmaddwd pw_8192; paddd pd_32768`.
        let a = _mm_add_epi32(
            _mm_madd_epi16(_mm_hadd_epi16(a, c), _mm_set1_epi16(8192)),
            _mm_set1_epi32(32_768),
        );
        let b = _mm_add_epi32(
            _mm_madd_epi16(_mm_hadd_epi16(b, d), _mm_set1_epi16(8192)),
            _mm_set1_epi32(32_768),
        );
        _mm_packs_epi32(_mm_srai_epi32::<16>(a), _mm_srai_epi32::<16>(b))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_v_coeff_pair_ssse3(filters: &[&[i8; 8]; 8], pair: usize) -> (__m128i, __m128i) {
        let tap = pair * 2;
        (
            _mm_setr_epi16(
                i16::from(filters[0][tap]), i16::from(filters[0][tap + 1]),
                i16::from(filters[1][tap]), i16::from(filters[1][tap + 1]),
                i16::from(filters[2][tap]), i16::from(filters[2][tap + 1]),
                i16::from(filters[3][tap]), i16::from(filters[3][tap + 1]),
            ),
            _mm_setr_epi16(
                i16::from(filters[4][tap]), i16::from(filters[4][tap + 1]),
                i16::from(filters[5][tap]), i16::from(filters[5][tap + 1]),
                i16::from(filters[6][tap]), i16::from(filters[6][tap + 1]),
                i16::from(filters[7][tap]), i16::from(filters[7][tap + 1]),
            ),
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_v_raw_8px_ssse3(
        mid: &[[i16; 8]; 15],
        row: usize,
        filters: &[&[i8; 8]; 8],
    ) -> (__m128i, __m128i) {
        let mut lo = _mm_setzero_si128();
        let mut hi = _mm_setzero_si128();
        for pair in 0..4 {
            let top = unsafe { _mm_loadu_si128(mid[row + pair * 2].as_ptr().cast()) };
            let bottom = unsafe { _mm_loadu_si128(mid[row + pair * 2 + 1].as_ptr().cast()) };
            let (coeff_lo, coeff_hi) = unsafe { warp_v_coeff_pair_ssse3(filters, pair) };
            lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(top, bottom), coeff_lo));
            hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(top, bottom), coeff_hi));
        }
        (lo, hi)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_filter_16bpc_ssse3(phase: i32) -> __m128i {
        let filter = warp_filter(phase);
        // `punpcklbw zero, filter`: signed filter bytes occupy the high byte of each word.
        _mm_setr_epi16(
            i16::from(filter[0]) << 8,
            i16::from(filter[1]) << 8,
            i16::from(filter[2]) << 8,
            i16::from(filter[3]) << 8,
            i16::from(filter[4]) << 8,
            i16::from(filter[5]) << 8,
            i16::from(filter[6]) << 8,
            i16::from(filter[7]) << 8,
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_dot_16bpc_ssse3(samples: __m128i, phase: i32) -> __m128i {
        // `pmaddwd; phaddd; phaddd` from high-bit-depth warp `.h`/`WARP_V`.
        let pairs = _mm_madd_epi16(samples, unsafe { warp_filter_16bpc_ssse3(phase) });
        let sums = _mm_hadd_epi32(pairs, pairs);
        _mm_hadd_epi32(sums, sums)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_8bpc_mid_ssse3(
        mid: &mut [[i16; 8]; 15],
        src: *const u8,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
    ) {
        for y in 0..15 {
            let src_row = unsafe { src.offset((y as isize - 3) * src_stride) };
            let row_mx = mx + y as i32 * i32::from(abcd[1]);
            let phases = core::array::from_fn(|x| row_mx + x as i32 * i32::from(abcd[0]));
            let values = unsafe { warp_h_8px_ssse3(src_row, &phases) };
            unsafe { _mm_storeu_si128(mid[y].as_mut_ptr().cast(), values) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn warp_affine_8x8_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
    ) {
        let mut mid = [[0i16; 8]; 15];
        // SAFETY: caller provides the 8x8 warp source contract.
        unsafe { warp_8bpc_mid_ssse3(&mut mid, src, src_stride, abcd, mx) };
        for y in 0..8 {
            let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            let filters = core::array::from_fn(|x| warp_filter(row_my + x as i32 * i32::from(abcd[2])));
            let (lo, hi) = unsafe { warp_v_raw_8px_ssse3(&mid, y, &filters) };
            // The scalar mid representation is the horizontal high word; this is its
            // `+1024; >>11; packssdw; packuswb` equivalent.
            let values = _mm_packus_epi16(
                _mm_packs_epi32(
                    _mm_srai_epi32::<11>(_mm_add_epi32(lo, _mm_set1_epi32(1024))),
                    _mm_srai_epi32::<11>(_mm_add_epi32(hi, _mm_set1_epi32(1024))),
                ),
                _mm_setzero_si128(),
            );
            unsafe { _mm_storel_epi64(dst_row.cast(), values) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn warp_affine_8x8_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        // SAFETY: forwards the raw 8x8 warp MC contract.
        unsafe {
            warp_affine_8x8_8bpc_ssse3_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                abcd,
                mx,
                my,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn warp_affine_8x8t_8bpc_ssse3_inner(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const u8,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
    ) {
        let mut mid = [[0i16; 8]; 15];
        // SAFETY: caller provides the 8x8 warp source contract.
        unsafe { warp_8bpc_mid_ssse3(&mut mid, src, src_stride, abcd, mx) };
        for y in 0..8 {
            let tmp_row = unsafe { tmp.add(y * tmp_stride) };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            let filters = core::array::from_fn(|x| warp_filter(row_my + x as i32 * i32::from(abcd[2])));
            let (lo, hi) = unsafe { warp_v_raw_8px_ssse3(&mid, y, &filters) };
            let values = _mm_sub_epi16(
                _mm_packs_epi32(
                    _mm_srai_epi32::<7>(_mm_add_epi32(lo, _mm_set1_epi32(64))),
                    _mm_srai_epi32::<7>(_mm_add_epi32(hi, _mm_set1_epi32(64))),
                ),
                _mm_set1_epi16(8192),
            );
            unsafe { _mm_storeu_si128(tmp_row.cast(), values) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn warp_affine_8x8t_8bpc_ssse3(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        tmp_len: usize,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(tmp_len >= tmp_stride * 8);
        // SAFETY: forwards the raw 8x8 prepared-warp MC contract.
        unsafe {
            warp_affine_8x8t_8bpc_ssse3_inner(tmp, tmp_stride, src.cast(), src_stride, abcd, mx, my)
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    unsafe fn warp_16bpc_mid_ssse3(
        mid: &mut [[i16; 8]; 15],
        src: *const u16,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        bitdepth_max: u16,
    ) {
        let (round, shift) = if bitdepth_max == 1023 { (1024, 11) } else { (4096, 13) };
        for y in 0..15 {
            let src_row = unsafe {
                src.cast::<u8>()
                    .offset((y as isize - 3) * src_stride)
                    .cast::<u16>()
            };
            let row_mx = mx + y as i32 * i32::from(abcd[1]);
            for x in 0..8 {
                // `punpcklbw; pmaddwd; phaddd; phaddd; paddd; psrad` from `.h`.
                let samples = unsafe { _mm_loadu_si128(src_row.offset(x as isize - 3).cast()) };
                let sum = unsafe {
                    warp_dot_16bpc_ssse3(samples, row_mx + x as i32 * i32::from(abcd[0]))
                };
                let sum = _mm_add_epi32(sum, _mm_set1_epi32(round));
                let sum = match shift {
                    11 => _mm_srai_epi32::<11>(sum),
                    13 => _mm_srai_epi32::<13>(sum),
                    _ => unreachable!(),
                };
                mid[y][x] = _mm_cvtsi128_si32(sum) as i16;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn warp_affine_8x8_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: u16,
    ) {
        let scale = _mm_set1_epi16(if bitdepth_max == 1023 { 4096 } else { 16384 });
        let max = _mm_set1_epi16(bitdepth_max as i16);
        let mut mid = [[0i16; 8]; 15];
        // SAFETY: caller provides the 8x8 warp source contract.
        unsafe { warp_16bpc_mid_ssse3(&mut mid, src, src_stride, abcd, mx, bitdepth_max) };
        for y in 0..8 {
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            for x in 0..8 {
                let samples = _mm_setr_epi16(
                    mid[y][x], mid[y + 1][x], mid[y + 2][x], mid[y + 3][x],
                    mid[y + 4][x], mid[y + 5][x], mid[y + 6][x], mid[y + 7][x],
                );
                // `punpckl/hbw; pmaddwd; paddd; psrad; packssdw; pmaxsw; pmulhrsw; pminsw`.
                let sum = unsafe {
                    warp_dot_16bpc_ssse3(samples, row_my + x as i32 * i32::from(abcd[2]))
                };
                let value = _mm_packs_epi32(_mm_srai_epi32::<16>(sum), _mm_setzero_si128());
                let value = _mm_min_epi16(
                    _mm_mulhrs_epi16(_mm_max_epi16(value, _mm_setzero_si128()), scale),
                    max,
                );
                // SAFETY: x is within the current destination row.
                unsafe { dst_row.add(x).write(_mm_cvtsi128_si32(value) as u16) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn warp_affine_8x8_16bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: forwards the raw 8x8 warp MC contract.
        unsafe {
            warp_affine_8x8_16bpc_ssse3_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                abcd,
                mx,
                my,
                bitdepth_max as u16,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn warp_affine_8x8t_16bpc_ssse3_inner(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const u16,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: u16,
    ) {
        let mut mid = [[0i16; 8]; 15];
        // SAFETY: caller provides the 8x8 warp source contract.
        unsafe { warp_16bpc_mid_ssse3(&mut mid, src, src_stride, abcd, mx, bitdepth_max) };
        for y in 0..8 {
            let tmp_row = unsafe { tmp.add(y * tmp_stride) };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            for x in 0..8 {
                let samples = _mm_setr_epi16(
                    mid[y][x], mid[y + 1][x], mid[y + 2][x], mid[y + 3][x],
                    mid[y + 4][x], mid[y + 5][x], mid[y + 6][x], mid[y + 7][x],
                );
                // `punpckl/hbw; pmaddwd; paddd; psrad; packssdw` from warp8x8t.
                let sum = unsafe {
                    warp_dot_16bpc_ssse3(samples, row_my + x as i32 * i32::from(abcd[2]))
                };
                let value = _mm_packs_epi32(
                    _mm_srai_epi32::<15>(_mm_add_epi32(sum, _mm_set1_epi32(16_384 - (8192 << 15)))),
                    _mm_setzero_si128(),
                );
                // SAFETY: x is within the current temporary row.
                unsafe { tmp_row.add(x).write(_mm_cvtsi128_si32(value) as i16) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn warp_affine_8x8t_16bpc_ssse3(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        tmp_len: usize,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(matches!(bitdepth_max, 1023 | 4095));
        assert!(tmp_len >= tmp_stride * 8);
        // SAFETY: forwards the raw 8x8 prepared-warp MC contract.
        unsafe {
            warp_affine_8x8t_16bpc_ssse3_inner(
                tmp,
                tmp_stride,
                src.cast(),
                src_stride,
                abcd,
                mx,
                my,
                bitdepth_max as u16,
            )
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_h_shuffle_8bpc_ssse3() -> __m128i {
        // `bilin_h_shuf4` from `src/x86/mc_sse.asm`.
        _mm_setr_epi16(0x0100, 0x0201, 0x0302, 0x0403, 0x0908, 0x0a09, 0x0b0a, 0x0c0b)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn subpel_h_shuffle_d_8bpc_ssse3() -> __m128i {
        // `subpel_h_shufD` from `src/x86/mc_sse.asm`, retained by `.hv_w2`.
        _mm_setr_epi16(0x0100, 0x0201, 0x0302, 0x0403, 0x0504, 0x0605, 0x0706, 0x0807)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_h_shuffle_2x2_8bpc_ssse3() -> __m128i {
        // `pshufd bilin_h_shuf4, q3120` in `.h_w2`.
        _mm_setr_epi16(0x0100, 0x0201, 0x0504, 0x0605, 0x0302, 0x0403, 0x0706, 0x0807)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_weights_8bpc_ssse3(fraction: i16) -> __m128i {
        // `imul fraction, 0x00ff00ff; add fraction, 0x00100010; movd; pshufd`.
        _mm_set1_epi16(((fraction << 8) | (16 - fraction)) as i16)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_h_8px_ssse3(bytes: __m128i, shuffle: __m128i, weights: __m128i) -> __m128i {
        _mm_maddubs_epi16(_mm_shuffle_epi8(bytes, shuffle), weights)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_h_8px_from_ptr_ssse3(
        src: *const u8,
        shuffle: __m128i,
        weights: __m128i,
    ) -> __m128i {
        // SAFETY: the caller supplies the 16-byte bilinear horizontal load contract.
        let bytes = unsafe { _mm_loadu_si128(src.cast::<__m128i>()) };
        unsafe { bilin_h_8px_ssse3(bytes, shuffle, weights) }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_h_round_8px_ssse3(values: __m128i, scale: __m128i) -> __m128i {
        _mm_mulhrs_epi16(values, scale)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_hv_finish_8px_ssse3(
        top: __m128i,
        bottom: __m128i,
        my: __m128i,
        fifteen: __m128i,
    ) -> __m128i {
        // Direct `psubw; pmulhw; pavgw; paddw; psrlw` translation.
        let delta = _mm_mulhi_epi16(_mm_sub_epi16(bottom, top), my);
        _mm_srli_epi16::<4>(_mm_add_epi16(delta, _mm_avg_epu16(top, fifteen)))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn store_bilin_high_8bpc_ssse3(dst: *mut u8, values: __m128i) {
        // `movhps [dst], values`; `movhpd` has the same integer bit move.
        unsafe { _mm_storeh_pd(dst.cast::<f64>(), _mm_castsi128_pd(values)) };
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_copy_8bpc_ssse3(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
    ) {
        match w {
            2 => {
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    // Direct `.put_w2` word moves.
                    unsafe {
                        dst0.cast::<u16>().write_unaligned(src0.cast::<u16>().read_unaligned());
                        dst1.cast::<u16>().write_unaligned(src1.cast::<u16>().read_unaligned());
                    }
                }
            }
            4 => {
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    // Direct `.put_w4` dword moves.
                    unsafe {
                        dst0.cast::<u32>().write_unaligned(src0.cast::<u32>().read_unaligned());
                        dst1.cast::<u32>().write_unaligned(src1.cast::<u32>().read_unaligned());
                    }
                }
            }
            8 => {
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    unsafe {
                        _mm_storel_epi64(dst0.cast::<__m128i>(), _mm_loadl_epi64(src0.cast()));
                        _mm_storel_epi64(dst1.cast::<__m128i>(), _mm_loadl_epi64(src1.cast()));
                    }
                }
            }
            16 | 32 => {
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    for x in (0..w).step_by(16) {
                        unsafe {
                            _mm_storeu_si128(
                                dst0.add(x).cast::<__m128i>(),
                                _mm_loadu_si128(src0.add(x).cast::<__m128i>()),
                            );
                            _mm_storeu_si128(
                                dst1.add(x).cast::<__m128i>(),
                                _mm_loadu_si128(src1.add(x).cast::<__m128i>()),
                            );
                        }
                    }
                }
            }
            64 | 128 => {
                for y in 0..h {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(16) {
                        unsafe {
                            _mm_storeu_si128(
                                dst_row.add(x).cast::<__m128i>(),
                                _mm_loadu_si128(src_row.add(x).cast::<__m128i>()),
                            );
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_h_8bpc_ssse3(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        weights: __m128i,
    ) {
        let scale = _mm_set1_epi16(2048);
        let shuffle = unsafe { subpel_h_shuffle_d_8bpc_ssse3() };
        match w {
            2 => {
                let shuffle = unsafe { bilin_h_shuffle_2x2_8bpc_ssse3() };
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    let bytes = _mm_unpacklo_epi32(
                        unsafe { _mm_loadu_si32(src0.cast()) },
                        unsafe { _mm_loadu_si32(src1.cast()) },
                    );
                    let pixels = _mm_packus_epi16(
                        unsafe { bilin_h_round_8px_ssse3(bilin_h_8px_ssse3(bytes, shuffle, weights), scale) },
                        _mm_setzero_si128(),
                    );
                    let rows = _mm_cvtsi128_si32(pixels) as u32;
                    unsafe {
                        dst0.cast::<u16>().write_unaligned(rows as u16);
                        dst1.cast::<u16>().write_unaligned((rows >> 16) as u16);
                    }
                }
            }
            4 => {
                let shuffle = unsafe { bilin_h_shuffle_8bpc_ssse3() };
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    let bytes = unsafe {
                        _mm_castpd_si128(_mm_loadh_pd(
                            _mm_castsi128_pd(_mm_loadl_epi64(src0.cast())),
                            src1.cast::<f64>(),
                        ))
                    };
                    let pixels = _mm_packus_epi16(
                        unsafe { bilin_h_round_8px_ssse3(bilin_h_8px_ssse3(bytes, shuffle, weights), scale) },
                        _mm_setzero_si128(),
                    );
                    unsafe {
                        _mm_storeu_si32(dst0.cast(), pixels);
                        _mm_storeu_si32(dst1.cast(), _mm_srli_epi64::<32>(pixels));
                    }
                }
            }
            8 => {
                for y in (0..h).step_by(2) {
                    let src0 = unsafe { src.offset(y as isize * src_stride) };
                    let src1 = unsafe { src0.offset(src_stride) };
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst0.offset(dst_stride) };
                    let row0 = unsafe { bilin_h_8px_from_ptr_ssse3(src0, shuffle, weights) };
                    let row1 = unsafe { bilin_h_8px_from_ptr_ssse3(src1, shuffle, weights) };
                    let pixels = _mm_packus_epi16(
                        unsafe { bilin_h_round_8px_ssse3(row0, scale) },
                        unsafe { bilin_h_round_8px_ssse3(row1, scale) },
                    );
                    unsafe {
                        _mm_storel_epi64(dst0.cast::<__m128i>(), pixels);
                        store_bilin_high_8bpc_ssse3(dst1, pixels);
                    }
                }
            }
            16 | 32 | 64 | 128 => {
                for y in 0..h {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(16) {
                        let lo = unsafe { bilin_h_8px_from_ptr_ssse3(src_row.add(x), shuffle, weights) };
                        let hi = unsafe { bilin_h_8px_from_ptr_ssse3(src_row.add(x + 8), shuffle, weights) };
                        unsafe {
                            _mm_storeu_si128(
                                dst_row.add(x).cast::<__m128i>(),
                                _mm_packus_epi16(
                                    bilin_h_round_8px_ssse3(lo, scale),
                                    bilin_h_round_8px_ssse3(hi, scale),
                                ),
                            );
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_v_8px_ssse3(top: __m128i, bottom: __m128i, weights: __m128i) -> __m128i {
        _mm_maddubs_epi16(_mm_unpacklo_epi8(top, bottom), weights)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_v_pairs_8px_ssse3(pairs: __m128i, weights: __m128i) -> __m128i {
        _mm_maddubs_epi16(pairs, weights)
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_v_8bpc_ssse3(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        weights: __m128i,
    ) {
        let scale = _mm_set1_epi16(2048);
        match w {
            2 => {
                let mut top = unsafe { _mm_loadu_si32(src.cast()) };
                for y in (0..h).step_by(2) {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    let mut bottom = _mm_insert_epi16(
                        top,
                        unsafe { src_row.offset(src_stride).cast::<u16>().read_unaligned() as i32 },
                        1,
                    );
                    let first = _mm_shufflelo_epi16::<0xb1>(bottom);
                    bottom = _mm_insert_epi16(
                        bottom,
                        unsafe { src_row.offset(2 * src_stride).cast::<u16>().read_unaligned() as i32 },
                        0,
                    );
                    let pixels = _mm_packus_epi16(
                        unsafe {
                            bilin_h_round_8px_ssse3(bilin_v_pairs_8px_ssse3(
                                _mm_unpacklo_epi8(first, bottom),
                                weights,
                            ), scale)
                        },
                        _mm_setzero_si128(),
                    );
                    let rows = _mm_cvtsi128_si32(pixels) as u32;
                    unsafe {
                        dst_row.cast::<u16>().write_unaligned((rows >> 16) as u16);
                        dst_row
                            .offset(dst_stride)
                            .cast::<u16>()
                            .write_unaligned(rows as u16);
                    }
                    top = bottom;
                }
            }
            4 => {
                let mut top = unsafe { _mm_loadu_si32(src.cast()) };
                for y in (0..h).step_by(2) {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    let middle = unsafe { _mm_loadu_si32(src_row.offset(src_stride).cast()) };
                    let bottom = unsafe { _mm_loadu_si32(src_row.offset(2 * src_stride).cast()) };
                    let pairs = _mm_unpacklo_epi8(
                        _mm_unpacklo_epi32(top, middle),
                        _mm_unpacklo_epi32(middle, bottom),
                    );
                    let pixels = _mm_packus_epi16(
                        unsafe { bilin_h_round_8px_ssse3(bilin_v_pairs_8px_ssse3(pairs, weights), scale) },
                        _mm_setzero_si128(),
                    );
                    unsafe {
                        _mm_storeu_si32(dst_row.cast(), pixels);
                        _mm_storeu_si32(dst_row.offset(dst_stride).cast(), _mm_srli_epi64::<32>(pixels));
                    }
                    top = bottom;
                }
            }
            8 => {
                let mut top = unsafe { _mm_loadl_epi64(src.cast()) };
                for y in (0..h).step_by(2) {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    let middle = unsafe { _mm_loadl_epi64(src_row.offset(src_stride).cast()) };
                    let bottom = unsafe { _mm_loadl_epi64(src_row.offset(2 * src_stride).cast()) };
                    let row0 = unsafe { bilin_h_round_8px_ssse3(bilin_v_8px_ssse3(top, middle, weights), scale) };
                    let row1 = unsafe { bilin_h_round_8px_ssse3(bilin_v_8px_ssse3(middle, bottom, weights), scale) };
                    let pixels = _mm_packus_epi16(row0, row1);
                    unsafe {
                        _mm_storel_epi64(dst_row.cast::<__m128i>(), pixels);
                        store_bilin_high_8bpc_ssse3(dst_row.offset(dst_stride), pixels);
                    }
                    top = bottom;
                }
            }
            16 | 32 | 64 | 128 => {
                for x in (0..w).step_by(16) {
                    let mut top = unsafe { _mm_loadu_si128(src.add(x).cast::<__m128i>()) };
                    for y in (0..h).step_by(2) {
                        let src_row = unsafe { src.offset(y as isize * src_stride).add(x) };
                        let dst_row = unsafe { dst.offset(y as isize * dst_stride).add(x) };
                        let middle = unsafe { _mm_loadu_si128(src_row.offset(src_stride).cast()) };
                        let bottom = unsafe { _mm_loadu_si128(src_row.offset(2 * src_stride).cast()) };
                        let row0_lo = unsafe { bilin_v_8px_ssse3(top, middle, weights) };
                        let row0_hi = unsafe {
                            bilin_v_pairs_8px_ssse3(_mm_unpackhi_epi8(top, middle), weights)
                        };
                        let row1_lo = unsafe { bilin_v_8px_ssse3(middle, bottom, weights) };
                        let row1_hi = unsafe {
                            bilin_v_pairs_8px_ssse3(_mm_unpackhi_epi8(middle, bottom), weights)
                        };
                        unsafe {
                            _mm_storeu_si128(
                                dst_row.cast::<__m128i>(),
                                _mm_packus_epi16(
                                    bilin_h_round_8px_ssse3(row0_lo, scale),
                                    bilin_h_round_8px_ssse3(row0_hi, scale),
                                ),
                            );
                            _mm_storeu_si128(
                                dst_row.offset(dst_stride).cast::<__m128i>(),
                                _mm_packus_epi16(
                                    bilin_h_round_8px_ssse3(row1_lo, scale),
                                    bilin_h_round_8px_ssse3(row1_hi, scale),
                                ),
                            );
                        }
                        top = bottom;
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_hv_8bpc_ssse3(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        h_weights: __m128i,
        my: i16,
    ) {
        let shuffle = unsafe { subpel_h_shuffle_d_8bpc_ssse3() };
        let my = _mm_set1_epi16(my << 11);
        let fifteen = _mm_set1_epi16(15);
        match w {
            2 => {
                let shuffle = unsafe { subpel_h_shuffle_d_8bpc_ssse3() };
                let mut top = _mm_unpacklo_epi32(
                    unsafe { _mm_loadu_si32(src.cast()) },
                    unsafe { _mm_loadu_si32(src.cast()) },
                );
                top = unsafe { bilin_h_8px_ssse3(top, shuffle, h_weights) };
                for y in (0..h).step_by(2) {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    let bottom = _mm_unpacklo_epi32(
                        unsafe { _mm_loadu_si32(src_row.offset(src_stride).cast()) },
                        unsafe { _mm_loadu_si32(src_row.offset(2 * src_stride).cast()) },
                    );
                    let bottom = unsafe { bilin_h_8px_ssse3(bottom, shuffle, h_weights) };
                    let paired_top = _mm_castps_si128(_mm_shuffle_ps::<0x4e>(
                        _mm_castsi128_ps(top),
                        _mm_castsi128_ps(bottom),
                    ));
                    let pixels = _mm_packus_epi16(
                        unsafe { bilin_hv_finish_8px_ssse3(paired_top, bottom, my, fifteen) },
                        _mm_setzero_si128(),
                    );
                    // `movq r6, m1; shr r6, 32`: row 1 occupies lanes 4–5.
                    let rows = _mm_cvtsi128_si64(pixels) as u64;
                    unsafe {
                        dst_row.cast::<u16>().write_unaligned(rows as u16);
                        dst_row
                            .offset(dst_stride)
                            .cast::<u16>()
                            .write_unaligned((rows >> 32) as u16);
                    }
                    top = bottom;
                }
            }
            4 => {
                let shuffle = unsafe { bilin_h_shuffle_8bpc_ssse3() };
                let mut top = unsafe {
                    bilin_h_8px_ssse3(
                        _mm_castpd_si128(_mm_loaddup_pd(src.cast())),
                        shuffle,
                        h_weights,
                    )
                };
                for y in (0..h).step_by(2) {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    let bottom_bytes = unsafe {
                        _mm_castpd_si128(_mm_loadh_pd(
                            _mm_castsi128_pd(_mm_loadl_epi64(src_row.offset(src_stride).cast())),
                            src_row.offset(2 * src_stride).cast::<f64>(),
                        ))
                    };
                    let bottom = unsafe { bilin_h_8px_ssse3(bottom_bytes, shuffle, h_weights) };
                    let paired_top = _mm_castps_si128(_mm_shuffle_ps::<0x4e>(
                        _mm_castsi128_ps(top),
                        _mm_castsi128_ps(bottom),
                    ));
                    let pixels = _mm_packus_epi16(
                        unsafe { bilin_hv_finish_8px_ssse3(paired_top, bottom, my, fifteen) },
                        _mm_setzero_si128(),
                    );
                    unsafe {
                        _mm_storeu_si32(dst_row.cast(), pixels);
                        _mm_storeu_si32(dst_row.offset(dst_stride).cast(), _mm_srli_epi64::<32>(pixels));
                    }
                    top = bottom;
                }
            }
            8 => {
                let mut top = unsafe { bilin_h_8px_from_ptr_ssse3(src, shuffle, h_weights) };
                for y in (0..h).step_by(2) {
                    let src_row = unsafe { src.offset(y as isize * src_stride) };
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    let middle = unsafe { bilin_h_8px_from_ptr_ssse3(src_row.offset(src_stride), shuffle, h_weights) };
                    let bottom = unsafe { bilin_h_8px_from_ptr_ssse3(src_row.offset(2 * src_stride), shuffle, h_weights) };
                    let row0 = unsafe { bilin_hv_finish_8px_ssse3(top, middle, my, fifteen) };
                    let row1 = unsafe { bilin_hv_finish_8px_ssse3(middle, bottom, my, fifteen) };
                    let pixels = _mm_packus_epi16(row0, row1);
                    unsafe {
                        _mm_storel_epi64(dst_row.cast::<__m128i>(), pixels);
                        store_bilin_high_8bpc_ssse3(dst_row.offset(dst_stride), pixels);
                    }
                    top = bottom;
                }
            }
            16 | 32 | 64 | 128 => {
                for x in (0..w).step_by(16) {
                    let mut top_lo = unsafe { bilin_h_8px_from_ptr_ssse3(src.add(x), shuffle, h_weights) };
                    let mut top_hi = unsafe { bilin_h_8px_from_ptr_ssse3(src.add(x + 8), shuffle, h_weights) };
                    for y in 0..h {
                        let src_row = unsafe { src.offset((y as isize + 1) * src_stride).add(x) };
                        let dst_row = unsafe { dst.offset(y as isize * dst_stride).add(x) };
                        let bottom_lo = unsafe { bilin_h_8px_from_ptr_ssse3(src_row, shuffle, h_weights) };
                        let bottom_hi = unsafe { bilin_h_8px_from_ptr_ssse3(src_row.add(8), shuffle, h_weights) };
                        unsafe {
                            _mm_storeu_si128(
                                dst_row.cast::<__m128i>(),
                                _mm_packus_epi16(
                                    bilin_hv_finish_8px_ssse3(top_lo, bottom_lo, my, fifteen),
                                    bilin_hv_finish_8px_ssse3(top_hi, bottom_hi, my, fifteen),
                                ),
                            );
                        }
                        top_lo = bottom_lo;
                        top_hi = bottom_hi;
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// # Safety
    ///
    /// Direct SSSE3 translation of `put_bilin_8bpc` from `mc_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_bilin_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
    ) {
        let paired_rows = match (mx == 0, my == 0) {
            // `.put_w2` through `.put_w32` each decrement height by two.
            (true, true) => w <= 32,
            // `.h_w2` through `.h_w8` operate on two rows per iteration.
            (false, true) => w <= 8,
            // Every `.v` width path uses the two-row vertical macro.
            (true, false) => true,
            // `.hv_w2` through `.hv_w8` operate on two rows per iteration.
            (false, false) => w <= 8,
        };
        assert!(
            matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128)
                && h <= 128
                && (!paired_rows || h % 2 == 0)
                && (0..16).contains(&mx)
                && (0..16).contains(&my)
        );
        let h_weights = unsafe { bilin_weights_8bpc_ssse3(mx) };
        if mx == 0 && my == 0 {
            unsafe { put_bilin_copy_8bpc_ssse3(dst, dst_stride, src, src_stride, w, h) };
        } else if my == 0 {
            unsafe { put_bilin_h_8bpc_ssse3(dst, dst_stride, src, src_stride, w, h, h_weights) };
        } else if mx == 0 {
            unsafe {
                put_bilin_v_8bpc_ssse3(
                    dst,
                    dst_stride,
                    src,
                    src_stride,
                    w,
                    h,
                    bilin_weights_8bpc_ssse3(my),
                )
            };
        } else {
            // `paddb m5, m5` before the horizontal `pmaddubsw` stages.
            unsafe {
                put_bilin_hv_8bpc_ssse3(
                    dst,
                    dst_stride,
                    src,
                    src_stride,
                    w,
                    h,
                    _mm_add_epi8(h_weights, h_weights),
                    my,
                )
            };
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the 8-bit `mc` bilinear DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_bilin_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        unsafe {
            put_bilin_8bpc_ssse3_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as i16,
                my as i16,
            )
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_copy_8px_ssse3(bytes: __m128i) -> __m128i {
        // `punpcklbw; psllw 4` from `.prep_w*`.
        _mm_slli_epi16::<4>(_mm_unpacklo_epi8(bytes, _mm_setzero_si128()))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_v_8px_ssse3(top: __m128i, bottom: __m128i, weights: __m128i) -> __m128i {
        // `punpcklbw; pmaddubsw` from `.v_w*`.
        _mm_maddubs_epi16(_mm_unpacklo_epi8(top, bottom), weights)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_hv_8px_ssse3(top: __m128i, bottom: __m128i, my: __m128i) -> __m128i {
        // `psubw; pmulhrsw; paddw` from `.hv_w*`.
        _mm_add_epi16(top, _mm_mulhrs_epi16(_mm_sub_epi16(bottom, top), my))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn store_prep_bilin_8px_ssse3(tmp: *mut i16, values: __m128i) {
        // The original writes are `mova`; mct scratch storage is 16-byte aligned.
        unsafe { _mm_store_si128(tmp.cast(), values) };
    }

    /// # Safety
    ///
    /// Direct SSSE3 translation of `prep_bilin_8bpc` from `mc_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_bilin_8bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && (0..16).contains(&mx) && (0..16).contains(&my));
        let grouped = match (mx == 0, my == 0, w) {
            (true, true, 4 | 8) | (false, true, 4 | 8) | (true, false, 4 | 8 | 16)
            | (false, false, 4) => 4,
            (true, true, 16) | (false, true, 16) | (false, false, _) | (true, false, _) => 2,
            _ => 1,
        };
        assert!(h % grouped == 0, "the assembly width path groups this many rows");

        if mx == 0 && my == 0 {
            match w {
                4 => {
                    for y in (0..h).step_by(4) {
                        let row = |n| unsafe { src.offset((y + n) as isize * src_stride) };
                        let a = unsafe { _mm_loadu_si32(row(0).cast()) };
                        let b = unsafe { _mm_loadu_si32(row(1).cast()) };
                        let c = unsafe { _mm_loadu_si32(row(2).cast()) };
                        let d = unsafe { _mm_loadu_si32(row(3).cast()) };
                        unsafe {
                            store_prep_bilin_8px_ssse3(
                                tmp.add(y * w),
                                prep_bilin_copy_8px_ssse3(_mm_unpacklo_epi32(a, b)),
                            );
                            store_prep_bilin_8px_ssse3(
                                tmp.add((y + 2) * w),
                                prep_bilin_copy_8px_ssse3(_mm_unpacklo_epi32(c, d)),
                            );
                        }
                    }
                }
                8 => {
                    for y in (0..h).step_by(4) {
                        for n in 0..4 {
                            let row = unsafe { src.offset((y + n) as isize * src_stride) };
                            unsafe {
                                store_prep_bilin_8px_ssse3(
                                    tmp.add((y + n) * w),
                                    prep_bilin_copy_8px_ssse3(_mm_loadl_epi64(row.cast())),
                                )
                            };
                        }
                    }
                }
                16 => {
                    for y in (0..h).step_by(2) {
                        for n in 0..2 {
                            let row = unsafe { src.offset((y + n) as isize * src_stride) };
                            let bytes = unsafe { _mm_loadu_si128(row.cast()) };
                            unsafe {
                                store_prep_bilin_8px_ssse3(tmp.add((y + n) * w), prep_bilin_copy_8px_ssse3(bytes));
                                store_prep_bilin_8px_ssse3(tmp.add((y + n) * w + 8), _mm_slli_epi16::<4>(_mm_unpackhi_epi8(bytes, _mm_setzero_si128())));
                            }
                        }
                    }
                }
                _ => {
                    for y in 0..h {
                        let row = unsafe { src.offset(y as isize * src_stride) };
                        for x in (0..w).step_by(16) {
                            let bytes = unsafe { _mm_loadu_si128(row.add(x).cast()) };
                            unsafe {
                                store_prep_bilin_8px_ssse3(tmp.add(y * w + x), prep_bilin_copy_8px_ssse3(bytes));
                                store_prep_bilin_8px_ssse3(tmp.add(y * w + x + 8), _mm_slli_epi16::<4>(_mm_unpackhi_epi8(bytes, _mm_setzero_si128())));
                            }
                        }
                    }
                }
            }
            return;
        }

        if my == 0 {
            let weights = unsafe { bilin_weights_8bpc_ssse3(mx) };
            let shuffle = unsafe { subpel_h_shuffle_d_8bpc_ssse3() };
            match w {
                4 => {
                    let shuffle = unsafe { bilin_h_shuffle_8bpc_ssse3() };
                    for y in (0..h).step_by(4) {
                        for n in [0, 2] {
                            let row0 = unsafe { src.offset((y + n) as isize * src_stride) };
                            let row1 = unsafe { row0.offset(src_stride) };
                            let bytes = unsafe { _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(row0.cast())), row1.cast())) };
                            unsafe { store_prep_bilin_8px_ssse3(tmp.add((y + n) * w), bilin_h_8px_ssse3(bytes, shuffle, weights)) };
                        }
                    }
                }
                8 => {
                    for y in (0..h).step_by(4) {
                        for n in 0..4 {
                            let row = unsafe { src.offset((y + n) as isize * src_stride) };
                            unsafe { store_prep_bilin_8px_ssse3(tmp.add((y + n) * w), bilin_h_8px_from_ptr_ssse3(row, shuffle, weights)) };
                        }
                    }
                }
                16 => {
                    for y in (0..h).step_by(2) {
                        for n in 0..2 {
                            let row = unsafe { src.offset((y + n) as isize * src_stride) };
                            unsafe {
                                store_prep_bilin_8px_ssse3(tmp.add((y + n) * w), bilin_h_8px_from_ptr_ssse3(row, shuffle, weights));
                                store_prep_bilin_8px_ssse3(tmp.add((y + n) * w + 8), bilin_h_8px_from_ptr_ssse3(row.add(8), shuffle, weights));
                            }
                        }
                    }
                }
                _ => {
                    for y in 0..h {
                        let row = unsafe { src.offset(y as isize * src_stride) };
                        for x in (0..w).step_by(32) {
                            unsafe {
                                store_prep_bilin_8px_ssse3(tmp.add(y * w + x), bilin_h_8px_from_ptr_ssse3(row.add(x), shuffle, weights));
                                store_prep_bilin_8px_ssse3(tmp.add(y * w + x + 8), bilin_h_8px_from_ptr_ssse3(row.add(x + 8), shuffle, weights));
                                store_prep_bilin_8px_ssse3(tmp.add(y * w + x + 16), bilin_h_8px_from_ptr_ssse3(row.add(x + 16), shuffle, weights));
                                store_prep_bilin_8px_ssse3(tmp.add(y * w + x + 24), bilin_h_8px_from_ptr_ssse3(row.add(x + 24), shuffle, weights));
                            }
                        }
                    }
                }
            }
            return;
        }

        if mx == 0 {
            let weights = unsafe { bilin_weights_8bpc_ssse3(my) };
            match w {
                4 => {
                    let mut top = unsafe { _mm_loadu_si32(src.cast()) };
                    for y in (0..h).step_by(4) {
                        let row = |n| unsafe { src.offset((y + n) as isize * src_stride) };
                        let one = unsafe { _mm_loadu_si32(row(1).cast()) };
                        let two = unsafe { _mm_loadu_si32(row(2).cast()) };
                        let three = unsafe { _mm_loadu_si32(row(3).cast()) };
                        let next = unsafe { _mm_loadu_si32(row(4).cast()) };
                        unsafe {
                            let out01 = prep_bilin_v_8px_ssse3(_mm_unpacklo_epi32(top, one), _mm_unpacklo_epi32(one, two), weights);
                            let out23 = prep_bilin_v_8px_ssse3(_mm_unpacklo_epi32(two, three), _mm_unpacklo_epi32(three, next), weights);
                            store_prep_bilin_8px_ssse3(tmp.add(y * w), out01);
                            store_prep_bilin_8px_ssse3(tmp.add((y + 2) * w), out23);
                        }
                        top = next;
                    }
                }
                8 => {
                    let mut top = unsafe { _mm_loadl_epi64(src.cast()) };
                    for y in (0..h).step_by(4) {
                        let row = |n| unsafe { src.offset((y + n) as isize * src_stride) };
                        let one = unsafe { _mm_loadl_epi64(row(1).cast()) };
                        let two = unsafe { _mm_loadl_epi64(row(2).cast()) };
                        let three = unsafe { _mm_loadl_epi64(row(3).cast()) };
                        let next = unsafe { _mm_loadl_epi64(row(4).cast()) };
                        unsafe {
                            store_prep_bilin_8px_ssse3(tmp.add(y * w), prep_bilin_v_8px_ssse3(top, one, weights));
                            store_prep_bilin_8px_ssse3(tmp.add((y + 1) * w), prep_bilin_v_8px_ssse3(one, two, weights));
                            store_prep_bilin_8px_ssse3(tmp.add((y + 2) * w), prep_bilin_v_8px_ssse3(two, three, weights));
                            store_prep_bilin_8px_ssse3(tmp.add((y + 3) * w), prep_bilin_v_8px_ssse3(three, next, weights));
                        }
                        top = next;
                    }
                }
                16 => {
                    let mut top = unsafe { _mm_loadu_si128(src.cast()) };
                    for y in (0..h).step_by(4) {
                        let row = |n| unsafe { src.offset((y + n) as isize * src_stride) };
                        let one = unsafe { _mm_loadu_si128(row(1).cast()) };
                        let two = unsafe { _mm_loadu_si128(row(2).cast()) };
                        let three = unsafe { _mm_loadu_si128(row(3).cast()) };
                        let next = unsafe { _mm_loadu_si128(row(4).cast()) };
                        for (n, a, b) in [(0, top, one), (1, one, two), (2, two, three), (3, three, next)] {
                            unsafe {
                                store_prep_bilin_8px_ssse3(tmp.add((y + n) * w), prep_bilin_v_8px_ssse3(a, b, weights));
                                store_prep_bilin_8px_ssse3(tmp.add((y + n) * w + 8), _mm_maddubs_epi16(_mm_unpackhi_epi8(a, b), weights));
                            }
                        }
                        top = next;
                    }
                }
                _ => {
                    for x in (0..w).step_by(32) {
                        let mut top0 = unsafe { _mm_loadu_si128(src.add(x).cast()) };
                        let mut top1 = unsafe { _mm_loadu_si128(src.add(x + 16).cast()) };
                        for y in (0..h).step_by(2) {
                            let row1 = unsafe { src.offset((y + 1) as isize * src_stride).add(x) };
                            let row2 = unsafe { src.offset((y + 2) as isize * src_stride).add(x) };
                            let mid0 = unsafe { _mm_loadu_si128(row1.cast()) };
                            let mid1 = unsafe { _mm_loadu_si128(row1.add(16).cast()) };
                            let bottom0 = unsafe { _mm_loadu_si128(row2.cast()) };
                            let bottom1 = unsafe { _mm_loadu_si128(row2.add(16).cast()) };
                            for (n, a0, a1, b0, b1) in [(0, top0, top1, mid0, mid1), (1, mid0, mid1, bottom0, bottom1)] {
                                let out = unsafe { tmp.add((y + n) * w + x) };
                                unsafe {
                                    store_prep_bilin_8px_ssse3(out, prep_bilin_v_8px_ssse3(a0, b0, weights));
                                    store_prep_bilin_8px_ssse3(out.add(8), _mm_maddubs_epi16(_mm_unpackhi_epi8(a0, b0), weights));
                                    store_prep_bilin_8px_ssse3(out.add(16), prep_bilin_v_8px_ssse3(a1, b1, weights));
                                    store_prep_bilin_8px_ssse3(out.add(24), _mm_maddubs_epi16(_mm_unpackhi_epi8(a1, b1), weights));
                                }
                            }
                            top0 = bottom0;
                            top1 = bottom1;
                        }
                    }
                }
            }
            return;
        }

        let h_weights = unsafe { bilin_weights_8bpc_ssse3(mx) };
        let my = _mm_set1_epi16(my << 11);
        let shuffle = unsafe { subpel_h_shuffle_d_8bpc_ssse3() };
        match w {
            4 => {
                let shuffle = unsafe { bilin_h_shuffle_8bpc_ssse3() };
                let mut top = unsafe { bilin_h_8px_ssse3(_mm_castpd_si128(_mm_loaddup_pd(src.cast())), shuffle, h_weights) };
                for y in (0..h).step_by(4) {
                    let row = |n| unsafe { src.offset((y + n) as isize * src_stride) };
                    let one_two = unsafe { _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(row(1).cast())), row(2).cast())) };
                    let three_four = unsafe { _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(row(3).cast())), row(4).cast())) };
                    let one_two = unsafe { bilin_h_8px_ssse3(one_two, shuffle, h_weights) };
                    let three_four = unsafe { bilin_h_8px_ssse3(three_four, shuffle, h_weights) };
                    unsafe {
                        let pair01 = _mm_castpd_si128(_mm_shuffle_pd::<1>(_mm_castsi128_pd(top), _mm_castsi128_pd(one_two)));
                        let pair23 = _mm_castpd_si128(_mm_shuffle_pd::<1>(_mm_castsi128_pd(one_two), _mm_castsi128_pd(three_four)));
                        store_prep_bilin_8px_ssse3(tmp.add(y * w), prep_bilin_hv_8px_ssse3(pair01, one_two, my));
                        store_prep_bilin_8px_ssse3(tmp.add((y + 2) * w), prep_bilin_hv_8px_ssse3(pair23, three_four, my));
                    }
                    top = three_four;
                }
            }
            8 => {
                let mut top = unsafe { bilin_h_8px_from_ptr_ssse3(src, shuffle, h_weights) };
                for y in (0..h).step_by(2) {
                    let row1 = unsafe { src.offset((y + 1) as isize * src_stride) };
                    let row2 = unsafe { src.offset((y + 2) as isize * src_stride) };
                    let middle = unsafe { bilin_h_8px_from_ptr_ssse3(row1, shuffle, h_weights) };
                    let bottom = unsafe { bilin_h_8px_from_ptr_ssse3(row2, shuffle, h_weights) };
                    unsafe {
                        store_prep_bilin_8px_ssse3(tmp.add(y * w), prep_bilin_hv_8px_ssse3(top, middle, my));
                        store_prep_bilin_8px_ssse3(tmp.add((y + 1) * w), prep_bilin_hv_8px_ssse3(middle, bottom, my));
                    }
                    top = bottom;
                }
            }
            _ => {
                for x in (0..w).step_by(16) {
                    let mut top0 = unsafe { bilin_h_8px_from_ptr_ssse3(src.add(x), shuffle, h_weights) };
                    let mut top1 = unsafe { bilin_h_8px_from_ptr_ssse3(src.add(x + 8), shuffle, h_weights) };
                    for y in (0..h).step_by(2) {
                        let row1 = unsafe { src.offset((y + 1) as isize * src_stride).add(x) };
                        let row2 = unsafe { src.offset((y + 2) as isize * src_stride).add(x) };
                        let middle0 = unsafe { bilin_h_8px_from_ptr_ssse3(row1, shuffle, h_weights) };
                        let middle1 = unsafe { bilin_h_8px_from_ptr_ssse3(row1.add(8), shuffle, h_weights) };
                        let bottom0 = unsafe { bilin_h_8px_from_ptr_ssse3(row2, shuffle, h_weights) };
                        let bottom1 = unsafe { bilin_h_8px_from_ptr_ssse3(row2.add(8), shuffle, h_weights) };
                        unsafe {
                            let out0 = tmp.add(y * w + x);
                            let out1 = tmp.add((y + 1) * w + x);
                            store_prep_bilin_8px_ssse3(out0, prep_bilin_hv_8px_ssse3(top0, middle0, my));
                            store_prep_bilin_8px_ssse3(out0.add(8), prep_bilin_hv_8px_ssse3(top1, middle1, my));
                            store_prep_bilin_8px_ssse3(out1, prep_bilin_hv_8px_ssse3(middle0, bottom0, my));
                            store_prep_bilin_8px_ssse3(out1.add(8), prep_bilin_hv_8px_ssse3(middle1, bottom1, my));
                        }
                        top0 = bottom0;
                        top1 = bottom1;
                    }
                }
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the 8-bit `mct` bilinear DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_bilin_8bpc_ssse3(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        unsafe {
            prep_bilin_8bpc_ssse3_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as i16,
                my as i16,
            )
        };
    }
    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn bilin_weight_16bpc_ssse3(fraction: i16) -> __m128i {
        _mm_shuffle_epi8(_mm_cvtsi32_si128(i32::from(fraction)), _mm_set1_epi16(256))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn load_bilin_16bpc_ssse3(src: *const u16, width: usize) -> __m128i {
        match width {
            2 => unsafe { load_2_u16_sse2(src) },
            4 => unsafe { _mm_loadl_epi64(src.cast()) },
            _ => unsafe { _mm_loadu_si128(src.cast()) },
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn store_bilin_16bpc_ssse3(dst: *mut u16, width: usize, values: __m128i) {
        unsafe {
            match width {
                2 => _mm_storeu_si32(dst.cast(), values),
                4 => _mm_storel_epi64(dst.cast(), values),
                _ => _mm_store_si128(dst.cast(), values),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_h_8px_16bpc_ssse3(
        a: __m128i, b: __m128i, w0: __m128i, w1: __m128i, round: __m128i,
    ) -> __m128i {
        _mm_srli_epi16::<4>(_mm_add_epi16(
            _mm_add_epi16(_mm_mullo_epi16(a, w0), round),
            _mm_mullo_epi16(b, w1),
        ))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_h_partial_16bpc_ssse3(
        src: *const u16, width: usize, w0: __m128i, w1: __m128i, round: __m128i,
    ) -> __m128i {
        match width {
            2 => {
                let a = unsafe { _mm_loadl_epi64(src.cast()) };
                unsafe { put_bilin_h_8px_16bpc_ssse3(a, _mm_srli_epi64::<16>(a), w0, w1, round) }
            }
            _ => unsafe {
                put_bilin_h_8px_16bpc_ssse3(
                    load_bilin_16bpc_ssse3(src, width),
                    load_bilin_16bpc_ssse3(src.add(1), width),
                    w0, w1, round,
                )
            },
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_hv_partial_16bpc_ssse3(
        src: *const u16, width: usize, w0: __m128i, w1: __m128i, round: __m128i,
    ) -> __m128i {
        let (a, b) = match width {
            2 => {
                let a = unsafe { _mm_loadl_epi64(src.cast()) };
                (a, _mm_srli_epi64::<16>(a))
            }
            _ => unsafe {
                (
                    load_bilin_16bpc_ssse3(src, width),
                    load_bilin_16bpc_ssse3(src.add(1), width),
                )
            },
        };
        _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_add_epi16(_mm_mullo_epi16(a, w0), round),
            _mm_mullo_epi16(b, w1),
        ))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_v_8px_16bpc_ssse3(top: __m128i, bottom: __m128i, my: __m128i) -> __m128i {
        _mm_add_epi16(top, _mm_mulhrs_epi16(_mm_sub_epi16(bottom, top), my))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_hv_8px_16bpc_ssse3(
        top: __m128i, bottom: __m128i, my: __m128i, final_scale: __m128i,
    ) -> __m128i {
        let diff = _mm_sub_epi16(bottom, top);
        let mixed = _mm_add_epi16(top, _mm_mulhi_epi16(_mm_add_epi16(diff, diff), my));
        _mm_mulhrs_epi16(mixed, final_scale)
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_copy_16bpc_ssse3(
        dst: *mut u16, dst_stride: isize, src: *const u16, src_stride: isize, w: usize, h: usize,
    ) {
        for y in 0..h {
            let src_row = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
            let dst_row = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
            for x in (0..w).step_by(8) {
                let width = (w - x).min(8);
                let values = unsafe { load_bilin_16bpc_ssse3(src_row.add(x), width) };
                unsafe { store_bilin_16bpc_ssse3(dst_row.add(x), width, values) };
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_h_16bpc_ssse3(
        dst: *mut u16, dst_stride: isize, src: *const u16, src_stride: isize,
        w: usize, h: usize, mx: i16, bitdepth_max: u16,
    ) {
        let w1 = unsafe { bilin_weight_16bpc_ssse3(mx) };
        let w0 = _mm_sub_epi16(_mm_set1_epi16(16), w1);
        let round = _mm_set1_epi16(if bitdepth_max == 1023 { 8 } else { 10 });
        for y in 0..h {
            let src_row = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
            let dst_row = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
            for x in (0..w).step_by(8) {
                let width = (w - x).min(8);
                let out = unsafe { put_bilin_h_partial_16bpc_ssse3(src_row.add(x), width, w0, w1, round) };
                unsafe { store_bilin_16bpc_ssse3(dst_row.add(x), width, out) };
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_v_16bpc_ssse3(
        dst: *mut u16, dst_stride: isize, src: *const u16, src_stride: isize,
        w: usize, h: usize, my: i16,
    ) {
        let my = unsafe { bilin_weight_16bpc_ssse3(my << 11) };
        for y in (0..h).step_by(2) {
            let top = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
            let middle = unsafe { top.cast::<u8>().offset(src_stride).cast::<u16>() };
            let bottom = unsafe { middle.cast::<u8>().offset(src_stride).cast::<u16>() };
            let dst0 = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
            let dst1 = unsafe { dst0.cast::<u8>().offset(dst_stride).cast::<u16>() };
            for x in (0..w).step_by(8) {
                let width = (w - x).min(8);
                let top = unsafe { load_bilin_16bpc_ssse3(top.add(x), width) };
                let middle = unsafe { load_bilin_16bpc_ssse3(middle.add(x), width) };
                let bottom = unsafe { load_bilin_16bpc_ssse3(bottom.add(x), width) };
                unsafe {
                    store_bilin_16bpc_ssse3(dst0.add(x), width, put_bilin_v_8px_16bpc_ssse3(top, middle, my));
                    store_bilin_16bpc_ssse3(dst1.add(x), width, put_bilin_v_8px_16bpc_ssse3(middle, bottom, my));
                }
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn put_bilin_hv_16bpc_ssse3(
        dst: *mut u16, dst_stride: isize, src: *const u16, src_stride: isize,
        w: usize, h: usize, mx: i16, my: i16, bitdepth_max: u16,
    ) {
        let mut w0 = unsafe { bilin_weight_16bpc_ssse3(16 - mx) };
        let mut w1 = unsafe { bilin_weight_16bpc_ssse3(mx) };
        let my = unsafe { bilin_weight_16bpc_ssse3(my << 11) };
        let final_scale = if bitdepth_max == 1023 {
            w0 = _mm_slli_epi16::<2>(w0);
            w1 = _mm_slli_epi16::<2>(w1);
            _mm_set1_epi16(2048)
        } else {
            _mm_set1_epi16(8192)
        };
        let round = _mm_set1_epi16(2);
        for y in (0..h).step_by(2) {
            let src0 = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
            let src1 = unsafe { src0.cast::<u8>().offset(src_stride).cast::<u16>() };
            let src2 = unsafe { src1.cast::<u8>().offset(src_stride).cast::<u16>() };
            let dst0 = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
            let dst1 = unsafe { dst0.cast::<u8>().offset(dst_stride).cast::<u16>() };
            for x in (0..w).step_by(8) {
                let width = (w - x).min(8);
                let top = unsafe { put_bilin_hv_partial_16bpc_ssse3(src0.add(x), width, w0, w1, round) };
                let middle = unsafe { put_bilin_hv_partial_16bpc_ssse3(src1.add(x), width, w0, w1, round) };
                let bottom = unsafe { put_bilin_hv_partial_16bpc_ssse3(src2.add(x), width, w0, w1, round) };
                unsafe {
                    store_bilin_16bpc_ssse3(dst0.add(x), width, put_bilin_hv_8px_16bpc_ssse3(top, middle, my, final_scale));
                    store_bilin_16bpc_ssse3(dst1.add(x), width, put_bilin_hv_8px_16bpc_ssse3(middle, bottom, my, final_scale));
                }
            }
        }
    }

    /// # Safety
    ///
    /// Direct SSSE3 translation of put_bilin_16bpc from mc16_sse.asm.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn put_bilin_16bpc_ssse3_inner(
        dst: *mut u16, dst_stride: isize, src: *const u16, src_stride: isize,
        w: usize, h: usize, mx: i16, my: i16, bitdepth_max: u16,
    ) {
        let paired_rows = match (mx == 0, my == 0) {
            (true, true) => w <= 16,
            (false, true) => w <= 8,
            _ => true,
        };
        assert!(
            matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128)
                && h <= 128 && (!paired_rows || h % 2 == 0)
                && (0..16).contains(&mx) && (0..16).contains(&my)
                && matches!(bitdepth_max, 1023 | 4095)
        );
        if mx == 0 && my == 0 {
            unsafe { put_bilin_copy_16bpc_ssse3(dst, dst_stride, src, src_stride, w, h) };
        } else if my == 0 {
            unsafe { put_bilin_h_16bpc_ssse3(dst, dst_stride, src, src_stride, w, h, mx, bitdepth_max) };
        } else if mx == 0 {
            unsafe { put_bilin_v_16bpc_ssse3(dst, dst_stride, src, src_stride, w, h, my) };
        } else {
            unsafe { put_bilin_hv_16bpc_ssse3(dst, dst_stride, src, src_stride, w, h, mx, my, bitdepth_max) };
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the 16-bit mc bilinear DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn put_bilin_16bpc_ssse3(
        dst: *mut DynPixel, dst_stride: isize, src: *const DynPixel, src_stride: isize,
        w: i32, h: i32, mx: i32, my: i32, bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            put_bilin_16bpc_ssse3_inner(
                dst.cast(), dst_stride, src.cast(), src_stride, w as usize, h as usize,
                mx as i16, my as i16, bitdepth_max as u16,
            )
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_copy_16bpc_ssse3(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        bitdepth_max: u16,
    ) {
        // Direct `pmullw prep_mul; psubw pw_8192` translation.
        let multiplier = _mm_set1_epi16(if bitdepth_max == 1023 { 16 } else { 4 });
        let offset = _mm_set1_epi16(8192);
        for y in 0..h {
            let src = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
            let dst = unsafe { tmp.add(y * w) };
            for x in (0..w).step_by(8) {
                let width = (w - x).min(8);
                let pixels = unsafe { load_bilin_16bpc_ssse3(src.add(x), width) };
                let values = _mm_sub_epi16(_mm_mullo_epi16(pixels, multiplier), offset);
                unsafe { store_bilin_16bpc_ssse3(dst.add(x).cast(), width, values) };
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_h_16bpc_ssse3_pixels(
        left: __m128i,
        right: __m128i,
        left_weight: __m128i,
        right_weight: __m128i,
        offset: __m128i,
    ) -> __m128i {
        // Direct `pmullw; pmullw; psubw pw_32766; paddw; psraw 2` translation.
        let left = _mm_sub_epi16(_mm_mullo_epi16(left, left_weight), offset);
        _mm_srai_epi16::<2>(_mm_add_epi16(left, _mm_mullo_epi16(right, right_weight)))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_h_16bpc_ssse3_row(
        dst: *mut i16,
        src: *const u16,
        w: usize,
        left_weight: __m128i,
        right_weight: __m128i,
        offset: __m128i,
    ) {
        for x in (0..w).step_by(8) {
            let width = (w - x).min(8);
            let values = unsafe {
                prep_bilin_h_16bpc_ssse3_pixels(
                    load_bilin_16bpc_ssse3(src.add(x), width),
                    load_bilin_16bpc_ssse3(src.add(x + 1), width),
                    left_weight,
                    right_weight,
                    offset,
                )
            };
            unsafe { store_bilin_16bpc_ssse3(dst.add(x).cast(), width, values) };
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_v_16bpc_ssse3_pixels(
        top: __m128i,
        bottom: __m128i,
        top_weight: __m128i,
        bottom_weight: __m128i,
        offset: __m128i,
    ) -> __m128i {
        // Direct `pmullw; pmullw; psubw pw_32766; paddw; psraw 2` translation.
        let top = _mm_sub_epi16(_mm_mullo_epi16(top, top_weight), offset);
        _mm_srai_epi16::<2>(_mm_add_epi16(top, _mm_mullo_epi16(bottom, bottom_weight)))
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn prep_bilin_hv_16bpc_ssse3_pixels(
        top: __m128i,
        bottom: __m128i,
        my: __m128i,
    ) -> __m128i {
        // Direct `psubw; pmulhrsw; paddw` translation.
        _mm_add_epi16(top, _mm_mulhrs_epi16(_mm_sub_epi16(bottom, top), my))
    }

    /// # Safety
    ///
    /// Direct SSSE3 translation of `prep_bilin_16bpc` in `mc16_sse.asm`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn prep_bilin_16bpc_ssse3_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
        bitdepth_max: u16,
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(h <= 128 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        let paired_rows = match (mx == 0, my == 0, w) {
            (true, true, 4 | 8) | (false, true, 4 | 8) | (true, false, _) | (false, false, _) => true,
            (true, true, 16) => true,
            _ => false,
        };
        if paired_rows {
            assert_eq!(h & 1, 0);
        }
        if matches!((mx == 0, my == 0, w), (true, true, 4 | 8)) {
            assert_eq!(h & 3, 0);
        }

        if mx == 0 && my == 0 {
            unsafe { prep_bilin_copy_16bpc_ssse3(tmp, src, src_stride, w, h, bitdepth_max) };
            return;
        }

        let mut right_weight = unsafe { bilin_weight_16bpc_ssse3(if mx != 0 { mx } else { my }) };
        let mut left_weight = _mm_sub_epi16(_mm_set1_epi16(16), right_weight);
        if bitdepth_max == 1023 {
            left_weight = _mm_slli_epi16::<2>(left_weight);
            right_weight = _mm_slli_epi16::<2>(right_weight);
        }
        let offset = _mm_set1_epi16(32766);

        if my == 0 {
            for y in 0..h {
                let src_row = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
                unsafe {
                    prep_bilin_h_16bpc_ssse3_row(
                        tmp.add(y * w), src_row, w, left_weight, right_weight, offset,
                    )
                };
            }
            return;
        }

        if mx == 0 {
            for y in 0..h {
                let top = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
                let bottom = unsafe { top.cast::<u8>().offset(src_stride).cast::<u16>() };
                let dst = unsafe { tmp.add(y * w) };
                for x in (0..w).step_by(8) {
                    let width = (w - x).min(8);
                    let values = unsafe {
                        prep_bilin_v_16bpc_ssse3_pixels(
                            load_bilin_16bpc_ssse3(top.add(x), width),
                            load_bilin_16bpc_ssse3(bottom.add(x), width),
                            left_weight,
                            right_weight,
                            offset,
                        )
                    };
                    unsafe { store_bilin_16bpc_ssse3(dst.add(x).cast(), width, values) };
                }
            }
            return;
        }

        let my = unsafe { bilin_weight_16bpc_ssse3(my << 11) };
        for y in 0..h {
            let top = unsafe { src.cast::<u8>().offset(y as isize * src_stride).cast::<u16>() };
            let bottom = unsafe { top.cast::<u8>().offset(src_stride).cast::<u16>() };
            let dst = unsafe { tmp.add(y * w) };
            for x in (0..w).step_by(8) {
                let width = (w - x).min(8);
                let top = unsafe {
                    prep_bilin_h_16bpc_ssse3_pixels(
                        load_bilin_16bpc_ssse3(top.add(x), width),
                        load_bilin_16bpc_ssse3(top.add(x + 1), width),
                        left_weight, right_weight, offset,
                    )
                };
                let bottom = unsafe {
                    prep_bilin_h_16bpc_ssse3_pixels(
                        load_bilin_16bpc_ssse3(bottom.add(x), width),
                        load_bilin_16bpc_ssse3(bottom.add(x + 1), width),
                        left_weight, right_weight, offset,
                    )
                };
                let values = unsafe { prep_bilin_hv_16bpc_ssse3_pixels(top, bottom, my) };
                unsafe { store_bilin_16bpc_ssse3(dst.add(x).cast(), width, values) };
            }
        }
    }

    /// # Safety
    ///
    /// Has the 16-bit prepared-bilinear DSP raw-pointer contract.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn prep_bilin_16bpc_ssse3(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            prep_bilin_16bpc_ssse3_inner(
                tmp, src.cast(), src_stride, w as usize, h as usize, mx as i16, my as i16,
                bitdepth_max as u16,
            )
        };
    }

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w` writable bytes, and the temporary
    /// buffers must each contain `w * h` values.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn avg_8bpc_sse2_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
    ) {
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: the next eight values are valid in both temporary buffers.
                let a = unsafe { _mm_loadu_si128(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the temporary-one load.
                let b = unsafe { _mm_loadu_si128(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                let pixels = _mm_packus_epi16(
                    _mm_srai_epi16::<5>(_mm_add_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(16))),
                    _mm_setzero_si128(),
                );
                // SAFETY: x + 8 <= w and the low 64 bits contain exactly eight pixels.
                unsafe { _mm_storel_epi64(dst.add(x).cast::<__m128i>(), pixels) };
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) + i32::from(tmp2[offset]) + 16) >> 5)
                    .clamp(0, 255) as u8;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `avg` DSP raw function pointer.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn avg_8bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { avg_8bpc_sse2_inner(dst.cast(), dst_stride, tmp1, tmp2, w as usize, h as usize) };
    }

    /// Direct `paddw; pmulhrsw pw_1024; packuswb` translation of `AVG`.
    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn avg_8bpc_ssse3_16px(tmp1: *const i16, tmp2: *const i16) -> __m128i {
        let scale = _mm_set1_epi16(1024);
        let lo = _mm_mulhrs_epi16(
            _mm_add_epi16(
                unsafe { _mm_loadu_si128(tmp1.cast::<__m128i>()) },
                unsafe { _mm_loadu_si128(tmp2.cast::<__m128i>()) },
            ),
            scale,
        );
        let hi = _mm_mulhrs_epi16(
            _mm_add_epi16(
                unsafe { _mm_loadu_si128(tmp1.add(8).cast::<__m128i>()) },
                unsafe { _mm_loadu_si128(tmp2.add(8).cast::<__m128i>()) },
            ),
            scale,
        );
        _mm_packus_epi16(lo, hi)
    }

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w` writable bytes, and the temporary
    /// buffers must each contain `w * h` values.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn avg_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(
            (w == 4 && h % 4 == 0) || (w == 8 && h % 2 == 0) || w >= 16,
            "the assembly jump table has only 4x4, 8x2, and 16-pixel paths"
        );
        let tmp1 = tmp1.as_ptr();
        let tmp2 = tmp2.as_ptr();
        match w {
            4 => {
                for y in (0..h).step_by(4) {
                    let pixels = unsafe { avg_8bpc_ssse3_16px(tmp1.add(y * w), tmp2.add(y * w)) };
                    unsafe {
                        _mm_storeu_si32(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storeu_si32(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<4>(pixels));
                        _mm_storeu_si32(dst.offset((y + 2) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                        _mm_storeu_si32(dst.offset((y + 3) as isize * dst_stride).cast(), _mm_srli_si128::<12>(pixels));
                    }
                }
            }
            8 => {
                for y in (0..h).step_by(2) {
                    let pixels = unsafe { avg_8bpc_ssse3_16px(tmp1.add(y * w), tmp2.add(y * w)) };
                    unsafe {
                        _mm_storel_epi64(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storel_epi64(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                    }
                }
            }
            _ => {
                for y in 0..h {
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(16) {
                        let pixels = unsafe { avg_8bpc_ssse3_16px(tmp1.add(y * w + x), tmp2.add(y * w + x)) };
                        unsafe { _mm_storeu_si128(dst_row.add(x).cast(), pixels) };
                    }
                }
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `avg` DSP raw function pointer.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn avg_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        unsafe { avg_8bpc_ssse3_inner(dst.cast(), dst_stride, tmp1, tmp2, w as usize, h as usize) };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn avg_16bpc_sse2_pixels(dst: *mut u16, a: __m128i, b: __m128i, bitdepth_max: u16) {
        let a = _mm_unpacklo_epi16(a, _mm_srai_epi16::<15>(a));
        let b = _mm_unpacklo_epi16(b, _mm_srai_epi16::<15>(b));
        let shifted = if bitdepth_max == 1023 {
            let sum = _mm_add_epi32(_mm_add_epi32(a, b), _mm_set1_epi32(16_400));
            _mm_srai_epi32::<5>(sum)
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            let sum = _mm_add_epi32(_mm_add_epi32(a, b), _mm_set1_epi32(16_388));
            _mm_srai_epi32::<3>(sum)
        };
        let pixels = _mm_min_epi16(
            _mm_max_epi16(
                _mm_packs_epi32(shifted, _mm_setzero_si128()),
                _mm_setzero_si128(),
            ),
            _mm_set1_epi16(bitdepth_max as i16),
        );
        // SAFETY: the caller provides four writable destination pixels.
        unsafe { _mm_storel_epi64(dst.cast::<__m128i>(), pixels) };
    }

    /// # Safety
    ///
    /// Has the 16-bit compound-average memory contract.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn avg_16bpc_sse2_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        bitdepth_max: u16,
    ) {
        let (round, shift) = if bitdepth_max == 1023 {
            (16_400, 5)
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            (16_388, 3)
        };
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                // SAFETY: x + 4 <= w covers four temporary values.
                let a = unsafe { _mm_loadl_epi64(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadl_epi64(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: x + 4 <= w covers four output pixels.
                unsafe { avg_16bpc_sse2_pixels(dst.add(x), a, b, bitdepth_max) };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) + i32::from(tmp2[offset]) + round) >> shift)
                    .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `avg` DSP raw function pointer at 16-bit
    /// pixel depth.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn avg_16bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            avg_16bpc_sse2_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                bitdepth_max as u16,
            )
        };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn w_avg_16bpc_sse2_pixels(
        dst: *mut u16,
        a: __m128i,
        b: __m128i,
        weight: i16,
        bitdepth_max: u16,
    ) {
        let other_weight = 16 - weight;
        let weights = _mm_set1_epi32((i32::from(other_weight) << 16) | i32::from(weight));
        let sum = _mm_madd_epi16(_mm_unpacklo_epi16(a, b), weights);
        let shifted = if bitdepth_max == 1023 {
            _mm_srai_epi32::<8>(_mm_add_epi32(sum, _mm_set1_epi32(131_200)))
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            _mm_srai_epi32::<6>(_mm_add_epi32(sum, _mm_set1_epi32(131_104)))
        };
        let pixels = _mm_min_epi16(
            _mm_max_epi16(
                _mm_packs_epi32(shifted, _mm_setzero_si128()),
                _mm_setzero_si128(),
            ),
            _mm_set1_epi16(bitdepth_max as i16),
        );
        // SAFETY: the caller provides four writable destination pixels.
        unsafe { _mm_storel_epi64(dst.cast::<__m128i>(), pixels) };
    }

    /// # Safety
    ///
    /// Has the 16-bit weighted compound-average memory contract.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn w_avg_16bpc_sse2_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        weight: i16,
        bitdepth_max: u16,
    ) {
        let (round, shift) = if bitdepth_max == 1023 {
            (131_200, 8)
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            (131_104, 6)
        };
        let other_weight = 16 - weight;
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                // SAFETY: x + 4 <= w covers four temporary values.
                let a = unsafe { _mm_loadl_epi64(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadl_epi64(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: x + 4 <= w covers four output pixels.
                unsafe { w_avg_16bpc_sse2_pixels(dst.add(x), a, b, weight, bitdepth_max) };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) * i32::from(weight)
                    + i32::from(tmp2[offset]) * i32::from(other_weight)
                    + round)
                    >> shift)
                    .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `w_avg` DSP raw function pointer at
    /// 16-bit pixel depth.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn w_avg_16bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        weight: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..=16).contains(&weight));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            w_avg_16bpc_sse2_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                weight as i16,
                bitdepth_max as u16,
            )
        };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn mask_16bpc_sse2_pixels(
        dst: *mut u16,
        a: __m128i,
        b: __m128i,
        weights: __m128i,
        bitdepth_max: u16,
    ) {
        let sum = _mm_madd_epi16(
            _mm_unpacklo_epi16(a, b),
            _mm_unpacklo_epi16(weights, _mm_sub_epi16(_mm_set1_epi16(64), weights)),
        );
        let shifted = if bitdepth_max == 1023 {
            _mm_srai_epi32::<10>(_mm_add_epi32(sum, _mm_set1_epi32(524_800)))
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            _mm_srai_epi32::<8>(_mm_add_epi32(sum, _mm_set1_epi32(524_416)))
        };
        let pixels = _mm_min_epi16(
            _mm_max_epi16(
                _mm_packs_epi32(shifted, _mm_setzero_si128()),
                _mm_setzero_si128(),
            ),
            _mm_set1_epi16(bitdepth_max as i16),
        );
        // SAFETY: the caller provides four writable destination pixels.
        unsafe { _mm_storel_epi64(dst.cast::<__m128i>(), pixels) };
    }

    /// # Safety
    ///
    /// Has the 16-bit compound-mask memory contract, and `mask` contains at
    /// least `w * h` weights in the range 0..=64.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn mask_16bpc_sse2_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: &[u8],
        bitdepth_max: u16,
    ) {
        let (round, shift) = if bitdepth_max == 1023 {
            (524_800, 10)
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            (524_416, 8)
        };
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                let mut raw_weights = [0i16; 4];
                for lane in 0..4 {
                    raw_weights[lane] = i16::from(mask[offset + lane]);
                }
                // SAFETY: x + 4 <= w covers four temporary values.
                let a = unsafe { _mm_loadl_epi64(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadl_epi64(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: `raw_weights` provides four i16 lanes.
                let weights = unsafe { _mm_loadl_epi64(raw_weights.as_ptr().cast::<__m128i>()) };
                // SAFETY: x + 4 <= w covers four output pixels.
                unsafe { mask_16bpc_sse2_pixels(dst.add(x), a, b, weights, bitdepth_max) };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let weight = i32::from(mask[offset]);
                let pixel = ((i32::from(tmp1[offset]) * weight
                    + i32::from(tmp2[offset]) * (64 - weight)
                    + round)
                    >> shift)
                    .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `mask` DSP raw function pointer at 16-bit
    /// pixel depth.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn mask_16bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: guaranteed by the raw DSP contract.
        let mask = unsafe { std::slice::from_raw_parts(mask, w as usize * h as usize) };
        debug_assert!(mask.iter().all(|&weight| weight <= 64));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            mask_16bpc_sse2_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                mask,
                bitdepth_max as u16,
            )
        };
    }

    /// # Safety
    ///
    /// Has the 8-bit weighted compound-average memory contract.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn w_avg_8bpc_sse2_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        weight: i16,
    ) {
        let other_weight = 16 - weight;
        let weights = _mm_set1_epi32((i32::from(other_weight) << 16) | i32::from(weight));
        let round = _mm_set1_epi32(128);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w and both temporary buffers have w * h values.
                let a = unsafe { _mm_loadu_si128(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadu_si128(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                let lo = _mm_srai_epi32::<8>(_mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(a, b), weights),
                    round,
                ));
                let hi = _mm_srai_epi32::<8>(_mm_add_epi32(
                    _mm_madd_epi16(_mm_unpackhi_epi16(a, b), weights),
                    round,
                ));
                let pixels = _mm_packus_epi16(_mm_packs_epi32(lo, hi), zero);
                // SAFETY: x + 8 <= w, and this is a row-local store.
                unsafe { _mm_storel_epi64(dst.add(x).cast::<__m128i>(), pixels) };
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) * i32::from(weight)
                    + i32::from(tmp2[offset]) * i32::from(other_weight)
                    + 128)
                    >> 8)
                    .clamp(0, 255) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `w_avg` DSP raw function pointer.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn w_avg_8bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        weight: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..=16).contains(&weight));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            w_avg_8bpc_sse2_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                weight as i16,
            )
        };
    }

    /// Direct `W_AVG` translation: two `psubw; pmulhw; paddw; pmulhrsw`
    /// lanes followed by `packuswb`.
    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_avg_8bpc_ssse3_16px(
        tmp1: *const i16,
        tmp2: *const i16,
        weight: i16,
    ) -> __m128i {
        let zero = _mm_setzero_si128();
        let mut factor = _mm_slli_epi16::<12>(_mm_shuffle_epi8(
            _mm_cvtsi32_si128(i32::from(weight)),
            zero,
        ));
        let (tmp1, tmp2) = if weight <= 7 {
            factor = _mm_sub_epi16(zero, factor);
            (tmp2, tmp1)
        } else {
            (tmp1, tmp2)
        };
        let a_lo = unsafe { _mm_loadu_si128(tmp1.cast()) };
        let a_hi = unsafe { _mm_loadu_si128(tmp1.add(8).cast()) };
        let b_lo = unsafe { _mm_loadu_si128(tmp2.cast()) };
        let b_hi = unsafe { _mm_loadu_si128(tmp2.add(8).cast()) };
        let lo = _mm_mulhrs_epi16(
            _mm_add_epi16(a_lo, _mm_mulhi_epi16(_mm_sub_epi16(a_lo, b_lo), factor)),
            _mm_set1_epi16(2048),
        );
        let hi = _mm_mulhrs_epi16(
            _mm_add_epi16(a_hi, _mm_mulhi_epi16(_mm_sub_epi16(a_hi, b_hi), factor)),
            _mm_set1_epi16(2048),
        );
        _mm_packus_epi16(lo, hi)
    }

    /// # Safety
    ///
    /// Has the 8-bit weighted compound-average memory contract.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn w_avg_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        weight: i16,
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(
            (w == 4 && h % 4 == 0) || (w == 8 && h % 2 == 0) || w >= 16,
            "the assembly jump table has only 4x4, 8x2, and 16-pixel paths"
        );
        let tmp1 = tmp1.as_ptr();
        let tmp2 = tmp2.as_ptr();
        match w {
            4 => {
                for y in (0..h).step_by(4) {
                    let pixels = unsafe { w_avg_8bpc_ssse3_16px(tmp1.add(y * w), tmp2.add(y * w), weight) };
                    unsafe {
                        _mm_storeu_si32(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storeu_si32(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<4>(pixels));
                        _mm_storeu_si32(dst.offset((y + 2) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                        _mm_storeu_si32(dst.offset((y + 3) as isize * dst_stride).cast(), _mm_srli_si128::<12>(pixels));
                    }
                }
            }
            8 => {
                for y in (0..h).step_by(2) {
                    let pixels = unsafe { w_avg_8bpc_ssse3_16px(tmp1.add(y * w), tmp2.add(y * w), weight) };
                    unsafe {
                        _mm_storel_epi64(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storel_epi64(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                    }
                }
            }
            _ => {
                for y in 0..h {
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(16) {
                        let pixels = unsafe {
                            w_avg_8bpc_ssse3_16px(tmp1.add(y * w + x), tmp2.add(y * w + x), weight)
                        };
                        unsafe { _mm_storeu_si128(dst_row.add(x).cast(), pixels) };
                    }
                }
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `w_avg` DSP raw function pointer.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn w_avg_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        weight: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..=16).contains(&weight));
        unsafe {
            w_avg_8bpc_ssse3_inner(
                dst.cast(), dst_stride, tmp1, tmp2, w as usize, h as usize, weight as i16,
            )
        };
    }

    /// # Safety
    ///
    /// Has the 8-bit compound-mask memory contract, and `mask` contains at
    /// least `w * h` weights in the range 0..=64.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn mask_8bpc_sse2_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        let round = _mm_set1_epi32(512);
        let max_weight = _mm_set1_epi16(64);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                // SAFETY: x + 4 <= w and both temporary buffers have w * h values.
                let a = unsafe { _mm_loadl_epi64(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadl_epi64(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: x + 4 <= w covers four mask bytes.
                let mask_bytes = _mm_cvtsi32_si128(unsafe {
                    std::ptr::read_unaligned(mask.as_ptr().add(offset).cast::<u32>()) as i32
                });
                let mask = _mm_unpacklo_epi8(mask_bytes, zero);
                let weights = _mm_unpacklo_epi16(mask, _mm_sub_epi16(max_weight, mask));
                let sum = _mm_srai_epi32::<10>(_mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(a, b), weights),
                    round,
                ));
                let pixels = _mm_packus_epi16(_mm_packs_epi32(sum, zero), zero);
                // SAFETY: x + 4 <= w, and unaligned output is permitted.
                unsafe {
                    dst.add(x)
                        .cast::<u32>()
                        .write_unaligned(_mm_cvtsi128_si32(pixels) as u32)
                };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let weight = i32::from(mask[offset]);
                let pixel = ((i32::from(tmp1[offset]) * weight
                    + i32::from(tmp2[offset]) * (64 - weight)
                    + 512)
                    >> 10)
                    .clamp(0, 255) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `mask` DSP raw function pointer.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn mask_8bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        // SAFETY: guaranteed by the raw DSP contract.
        let mask = unsafe { std::slice::from_raw_parts(mask, w as usize * h as usize) };
        debug_assert!(mask.iter().all(|&weight| weight <= 64));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            mask_8bpc_sse2_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                mask,
            )
        };
    }

    /// Direct `psubw; paddw; pmulhw; paddw; pmulhrsw; packuswb`
    /// translation of the assembly's `MASK` macro.
    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn mask_8bpc_ssse3_16px(
        tmp1: *const i16,
        tmp2: *const i16,
        mask: *const u8,
    ) -> __m128i {
        let zero = _mm_setzero_si128();
        let mask = unsafe { _mm_loadu_si128(mask.cast()) };
        let neg_mask = _mm_sub_epi8(zero, mask);
        let neg_mask = _mm_add_epi8(neg_mask, neg_mask);
        let factor_lo = _mm_unpacklo_epi8(zero, neg_mask);
        let factor_hi = _mm_unpackhi_epi8(zero, neg_mask);
        let a_lo = unsafe { _mm_loadu_si128(tmp1.cast()) };
        let a_hi = unsafe { _mm_loadu_si128(tmp1.add(8).cast()) };
        let b_lo = unsafe { _mm_loadu_si128(tmp2.cast()) };
        let b_hi = unsafe { _mm_loadu_si128(tmp2.add(8).cast()) };
        let diff_lo = _mm_sub_epi16(b_lo, a_lo);
        let diff_hi = _mm_sub_epi16(b_hi, a_hi);
        let diff_lo = _mm_add_epi16(diff_lo, diff_lo);
        let diff_hi = _mm_add_epi16(diff_hi, diff_hi);
        let lo = _mm_mulhrs_epi16(
            _mm_add_epi16(b_lo, _mm_mulhi_epi16(diff_lo, factor_lo)),
            _mm_set1_epi16(2048),
        );
        let hi = _mm_mulhrs_epi16(
            _mm_add_epi16(b_hi, _mm_mulhi_epi16(diff_hi, factor_hi)),
            _mm_set1_epi16(2048),
        );
        _mm_packus_epi16(lo, hi)
    }

    /// # Safety
    ///
    /// Has the 8-bit compound-mask memory contract, and `mask` contains at
    /// least `w * h` weights in the range 0..=64.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn mask_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(
            (w == 4 && h % 4 == 0) || (w == 8 && h % 2 == 0) || w >= 16,
            "the assembly jump table has only 4x4, 8x2, and 16-pixel paths"
        );
        assert_eq!(mask.len(), w * h);
        let tmp1 = tmp1.as_ptr();
        let tmp2 = tmp2.as_ptr();
        let mask = mask.as_ptr();
        match w {
            4 => {
                for y in (0..h).step_by(4) {
                    let pixels = unsafe { mask_8bpc_ssse3_16px(tmp1.add(y * w), tmp2.add(y * w), mask.add(y * w)) };
                    unsafe {
                        _mm_storeu_si32(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storeu_si32(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<4>(pixels));
                        _mm_storeu_si32(dst.offset((y + 2) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                        _mm_storeu_si32(dst.offset((y + 3) as isize * dst_stride).cast(), _mm_srli_si128::<12>(pixels));
                    }
                }
            }
            8 => {
                for y in (0..h).step_by(2) {
                    let pixels = unsafe { mask_8bpc_ssse3_16px(tmp1.add(y * w), tmp2.add(y * w), mask.add(y * w)) };
                    unsafe {
                        _mm_storel_epi64(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storel_epi64(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                    }
                }
            }
            _ => {
                for y in 0..h {
                    let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                    for x in (0..w).step_by(16) {
                        let pixels = unsafe {
                            mask_8bpc_ssse3_16px(tmp1.add(y * w + x), tmp2.add(y * w + x), mask.add(y * w + x))
                        };
                        unsafe { _mm_storeu_si128(dst_row.add(x).cast(), pixels) };
                    }
                }
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `mask` DSP raw function pointer.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn mask_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let mask = unsafe { std::slice::from_raw_parts(mask, w as usize * h as usize) };
        debug_assert!(mask.iter().all(|&weight| weight <= 64));
        unsafe { mask_8bpc_ssse3_inner(dst.cast(), dst_stride, tmp1, tmp2, w as usize, h as usize, mask) };
    }

    #[inline]
    fn w_mask_weight(a: i16, b: i16) -> u8 {
        (38 + ((a.abs_diff(b).saturating_add(8) >> 8).min(26))) as u8
    }

    #[inline]
    unsafe fn store_w_mask<const SS_HOR: bool, const SS_VER: bool>(
        mask: *mut u8,
        w: usize,
        y: usize,
        x: usize,
        m: u8,
        n: u8,
        sign: u8,
    ) {
        if SS_HOR {
            let index = (y >> SS_VER as usize) * (w >> 1) + (x >> 1);
            let value = if SS_VER {
                if y & 1 == 0 {
                    m + n
                } else {
                    // SAFETY: even row wrote this same mask entry first.
                    ((u16::from(m + n + 2 - sign) + u16::from(unsafe { mask.add(index).read() }))
                        >> 2) as u8
                }
            } else {
                (m + n + 1 - sign) >> 1
            };
            // SAFETY: `index` is within the subsampled mask shape.
            unsafe { mask.add(index).write(value) };
        } else {
            let index = y * w + x;
            // SAFETY: `index` is within the full-resolution mask shape.
            unsafe { mask.add(index).write(m) };
        }
    }

    /// # Safety
    ///
    /// `dst` must provide `h` rows of `w` writable bytes, the temporary
    /// buffers must contain `w * h` entries, and `mask` must have the shape
    /// specified by `SS_HOR` and `SS_VER`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn w_mask_8bpc_sse2_inner<const SS_HOR: bool, const SS_VER: bool>(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: *mut u8,
        sign: u8,
    ) {
        debug_assert!(sign <= 1);
        let max = _mm_set1_epi16(64);
        let round = _mm_set1_epi32(512);
        let zero = _mm_setzero_si128();
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w and both temporary buffers have w * h values.
                let a = unsafe { _mm_loadu_si128(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadu_si128(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                let mut raw_weights = [0i16; 8];
                for lane in 0..8 {
                    raw_weights[lane] =
                        i16::from(w_mask_weight(tmp1[offset + lane], tmp2[offset + lane]));
                }
                // SAFETY: `raw_weights` provides eight i16 lanes.
                let weights = unsafe { _mm_loadu_si128(raw_weights.as_ptr().cast::<__m128i>()) };
                let complements = _mm_sub_epi16(max, weights);
                let lo = _mm_srai_epi32::<10>(_mm_add_epi32(
                    _mm_madd_epi16(
                        _mm_unpacklo_epi16(a, b),
                        _mm_unpacklo_epi16(weights, complements),
                    ),
                    round,
                ));
                let hi = _mm_srai_epi32::<10>(_mm_add_epi32(
                    _mm_madd_epi16(
                        _mm_unpackhi_epi16(a, b),
                        _mm_unpackhi_epi16(weights, complements),
                    ),
                    round,
                ));
                let pixels = _mm_packus_epi16(_mm_packs_epi32(lo, hi), zero);
                // SAFETY: x + 8 <= w, and this is a row-local store.
                unsafe { _mm_storel_epi64(dst.add(x).cast::<__m128i>(), pixels) };

                if SS_HOR {
                    for lane in (0..8).step_by(2) {
                        // SAFETY: each pair belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                raw_weights[lane + 1] as u8,
                                sign,
                            )
                        };
                    }
                } else {
                    for lane in 0..8 {
                        // SAFETY: each lane belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                0,
                                sign,
                            )
                        };
                    }
                }
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                let a = tmp1[offset];
                let b = tmp2[offset];
                let m = w_mask_weight(a, b);
                let pixel = ((i32::from(a) * i32::from(m) + i32::from(b) * i32::from(64 - m) + 512)
                    >> 10)
                    .clamp(0, 255) as u8;
                // SAFETY: `x < w` is a row-local destination write.
                unsafe { dst.add(x).write(pixel) };
                if SS_HOR {
                    debug_assert!(x + 1 < w);
                    let next_a = tmp1[offset + 1];
                    let next_b = tmp2[offset + 1];
                    let n = w_mask_weight(next_a, next_b);
                    let next_pixel = ((i32::from(next_a) * i32::from(n)
                        + i32::from(next_b) * i32::from(64 - n)
                        + 512)
                        >> 10)
                        .clamp(0, 255) as u8;
                    // SAFETY: `x + 1 < w` is a row-local destination write.
                    unsafe { dst.add(x + 1).write(next_pixel) };
                    // SAFETY: this pair belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, n, sign) };
                    x += 2;
                } else {
                    // SAFETY: this pixel belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, 0, sign) };
                    x += 1;
                }
            }
        }
    }

    macro_rules! w_mask_8bpc_sse2 {
        ($name:ident, $ss_hor:literal, $ss_ver:literal) => {
            /// # Safety
            ///
            /// Has the same contract as the corresponding `w_mask` DSP raw
            /// function pointer.
            #[target_feature(enable = "sse2")]
            pub(super) unsafe extern "C" fn $name(
                dst: *mut DynPixel,
                dst_stride: isize,
                tmp1: &[i16; COMPINTER_LEN],
                tmp2: &[i16; COMPINTER_LEN],
                w: i32,
                h: i32,
                mask: &mut [u8; SEG_MASK_LEN],
                sign: i32,
                _bitdepth_max: c_int,
                _dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                assert!(w > 0 && h > 0 && (0..=1).contains(&sign));
                // SAFETY: forwards the validated dimensions and DSP contract.
                unsafe {
                    w_mask_8bpc_sse2_inner::<$ss_hor, $ss_ver>(
                        dst.cast(),
                        dst_stride,
                        tmp1,
                        tmp2,
                        w as usize,
                        h as usize,
                        mask.as_mut_ptr(),
                        sign as u8,
                    )
                };
            }
        };
    }

    w_mask_8bpc_sse2!(w_mask_444_8bpc_sse2, false, false);
    w_mask_8bpc_sse2!(w_mask_422_8bpc_sse2, true, false);
    w_mask_8bpc_sse2!(w_mask_420_8bpc_sse2, true, true);

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_8bpc_ssse3_16px(
        tmp1: *const i16,
        tmp2: *const i16,
    ) -> (__m128i, __m128i, __m128i) {
        let a_lo = unsafe { _mm_loadu_si128(tmp1.cast()) };
        let a_hi = unsafe { _mm_loadu_si128(tmp1.add(8).cast()) };
        let b_lo = unsafe { _mm_loadu_si128(tmp2.cast()) };
        let b_hi = unsafe { _mm_loadu_si128(tmp2.add(8).cast()) };
        let d_lo = _mm_sub_epi16(b_lo, a_lo);
        let d_hi = _mm_sub_epi16(b_hi, a_hi);
        let q_lo = _mm_srli_epi16::<8>(_mm_subs_epu16(_mm_set1_epi16(6903), _mm_abs_epi16(d_lo)));
        let q_hi = _mm_srli_epi16::<8>(_mm_subs_epu16(_mm_set1_epi16(6903), _mm_abs_epi16(d_hi)));
        let p_lo = _mm_mulhrs_epi16(
            _mm_add_epi16(a_lo, _mm_mulhi_epi16(d_lo, _mm_slli_epi16::<10>(q_lo))),
            _mm_set1_epi16(2048),
        );
        let p_hi = _mm_mulhrs_epi16(
            _mm_add_epi16(a_hi, _mm_mulhi_epi16(d_hi, _mm_slli_epi16::<10>(q_hi))),
            _mm_set1_epi16(2048),
        );
        (_mm_packus_epi16(p_lo, p_hi), q_lo, q_hi)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_444_ssse3(mask: *mut u8, q_lo: __m128i, q_hi: __m128i) {
        let q = _mm_packus_epi16(q_lo, q_hi);
        unsafe { _mm_storeu_si128(mask.cast(), _mm_sub_epi8(_mm_set1_epi8(64), q)) };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_422_ssse3(mask: *mut u8, q_lo: __m128i, q_hi: __m128i, sign: u8) {
        let pairs = _mm_packus_epi16(_mm_hadd_epi16(q_lo, q_hi), _mm_setzero_si128());
        let reduced = _mm_avg_epu8(
            _mm_sub_epi8(_mm_set1_epi8((128 - sign) as i8), pairs),
            _mm_setzero_si128(),
        );
        unsafe { _mm_storel_epi64(mask.cast(), reduced) };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_420_2rows_ssse3(
        mask: *mut u8,
        q0_lo: __m128i,
        q0_hi: __m128i,
        q1_lo: __m128i,
        q1_hi: __m128i,
        sign: u8,
    ) {
        let pairs = _mm_hadd_epi16(_mm_add_epi16(q0_lo, q1_lo), _mm_add_epi16(q0_hi, q1_hi));
        let reduced = _mm_srli_epi16::<2>(_mm_sub_epi16(
            _mm_set1_epi16(258 - i16::from(sign)),
            pairs,
        ));
        unsafe { _mm_storel_epi64(mask.cast(), _mm_packus_epi16(reduced, _mm_setzero_si128())) };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_420_2x8_ssse3(mask: *mut u8, q_lo: __m128i, q_hi: __m128i, sign: u8) {
        let pairs = _mm_hadd_epi16(_mm_add_epi16(q_lo, q_hi), _mm_add_epi16(q_lo, q_hi));
        let reduced = _mm_srli_epi16::<2>(_mm_sub_epi16(
            _mm_set1_epi16(258 - i16::from(sign)),
            pairs,
        ));
        unsafe {
            mask.cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(reduced, reduced)) as u32)
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_420_4rows_ssse3(mask: *mut u8, q_lo: __m128i, q_hi: __m128i, sign: u8) {
        let pairs = _mm_hadd_epi16(q_lo, q_hi);
        let transposed = _mm_shufflehi_epi16::<0xd8>(_mm_shufflelo_epi16::<0xd8>(pairs));
        let sums = _mm_hadd_epi16(transposed, transposed);
        let reduced = _mm_srli_epi16::<2>(_mm_sub_epi16(
            _mm_set1_epi16(258 - i16::from(sign)),
            sums,
        ));
        unsafe {
            mask.cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(reduced, reduced)) as u32)
        };
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn w_mask_8bpc_ssse3_inner<const SS_HOR: bool, const SS_VER: bool>(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: *mut u8,
        sign: u8,
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(sign <= 1);
        let src1 = tmp1.as_ptr();
        let src2 = tmp2.as_ptr();
        match w {
            4 => {
                assert_eq!(h & 3, 0);
                for y in (0..h).step_by(4) {
                    let (pixels, q_lo, q_hi) = unsafe { w_mask_8bpc_ssse3_16px(src1.add(y * w), src2.add(y * w)) };
                    unsafe {
                        _mm_storeu_si32(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storeu_si32(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<4>(pixels));
                        _mm_storeu_si32(dst.offset((y + 2) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                        _mm_storeu_si32(dst.offset((y + 3) as isize * dst_stride).cast(), _mm_srli_si128::<12>(pixels));
                    }
                    if !SS_HOR {
                        unsafe { w_mask_store_444_ssse3(mask.add(y * w), q_lo, q_hi) };
                    } else if !SS_VER {
                        unsafe { w_mask_store_422_ssse3(mask.add(y * (w >> 1)), q_lo, q_hi, sign) };
                    } else {
                        unsafe { w_mask_store_420_4rows_ssse3(mask.add((y >> 1) * (w >> 1)), q_lo, q_hi, sign) };
                    }
                }
            }
            8 => {
                assert_eq!(h & 1, 0);
                for y in (0..h).step_by(2) {
                    let (pixels, q_lo, q_hi) = unsafe { w_mask_8bpc_ssse3_16px(src1.add(y * w), src2.add(y * w)) };
                    unsafe {
                        _mm_storel_epi64(dst.offset(y as isize * dst_stride).cast(), pixels);
                        _mm_storel_epi64(dst.offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<8>(pixels));
                    }
                    if !SS_HOR {
                        unsafe { w_mask_store_444_ssse3(mask.add(y * w), q_lo, q_hi) };
                    } else if !SS_VER {
                        unsafe { w_mask_store_422_ssse3(mask.add(y * (w >> 1)), q_lo, q_hi, sign) };
                    } else {
                        unsafe { w_mask_store_420_2x8_ssse3(mask.add((y >> 1) * (w >> 1)), q_lo, q_hi, sign) };
                    }
                }
            }
            _ => {
                assert_eq!(h & 1, 0);
                for y in (0..h).step_by(2) {
                    let dst0 = unsafe { dst.offset(y as isize * dst_stride) };
                    let dst1 = unsafe { dst.offset((y + 1) as isize * dst_stride) };
                    for x in (0..w).step_by(16) {
                        let (p0, q0_lo, q0_hi) = unsafe { w_mask_8bpc_ssse3_16px(src1.add(y * w + x), src2.add(y * w + x)) };
                        let (p1, q1_lo, q1_hi) = unsafe { w_mask_8bpc_ssse3_16px(src1.add((y + 1) * w + x), src2.add((y + 1) * w + x)) };
                        unsafe {
                            _mm_storeu_si128(dst0.add(x).cast(), p0);
                            _mm_storeu_si128(dst1.add(x).cast(), p1);
                        }
                        if !SS_HOR {
                            unsafe {
                                w_mask_store_444_ssse3(mask.add(y * w + x), q0_lo, q0_hi);
                                w_mask_store_444_ssse3(mask.add((y + 1) * w + x), q1_lo, q1_hi);
                            }
                        } else if !SS_VER {
                            unsafe {
                                w_mask_store_422_ssse3(mask.add((y * (w >> 1)) + (x >> 1)), q0_lo, q0_hi, sign);
                                w_mask_store_422_ssse3(mask.add(((y + 1) * (w >> 1)) + (x >> 1)), q1_lo, q1_hi, sign);
                            }
                        } else {
                            unsafe { w_mask_store_420_2rows_ssse3(mask.add((y >> 1) * (w >> 1) + (x >> 1)), q0_lo, q0_hi, q1_lo, q1_hi, sign) };
                        }
                    }
                }
            }
        }
    }

    macro_rules! w_mask_8bpc_ssse3 {
        ($name:ident, $ss_hor:literal, $ss_ver:literal) => {
            #[target_feature(enable = "ssse3")]
            pub(super) unsafe extern "C" fn $name(
                dst: *mut DynPixel, dst_stride: isize,
                tmp1: &[i16; COMPINTER_LEN], tmp2: &[i16; COMPINTER_LEN],
                w: i32, h: i32, mask: &mut [u8; SEG_MASK_LEN], sign: i32,
                _bitdepth_max: c_int, _dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                assert!(w > 0 && h > 0 && (0..=1).contains(&sign));
                unsafe { w_mask_8bpc_ssse3_inner::<$ss_hor, $ss_ver>(dst.cast(), dst_stride, tmp1, tmp2, w as usize, h as usize, mask.as_mut_ptr(), sign as u8) };
            }
        };
    }
    w_mask_8bpc_ssse3!(w_mask_444_8bpc_ssse3, false, false);
    w_mask_8bpc_ssse3!(w_mask_422_8bpc_ssse3, true, false);
    w_mask_8bpc_ssse3!(w_mask_420_8bpc_ssse3, true, true);

    #[inline]
    fn w_mask_16bpc_weight(a: i16, b: i16) -> u8 {
        (38 + ((a.abs_diff(b).saturating_add(32) >> 10).min(26))) as u8
    }

    /// # Safety
    ///
    /// `dst` must provide `h` rows of `w` writable u16 pixels, the temporary
    /// buffers must contain `w * h` entries, and `mask` must have the shape
    /// specified by `SS_HOR` and `SS_VER`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn w_mask_16bpc_sse2_inner<const SS_HOR: bool, const SS_VER: bool>(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: *mut u8,
        sign: u8,
        bitdepth_max: u16,
    ) {
        debug_assert!(sign <= 1);
        let (round, shift) = if bitdepth_max == 1023 {
            (524_800, 10)
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            (524_416, 8)
        };
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                let mut raw_weights = [0i16; 4];
                for lane in 0..4 {
                    raw_weights[lane] = i16::from(w_mask_16bpc_weight(
                        tmp1[offset + lane],
                        tmp2[offset + lane],
                    ));
                }
                // SAFETY: x + 4 <= w covers four temporary values.
                let a = unsafe { _mm_loadl_epi64(tmp1.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { _mm_loadl_epi64(tmp2.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: `raw_weights` provides four i16 lanes.
                let weights = unsafe { _mm_loadl_epi64(raw_weights.as_ptr().cast::<__m128i>()) };
                // SAFETY: x + 4 <= w covers four output pixels.
                unsafe { mask_16bpc_sse2_pixels(dst.add(x), a, b, weights, bitdepth_max) };
                if SS_HOR {
                    for lane in (0..4).step_by(2) {
                        // SAFETY: each pair belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                raw_weights[lane + 1] as u8,
                                sign,
                            )
                        };
                    }
                } else {
                    for lane in 0..4 {
                        // SAFETY: each lane belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                0,
                                sign,
                            )
                        };
                    }
                }
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let a = tmp1[offset];
                let b = tmp2[offset];
                let m = w_mask_16bpc_weight(a, b);
                let pixel =
                    ((i32::from(a) * i32::from(m) + i32::from(b) * i32::from(64 - m) + round)
                        >> shift)
                        .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                if SS_HOR {
                    debug_assert!(x + 1 < w);
                    let next_a = tmp1[offset + 1];
                    let next_b = tmp2[offset + 1];
                    let n = w_mask_16bpc_weight(next_a, next_b);
                    let next_pixel = ((i32::from(next_a) * i32::from(n)
                        + i32::from(next_b) * i32::from(64 - n)
                        + round)
                        >> shift)
                        .clamp(0, i32::from(bitdepth_max))
                        as u16;
                    // SAFETY: `x + 1 < w` is a row-local destination store.
                    unsafe { dst.add(x + 1).write(next_pixel) };
                    // SAFETY: this pair belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, n, sign) };
                    x += 2;
                } else {
                    // SAFETY: this pixel belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, 0, sign) };
                    x += 1;
                }
            }
        }
    }

    macro_rules! w_mask_16bpc_sse2 {
        ($name:ident, $ss_hor:literal, $ss_ver:literal) => {
            /// # Safety
            ///
            /// Has the same contract as the corresponding `w_mask` DSP raw
            /// function pointer at 16-bit pixel depth.
            #[target_feature(enable = "sse2")]
            pub(super) unsafe extern "C" fn $name(
                dst: *mut DynPixel,
                dst_stride: isize,
                tmp1: &[i16; COMPINTER_LEN],
                tmp2: &[i16; COMPINTER_LEN],
                w: i32,
                h: i32,
                mask: &mut [u8; SEG_MASK_LEN],
                sign: i32,
                bitdepth_max: c_int,
                _dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                assert!(w > 0 && h > 0 && (0..=1).contains(&sign));
                assert!(matches!(bitdepth_max, 1023 | 4095));
                // SAFETY: forwards the validated dimensions and DSP contract.
                unsafe {
                    w_mask_16bpc_sse2_inner::<$ss_hor, $ss_ver>(
                        dst.cast(),
                        dst_stride,
                        tmp1,
                        tmp2,
                        w as usize,
                        h as usize,
                        mask.as_mut_ptr(),
                        sign as u8,
                        bitdepth_max as u16,
                    )
                };
            }
        };
    }

    w_mask_16bpc_sse2!(w_mask_444_16bpc_sse2, false, false);
    w_mask_16bpc_sse2!(w_mask_422_16bpc_sse2, true, false);
    w_mask_16bpc_sse2!(w_mask_420_16bpc_sse2, true, true);

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_16bpc_ssse3_8px(
        tmp1: *const i16,
        tmp2: *const i16,
        bidir_rnd: __m128i,
        bidir_mul: __m128i,
    ) -> (__m128i, __m128i) {
        // Direct `mova; punpcklwd; punpckhwd; psubsw; pabsw; psubusw;
        // psrlw; psubw; punpck*wd; pmaddwd; psrad; packssdw; pmaxsw;
        // psubsw; pmulhw` translation of `W_MASK`.
        let a = unsafe { _mm_loadu_si128(tmp1.cast()) };
        let b = unsafe { _mm_loadu_si128(tmp2.cast()) };
        let pairs_lo = _mm_unpacklo_epi16(b, a);
        let pairs_hi = _mm_unpackhi_epi16(b, a);
        let q = _mm_srli_epi16::<10>(_mm_subs_epu16(
            _mm_set1_epi16(27_615),
            _mm_abs_epi16(_mm_subs_epi16(a, b)),
        ));
        let m = _mm_sub_epi16(_mm_set1_epi16(64), q);
        let pixels_lo = _mm_srai_epi32::<5>(_mm_madd_epi16(
            _mm_unpacklo_epi16(q, m),
            pairs_lo,
        ));
        let pixels_hi = _mm_srai_epi32::<5>(_mm_madd_epi16(
            _mm_unpackhi_epi16(q, m),
            pairs_hi,
        ));
        let pixels = _mm_packs_epi32(pixels_lo, pixels_hi);
        let pixels = _mm_max_epi16(pixels, bidir_rnd);
        (_mm_mulhi_epi16(_mm_subs_epi16(pixels, bidir_rnd), bidir_mul), m)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_444_16bpc_ssse3(mask: *mut u8, m0: __m128i, m1: __m128i) {
        // Direct `packuswb; mova` translation.
        unsafe { _mm_storeu_si128(mask.cast(), _mm_packus_epi16(m0, m1)) };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_422_16bpc_ssse3(
        mask: *mut u8,
        m0: __m128i,
        m1: __m128i,
        sign: u8,
    ) {
        // Direct `phaddw; packuswb; psubb; pavgb` translation.
        let pairs = _mm_packus_epi16(_mm_hadd_epi16(m0, m1), _mm_setzero_si128());
        let reduced = _mm_avg_epu8(
            _mm_sub_epi8(pairs, _mm_set1_epi8(sign as i8)),
            _mm_setzero_si128(),
        );
        unsafe { _mm_storel_epi64(mask.cast(), reduced) };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_420_2rows_16bpc_ssse3(
        mask: *mut u8,
        m0_lo: __m128i,
        m0_hi: __m128i,
        m1_lo: __m128i,
        m1_hi: __m128i,
        sign: u8,
    ) {
        // Direct `paddw; phaddw; paddw; psrlw; packuswb` translation.
        let pairs = _mm_hadd_epi16(
            _mm_add_epi16(m0_lo, m1_lo),
            _mm_add_epi16(m0_hi, m1_hi),
        );
        let reduced = _mm_srli_epi16::<2>(_mm_add_epi16(
            pairs,
            _mm_set1_epi16(2 - i16::from(sign)),
        ));
        unsafe { _mm_storel_epi64(mask.cast(), _mm_packus_epi16(reduced, _mm_setzero_si128())) };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_420_2x8_16bpc_ssse3(
        mask: *mut u8,
        m0: __m128i,
        m1: __m128i,
        sign: u8,
    ) {
        // Direct `paddw; phaddw; paddw; psrlw; packuswb` translation.
        let pairs = _mm_hadd_epi16(_mm_add_epi16(m0, m1), _mm_add_epi16(m0, m1));
        let reduced = _mm_srli_epi16::<2>(_mm_add_epi16(
            pairs,
            _mm_set1_epi16(2 - i16::from(sign)),
        ));
        unsafe {
            mask.cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(reduced, reduced)) as u32)
        };
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn w_mask_store_420_4x4_16bpc_ssse3(
        mask: *mut u8,
        m0: __m128i,
        m1: __m128i,
        sign: u8,
    ) {
        // Direct `phaddw; phaddd; paddw; psrlw; packuswb` translation.
        let horizontal = _mm_hadd_epi16(m0, m1);
        let vertical = _mm_hadd_epi32(horizontal, horizontal);
        let reduced = _mm_srli_epi16::<2>(_mm_add_epi16(
            vertical,
            _mm_set1_epi16(2 - i16::from(sign)),
        ));
        unsafe {
            mask.cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(reduced, reduced)) as u32)
        };
    }

    /// # Safety
    ///
    /// `dst` must provide `h` rows of `w` writable u16 pixels, the temporary
    /// buffers must contain `w * h` entries, and `mask` must have the shape
    /// specified by `SS_HOR` and `SS_VER`.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn w_mask_16bpc_ssse3_inner<const SS_HOR: bool, const SS_VER: bool>(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: *mut u8,
        sign: u8,
        bitdepth_max: u16,
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32 | 64 | 128));
        assert!(sign <= 1);
        let (bidir_rnd, bidir_mul) = if bitdepth_max == 1023 {
            (-16_400, 2_048)
        } else {
            assert_eq!(bitdepth_max, 4095);
            (-16_388, 8_192)
        };
        let bidir_rnd = _mm_set1_epi16(bidir_rnd);
        let bidir_mul = _mm_set1_epi16(bidir_mul);
        let src1 = tmp1.as_ptr();
        let src2 = tmp2.as_ptr();
        match w {
            4 => {
                assert_eq!(h & 3, 0);
                for y in (0..h).step_by(4) {
                    let (p0, m0) = unsafe {
                        w_mask_16bpc_ssse3_8px(src1.add(y * w), src2.add(y * w), bidir_rnd, bidir_mul)
                    };
                    let (p1, m1) = unsafe {
                        w_mask_16bpc_ssse3_8px(src1.add((y + 2) * w), src2.add((y + 2) * w), bidir_rnd, bidir_mul)
                    };
                    unsafe {
                        _mm_storel_epi64(dst.cast::<u8>().offset(y as isize * dst_stride).cast(), p0);
                        _mm_storel_epi64(dst.cast::<u8>().offset((y + 1) as isize * dst_stride).cast(), _mm_srli_si128::<8>(p0));
                        _mm_storel_epi64(dst.cast::<u8>().offset((y + 2) as isize * dst_stride).cast(), p1);
                        _mm_storel_epi64(dst.cast::<u8>().offset((y + 3) as isize * dst_stride).cast(), _mm_srli_si128::<8>(p1));
                    }
                    if !SS_HOR {
                        unsafe { w_mask_store_444_16bpc_ssse3(mask.add(y * w), m0, m1) };
                    } else if !SS_VER {
                        unsafe { w_mask_store_422_16bpc_ssse3(mask.add(y * (w >> 1)), m0, m1, sign) };
                    } else {
                        unsafe { w_mask_store_420_4x4_16bpc_ssse3(mask.add((y >> 1) * (w >> 1)), m0, m1, sign) };
                    }
                }
            }
            8 => {
                assert_eq!(h & 1, 0);
                for y in (0..h).step_by(2) {
                    let (p0, m0) = unsafe {
                        w_mask_16bpc_ssse3_8px(src1.add(y * w), src2.add(y * w), bidir_rnd, bidir_mul)
                    };
                    let (p1, m1) = unsafe {
                        w_mask_16bpc_ssse3_8px(src1.add((y + 1) * w), src2.add((y + 1) * w), bidir_rnd, bidir_mul)
                    };
                    unsafe {
                        _mm_storeu_si128(dst.cast::<u8>().offset(y as isize * dst_stride).cast(), p0);
                        _mm_storeu_si128(dst.cast::<u8>().offset((y + 1) as isize * dst_stride).cast(), p1);
                    }
                    if !SS_HOR {
                        unsafe { w_mask_store_444_16bpc_ssse3(mask.add(y * w), m0, m1) };
                    } else if !SS_VER {
                        unsafe { w_mask_store_422_16bpc_ssse3(mask.add(y * (w >> 1)), m0, m1, sign) };
                    } else {
                        unsafe { w_mask_store_420_2x8_16bpc_ssse3(mask.add((y >> 1) * (w >> 1)), m0, m1, sign) };
                    }
                }
            }
            _ => {
                assert_eq!(h & 1, 0);
                for y in (0..h).step_by(2) {
                    let dst0 = unsafe { dst.cast::<u8>().offset(y as isize * dst_stride).cast::<u16>() };
                    let dst1 = unsafe { dst.cast::<u8>().offset((y + 1) as isize * dst_stride).cast::<u16>() };
                    for x in (0..w).step_by(16) {
                        let (p0_lo, m0_lo) = unsafe {
                            w_mask_16bpc_ssse3_8px(src1.add(y * w + x), src2.add(y * w + x), bidir_rnd, bidir_mul)
                        };
                        let (p0_hi, m0_hi) = unsafe {
                            w_mask_16bpc_ssse3_8px(src1.add(y * w + x + 8), src2.add(y * w + x + 8), bidir_rnd, bidir_mul)
                        };
                        let (p1_lo, m1_lo) = unsafe {
                            w_mask_16bpc_ssse3_8px(src1.add((y + 1) * w + x), src2.add((y + 1) * w + x), bidir_rnd, bidir_mul)
                        };
                        let (p1_hi, m1_hi) = unsafe {
                            w_mask_16bpc_ssse3_8px(src1.add((y + 1) * w + x + 8), src2.add((y + 1) * w + x + 8), bidir_rnd, bidir_mul)
                        };
                        unsafe {
                            _mm_storeu_si128(dst0.add(x).cast(), p0_lo);
                            _mm_storeu_si128(dst0.add(x + 8).cast(), p0_hi);
                            _mm_storeu_si128(dst1.add(x).cast(), p1_lo);
                            _mm_storeu_si128(dst1.add(x + 8).cast(), p1_hi);
                        }
                        if !SS_HOR {
                            unsafe {
                                w_mask_store_444_16bpc_ssse3(mask.add(y * w + x), m0_lo, m0_hi);
                                w_mask_store_444_16bpc_ssse3(mask.add((y + 1) * w + x), m1_lo, m1_hi);
                            }
                        } else if !SS_VER {
                            unsafe {
                                w_mask_store_422_16bpc_ssse3(mask.add(y * (w >> 1) + (x >> 1)), m0_lo, m0_hi, sign);
                                w_mask_store_422_16bpc_ssse3(mask.add((y + 1) * (w >> 1) + (x >> 1)), m1_lo, m1_hi, sign);
                            }
                        } else {
                            unsafe { w_mask_store_420_2rows_16bpc_ssse3(mask.add((y >> 1) * (w >> 1) + (x >> 1)), m0_lo, m0_hi, m1_lo, m1_hi, sign) };
                        }
                    }
                }
            }
        }
    }

    macro_rules! w_mask_16bpc_ssse3 {
        ($name:ident, $ss_hor:literal, $ss_ver:literal) => {
            /// # Safety
            ///
            /// Has the same contract as the corresponding `w_mask` DSP raw
            /// function pointer at 16-bit pixel depth.
            #[target_feature(enable = "ssse3")]
            pub(super) unsafe extern "C" fn $name(
                dst: *mut DynPixel,
                dst_stride: isize,
                tmp1: &[i16; COMPINTER_LEN],
                tmp2: &[i16; COMPINTER_LEN],
                w: i32,
                h: i32,
                mask: &mut [u8; SEG_MASK_LEN],
                sign: i32,
                bitdepth_max: c_int,
                _dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                assert!(w > 0 && h > 0 && (0..=1).contains(&sign));
                assert!(matches!(bitdepth_max, 1023 | 4095));
                // SAFETY: forwards the validated dimensions and DSP contract.
                unsafe {
                    w_mask_16bpc_ssse3_inner::<$ss_hor, $ss_ver>(
                        dst.cast(),
                        dst_stride,
                        tmp1,
                        tmp2,
                        w as usize,
                        h as usize,
                        mask.as_mut_ptr(),
                        sign as u8,
                        bitdepth_max as u16,
                    )
                };
            }
        };
    }

    w_mask_16bpc_ssse3!(w_mask_444_16bpc_ssse3, false, false);
    w_mask_16bpc_ssse3!(w_mask_422_16bpc_ssse3, true, false);
    w_mask_16bpc_ssse3!(w_mask_420_16bpc_ssse3, true, true);

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w` writable bytes; `tmp` and `mask`
    /// must each contain `w * h` entries.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn blend_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp: &[u8],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        let round = _mm_set1_epi16(32);
        let max_weight = _mm_set1_epi8(64);
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 16 <= w {
                let offset = y * w + x;
                // SAFETY: the next 16 bytes are valid in all three rows.
                let a = unsafe { _mm_loadu_si128(dst.add(x).cast::<__m128i>()) };
                // SAFETY: same bounds as the destination load.
                let b = unsafe { _mm_loadu_si128(tmp.as_ptr().add(offset).cast::<__m128i>()) };
                // SAFETY: same bounds as the destination load.
                let m = unsafe { _mm_loadu_si128(mask.as_ptr().add(offset).cast::<__m128i>()) };
                let weights = _mm_unpacklo_epi8(_mm_sub_epi8(max_weight, m), m);
                let weights_hi = _mm_unpackhi_epi8(_mm_sub_epi8(max_weight, m), m);
                let sums_lo = _mm_srli_epi16::<6>(_mm_adds_epu16(
                    _mm_maddubs_epi16(_mm_unpacklo_epi8(a, b), weights),
                    round,
                ));
                let sums_hi = _mm_srli_epi16::<6>(_mm_adds_epu16(
                    _mm_maddubs_epi16(_mm_unpackhi_epi8(a, b), weights_hi),
                    round,
                ));
                let pixels = _mm_packus_epi16(sums_lo, sums_hi);
                // SAFETY: x + 16 <= w and this is a row-local unaligned store.
                unsafe { _mm_storeu_si128(dst.add(x).cast::<__m128i>(), pixels) };
                x += 16;
            }
            while x < w {
                let offset = y * w + x;
                let weight = u32::from(mask[offset]);
                // SAFETY: `x < w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel = ((a * (64 - weight) + u32::from(tmp[offset]) * weight + 32) >> 6) as u8;
                // SAFETY: `x < w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend` DSP raw function pointer.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn blend_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: guaranteed by the raw DSP contract.
        let mask = unsafe { std::slice::from_raw_parts(mask, len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            blend_8bpc_ssse3_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize, mask)
        };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn blend_16bpc_sse2_pixels(dst: *mut u16, tmp: *const u16, weights: __m128i) {
        // SAFETY: the caller provides four readable destination and temporary pixels.
        let a = unsafe { _mm_loadl_epi64(dst.cast::<__m128i>()) };
        // SAFETY: same bounds as the destination load.
        let b = unsafe { _mm_loadl_epi64(tmp.cast::<__m128i>()) };
        let signed_bias = _mm_set1_epi16(i16::MIN);
        let sum = _mm_madd_epi16(
            _mm_unpacklo_epi16(_mm_xor_si128(a, signed_bias), _mm_xor_si128(b, signed_bias)),
            _mm_unpacklo_epi16(_mm_sub_epi16(_mm_set1_epi16(64), weights), weights),
        );
        let pixels = _mm_xor_si128(
            _mm_packs_epi32(
                _mm_sub_epi32(
                    _mm_srai_epi32::<6>(_mm_add_epi32(sum, _mm_set1_epi32(2_097_184))),
                    _mm_set1_epi32(32_768),
                ),
                _mm_setzero_si128(),
            ),
            _mm_set1_epi16(i16::MIN),
        );
        // SAFETY: the caller provides four writable destination pixels.
        unsafe { _mm_storel_epi64(dst.cast::<__m128i>(), pixels) };
    }

    /// # Safety
    ///
    /// Has the 16-bit inter/intra blend memory contract.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn blend_16bpc_sse2_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                let mut raw_weights = [0i16; 4];
                for lane in 0..4 {
                    raw_weights[lane] = i16::from(mask[offset + lane]);
                }
                // SAFETY: `raw_weights` provides four i16 lanes.
                let weights = unsafe { _mm_loadl_epi64(raw_weights.as_ptr().cast::<__m128i>()) };
                // SAFETY: x + 4 <= w covers a complete vector group.
                unsafe { blend_16bpc_sse2_pixels(dst.add(x), tmp.as_ptr().add(offset), weights) };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let weight = u32::from(mask[offset]);
                // SAFETY: `x < w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[offset]) * weight + 32) >> 6) as u16;
                // SAFETY: `x < w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend` DSP raw function pointer at
    /// 16-bit pixel depth.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn blend_16bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: guaranteed by the raw DSP contract.
        let mask = unsafe { std::slice::from_raw_parts(mask, len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            blend_16bpc_sse2_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize, mask)
        };
    }

    /// # Safety
    ///
    /// Has the vertical OBMC `blend_v` memory contract at 16-bit pixel depth.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn blend_v_16bpc_sse2_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
    ) {
        let dst_w = w * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[w..];
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= dst_w {
                let offset = y * w + x;
                let mut raw_weights = [0i16; 4];
                for lane in 0..4 {
                    raw_weights[lane] = i16::from(mask[x + lane]);
                }
                // SAFETY: `raw_weights` provides four i16 lanes.
                let weights = unsafe { _mm_loadl_epi64(raw_weights.as_ptr().cast::<__m128i>()) };
                // SAFETY: x + 4 <= dst_w <= w covers a complete vector group.
                unsafe { blend_16bpc_sse2_pixels(dst.add(x), tmp.as_ptr().add(offset), weights) };
                x += 4;
            }
            while x < dst_w {
                let weight = u32::from(mask[x]);
                // SAFETY: `x < dst_w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u16;
                // SAFETY: `x < dst_w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_v` DSP raw function pointer.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn blend_v_16bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_v_16bpc_sse2_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    /// # Safety
    ///
    /// Has the horizontal OBMC `blend_h` memory contract at 16-bit pixel depth.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn blend_h_16bpc_sse2_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
    ) {
        let out_h = h * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[h..];
        for y in 0..out_h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let weights = _mm_set1_epi16(i16::from(mask[y]));
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                // SAFETY: x + 4 <= w covers a complete vector group.
                unsafe { blend_16bpc_sse2_pixels(dst.add(x), tmp.as_ptr().add(offset), weights) };
                x += 4;
            }
            while x < w {
                let weight = u32::from(mask[y]);
                // SAFETY: `x < w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u16;
                // SAFETY: `x < w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_h` DSP raw function pointer.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn blend_h_16bpc_sse2(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let out_h = h as usize * 3 >> 2;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), w as usize * out_h) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_h_16bpc_sse2_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    /// Direct `psubw; pmullw pw_m512; pmulhrsw; paddw` translation.
    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn blend_16bpc_ssse3_8px(a: __m128i, b: __m128i, mask: __m128i) -> __m128i {
        let weights = _mm_mullo_epi16(
            _mm_unpacklo_epi8(mask, _mm_setzero_si128()),
            _mm_set1_epi16(-512),
        );
        _mm_add_epi16(a, _mm_mulhrs_epi16(_mm_sub_epi16(a, b), weights))
    }

    /// # Safety
    ///
    /// Has the 16-bit inter/intra blend memory contract.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn blend_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        assert!(matches!(w, 4 | 8 | 16 | 32));
        let row = |y| unsafe {
            dst.cast::<u8>()
                .offset(y as isize * dst_stride)
                .cast::<u16>()
        };
        match w {
            4 => {
                assert_eq!(h & 3, 0);
                for y in (0..h).step_by(4) {
                    for y in [y, y + 2] {
                        let dst0 = row(y);
                        let dst1 = row(y + 1);
                        let a = _mm_unpacklo_epi64(
                            unsafe { _mm_loadl_epi64(dst0.cast()) },
                            unsafe { _mm_loadl_epi64(dst1.cast()) },
                        );
                        let b = unsafe { _mm_loadu_si128(tmp.as_ptr().add(y * w).cast()) };
                        let weights = unsafe { _mm_loadl_epi64(mask.as_ptr().add(y * w).cast()) };
                        let pixels = unsafe { blend_16bpc_ssse3_8px(a, b, weights) };
                        unsafe {
                            _mm_storel_epi64(dst0.cast(), pixels);
                            _mm_storel_epi64(dst1.cast(), _mm_srli_si128::<8>(pixels));
                        }
                    }
                }
            }
            8 => {
                assert_eq!(h & 1, 0);
                for y in (0..h).step_by(2) {
                    let weights = unsafe { _mm_loadu_si128(mask.as_ptr().add(y * w).cast()) };
                    for (row_idx, weights) in [(y, weights), (y + 1, _mm_srli_si128::<8>(weights))] {
                        let dst = row(row_idx);
                        let offset = row_idx * w;
                        let pixels = unsafe {
                            blend_16bpc_ssse3_8px(
                                _mm_loadu_si128(dst.cast()),
                                _mm_loadu_si128(tmp.as_ptr().add(offset).cast()),
                                weights,
                            )
                        };
                        unsafe { _mm_storeu_si128(dst.cast(), pixels) };
                    }
                }
            }
            16 | 32 => {
                for y in 0..h {
                    let dst = row(y);
                    let offset = y * w;
                    for x in (0..w).step_by(16) {
                        let weights = unsafe { _mm_loadu_si128(mask.as_ptr().add(offset + x).cast()) };
                        for (lane, weights) in [(0, weights), (8, _mm_srli_si128::<8>(weights))] {
                            let pixels = unsafe {
                                blend_16bpc_ssse3_8px(
                                    _mm_loadu_si128(dst.add(x + lane).cast()),
                                    _mm_loadu_si128(tmp.as_ptr().add(offset + x + lane).cast()),
                                    weights,
                                )
                            };
                            unsafe { _mm_storeu_si128(dst.add(x + lane).cast(), pixels) };
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend` DSP raw function pointer at
    /// 16-bit pixel depth.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn blend_16bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        let mask = unsafe { std::slice::from_raw_parts(mask, len) };
        unsafe {
            blend_16bpc_ssse3_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize, mask)
        };
    }

    const OBMC_MASKS_16BPC: [i16; 64] = [
        0, 0, 9728, 0, 12800, 7168, 2560, 0, 14336, 11264, 8192, 5632, 3584, 1536, 0, 0,
        15360, 13824, 12288, 10752, 9216, 7680, 6144, 5120, 4096, 3072, 2048, 1536, 0, 0, 0, 0,
        15872, 14848, 14336, 13312, 12288, 11776, 10752, 10240, 9728, 8704, 8192, 7168, 6656,
        6144, 5632, 4608, 4096, 3584, 3072, 2560, 2048, 2048, 1536, 1024, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    const BLEND_SHUF: [u8; 16] = [0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3];

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn blend_16bpc_ssse3_obmc_8px(a: __m128i, b: __m128i, weights: __m128i) -> __m128i {
        _mm_add_epi16(a, _mm_mulhrs_epi16(_mm_sub_epi16(b, a), weights))
    }

    /// # Safety
    ///
    /// Has the vertical OBMC `blend_v` memory contract at 16-bit pixel depth.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn blend_v_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32));
        assert!(tmp.len() >= w * h);
        let row = |y| unsafe {
            dst.cast::<u8>()
                .offset(y as isize * dst_stride)
                .cast::<u16>()
        };
        let mask = unsafe { OBMC_MASKS_16BPC.as_ptr().add(w) };
        match w {
            2 => {
                assert_eq!(h & 1, 0);
                let weights = unsafe { _mm_loadu_si32(mask.cast()) };
                for y in (0..h).step_by(2) {
                    let dst0 = row(y);
                    let dst1 = row(y + 1);
                    let pixels0 = unsafe {
                        blend_16bpc_ssse3_obmc_8px(
                            load_2_u16_sse2(dst0),
                            load_2_u16_sse2(tmp.as_ptr().add(y * w)),
                            weights,
                        )
                    };
                    let pixels1 = unsafe {
                        blend_16bpc_ssse3_obmc_8px(
                            load_2_u16_sse2(dst1),
                            load_2_u16_sse2(tmp.as_ptr().add((y + 1) * w)),
                            weights,
                        )
                    };
                    unsafe {
                        store_2_u16_sse2(dst0, pixels0);
                        store_2_u16_sse2(dst1, pixels1);
                    }
                }
            }
            4 => {
                assert_eq!(h & 1, 0);
                let weights = unsafe { _mm_loadl_epi64(mask.cast()) };
                let weights = _mm_unpacklo_epi64(weights, weights);
                for y in (0..h).step_by(2) {
                    let dst0 = row(y);
                    let dst1 = row(y + 1);
                    let a = _mm_unpacklo_epi64(
                        unsafe { _mm_loadl_epi64(dst0.cast()) },
                        unsafe { _mm_loadl_epi64(dst1.cast()) },
                    );
                    let pixels = unsafe {
                        blend_16bpc_ssse3_obmc_8px(
                            a,
                            _mm_loadu_si128(tmp.as_ptr().add(y * w).cast()),
                            weights,
                        )
                    };
                    unsafe {
                        _mm_storel_epi64(dst0.cast(), pixels);
                        _mm_storel_epi64(dst1.cast(), _mm_srli_si128::<8>(pixels));
                    }
                }
            }
            8 => {
                assert_eq!(h & 1, 0);
                let weights = unsafe { _mm_loadu_si128(mask.cast()) };
                for y in (0..h).step_by(2) {
                    for row_idx in [y, y + 1] {
                        let dst = row(row_idx);
                        let pixels = unsafe {
                            blend_16bpc_ssse3_obmc_8px(
                                _mm_loadu_si128(dst.cast()),
                                _mm_loadu_si128(tmp.as_ptr().add(row_idx * w).cast()),
                                weights,
                            )
                        };
                        unsafe { _mm_storeu_si128(dst.cast(), pixels) };
                    }
                }
            }
            16 => {
                let weights_lo = unsafe { _mm_loadu_si128(mask.cast()) };
                let weights_hi = unsafe { _mm_loadl_epi64(mask.add(8).cast()) };
                for y in 0..h {
                    let dst = row(y);
                    let offset = y * w;
                    for (x, weights) in [(0, weights_lo), (8, weights_hi)] {
                        let pixels = unsafe {
                            blend_16bpc_ssse3_obmc_8px(
                                _mm_loadu_si128(dst.add(x).cast()),
                                _mm_loadu_si128(tmp.as_ptr().add(offset + x).cast()),
                                weights,
                            )
                        };
                        unsafe { _mm_storeu_si128(dst.add(x).cast(), pixels) };
                    }
                }
            }
            32 => {
                let weights0 = unsafe { _mm_loadu_si128(mask.cast()) };
                let weights1 = unsafe { _mm_loadu_si128(mask.add(8).cast()) };
                let weights2 = unsafe { _mm_loadu_si128(mask.add(16).cast()) };
                for y in 0..h {
                    let dst = row(y);
                    let offset = y * w;
                    for (x, weights) in [(0, weights0), (8, weights1), (16, weights2)] {
                        let pixels = unsafe {
                            blend_16bpc_ssse3_obmc_8px(
                                _mm_loadu_si128(dst.add(x).cast()),
                                _mm_loadu_si128(tmp.as_ptr().add(offset + x).cast()),
                                weights,
                            )
                        };
                        unsafe { _mm_storeu_si128(dst.add(x).cast(), pixels) };
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn blend_v_16bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        unsafe { blend_v_16bpc_ssse3_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    /// # Safety
    ///
    /// Has the horizontal OBMC `blend_h` memory contract at 16-bit pixel depth.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn blend_h_16bpc_ssse3_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
    ) {
        assert!(matches!(w, 2 | 4 | 8 | 16 | 32 | 64 | 128));
        assert!(matches!(h, 2 | 4 | 8 | 16 | 32));
        let out_h = h * 3 >> 2;
        let rows = out_h + usize::from(w <= 8 && out_h & 1 != 0);
        assert!(tmp.len() >= w * rows);
        let row = |y| unsafe {
            dst.cast::<u8>()
                .offset(y as isize * dst_stride)
                .cast::<u16>()
        };
        let mask = unsafe { OBMC_MASKS_16BPC.as_ptr().add(h) };
        match w {
            2 => {
                for y in (0..rows).step_by(2) {
                    let dst0 = row(y);
                    let dst1 = row(y + 1);
                    let weights = unsafe { _mm_loadu_si32(mask.add(y).cast()) };
                    let weights = _mm_unpacklo_epi16(weights, weights);
                    let a = _mm_unpacklo_epi32(
                        unsafe { _mm_loadu_si32(dst0.cast()) },
                        unsafe { _mm_loadu_si32(dst1.cast()) },
                    );
                    let pixels = unsafe {
                        blend_16bpc_ssse3_obmc_8px(
                            a,
                            _mm_loadl_epi64(tmp.as_ptr().add(y * w).cast()),
                            weights,
                        )
                    };
                    unsafe {
                        store_2_u16_sse2(dst0, pixels);
                        store_2_u16_sse2(dst1, _mm_srli_si128::<4>(pixels));
                    }
                }
            }
            4 => {
                let blend_shuf = unsafe { _mm_loadu_si128(BLEND_SHUF.as_ptr().cast()) };
                for y in (0..rows).step_by(2) {
                    let dst0 = row(y);
                    let dst1 = row(y + 1);
                    let weights = unsafe {
                        _mm_shuffle_epi8(_mm_loadu_si32(mask.add(y).cast()), blend_shuf)
                    };
                    let a = _mm_unpacklo_epi64(
                        unsafe { _mm_loadl_epi64(dst0.cast()) },
                        unsafe { _mm_loadl_epi64(dst1.cast()) },
                    );
                    let pixels = unsafe {
                        blend_16bpc_ssse3_obmc_8px(
                            a,
                            _mm_loadu_si128(tmp.as_ptr().add(y * w).cast()),
                            weights,
                        )
                    };
                    unsafe {
                        _mm_storel_epi64(dst0.cast(), pixels);
                        _mm_storel_epi64(dst1.cast(), _mm_srli_si128::<8>(pixels));
                    }
                }
            }
            8 => {
                let blend_shuf_lo = unsafe { _mm_loadl_epi64(BLEND_SHUF.as_ptr().cast()) };
                let blend_shuf_lo = _mm_unpacklo_epi64(blend_shuf_lo, blend_shuf_lo);
                let blend_shuf_hi = unsafe { _mm_loadl_epi64(BLEND_SHUF.as_ptr().add(8).cast()) };
                let blend_shuf_hi = _mm_unpacklo_epi64(blend_shuf_hi, blend_shuf_hi);
                for y in (0..rows).step_by(2) {
                    let dst0 = row(y);
                    let dst1 = row(y + 1);
                    let weights = unsafe { _mm_loadu_si32(mask.add(y).cast()) };
                    for (row_idx, dst, weights) in [
                        (y, dst0, _mm_shuffle_epi8(weights, blend_shuf_lo)),
                        (y + 1, dst1, _mm_shuffle_epi8(weights, blend_shuf_hi)),
                    ] {
                        let pixels = unsafe {
                            blend_16bpc_ssse3_obmc_8px(
                                _mm_loadu_si128(dst.cast()),
                                _mm_loadu_si128(tmp.as_ptr().add(row_idx * w).cast()),
                                weights,
                            )
                        };
                        unsafe { _mm_storeu_si128(dst.cast(), pixels) };
                    }
                }
            }
            16 | 32 | 64 | 128 => {
                let blend_shuf = unsafe { _mm_loadl_epi64(BLEND_SHUF.as_ptr().cast()) };
                let blend_shuf = _mm_unpacklo_epi64(blend_shuf, blend_shuf);
                for y in 0..out_h {
                    let dst = row(y);
                    let weights = unsafe {
                        _mm_shuffle_epi8(_mm_loadu_si32(mask.add(y).cast()), blend_shuf)
                    };
                    for x in (0..w).step_by(16) {
                        let offset = y * w + x;
                        for lane in [0, 8] {
                            let pixels = unsafe {
                                blend_16bpc_ssse3_obmc_8px(
                                    _mm_loadu_si128(dst.add(x + lane).cast()),
                                    _mm_loadu_si128(tmp.as_ptr().add(offset + lane).cast()),
                                    weights,
                                )
                            };
                            unsafe { _mm_storeu_si128(dst.add(x + lane).cast(), pixels) };
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn blend_h_16bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let w = w as usize;
        let h = h as usize;
        let out_h = h * 3 >> 2;
        let rows = out_h + usize::from(w <= 8 && out_h & 1 != 0);
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), w * rows) };
        unsafe { blend_h_16bpc_ssse3_inner(dst.cast(), dst_stride, tmp, w, h) };
    }

    #[target_feature(enable = "ssse3")]
    unsafe fn blend_8bpc_ssse3_pixels(dst: *mut u8, tmp: *const u8, mask: __m128i) {
        // SAFETY: the caller provides 16 readable destination and temporary bytes.
        let a = unsafe { _mm_loadu_si128(dst.cast::<__m128i>()) };
        // SAFETY: same bounds as the destination load.
        let b = unsafe { _mm_loadu_si128(tmp.cast::<__m128i>()) };
        let max_weight = _mm_set1_epi8(64);
        let round = _mm_set1_epi16(32);
        let weights = _mm_unpacklo_epi8(_mm_sub_epi8(max_weight, mask), mask);
        let weights_hi = _mm_unpackhi_epi8(_mm_sub_epi8(max_weight, mask), mask);
        let sums_lo = _mm_srli_epi16::<6>(_mm_adds_epu16(
            _mm_maddubs_epi16(_mm_unpacklo_epi8(a, b), weights),
            round,
        ));
        let sums_hi = _mm_srli_epi16::<6>(_mm_adds_epu16(
            _mm_maddubs_epi16(_mm_unpackhi_epi8(a, b), weights_hi),
            round,
        ));
        let pixels = _mm_packus_epi16(sums_lo, sums_hi);
        // SAFETY: the caller provides 16 writable destination bytes.
        unsafe { _mm_storeu_si128(dst.cast::<__m128i>(), pixels) };
    }

    /// # Safety
    ///
    /// Has the vertical OBMC `blend_v` memory contract at 8-bit pixel depth.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn blend_v_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp: &[u8],
        w: usize,
        h: usize,
    ) {
        let dst_w = w * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[w..];
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 16 <= dst_w {
                let offset = y * w + x;
                // SAFETY: x + 16 <= dst_w covers both vector inputs.
                let m = unsafe { _mm_loadu_si128(mask.as_ptr().add(x).cast::<__m128i>()) };
                // SAFETY: x + 16 <= dst_w <= w covers a complete vector group.
                unsafe { blend_8bpc_ssse3_pixels(dst.add(x), tmp.as_ptr().add(offset), m) };
                x += 16;
            }
            while x < dst_w {
                let weight = u32::from(mask[x]);
                // SAFETY: `x < dst_w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u8;
                // SAFETY: `x < dst_w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_v` DSP raw function pointer.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn blend_v_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_v_8bpc_ssse3_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    /// # Safety
    ///
    /// Has the horizontal OBMC `blend_h` memory contract at 8-bit pixel depth.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn blend_h_8bpc_ssse3_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp: &[u8],
        w: usize,
        h: usize,
    ) {
        let out_h = h * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[h..];
        for y in 0..out_h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let m = _mm_set1_epi8(mask[y] as i8);
            let mut x = 0;
            while x + 16 <= w {
                let offset = y * w + x;
                // SAFETY: x + 16 <= w covers a complete vector group.
                unsafe { blend_8bpc_ssse3_pixels(dst.add(x), tmp.as_ptr().add(offset), m) };
                x += 16;
            }
            while x < w {
                let weight = u32::from(mask[y]);
                // SAFETY: `x < w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u8;
                // SAFETY: `x < w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_h` DSP raw function pointer.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn blend_h_8bpc_ssse3(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let out_h = h as usize * 3 >> 2;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), w as usize * out_h) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_h_8bpc_ssse3_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn copy_bytes_sse2(dst: *mut u8, src: *const u8, len: usize) {
        let mut offset = 0;
        while offset + 16 <= len {
            // SAFETY: each iteration operates on the next in-bounds 16-byte chunk.
            let pixels = unsafe { _mm_loadu_si128(src.add(offset).cast::<__m128i>()) };
            // SAFETY: each iteration operates on the next in-bounds 16-byte chunk.
            unsafe { _mm_storeu_si128(dst.add(offset).cast::<__m128i>(), pixels) };
            offset += 16;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided ranges.
            unsafe { dst.add(offset).write(src.add(offset).read()) };
            offset += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn fill_bytes_sse2(dst: *mut u8, value: u8, len: usize) {
        let pixels = _mm_set1_epi8(value as i8);
        let mut offset = 0;
        while offset + 16 <= len {
            // SAFETY: each iteration operates on the next in-bounds 16-byte chunk.
            unsafe { _mm_storeu_si128(dst.add(offset).cast::<__m128i>(), pixels) };
            offset += 16;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided destination range.
            unsafe { dst.add(offset).write(value) };
            offset += 1;
        }
    }

    /// # Safety
    ///
    /// Has the same byte-level memory contract as the 8-bit `emu_edge` DSP
    /// function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn emu_edge_8bpc_sse2_inner(
        bw: usize,
        bh: usize,
        iw: usize,
        ih: usize,
        x: isize,
        y: isize,
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
    ) {
        let ref_x = x.clamp(0, iw as isize - 1);
        let ref_y = y.clamp(0, ih as isize - 1);
        // SAFETY: the DSP contract guarantees this reference position is valid.
        let src = unsafe { src.offset(ref_y * src_stride + ref_x) };
        let left_ext = (-x).clamp(0, bw as isize - 1) as usize;
        let right_ext = (x + bw as isize - iw as isize).clamp(0, bw as isize - 1) as usize;
        let top_ext = (-y).clamp(0, bh as isize - 1) as usize;
        let bottom_ext = (y + bh as isize - ih as isize).clamp(0, bh as isize - 1) as usize;
        let center_w = bw - left_ext - right_ext;
        let center_h = bh - top_ext - bottom_ext;

        for row in 0..center_h {
            // SAFETY: all row origins are valid under the DSP contract.
            let dst_row = unsafe { dst.offset((top_ext + row) as isize * dst_stride) };
            // SAFETY: `row < center_h` selects one visible source row.
            let src_row = unsafe { src.offset(row as isize * src_stride) };
            // SAFETY: the visible center is in-bounds in both rows.
            unsafe { copy_bytes_sse2(dst_row.add(left_ext), src_row, center_w) };
            if left_ext != 0 {
                // SAFETY: the copied center has at least one byte.
                let value = unsafe { dst_row.add(left_ext).read() };
                // SAFETY: the left extension lies in this destination row.
                unsafe { fill_bytes_sse2(dst_row, value, left_ext) };
            }
            if right_ext != 0 {
                // SAFETY: the copied center has at least one byte.
                let value = unsafe { dst_row.add(left_ext + center_w - 1).read() };
                // SAFETY: the right extension lies in this destination row.
                unsafe { fill_bytes_sse2(dst_row.add(left_ext + center_w), value, right_ext) };
            }
        }

        // SAFETY: `center_h > 0` by the edge-emulation contract.
        let first_row = unsafe { dst.offset(top_ext as isize * dst_stride) };
        for row in 0..top_ext {
            // SAFETY: both rows are within the caller-provided destination buffer.
            unsafe { copy_bytes_sse2(dst.offset(row as isize * dst_stride), first_row, bw) };
        }
        // SAFETY: `center_h > 0` and this identifies its final row.
        let last_row = unsafe { dst.offset((top_ext + center_h - 1) as isize * dst_stride) };
        for row in 0..bottom_ext {
            // SAFETY: both rows are within the caller-provided destination buffer.
            unsafe {
                copy_bytes_sse2(
                    dst.offset((top_ext + center_h + row) as isize * dst_stride),
                    last_row,
                    bw,
                )
            };
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `emu_edge` DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn emu_edge_8bpc_sse2(
        bw: isize,
        bh: isize,
        iw: isize,
        ih: isize,
        x: isize,
        y: isize,
        dst: *mut [DynPixel; EMU_EDGE_LEN],
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        _src: *const FFISafe<Rav1dPictureDataComponent>,
    ) {
        assert!(bw > 0 && bh > 0 && iw > 0 && ih > 0);
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            emu_edge_8bpc_sse2_inner(
                bw as usize,
                bh as usize,
                iw as usize,
                ih as usize,
                x,
                y,
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
            )
        };
    }

    #[target_feature(enable = "sse2")]
    unsafe fn copy_u16_sse2(dst: *mut u16, src: *const u16, len: usize) {
        let mut offset = 0;
        while offset + 8 <= len {
            // SAFETY: each iteration operates on the next in-bounds eight-pixel chunk.
            let pixels = unsafe { _mm_loadu_si128(src.add(offset).cast::<__m128i>()) };
            // SAFETY: each iteration operates on the next in-bounds eight-pixel chunk.
            unsafe { _mm_storeu_si128(dst.add(offset).cast::<__m128i>(), pixels) };
            offset += 8;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided ranges.
            unsafe { dst.add(offset).write(src.add(offset).read()) };
            offset += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn fill_u16_sse2(dst: *mut u16, value: u16, len: usize) {
        let pixels = _mm_set1_epi16(value as i16);
        let mut offset = 0;
        while offset + 8 <= len {
            // SAFETY: each iteration operates on the next in-bounds eight-pixel chunk.
            unsafe { _mm_storeu_si128(dst.add(offset).cast::<__m128i>(), pixels) };
            offset += 8;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided destination range.
            unsafe { dst.add(offset).write(value) };
            offset += 1;
        }
    }

    /// # Safety
    ///
    /// Has the same pixel-level memory contract as the 16-bit `emu_edge` DSP
    /// function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn emu_edge_16bpc_sse2_inner(
        bw: usize,
        bh: usize,
        iw: usize,
        ih: usize,
        x: isize,
        y: isize,
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
    ) {
        let ref_x = x.clamp(0, iw as isize - 1);
        let ref_y = y.clamp(0, ih as isize - 1);
        // SAFETY: strides are expressed in bytes by the raw DSP interface.
        let src = unsafe {
            src.cast::<u8>()
                .offset(ref_y * src_stride)
                .cast::<u16>()
                .add(ref_x as usize)
        };
        let left_ext = (-x).clamp(0, bw as isize - 1) as usize;
        let right_ext = (x + bw as isize - iw as isize).clamp(0, bw as isize - 1) as usize;
        let top_ext = (-y).clamp(0, bh as isize - 1) as usize;
        let bottom_ext = (y + bh as isize - ih as isize).clamp(0, bh as isize - 1) as usize;
        let center_w = bw - left_ext - right_ext;
        let center_h = bh - top_ext - bottom_ext;

        for row in 0..center_h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset((top_ext + row) as isize * dst_stride)
                    .cast::<u16>()
            };
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let src_row = unsafe {
                src.cast::<u8>()
                    .offset(row as isize * src_stride)
                    .cast::<u16>()
            };
            // SAFETY: the visible center is in-bounds in both rows.
            unsafe { copy_u16_sse2(dst_row.add(left_ext), src_row, center_w) };
            if left_ext != 0 {
                // SAFETY: the copied center has at least one pixel.
                let value = unsafe { dst_row.add(left_ext).read() };
                // SAFETY: the left extension lies in this destination row.
                unsafe { fill_u16_sse2(dst_row, value, left_ext) };
            }
            if right_ext != 0 {
                // SAFETY: the copied center has at least one pixel.
                let value = unsafe { dst_row.add(left_ext + center_w - 1).read() };
                // SAFETY: the right extension lies in this destination row.
                unsafe { fill_u16_sse2(dst_row.add(left_ext + center_w), value, right_ext) };
            }
        }

        // SAFETY: `center_h > 0` by the edge-emulation contract.
        let first_row = unsafe {
            dst.cast::<u8>()
                .offset(top_ext as isize * dst_stride)
                .cast::<u16>()
        };
        for row in 0..top_ext {
            // SAFETY: both rows lie within the caller-provided destination buffer.
            unsafe {
                copy_u16_sse2(
                    dst.cast::<u8>()
                        .offset(row as isize * dst_stride)
                        .cast::<u16>(),
                    first_row,
                    bw,
                )
            };
        }
        // SAFETY: `center_h > 0` and this identifies its final row.
        let last_row = unsafe {
            dst.cast::<u8>()
                .offset((top_ext + center_h - 1) as isize * dst_stride)
                .cast::<u16>()
        };
        for row in 0..bottom_ext {
            // SAFETY: both rows lie within the caller-provided destination buffer.
            unsafe {
                copy_u16_sse2(
                    dst.cast::<u8>()
                        .offset((top_ext + center_h + row) as isize * dst_stride)
                        .cast::<u16>(),
                    last_row,
                    bw,
                )
            };
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `emu_edge` DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe extern "C" fn emu_edge_16bpc_sse2(
        bw: isize,
        bh: isize,
        iw: isize,
        ih: isize,
        x: isize,
        y: isize,
        dst: *mut [DynPixel; EMU_EDGE_LEN],
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        _src: *const FFISafe<Rav1dPictureDataComponent>,
    ) {
        assert!(bw > 0 && bh > 0 && iw > 0 && ih > 0);
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            emu_edge_16bpc_sse2_inner(
                bw as usize,
                bh as usize,
                iw as usize,
                ih as usize,
                x,
                y,
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
            )
        };
    }

    #[cfg(test)]
    mod tests {
        use super::super::{resize, resize_rust};
        use super::*;
        use crate::include::common::bitdepth::BitDepth8;

        fn reference_8tap_8bpc(
            src: &[u8],
            src_stride: usize,
            src_base: usize,
            w: usize,
            h: usize,
            mx: usize,
            my: usize,
            filter: Filter2d,
        ) -> (Vec<u8>, Vec<i16>) {
            let dot = |row: isize, x: isize, taps: &[i8; 8]| {
                (0..8)
                    .map(|k| {
                        i32::from(taps[k])
                            * i32::from(
                                src[(src_base as isize + row * src_stride as isize + x + k as isize)
                                    as usize],
                            )
                    })
                    .sum::<i32>()
            };
            let (h_filter, v_filter) = filter.hv();
            let fh = get_filter(mx, w, h_filter);
            let fv = get_filter(my, h, v_filter);
            let mut put = vec![0; w * h];
            let mut prep = vec![0; w * h];
            if let (Some(fh), Some(fv)) = (fh, fv) {
                let mut mid = vec![0i16; (h + 7) * w];
                for y in 0..h + 7 {
                    for x in 0..w {
                        mid[y * w + x] =
                            ((dot(y as isize - 3, x as isize - 3, fh) + 2) >> 2) as i16;
                    }
                }
                for y in 0..h {
                    for x in 0..w {
                        let value = (0..8)
                            .map(|k| i32::from(fv[k]) * i32::from(mid[(y + k) * w + x]))
                            .sum::<i32>();
                        put[y * w + x] = clip_u8((value + 128) >> 8);
                        prep[y * w + x] = ((value + 32) >> 6) as i16 - 8192;
                    }
                }
            } else if let Some(fh) = fh {
                for y in 0..h {
                    for x in 0..w {
                        let value = dot(y as isize, x as isize - 3, fh);
                        put[y * w + x] = clip_u8((value + 34) >> 6);
                        prep[y * w + x] = ((value + 2) >> 2) as i16 - 8192;
                    }
                }
            } else if let Some(fv) = fv {
                for y in 0..h {
                    for x in 0..w {
                        let value = (0..8)
                            .map(|k| {
                                i32::from(fv[k])
                                    * i32::from(
                                        src[(src_base as isize
                                            + (y as isize + k as isize - 3) * src_stride as isize
                                            + x as isize)
                                            as usize],
                                    )
                            })
                            .sum::<i32>();
                        put[y * w + x] = clip_u8((value + 32) >> 6);
                        prep[y * w + x] = ((value + 2) >> 2) as i16 - 8192;
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let value = src[src_base + y * src_stride + x];
                        put[y * w + x] = value;
                        prep[y * w + x] = (i16::from(value) << 4) - 8192;
                    }
                }
            }
            (put, prep)
        }

        #[test]
        fn unscaled_8tap_8bpc_ssse3_matches_scalar_formula() {
            const PAD: usize = 4;
            for (w, h) in [(2, 8), (4, 4), (8, 2), (16, 4), (32, 8), (64, 8), (128, 8)] {
                let src_stride = w + PAD * 2 + 16;
                let dst_stride = w + 8;
                let src = (0..src_stride * (h + PAD * 2))
                    .map(|i| (i * 37 % 256) as u8)
                    .collect::<Vec<_>>();
                let src_base = PAD * src_stride + PAD;
                for filter in [
                    Filter2d::Regular8Tap,
                    Filter2d::RegularSmooth8Tap,
                    Filter2d::RegularSharp8Tap,
                    Filter2d::SharpRegular8Tap,
                    Filter2d::SharpSmooth8Tap,
                    Filter2d::Sharp8Tap,
                    Filter2d::SmoothRegular8Tap,
                    Filter2d::Smooth8Tap,
                    Filter2d::SmoothSharp8Tap,
                ] {
                    for (mx, my) in [(0, 0), (1, 0), (0, 15), (5, 11)] {
                        let (put_expected, prep_expected) =
                            reference_8tap_8bpc(&src, src_stride, src_base, w, h, mx, my, filter);
                        let mut put_got = vec![0xa5; dst_stride * h];
                        let mut prep_got = vec![0xa5a5u16 as i16; w * h];
                        // SAFETY: `src_base` leaves the three-pixel/row 8-tap padding required by MC.
                        unsafe {
                            put_8tap_8bpc_ssse3_inner(
                                put_got.as_mut_ptr(),
                                dst_stride as isize,
                                src.as_ptr().add(src_base),
                                src_stride as isize,
                                w,
                                h,
                                mx,
                                my,
                                filter,
                            );
                            prep_8tap_8bpc_ssse3_inner(
                                prep_got.as_mut_ptr(),
                                src.as_ptr().add(src_base),
                                src_stride as isize,
                                w,
                                h,
                                mx,
                                my,
                                filter,
                            );
                        }
                        for y in 0..h {
                            assert_eq!(
                                &put_got[y * dst_stride..][..w],
                                &put_expected[y * w..][..w],
                                "put w={w}, h={h}, filter={}, mx={mx}, my={my}",
                                filter as usize,
                            );
                        }
                        assert_eq!(
                            prep_got, prep_expected,
                            "prep w={w}, h={h}, filter={}, mx={mx}, my={my}",
                            filter as usize,
                        );
                    }
                }
            }
        }

        fn reference_8tap_16bpc(
            src: &[u16],
            src_stride: usize,
            src_base: usize,
            w: usize,
            h: usize,
            mx: usize,
            my: usize,
            bitdepth_max: u16,
            filter: Filter2d,
        ) -> (Vec<u16>, Vec<i16>) {
            let ib = if bitdepth_max == 1023 { 4 } else { 2 };
            let dot = |row: isize, x: isize, taps: &[i8; 8]| {
                (0..8)
                    .map(|k| {
                        i32::from(taps[k])
                            * i32::from(
                                src[(src_base as isize + row * src_stride as isize + x + k as isize)
                                    as usize],
                            )
                    })
                    .sum::<i32>()
            };
            let (h_filter, v_filter) = filter.hv();
            let fh = get_filter(mx, w, h_filter);
            let fv = get_filter(my, h, v_filter);
            let mut put = vec![0; w * h];
            let mut prep = vec![0; w * h];
            if let (Some(fh), Some(fv)) = (fh, fv) {
                let mut mid = vec![0i16; (h + 7) * w];
                for y in 0..h + 7 {
                    for x in 0..w {
                        mid[y * w + x] =
                            round_8tap_h(dot(y as isize - 3, x as isize - 3, fh), ib) as i16;
                    }
                }
                for y in 0..h {
                    for x in 0..w {
                        let value = (0..8)
                            .map(|k| i32::from(fv[k]) * i32::from(mid[(y + k) * w + x]))
                            .sum::<i32>();
                        put[y * w + x] =
                            clip_u16((value + (1 << (6 + ib - 1))) >> (6 + ib), bitdepth_max);
                        prep[y * w + x] = ((value + 32) >> 6) as i16 - 8192;
                    }
                }
            } else if let Some(fh) = fh {
                let round = 32 + (1 << (6 - ib - 1));
                for y in 0..h {
                    for x in 0..w {
                        let value = dot(y as isize, x as isize - 3, fh);
                        put[y * w + x] = clip_u16((value + round) >> 6, bitdepth_max);
                        prep[y * w + x] = round_8tap_h(value, ib) as i16 - 8192;
                    }
                }
            } else if let Some(fv) = fv {
                for y in 0..h {
                    for x in 0..w {
                        let value = (0..8)
                            .map(|k| {
                                i32::from(fv[k])
                                    * i32::from(
                                        src[(src_base as isize
                                            + (y as isize + k as isize - 3) * src_stride as isize
                                            + x as isize)
                                            as usize],
                                    )
                            })
                            .sum::<i32>();
                        put[y * w + x] = clip_u16((value + 32) >> 6, bitdepth_max);
                        prep[y * w + x] = round_8tap_h(value, ib) as i16 - 8192;
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let value = src[src_base + y * src_stride + x];
                        put[y * w + x] = value;
                        prep[y * w + x] = ((value as i16) << ib) - 8192;
                    }
                }
            }
            (put, prep)
        }

        #[test]
        fn unscaled_8tap_16bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 32;
            const DST_STRIDE: usize = 20;
            const W: usize = 8;
            const H: usize = 8;
            const PAD: usize = 4;
            let src_base = PAD * SRC_STRIDE + PAD;
            for bitdepth_max in [1023u16, 4095] {
                let src = (0..SRC_STRIDE * (H + PAD * 2))
                    .map(|i| (i * 977 % (usize::from(bitdepth_max) + 1)) as u16)
                    .collect::<Vec<_>>();
                for filter in [
                    Filter2d::Regular8Tap,
                    Filter2d::RegularSmooth8Tap,
                    Filter2d::RegularSharp8Tap,
                    Filter2d::SharpRegular8Tap,
                    Filter2d::SharpSmooth8Tap,
                    Filter2d::Sharp8Tap,
                    Filter2d::SmoothRegular8Tap,
                    Filter2d::Smooth8Tap,
                    Filter2d::SmoothSharp8Tap,
                ] {
                    for (mx, my) in [(0, 0), (5, 0), (0, 11), (5, 11)] {
                        let (put_expected, prep_expected) = reference_8tap_16bpc(
                            &src,
                            SRC_STRIDE,
                            src_base,
                            W,
                            H,
                            mx,
                            my,
                            bitdepth_max,
                            filter,
                        );
                        let mut put_got = vec![0xa5a5; DST_STRIDE * H];
                        let mut prep_got = vec![0xa5a5u16 as i16; W * H];
                        // SAFETY: `src_base` leaves the three-pixel/row 8-tap padding required by MC.
                        unsafe {
                            put_8tap_16bpc_ssse3_inner(
                                put_got.as_mut_ptr(),
                                (DST_STRIDE * size_of::<u16>()) as isize,
                                src.as_ptr().add(src_base),
                                (SRC_STRIDE * size_of::<u16>()) as isize,
                                W,
                                H,
                                mx,
                                my,
                                bitdepth_max,
                                filter,
                            );
                            prep_8tap_16bpc_ssse3_inner(
                                prep_got.as_mut_ptr(),
                                src.as_ptr().add(src_base),
                                (SRC_STRIDE * size_of::<u16>()) as isize,
                                W,
                                H,
                                mx,
                                my,
                                bitdepth_max,
                                filter,
                            );
                        }
                        for y in 0..H {
                            assert_eq!(
                                &put_got[y * DST_STRIDE..][..W],
                                &put_expected[y * W..][..W],
                                "put bitdepth_max={bitdepth_max}, filter={}, mx={mx}, my={my}",
                                filter as usize,
                            );
                        }
                        assert_eq!(
                            prep_got, prep_expected,
                            "prep bitdepth_max={bitdepth_max}, filter={}, mx={mx}, my={my}",
                            filter as usize,
                        );
                    }
                }
            }
        }

        #[test]
        fn warp_16bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 32;
            const DST_STRIDE: usize = 12;
            const TMP_STRIDE: usize = 11;
            const ABCD: [i16; 4] = [99, -57, 73, 51];
            for bitdepth_max in [1023u16, 4095] {
                let src = (0..SRC_STRIDE * 15)
                    .map(|i| (i * 977 % (usize::from(bitdepth_max) + 1)) as u16)
                    .collect::<Vec<_>>();
                let mut mid = [[0i16; 8]; 15];
                for y in 0..15 {
                    let row_mx = y as i32 * i32::from(ABCD[1]);
                    for x in 0..8 {
                        let filter = warp_filter(row_mx + x as i32 * i32::from(ABCD[0]));
                        let sum = (0..8)
                            .map(|tap| i32::from(src[y * SRC_STRIDE + x + tap]) * i32::from(filter[tap]))
                            .sum::<i32>();
                        mid[y][x] = if bitdepth_max == 1023 {
                            ((sum + 4) >> 3) as i16
                        } else {
                            ((sum + 16) >> 5) as i16
                        };
                    }
                }
                let mut expected_dst = vec![0xa5a5; DST_STRIDE * 8];
                let mut expected_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
                for y in 0..8 {
                    let row_my = y as i32 * i32::from(ABCD[3]);
                    for x in 0..8 {
                        let filter = warp_filter(row_my + x as i32 * i32::from(ABCD[2]));
                        let sum = (0..8)
                            .map(|tap| i32::from(mid[y + tap][x]) * i32::from(filter[tap]))
                            .sum::<i32>();
                        expected_dst[y * DST_STRIDE + x] = if bitdepth_max == 1023 {
                            clip_u16((sum + 1024) >> 11, bitdepth_max)
                        } else {
                            clip_u16((sum + 256) >> 9, bitdepth_max)
                        };
                        expected_tmp[y * TMP_STRIDE + x] = ((sum + 64) >> 7) as i16 - 8192;
                    }
                }
                let mut got_dst = vec![0xa5a5; DST_STRIDE * 8];
                let mut got_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
                // SAFETY: source has three-pixel padding on every side of the 8x8 warp block.
                unsafe {
                    warp_affine_8x8_16bpc_ssse3_inner(
                        got_dst.as_mut_ptr(),
                        (DST_STRIDE * size_of::<u16>()) as isize,
                        src.as_ptr().add(3 * SRC_STRIDE + 3),
                        (SRC_STRIDE * size_of::<u16>()) as isize,
                        &ABCD,
                        0,
                        0,
                        bitdepth_max,
                    );
                    warp_affine_8x8t_16bpc_ssse3_inner(
                        got_tmp.as_mut_ptr(),
                        TMP_STRIDE,
                        src.as_ptr().add(3 * SRC_STRIDE + 3),
                        (SRC_STRIDE * size_of::<u16>()) as isize,
                        &ABCD,
                        0,
                        0,
                        bitdepth_max,
                    );
                }
                assert_eq!(got_dst, expected_dst, "bitdepth_max={bitdepth_max}");
                assert_eq!(got_tmp, expected_tmp, "bitdepth_max={bitdepth_max}");
            }
        }

        #[test]
        fn warp_8bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 32;
            const DST_STRIDE: usize = 12;
            const TMP_STRIDE: usize = 11;
            const ABCD: [i16; 4] = [99, -57, 73, 51];
            let src = (0..SRC_STRIDE * 15)
                .map(|i| ((i * 53 + 37) & 255) as u8)
                .collect::<Vec<_>>();
            let mut mid = [[0i16; 8]; 15];
            for y in 0..15 {
                let row_mx = y as i32 * i32::from(ABCD[1]);
                for x in 0..8 {
                    let filter = warp_filter(row_mx + x as i32 * i32::from(ABCD[0]));
                    let sum = (0..8)
                        .map(|tap| i32::from(src[y * SRC_STRIDE + x + tap]) * i32::from(filter[tap]))
                        .sum::<i32>();
                    mid[y][x] = ((sum + 4) >> 3) as i16;
                }
            }
            let mut expected_dst = vec![0xa5; DST_STRIDE * 8];
            let mut expected_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
            for y in 0..8 {
                let row_my = y as i32 * i32::from(ABCD[3]);
                for x in 0..8 {
                    let filter = warp_filter(row_my + x as i32 * i32::from(ABCD[2]));
                    let sum = (0..8)
                        .map(|tap| i32::from(mid[y + tap][x]) * i32::from(filter[tap]))
                        .sum::<i32>();
                    expected_dst[y * DST_STRIDE + x] = clip_u8((sum + 1024) >> 11);
                    expected_tmp[y * TMP_STRIDE + x] = ((sum + 64) >> 7) as i16 - 8192;
                }
            }
            let mut got_dst = vec![0xa5; DST_STRIDE * 8];
            let mut got_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
            // SAFETY: source has three-pixel padding on every side of the 8x8 warp block.
            unsafe {
                warp_affine_8x8_8bpc_ssse3_inner(
                    got_dst.as_mut_ptr(),
                    DST_STRIDE as isize,
                    src.as_ptr().add(3 * SRC_STRIDE + 3),
                    SRC_STRIDE as isize,
                    &ABCD,
                    0,
                    0,
                );
                warp_affine_8x8t_8bpc_ssse3_inner(
                    got_tmp.as_mut_ptr(),
                    TMP_STRIDE,
                    src.as_ptr().add(3 * SRC_STRIDE + 3),
                    SRC_STRIDE as isize,
                    &ABCD,
                    0,
                    0,
                );
            }
            assert_eq!(got_dst, expected_dst);
            assert_eq!(got_tmp, expected_tmp);
        }

        #[test]
        fn resize_dot_8_sse2_matches_scalar_formula() {
            let samples = [3i16, 17, 29, 43, 71, 97, 131, 191];
            for filter in dav1d_resize_filter.0 {
                // SAFETY: The local source array contains exactly eight i16 samples.
                let got = unsafe {
                    let samples = _mm_loadu_si128(samples.as_ptr().cast::<__m128i>());
                    dot_8_i16_sse2(samples, &filter)
                };
                let expected = samples
                    .into_iter()
                    .zip(filter)
                    .map(|(sample, coefficient)| i32::from(sample) * i32::from(coefficient))
                    .sum::<i32>();
                assert_eq!(got, expected, "filter={filter:?}");
            }
        }

        #[test]
        fn resize_sse2_matches_scalar() {
            #[repr(align(64))]
            struct Aligned([u8; 64]);

            let mut src_pixels = Aligned(core::array::from_fn(|i| (i * 37 + 11) as u8));
            let mut scalar_pixels = Aligned(core::array::from_fn(|i| (i * 19 + 23) as u8));
            let mut simd_pixels = Aligned(scalar_pixels.0);
            let src = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut src_pixels.0, 32);
            let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 32);
            let simd = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd_pixels.0, 32);
            let bd = BitDepth8::new(());
            let src = src.with_offset::<BitDepth8>();
            let scalar_dst = WithOffset::pic(scalar.with_offset::<BitDepth8>());
            let simd_dst = WithOffset::pic(simd.with_offset::<BitDepth8>());

            resize_rust(scalar_dst, src, 19, 2, 16, 17_531, 7_319, bd);
            resize::Fn::new(resize_sse2_erased::<BitDepth8>)
                .call(simd_dst, src, 19, 2, 16, 17_531, 7_319, bd);

            assert_eq!(scalar_pixels.0, simd_pixels.0);
        }

        #[test]
        fn scaled_bilin_8bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 192;
            const DST_STRIDE: usize = 160;
            const H: usize = 8;
            for w in [2, 4, 8, 16, 32, 64, 128] {
                for (mx, my, dx, dy) in [
                    (0, 0, 1024, 1024),
                    (37, 499, 1056, 960),
                    (1023, 1023, 1, 1),
                    (960, 64, 97, 2048),
                ] {
                    let tmp_h = ((H - 1) * dy + my >> 10) + 8;
                    let src = (0..SRC_STRIDE * (tmp_h + 6))
                        .map(|i| (i * 37 % 256) as u8)
                        .collect::<Vec<_>>();
                    let src_base = 3 * SRC_STRIDE + 3;
                    let mut mid = vec![0i16; tmp_h * w];
                    for y in 0..tmp_h {
                        let mut imx = mx;
                        let mut ioff = 0usize;
                        for x in 0..w {
                            let a = i32::from(src[(y + 3) * SRC_STRIDE + ioff + 3]);
                            let b = i32::from(src[(y + 3) * SRC_STRIDE + ioff + 4]);
                            mid[y * w + x] = (16 * a + ((imx >> 6) as i32) * (b - a)) as i16;
                            imx += dx;
                            ioff += imx >> 10;
                            imx &= 0x3ff;
                        }
                    }
                    let mut put_expected = vec![0; w * H];
                    let mut prep_expected = vec![0; w * H];
                    let mut current_my = my;
                    let mut row = 0usize;
                    for y in 0..H {
                        for x in 0..w {
                            let a = i32::from(mid[row * w + x]);
                            let b = i32::from(mid[(row + 1) * w + x]);
                            let value = 16 * a + ((current_my >> 6) as i32) * (b - a);
                            put_expected[y * w + x] = clip_u8((value + 128) >> 8);
                            prep_expected[y * w + x] = ((value + 8) >> 4) as i16 - 8192;
                        }
                        current_my += dy;
                        row += current_my >> 10;
                        current_my &= 0x3ff;
                    }
                    let mut put_got = vec![0xa5; DST_STRIDE * H];
                    let mut prep_got = vec![0xa5a5u16 as i16; w * H];
                    // SAFETY: source has the original three-pixel/row 8-tap padding.
                    unsafe {
                        put_bilin_scaled_8bpc_ssse3_inner(
                            put_got.as_mut_ptr(),
                            DST_STRIDE as isize,
                            src.as_ptr().add(src_base),
                            SRC_STRIDE as isize,
                            w,
                            H,
                            mx,
                            my,
                            dx,
                            dy,
                        );
                        prep_bilin_scaled_8bpc_ssse3_inner(
                            prep_got.as_mut_ptr(),
                            src.as_ptr().add(src_base),
                            SRC_STRIDE as isize,
                            w,
                            H,
                            mx,
                            my,
                            dx,
                            dy,
                        );
                    }
                    for y in 0..H {
                        assert_eq!(&put_got[y * DST_STRIDE..][..w], &put_expected[y * w..][..w]);
                    }
                    assert_eq!(prep_got, prep_expected);
                }
            }
        }

        #[test]
        fn scaled_8tap_8bpc_ssse3_matches_packed_assembly_formula() {
            const SRC_STRIDE: usize = 192;
            const DST_STRIDE: usize = 160;
            const H: usize = 8;
            let sat_i16 = |value: i32| value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            for w in [2, 4, 8, 16, 32, 64, 128] {
                for filter in [
                    Filter2d::Regular8Tap,
                    Filter2d::RegularSmooth8Tap,
                    Filter2d::RegularSharp8Tap,
                    Filter2d::SharpRegular8Tap,
                    Filter2d::SharpSmooth8Tap,
                    Filter2d::Sharp8Tap,
                    Filter2d::SmoothRegular8Tap,
                    Filter2d::Smooth8Tap,
                    Filter2d::SmoothSharp8Tap,
                ] {
                    for (mx, my, dx, dy) in [
                        (0, 0, 1024, 1024),
                        (37, 499, 1056, 960),
                        (1023, 1023, 1, 1),
                        (960, 64, 97, 2048),
                    ] {
                        let tmp_h = ((H - 1) * dy + my >> 10) + 8;
                        let src = (0..SRC_STRIDE * (tmp_h + 6))
                            .map(|i| (i * 37 % 256) as u8)
                            .collect::<Vec<_>>();
                        let mut mid = vec![0i16; tmp_h * w];
                        let (mut imx, mut ioff) = (mx, 0usize);
                        for x in 0..w {
                            let filter = scaled_8tap_filter(imx >> 6, w, filter.h());
                            for y in 0..tmp_h {
                                let pairs = core::array::from_fn::<_, 4, _>(|pair| {
                                    sat_i16(
                                        i32::from(src[y * SRC_STRIDE + ioff + pair * 2])
                                            * i32::from(filter[pair * 2])
                                            + i32::from(src[y * SRC_STRIDE + ioff + pair * 2 + 1])
                                                * i32::from(filter[pair * 2 + 1]),
                                    )
                                });
                                // `pmaddubsw; phaddw; phaddw; pmulhrsw pw_8192`.
                                let sum = pairs[0]
                                    .wrapping_add(pairs[1])
                                    .wrapping_add(pairs[2].wrapping_add(pairs[3]));
                                mid[y * w + x] = ((i32::from(sum) + 2) >> 2) as i16;
                            }
                            imx += dx;
                            ioff += imx >> 10;
                            imx &= 0x3ff;
                        }

                        let mut put_expected = vec![0; w * H];
                        let mut prep_expected = vec![0; w * H];
                        let (mut current_my, mut row) = (my, 0usize);
                        for y in 0..H {
                            let filter = scaled_8tap_filter(current_my >> 6, H, filter.v());
                            for x in 0..w {
                                let sum = (0..4)
                                    .map(|pair| {
                                        i32::from(mid[(row + pair * 2) * w + x])
                                            * i32::from(filter[pair * 2])
                                            + i32::from(mid[(row + pair * 2 + 1) * w + x])
                                                * i32::from(filter[pair * 2 + 1])
                                    })
                                    .sum::<i32>();
                                put_expected[y * w + x] = clip_u8(
                                    i32::from(sat_i16((sum + 512) >> 10)),
                                );
                                prep_expected[y * w + x] = sat_i16((sum + 32) >> 6).wrapping_sub(8192);
                            }
                            current_my += dy;
                            row += current_my >> 10;
                            current_my &= 0x3ff;
                        }

                        let src_base = 3 * SRC_STRIDE + 3;
                        let mut put_got = vec![0xa5; DST_STRIDE * H];
                        let mut prep_got = vec![0xa5a5u16 as i16; w * H];
                        // SAFETY: source has the three-pixel/row 8-tap padding and every scaled row.
                        unsafe {
                            put_8tap_scaled_8bpc_ssse3_inner(
                                put_got.as_mut_ptr(),
                                DST_STRIDE as isize,
                                src.as_ptr().add(src_base),
                                SRC_STRIDE as isize,
                                w,
                                H,
                                mx,
                                my,
                                dx,
                                dy,
                                filter,
                            );
                            prep_8tap_scaled_8bpc_ssse3_inner(
                                prep_got.as_mut_ptr(),
                                src.as_ptr().add(src_base),
                                SRC_STRIDE as isize,
                                w,
                                H,
                                mx,
                                my,
                                dx,
                                dy,
                                filter,
                            );
                        }
                        for y in 0..H {
                            assert_eq!(
                                &put_got[y * DST_STRIDE..][..w],
                                &put_expected[y * w..][..w],
                                "put w={w}, filter={}, mx={mx}, my={my}, dx={dx}, dy={dy}",
                                filter as usize,
                            );
                        }
                        assert_eq!(
                            prep_got,
                            prep_expected,
                            "prep w={w}, filter={}, mx={mx}, my={my}, dx={dx}, dy={dy}",
                            filter as usize,
                        );
                    }
                }
            }
        }

        #[test]
        fn scaled_8tap_16bpc_ssse3_matches_packed_assembly_formula() {
            const SRC_STRIDE: usize = 192;
            const DST_STRIDE: usize = 160;
            const H: usize = 8;
            let sat_i16 = |value: i32| value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            for bitdepth_max in [1023u16, 4095] {
                for w in [2, 4, 8, 16, 32, 64, 128] {
                    for filter in [
                        Filter2d::Regular8Tap,
                        Filter2d::RegularSmooth8Tap,
                        Filter2d::RegularSharp8Tap,
                        Filter2d::SharpRegular8Tap,
                        Filter2d::SharpSmooth8Tap,
                        Filter2d::Sharp8Tap,
                        Filter2d::SmoothRegular8Tap,
                        Filter2d::Smooth8Tap,
                        Filter2d::SmoothSharp8Tap,
                    ] {
                        for (mx, my, dx, dy) in [
                            (0, 0, 1024, 1024),
                            (37, 499, 1056, 960),
                            (1023, 1023, 1, 1),
                            (960, 64, 97, 2048),
                        ] {
                            let tmp_h = ((H - 1) * dy + my >> 10) + 8;
                            let src = (0..SRC_STRIDE * (tmp_h + 6))
                                .map(|i| (i * 977 % (usize::from(bitdepth_max) + 1)) as u16)
                                .collect::<Vec<_>>();
                            let mut mid = vec![0i16; tmp_h * w];
                            let (mut imx, mut ioff) = (mx, 0usize);
                            for x in 0..w {
                                let filter = scaled_8tap_filter(imx >> 6, w, filter.h());
                                for y in 0..tmp_h {
                                    let sum = (0..4)
                                        .map(|pair| {
                                            i32::from(src[y * SRC_STRIDE + ioff + pair * 2])
                                                * i32::from(filter[pair * 2])
                                                + i32::from(src[y * SRC_STRIDE + ioff + pair * 2 + 1])
                                                    * i32::from(filter[pair * 2 + 1])
                                        })
                                        .sum::<i32>();
                                    // `pmaddwd; phaddd; phaddd; paddd hround; psrad; packssdw`.
                                    mid[y * w + x] = if bitdepth_max == 1023 {
                                        sat_i16((sum + 2) >> 2)
                                    } else {
                                        sat_i16((sum + 8) >> 4)
                                    };
                                }
                                imx += dx;
                                ioff += imx >> 10;
                                imx &= 0x3ff;
                            }

                            let mut put_expected = vec![0u16; w * H];
                            let mut prep_expected = vec![0i16; w * H];
                            let (mut current_my, mut row) = (my, 0usize);
                            for y in 0..H {
                                let filter = scaled_8tap_filter(current_my >> 6, H, filter.v());
                                for x in 0..w {
                                    let sum = (0..4)
                                        .map(|pair| {
                                            i32::from(mid[(row + pair * 2) * w + x])
                                                * i32::from(filter[pair * 2])
                                                + i32::from(mid[(row + pair * 2 + 1) * w + x])
                                                    * i32::from(filter[pair * 2 + 1])
                                        })
                                        .sum::<i32>();
                                    let value = if bitdepth_max == 1023 {
                                        (sum + 512) >> 10
                                    } else {
                                        (sum + 128) >> 8
                                    };
                                    put_expected[y * w + x] = value.clamp(0, i32::from(bitdepth_max)) as u16;
                                    prep_expected[y * w + x] = sat_i16((sum - 524_256) >> 6);
                                }
                                current_my += dy;
                                row += current_my >> 10;
                                current_my &= 0x3ff;
                            }

                            let src_base = 3 * SRC_STRIDE + 3;
                            let mut put_got = vec![0xa5a5u16; DST_STRIDE * H];
                            let mut prep_got = vec![0xa5a5u16 as i16; w * H];
                            // SAFETY: source has the three-pixel/row 8-tap padding and every scaled row.
                            unsafe {
                                put_8tap_scaled_16bpc_ssse3_inner(
                                    put_got.as_mut_ptr(),
                                    (DST_STRIDE * size_of::<u16>()) as isize,
                                    src.as_ptr().add(src_base),
                                    (SRC_STRIDE * size_of::<u16>()) as isize,
                                    w,
                                    H,
                                    mx,
                                    my,
                                    dx,
                                    dy,
                                    bitdepth_max,
                                    filter,
                                );
                                prep_8tap_scaled_16bpc_ssse3_inner(
                                    prep_got.as_mut_ptr(),
                                    src.as_ptr().add(src_base),
                                    (SRC_STRIDE * size_of::<u16>()) as isize,
                                    w,
                                    H,
                                    mx,
                                    my,
                                    dx,
                                    dy,
                                    bitdepth_max,
                                    filter,
                                );
                            }
                            for y in 0..H {
                                assert_eq!(
                                    &put_got[y * DST_STRIDE..][..w],
                                    &put_expected[y * w..][..w],
                                    "put max={bitdepth_max}, w={w}, filter={}, mx={mx}, my={my}, dx={dx}, dy={dy}",
                                    filter as usize,
                                );
                            }
                            assert_eq!(
                                prep_got,
                                prep_expected,
                                "prep max={bitdepth_max}, w={w}, filter={}, mx={mx}, my={my}, dx={dx}, dy={dy}",
                                filter as usize,
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn scaled_bilin_16bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 192;
            const DST_STRIDE: usize = 160;
            const H: usize = 8;
            for w in [2, 4, 8, 16, 32, 64, 128] {
                for bitdepth_max in [1023u16, 4095] {
                    for (mx, my, dx, dy) in [
                        (0, 0, 1024, 1024),
                        (37, 499, 1056, 960),
                        (1023, 1023, 1, 1),
                        (960, 64, 97, 2048),
                    ] {
                    let tmp_h = ((H - 1) * dy + my >> 10) + 8;
                    let src = (0..SRC_STRIDE * (tmp_h + 6))
                        .map(|i| (i * 977 % (usize::from(bitdepth_max) + 1)) as u16)
                        .collect::<Vec<_>>();
                    let src_base = 3 * SRC_STRIDE + 3;
                    let mut mid = vec![0i16; tmp_h * w];
                    for y in 0..tmp_h {
                        let mut imx = mx;
                        let mut ioff = 0usize;
                        for x in 0..w {
                            let filter = scaled_bilin_filter(imx >> 6);
                            let sum = (0..8)
                                .map(|k| {
                                    i32::from(filter[k])
                                        * i32::from(src[y * SRC_STRIDE + ioff + k])
                                })
                                .sum::<i32>();
                            mid[y * w + x] = if bitdepth_max == 1023 {
                                ((sum + 2) >> 2) as i16
                            } else {
                                ((sum + 8) >> 4) as i16
                            };
                            imx += dx;
                            ioff += imx >> 10;
                            imx &= 0x3ff;
                        }
                    }
                    let mut put_expected = vec![0; w * H];
                    let mut prep_expected = vec![0; w * H];
                    let mut current_my = my;
                    let mut row = 0usize;
                    for y in 0..H {
                        let filter = scaled_bilin_filter(current_my >> 6);
                        for x in 0..w {
                            let sum = (0..8)
                                .map(|k| i32::from(filter[k]) * i32::from(mid[(row + k) * w + x]))
                                .sum::<i32>();
                            put_expected[y * w + x] = clip_u16(
                                if bitdepth_max == 1023 {
                                    (sum + 512) >> 10
                                } else {
                                    (sum + 128) >> 8
                                },
                                bitdepth_max,
                            );
                            prep_expected[y * w + x] = ((sum - 524_256) >> 6) as i16;
                        }
                        current_my += dy;
                        row += current_my >> 10;
                        current_my &= 0x3ff;
                    }
                    let mut put_got = vec![0xa5a5; DST_STRIDE * H];
                    let mut prep_got = vec![0xa5a5u16 as i16; w * H];
                    // SAFETY: source has the original three-pixel/row 8-tap padding.
                    unsafe {
                        put_bilin_scaled_16bpc_ssse3_inner(
                            put_got.as_mut_ptr(),
                            (DST_STRIDE * size_of::<u16>()) as isize,
                            src.as_ptr().add(src_base),
                            (SRC_STRIDE * size_of::<u16>()) as isize,
                            w,
                            H,
                            mx,
                            my,
                            dx,
                            dy,
                            bitdepth_max,
                        );
                        prep_bilin_scaled_16bpc_ssse3_inner(
                            prep_got.as_mut_ptr(),
                            src.as_ptr().add(src_base),
                            (SRC_STRIDE * size_of::<u16>()) as isize,
                            w,
                            H,
                            mx,
                            my,
                            dx,
                            dy,
                            bitdepth_max,
                        );
                    }
                    for y in 0..H {
                        assert_eq!(&put_got[y * DST_STRIDE..][..w], &put_expected[y * w..][..w]);
                    }
                    assert_eq!(prep_got, prep_expected);
                }
                }
            }
        }

        #[test]
        fn avg_8bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 80;
            const W: usize = 52;
            const H: usize = 60;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 97 % 14_345) as i32 - 5_132) as i16;
                tmp2[i] = ((i * 43 % 14_345) as i32 - 5_132) as i16;
            }
            let mut got = vec![0xa5; STRIDE * H];
            let mut expected = got.clone();
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    expected[y * STRIDE + x] =
                        ((i32::from(tmp1[i]) + i32::from(tmp2[i]) + 16) >> 5).clamp(0, 255) as u8;
                }
            }
            // SAFETY: `got` has H rows of at least W bytes at the given stride.
            unsafe { avg_8bpc_sse2_inner(got.as_mut_ptr(), STRIDE as isize, &tmp1, &tmp2, W, H) };
            assert_eq!(got, expected);
        }

        #[test]
        fn put_bilin_8bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 144;
            const DST_STRIDE: usize = 160;
            const H: usize = 8;
            let src = (0..SRC_STRIDE * (H + 1))
                .map(|i| (i * 97) as u8)
                .collect::<Vec<_>>();
            for w in [2, 4, 8, 16, 32, 64, 128] {
                for (mx, my) in [(0i16, 0i16), (5, 0), (0, 11), (5, 11)] {
                    let mut got = vec![0xa5; DST_STRIDE * H];
                    let mut expected = got.clone();
                    for y in 0..H {
                        for x in 0..w {
                            let a = i32::from(src[y * SRC_STRIDE + x]);
                            let b = i32::from(src[y * SRC_STRIDE + x + 1]);
                            let c = i32::from(src[(y + 1) * SRC_STRIDE + x]);
                            let d = i32::from(src[(y + 1) * SRC_STRIDE + x + 1]);
                            expected[y * DST_STRIDE + x] = if mx != 0 && my != 0 {
                                let top = 16 * a + i32::from(mx) * (b - a);
                                let bottom = 16 * c + i32::from(mx) * (d - c);
                                ((16 * top + i32::from(my) * (bottom - top) + 128) >> 8) as u8
                            } else if mx != 0 {
                                ((16 * a + i32::from(mx) * (b - a) + 8) >> 4) as u8
                            } else if my != 0 {
                                ((16 * a + i32::from(my) * (c - a) + 8) >> 4) as u8
                            } else {
                                a as u8
                            };
                        }
                    }
                    // SAFETY: test rows provide the exact width-specific bilinear load contract.
                    unsafe {
                        put_bilin_8bpc_ssse3_inner(
                            got.as_mut_ptr(),
                            DST_STRIDE as isize,
                            src.as_ptr(),
                            SRC_STRIDE as isize,
                            w,
                            H,
                            mx,
                            my,
                        )
                    };
                    for y in 0..H {
                        let row = y * DST_STRIDE;
                        assert_eq!(
                            &got[row..row + w],
                            &expected[row..row + w],
                            "{w}x{H}, y={y}, mx={mx}, my={my}",
                        );
                    }
                }
            }
        }

        #[test]
        fn prep_bilin_8bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 144;
            const H: usize = 8;
            let src = (0..SRC_STRIDE * (H + 1))
                .map(|i| (i * 97) as u8)
                .collect::<Vec<_>>();
            for w in [4, 8, 16, 32, 64, 128] {
                for (mx, my) in [(0i16, 0i16), (5, 0), (0, 11), (5, 11)] {
                    let mut got = vec![0xa5a5u16 as i16; w * H];
                    let mut expected = got.clone();
                    for y in 0..H {
                        for x in 0..w {
                            let a = i32::from(src[y * SRC_STRIDE + x]);
                            let b = i32::from(src[y * SRC_STRIDE + x + 1]);
                            let c = i32::from(src[(y + 1) * SRC_STRIDE + x]);
                            let d = i32::from(src[(y + 1) * SRC_STRIDE + x + 1]);
                            expected[y * w + x] = if mx != 0 && my != 0 {
                                let top = 16 * a + i32::from(mx) * (b - a);
                                let bottom = 16 * c + i32::from(mx) * (d - c);
                                (top + ((i32::from(my) * (bottom - top) + 8) >> 4)) as i16
                            } else if mx != 0 {
                                (16 * a + i32::from(mx) * (b - a)) as i16
                            } else if my != 0 {
                                (16 * a + i32::from(my) * (c - a)) as i16
                            } else {
                                (a << 4) as i16
                            };
                        }
                    }
                    // SAFETY: test rows provide the original width-specific load contract.
                    unsafe {
                        prep_bilin_8bpc_ssse3_inner(
                            got.as_mut_ptr(),
                            src.as_ptr(),
                            SRC_STRIDE as isize,
                            w,
                            H,
                            mx,
                            my,
                        )
                    };
                    assert_eq!(got, expected, "{w}x{H}, mx={mx}, my={my}");
                }
            }
        }

        #[test]
        fn put_bilin_16bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 144;
            const DST_STRIDE: usize = 160;
            const H: usize = 8;
            for bitdepth_max in [1023u16, 4095] {
                let src = (0..SRC_STRIDE * (H + 1))
                    .map(|i| (i * 977 % (usize::from(bitdepth_max) + 1)) as u16)
                    .collect::<Vec<_>>();
                let ib = if bitdepth_max == 1023 { 4 } else { 2 };
                for w in [2, 4, 8, 16, 32, 64, 128] {
                    for (mx, my) in [(0i16, 0i16), (5, 0), (0, 11), (5, 11)] {
                        let mut got = vec![0xa5a5; DST_STRIDE * H];
                        let mut expected = got.clone();
                        for y in 0..H {
                            for x in 0..w {
                            let a = i32::from(src[y * SRC_STRIDE + x]);
                            let b = i32::from(src[y * SRC_STRIDE + x + 1]);
                            let c = i32::from(src[(y + 1) * SRC_STRIDE + x]);
                            let d = i32::from(src[(y + 1) * SRC_STRIDE + x + 1]);
                                expected[y * DST_STRIDE + x] = if mx != 0 && my != 0 {
                                let top = 16 * a + i32::from(mx) * (b - a);
                                let bottom = 16 * c + i32::from(mx) * (d - c);
                                let (top, bottom, round, shift) = if ib == 4 {
                                    (top, bottom, 128, 8)
                                } else {
                                    ((top + 2) >> 2, (bottom + 2) >> 2, 32, 6)
                                };
                                ((16 * top + i32::from(my) * (bottom - top) + round) >> shift)
                                    as u16
                            } else if mx != 0 {
                                let sum = 16 * a + i32::from(mx) * (b - a);
                                let mid = if ib == 4 { sum } else { (sum + 2) >> 2 };
                                ((mid + if ib == 4 { 8 } else { 2 }) >> ib) as u16
                            } else if my != 0 {
                                ((16 * a + i32::from(my) * (c - a) + 8) >> 4) as u16
                            } else {
                                a as u16
                                };
                            }
                        }
                        // SAFETY: test rows provide the exact width-specific bilinear contract.
                        unsafe {
                            put_bilin_16bpc_ssse3_inner(
                                got.as_mut_ptr(),
                                (DST_STRIDE * size_of::<u16>()) as isize,
                                src.as_ptr(),
                                (SRC_STRIDE * size_of::<u16>()) as isize,
                                w,
                                H,
                                mx,
                                my,
                                bitdepth_max,
                            )
                        };
                        assert_eq!(
                            got, expected,
                            "{w}x{H}, bitdepth_max={bitdepth_max}, mx={mx}, my={my}"
                        );
                    }
                }
            }
        }

        #[test]
        fn prep_bilin_16bpc_ssse3_matches_scalar_formula() {
            const SRC_STRIDE: usize = 160;
            const H: usize = 8;
            for w in [4, 8, 16, 32, 64, 128] {
                for bitdepth_max in [1023u16, 4095] {
                    let src = (0..SRC_STRIDE * (H + 1))
                        .map(|i| (i * 977 % (usize::from(bitdepth_max) + 1)) as u16)
                        .collect::<Vec<_>>();
                    let ib = if bitdepth_max == 1023 { 4 } else { 2 };
                    for (mx, my) in [(0i16, 0i16), (5, 0), (0, 11), (5, 11)] {
                        let mut got = vec![0xa5a5u16 as i16; w * H];
                        let mut expected = got.clone();
                        for y in 0..H {
                            for x in 0..w {
                                let a = i32::from(src[y * SRC_STRIDE + x]);
                                let b = i32::from(src[y * SRC_STRIDE + x + 1]);
                                let c = i32::from(src[(y + 1) * SRC_STRIDE + x]);
                                let d = i32::from(src[(y + 1) * SRC_STRIDE + x + 1]);
                                let value = if mx != 0 && my != 0 {
                                    let top = 16 * a + i32::from(mx) * (b - a);
                                    let bottom = 16 * c + i32::from(mx) * (d - c);
                                    let (top, bottom) = if ib == 4 {
                                        (top, bottom)
                                    } else {
                                        ((top + 2) >> 2, (bottom + 2) >> 2)
                                    };
                                    (16 * top + i32::from(my) * (bottom - top) + 8) >> 4
                                } else if mx != 0 {
                                    let sum = 16 * a + i32::from(mx) * (b - a);
                                    if ib == 4 {
                                        sum
                                    } else {
                                        (sum + 2) >> 2
                                    }
                                } else if my != 0 {
                                    let sum = 16 * a + i32::from(my) * (c - a);
                                    if ib == 4 {
                                        sum
                                    } else {
                                        (sum + 2) >> 2
                                    }
                                } else {
                                    a << ib
                                };
                                expected[y * w + x] = value as i16 - 8192;
                            }
                        }
                        // SAFETY: test rows provide the bilinear source and temporary contracts.
                        unsafe {
                            prep_bilin_16bpc_ssse3_inner(
                                got.as_mut_ptr(),
                                src.as_ptr(),
                                (SRC_STRIDE * size_of::<u16>()) as isize,
                                w,
                                H,
                                mx,
                                my,
                                bitdepth_max,
                            )
                        };
                        assert_eq!(
                            got, expected,
                            "{w}x{H}, bitdepth_max={bitdepth_max}, mx={mx}, my={my}"
                        );
                    }
                }
            }
        }

        #[test]
        fn avg_16bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 80;
            const W: usize = 52;
            const H: usize = 60;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
                tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
            }
            for bitdepth_max in [1023u16, 4095] {
                let mut got = vec![0xa5a5; STRIDE * H];
                let mut expected = got.clone();
                let (round, shift) = if bitdepth_max == 1023 {
                    (16_400, 5)
                } else {
                    (16_388, 3)
                };
                for y in 0..H {
                    for x in 0..W {
                        let i = y * W + x;
                        expected[y * STRIDE + x] =
                            ((i32::from(tmp1[i]) + i32::from(tmp2[i]) + round) >> shift)
                                .clamp(0, i32::from(bitdepth_max))
                                as u16;
                    }
                }
                // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
                unsafe {
                    avg_16bpc_sse2_inner(
                        got.as_mut_ptr(),
                        (STRIDE * size_of::<u16>()) as isize,
                        &tmp1,
                        &tmp2,
                        W,
                        H,
                        bitdepth_max,
                    )
                };
                assert_eq!(got, expected, "bitdepth_max={bitdepth_max}");
            }
        }

        #[test]
        fn w_avg_16bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 24;
            const W: usize = 12;
            const H: usize = 8;
            const WEIGHT: i16 = 5;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
                tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
            }
            for bitdepth_max in [1023u16, 4095] {
                let mut got = vec![0xa5a5; STRIDE * H];
                let mut expected = got.clone();
                let (round, shift) = if bitdepth_max == 1023 {
                    (131_200, 8)
                } else {
                    (131_104, 6)
                };
                for y in 0..H {
                    for x in 0..W {
                        let i = y * W + x;
                        expected[y * STRIDE + x] = ((i32::from(tmp1[i]) * i32::from(WEIGHT)
                            + i32::from(tmp2[i]) * i32::from(16 - WEIGHT)
                            + round)
                            >> shift)
                            .clamp(0, i32::from(bitdepth_max))
                            as u16;
                    }
                }
                // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
                unsafe {
                    w_avg_16bpc_sse2_inner(
                        got.as_mut_ptr(),
                        (STRIDE * size_of::<u16>()) as isize,
                        &tmp1,
                        &tmp2,
                        W,
                        H,
                        WEIGHT,
                        bitdepth_max,
                    )
                };
                assert_eq!(got, expected, "bitdepth_max={bitdepth_max}");
            }
        }

        #[test]
        fn mask_16bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 24;
            const W: usize = 12;
            const H: usize = 8;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            let mut mask = vec![0u8; W * H];
            for i in 0..W * H {
                tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
                tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
                mask[i] = (i * 29 % 65) as u8;
            }
            for bitdepth_max in [1023u16, 4095] {
                let mut got = vec![0xa5a5; STRIDE * H];
                let mut expected = got.clone();
                let (round, shift) = if bitdepth_max == 1023 {
                    (524_800, 10)
                } else {
                    (524_416, 8)
                };
                for y in 0..H {
                    for x in 0..W {
                        let i = y * W + x;
                        let weight = i32::from(mask[i]);
                        expected[y * STRIDE + x] = ((i32::from(tmp1[i]) * weight
                            + i32::from(tmp2[i]) * (64 - weight)
                            + round)
                            >> shift)
                            .clamp(0, i32::from(bitdepth_max))
                            as u16;
                    }
                }
                // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
                unsafe {
                    mask_16bpc_sse2_inner(
                        got.as_mut_ptr(),
                        (STRIDE * size_of::<u16>()) as isize,
                        &tmp1,
                        &tmp2,
                        W,
                        H,
                        &mask,
                        bitdepth_max,
                    )
                };
                assert_eq!(got, expected, "bitdepth_max={bitdepth_max}");
            }
        }

        #[test]
        fn w_avg_8bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 80;
            const W: usize = 52;
            const H: usize = 60;
            const WEIGHT: i16 = 11;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 97 % 14_345) as i32 - 5_132) as i16;
                tmp2[i] = ((i * 43 % 14_345) as i32 - 5_132) as i16;
            }
            let mut got = vec![0xa5; STRIDE * H];
            let mut expected = got.clone();
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    expected[y * STRIDE + x] = ((i32::from(tmp1[i]) * i32::from(WEIGHT)
                        + i32::from(tmp2[i]) * i32::from(16 - WEIGHT)
                        + 128)
                        >> 8)
                        .clamp(0, 255) as u8;
                }
            }
            // SAFETY: `got` has H rows of at least W bytes at the given stride.
            unsafe {
                w_avg_8bpc_sse2_inner(
                    got.as_mut_ptr(),
                    STRIDE as isize,
                    &tmp1,
                    &tmp2,
                    W,
                    H,
                    WEIGHT,
                )
            };
            assert_eq!(got, expected);
        }

        #[test]
        fn mask_8bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 80;
            const W: usize = 52;
            const H: usize = 60;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 97 % 14_345) as i32 - 5_132) as i16;
                tmp2[i] = ((i * 43 % 14_345) as i32 - 5_132) as i16;
            }
            let mask = (0..W * H).map(|i| (i * 29 % 65) as u8).collect::<Vec<_>>();
            let mut got = vec![0xa5; STRIDE * H];
            let mut expected = got.clone();
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    let weight = i32::from(mask[i]);
                    expected[y * STRIDE + x] =
                        ((i32::from(tmp1[i]) * weight + i32::from(tmp2[i]) * (64 - weight) + 512)
                            >> 10)
                            .clamp(0, 255) as u8;
                }
            }
            // SAFETY: `got` has H rows of at least W bytes at the given stride.
            unsafe {
                mask_8bpc_sse2_inner(got.as_mut_ptr(), STRIDE as isize, &tmp1, &tmp2, W, H, &mask)
            };
            assert_eq!(got, expected);
        }

        fn w_mask_expected<const SS_HOR: bool, const SS_VER: bool>(
            tmp1: &[i16],
            tmp2: &[i16],
            w: usize,
            h: usize,
            stride: usize,
            sign: u8,
        ) -> (Vec<u8>, Vec<u8>) {
            let mut dst = vec![0xa5; stride * h];
            let mut mask = vec![0xa5; (w >> SS_HOR as usize) * (h >> SS_VER as usize)];
            for y in 0..h {
                let mut x = 0;
                while x < w {
                    let offset = y * w + x;
                    let m = w_mask_weight(tmp1[offset], tmp2[offset]);
                    dst[y * stride + x] = ((i32::from(tmp1[offset]) * i32::from(m)
                        + i32::from(tmp2[offset]) * i32::from(64 - m)
                        + 512)
                        >> 10)
                        .clamp(0, 255) as u8;
                    if SS_HOR {
                        let n = w_mask_weight(tmp1[offset + 1], tmp2[offset + 1]);
                        dst[y * stride + x + 1] = ((i32::from(tmp1[offset + 1]) * i32::from(n)
                            + i32::from(tmp2[offset + 1]) * i32::from(64 - n)
                            + 512)
                            >> 10)
                            .clamp(0, 255) as u8;
                        let index = (y >> SS_VER as usize) * (w >> 1) + (x >> 1);
                        mask[index] = if SS_VER {
                            if y & 1 == 0 {
                                m + n
                            } else {
                                ((u16::from(m + n + 2 - sign) + u16::from(mask[index])) >> 2) as u8
                            }
                        } else {
                            (m + n + 1 - sign) >> 1
                        };
                        x += 2;
                    } else {
                        mask[y * w + x] = m;
                        x += 1;
                    }
                }
            }
            (dst, mask)
        }

        fn test_w_mask<const SS_HOR: bool, const SS_VER: bool>() {
            const STRIDE: usize = 20;
            const W: usize = 12;
            const H: usize = 8;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 251 % 14_345) as i32 - 5_132) as i16;
                tmp2[i] = ((i * 79 % 14_345) as i32 - 5_132) as i16;
            }
            for sign in 0..=1 {
                let mut got_dst = vec![0xa5; STRIDE * H];
                let mut got_mask = [0xa5; SEG_MASK_LEN];
                let (expected_dst, expected_mask) =
                    w_mask_expected::<SS_HOR, SS_VER>(&tmp1, &tmp2, W, H, STRIDE, sign);
                // SAFETY: test buffers provide H rows of W writable bytes and enough mask entries.
                unsafe {
                    w_mask_8bpc_sse2_inner::<SS_HOR, SS_VER>(
                        got_dst.as_mut_ptr(),
                        STRIDE as isize,
                        &tmp1,
                        &tmp2,
                        W,
                        H,
                        got_mask.as_mut_ptr(),
                        sign,
                    )
                };
                assert_eq!(got_dst, expected_dst);
                assert_eq!(
                    &got_mask[..expected_mask.len()],
                    expected_mask.as_slice(),
                    "sign={sign}"
                );
            }
        }

        #[test]
        fn w_mask_444_8bpc_sse2_matches_scalar_formula() {
            test_w_mask::<false, false>();
        }

        #[test]
        fn w_mask_422_8bpc_sse2_matches_scalar_formula() {
            test_w_mask::<true, false>();
        }

        #[test]
        fn w_mask_420_8bpc_sse2_matches_scalar_formula() {
            test_w_mask::<true, true>();
        }

        fn test_w_mask_16<const SS_HOR: bool, const SS_VER: bool>() {
            const STRIDE: usize = 20;
            const W: usize = 12;
            const H: usize = 8;
            let mut tmp1 = [0i16; COMPINTER_LEN];
            let mut tmp2 = [0i16; COMPINTER_LEN];
            for i in 0..W * H {
                tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
                tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
            }
            for bitdepth_max in [1023u16, 4095] {
                let (round, shift) = if bitdepth_max == 1023 {
                    (524_800, 10)
                } else {
                    (524_416, 8)
                };
                for sign in 0..=1 {
                    let mut got_dst = vec![0xa5a5; STRIDE * H];
                    let mut expected_dst = got_dst.clone();
                    let mut got_mask = [0xa5; SEG_MASK_LEN];
                    let mut expected_mask =
                        vec![0xa5; (W >> SS_HOR as usize) * (H >> SS_VER as usize)];
                    for y in 0..H {
                        let mut x = 0;
                        while x < W {
                            let offset = y * W + x;
                            let m = w_mask_16bpc_weight(tmp1[offset], tmp2[offset]);
                            expected_dst[y * STRIDE + x] = ((i32::from(tmp1[offset])
                                * i32::from(m)
                                + i32::from(tmp2[offset]) * i32::from(64 - m)
                                + round)
                                >> shift)
                                .clamp(0, i32::from(bitdepth_max))
                                as u16;
                            if SS_HOR {
                                let n = w_mask_16bpc_weight(tmp1[offset + 1], tmp2[offset + 1]);
                                expected_dst[y * STRIDE + x + 1] = ((i32::from(tmp1[offset + 1])
                                    * i32::from(n)
                                    + i32::from(tmp2[offset + 1]) * i32::from(64 - n)
                                    + round)
                                    >> shift)
                                    .clamp(0, i32::from(bitdepth_max))
                                    as u16;
                                let index = (y >> SS_VER as usize) * (W >> 1) + (x >> 1);
                                expected_mask[index] = if SS_VER {
                                    if y & 1 == 0 {
                                        m + n
                                    } else {
                                        ((u16::from(m + n + 2 - sign)
                                            + u16::from(expected_mask[index]))
                                            >> 2) as u8
                                    }
                                } else {
                                    (m + n + 1 - sign) >> 1
                                };
                                x += 2;
                            } else {
                                expected_mask[y * W + x] = m;
                                x += 1;
                            }
                        }
                    }
                    // SAFETY: test buffers provide H rows of W writable u16 pixels and enough mask entries.
                    unsafe {
                        w_mask_16bpc_sse2_inner::<SS_HOR, SS_VER>(
                            got_dst.as_mut_ptr(),
                            (STRIDE * size_of::<u16>()) as isize,
                            &tmp1,
                            &tmp2,
                            W,
                            H,
                            got_mask.as_mut_ptr(),
                            sign,
                            bitdepth_max,
                        )
                    };
                    assert_eq!(
                        got_dst, expected_dst,
                        "bitdepth_max={bitdepth_max}, sign={sign}"
                    );
                    assert_eq!(
                        &got_mask[..expected_mask.len()],
                        expected_mask.as_slice(),
                        "bitdepth_max={bitdepth_max}, sign={sign}"
                    );
                }
            }
        }

        #[test]
        fn w_mask_444_16bpc_sse2_matches_scalar_formula() {
            test_w_mask_16::<false, false>();
        }

        #[test]
        fn w_mask_422_16bpc_sse2_matches_scalar_formula() {
            test_w_mask_16::<true, false>();
        }

        #[test]
        fn w_mask_420_16bpc_sse2_matches_scalar_formula() {
            test_w_mask_16::<true, true>();
        }

        #[test]
        fn blend_8bpc_ssse3_matches_scalar_formula() {
            const STRIDE: usize = 32;
            const W: usize = 20;
            const H: usize = 4;
            let tmp = (0..W * H).map(|i| (i * 97) as u8).collect::<Vec<_>>();
            let mask = (0..W * H).map(|i| (i * 29 % 65) as u8).collect::<Vec<_>>();
            let mut got = (0..STRIDE * H).map(|i| (i * 43) as u8).collect::<Vec<_>>();
            let mut expected = got.clone();
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    let m = u32::from(mask[i]);
                    expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                        + u32::from(tmp[i]) * m
                        + 32)
                        >> 6) as u8;
                }
            }
            // SAFETY: `got` has H rows of at least W bytes at the given stride.
            unsafe { blend_8bpc_ssse3_inner(got.as_mut_ptr(), STRIDE as isize, &tmp, W, H, &mask) };
            assert_eq!(got, expected);
        }

        #[test]
        fn blend_16bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 24;
            const W: usize = 12;
            const H: usize = 8;
            let tmp = (0..W * H).map(|i| (i * 977) as u16).collect::<Vec<_>>();
            let mask = (0..W * H).map(|i| (i * 29 % 65) as u8).collect::<Vec<_>>();
            let mut got = (0..STRIDE * H)
                .map(|i| (i * 379) as u16)
                .collect::<Vec<_>>();
            let mut expected = got.clone();
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    let weight = u32::from(mask[i]);
                    expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x])
                        * (64 - weight)
                        + u32::from(tmp[i]) * weight
                        + 32)
                        >> 6) as u16;
                }
            }
            // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
            unsafe {
                blend_16bpc_sse2_inner(
                    got.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    &tmp,
                    W,
                    H,
                    &mask,
                )
            };
            assert_eq!(got, expected);
        }

        #[test]
        fn blend_v_16bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 32;
            const W: usize = 16;
            const H: usize = 8;
            const DST_W: usize = W * 3 / 4;
            let tmp = (0..W * H).map(|i| (i * 977) as u16).collect::<Vec<_>>();
            let mut got = (0..STRIDE * H)
                .map(|i| (i * 379) as u16)
                .collect::<Vec<_>>();
            let mut expected = got.clone();
            let mask = &dav1d_obmc_masks.0[W..];
            for y in 0..H {
                for x in 0..DST_W {
                    let weight = u32::from(mask[x]);
                    expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x])
                        * (64 - weight)
                        + u32::from(tmp[y * W + x]) * weight
                        + 32)
                        >> 6) as u16;
                }
            }
            // SAFETY: `got` has H rows of DST_W writable u16 pixels at the byte stride.
            unsafe {
                blend_v_16bpc_sse2_inner(
                    got.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    &tmp,
                    W,
                    H,
                )
            };
            assert_eq!(got, expected);
        }

        #[test]
        fn blend_h_16bpc_sse2_matches_scalar_formula() {
            const STRIDE: usize = 32;
            const W: usize = 16;
            const H: usize = 8;
            const OUT_H: usize = H * 3 / 4;
            let tmp = (0..W * OUT_H).map(|i| (i * 977) as u16).collect::<Vec<_>>();
            let mut got = (0..STRIDE * OUT_H)
                .map(|i| (i * 379) as u16)
                .collect::<Vec<_>>();
            let mut expected = got.clone();
            let mask = &dav1d_obmc_masks.0[H..];
            for y in 0..OUT_H {
                let weight = u32::from(mask[y]);
                for x in 0..W {
                    expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x])
                        * (64 - weight)
                        + u32::from(tmp[y * W + x]) * weight
                        + 32)
                        >> 6) as u16;
                }
            }
            // SAFETY: `got` has OUT_H rows of W writable u16 pixels at the byte stride.
            unsafe {
                blend_h_16bpc_sse2_inner(
                    got.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    &tmp,
                    W,
                    H,
                )
            };
            assert_eq!(got, expected);
        }

        #[test]
        fn blend_v_8bpc_ssse3_matches_scalar_formula() {
            const STRIDE: usize = 32;
            const W: usize = 32;
            const H: usize = 8;
            const DST_W: usize = W * 3 / 4;
            let tmp = (0..W * H).map(|i| (i * 97) as u8).collect::<Vec<_>>();
            let mut got = (0..STRIDE * H).map(|i| (i * 43) as u8).collect::<Vec<_>>();
            let mut expected = got.clone();
            let mask = &dav1d_obmc_masks.0[W..];
            for y in 0..H {
                for x in 0..DST_W {
                    let m = u32::from(mask[x]);
                    expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                        + u32::from(tmp[y * W + x]) * m
                        + 32)
                        >> 6) as u8;
                }
            }
            // SAFETY: `got` has H rows of DST_W writable bytes at the given stride.
            unsafe { blend_v_8bpc_ssse3_inner(got.as_mut_ptr(), STRIDE as isize, &tmp, W, H) };
            assert_eq!(got, expected);
        }

        #[test]
        fn blend_h_8bpc_ssse3_matches_scalar_formula() {
            const STRIDE: usize = 32;
            const W: usize = 32;
            const H: usize = 8;
            const OUT_H: usize = H * 3 / 4;
            let tmp = (0..W * OUT_H).map(|i| (i * 97) as u8).collect::<Vec<_>>();
            let mut got = (0..STRIDE * OUT_H)
                .map(|i| (i * 43) as u8)
                .collect::<Vec<_>>();
            let mut expected = got.clone();
            let mask = &dav1d_obmc_masks.0[H..];
            for y in 0..OUT_H {
                let m = u32::from(mask[y]);
                for x in 0..W {
                    expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                        + u32::from(tmp[y * W + x]) * m
                        + 32)
                        >> 6) as u8;
                }
            }
            // SAFETY: `got` has OUT_H rows of W writable bytes at the given stride.
            unsafe { blend_h_8bpc_ssse3_inner(got.as_mut_ptr(), STRIDE as isize, &tmp, W, H) };
            assert_eq!(got, expected);
        }

        #[test]
        fn emu_edge_8bpc_sse2_matches_clamped_source() {
            const SRC_STRIDE: usize = 24;
            const DST_STRIDE: usize = 32;
            const IW: usize = 19;
            const IH: usize = 11;
            const BW: usize = 23;
            const BH: usize = 15;
            let src = (0..SRC_STRIDE * IH)
                .map(|i| (i * 97) as u8)
                .collect::<Vec<_>>();
            for (x, y) in [(-5, -4), (6, 3)] {
                let mut got = vec![0xa5; DST_STRIDE * BH];
                let mut expected = got.clone();
                for row in 0..BH {
                    for col in 0..BW {
                        let src_y = (y + row as isize).clamp(0, IH as isize - 1) as usize;
                        let src_x = (x + col as isize).clamp(0, IW as isize - 1) as usize;
                        expected[row * DST_STRIDE + col] = src[src_y * SRC_STRIDE + src_x];
                    }
                }
                // SAFETY: all dimensions and strides describe the allocated test buffers.
                unsafe {
                    emu_edge_8bpc_sse2_inner(
                        BW,
                        BH,
                        IW,
                        IH,
                        x,
                        y,
                        got.as_mut_ptr(),
                        DST_STRIDE as isize,
                        src.as_ptr(),
                        SRC_STRIDE as isize,
                    )
                };
                assert_eq!(got, expected);
            }
        }

        #[test]
        fn emu_edge_16bpc_sse2_matches_clamped_source() {
            const SRC_STRIDE: usize = 24;
            const DST_STRIDE: usize = 32;
            const IW: usize = 19;
            const IH: usize = 11;
            const BW: usize = 23;
            const BH: usize = 15;
            let src = (0..SRC_STRIDE * IH)
                .map(|i| (i * 977) as u16)
                .collect::<Vec<_>>();
            for (x, y) in [(-5, -4), (6, 3)] {
                let mut got = vec![0xa5a5; DST_STRIDE * BH];
                let mut expected = got.clone();
                for row in 0..BH {
                    for col in 0..BW {
                        let src_y = (y + row as isize).clamp(0, IH as isize - 1) as usize;
                        let src_x = (x + col as isize).clamp(0, IW as isize - 1) as usize;
                        expected[row * DST_STRIDE + col] = src[src_y * SRC_STRIDE + src_x];
                    }
                }
                // SAFETY: all dimensions and byte strides describe the allocated test buffers.
                unsafe {
                    emu_edge_16bpc_sse2_inner(
                        BW,
                        BH,
                        IW,
                        IH,
                        x,
                        y,
                        got.as_mut_ptr(),
                        (DST_STRIDE * size_of::<u16>()) as isize,
                        src.as_ptr(),
                        (SRC_STRIDE * size_of::<u16>()) as isize,
                    )
                };
                assert_eq!(got, expected);
            }
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
mod neon {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64 as neon_arch;
    #[cfg(target_arch = "arm")]
    use std::arch::arm as neon_arch;
    use std::ffi::c_int;

    use neon_arch::{
        int16x4_t, int16x8_t, int32x4_t, uint16x4_t, vabdq_s16, vaddq_s16, vaddq_s32, vaddq_u16,
        vaddq_u32, vcombine_s16, vdup_n_s16, vdup_n_u16, vdup_n_u8, vdupq_n_s16, vdupq_n_s32,
        vdupq_n_u16, vdupq_n_u32, vdupq_n_u8, vget_high_s16, vget_high_u16, vget_lane_u32,
        vget_low_s16, vget_low_u16, vgetq_lane_s32, vld1_s16, vld1_u16, vld1_u8, vld1q_s16,
        vld1q_u16, vld1q_u8, vmin_u16, vminq_s16, vmlal_n_s16, vmlal_s16, vmlal_u16, vmlal_u8,
        vmovl_s16, vmovl_u16, vmovl_u8, vmull_n_s16, vmull_s16, vmull_u16, vmull_u8, vmulq_n_s16,
        vmulq_n_s32, vmulq_s16, vmulq_s32, vqmovn_s32, vqmovn_u16, vqmovn_u32, vqmovun_s16,
        vqmovun_s32, vreinterpret_s16_u16, vreinterpret_u32_u8, vreinterpretq_s16_u16,
        vreinterpretq_s32_u32, vshlq_n_s16, vshlq_n_s32, vshrq_n_s16, vshrq_n_s32, vshrq_n_u16,
        vshrq_n_u32, vst1_s16, vst1_u16, vst1_u8, vst1q_s16, vst1q_u16, vst1q_u8, vsub_s16,
        vsub_u16, vsub_u8, vsubq_s16, vsubq_s32,
    };

    use super::{
        dav1d_mc_warp_filter, dav1d_obmc_masks, dav1d_resize_filter, get_filter, iclip,
        AlignedVec64, AsPrimitive, BitDepth, DynPixel, FFISafe,
        FFISafeRav1dPictureDataComponentOffset, Filter2d, PicOrBuf, Rav1dPictureDataComponent,
        WithOffset, COMPINTER_LEN, EMU_EDGE_LEN, MID_STRIDE, SCRATCH_INTER_INTRA_BUF_LEN,
        SCRATCH_LAP_LEN, SEG_MASK_LEN,
    };
    use crate::strided::Strided as _;

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn bilin_h_mid_8bpc_neon(dst: *mut i16, src: *const u8, w: usize, mx: i16) {
        let mut x = 0;
        while x + 8 <= w {
            let a = vmovl_u8(unsafe { vld1_u8(src.add(x)) });
            let b = vmovl_u8(unsafe { vld1_u8(src.add(x + 1)) });
            let sum = vaddq_s16(
                vmulq_n_s16(vreinterpretq_s16_u16(a), 16 - mx),
                vmulq_n_s16(vreinterpretq_s16_u16(b), mx),
            );
            unsafe { vst1q_s16(dst.add(x), sum) };
            x += 8;
        }
        while x < w {
            let a = i16::from(unsafe { src.add(x).read() });
            let b = i16::from(unsafe { src.add(x + 1).read() });
            unsafe { dst.add(x).write(a * (16 - mx) + b * mx) };
            x += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn put_bilin_h_8bpc_neon(dst: *mut u8, src: *const u8, w: usize, mx: i16) {
        let mut x = 0;
        let round = vdupq_n_s16(8);
        while x + 8 <= w {
            let a = vmovl_u8(unsafe { vld1_u8(src.add(x)) });
            let b = vmovl_u8(unsafe { vld1_u8(src.add(x + 1)) });
            let sum = vaddq_s16(
                vmulq_n_s16(vreinterpretq_s16_u16(a), 16 - mx),
                vmulq_n_s16(vreinterpretq_s16_u16(b), mx),
            );
            unsafe {
                vst1_u8(
                    dst.add(x),
                    vqmovun_s16(vshrq_n_s16::<4>(vaddq_s16(sum, round))),
                )
            };
            x += 8;
        }
        while x < w {
            let a = i32::from(unsafe { src.add(x).read() });
            let b = i32::from(unsafe { src.add(x + 1).read() });
            unsafe {
                dst.add(x)
                    .write(((a * i32::from(16 - mx) + b * i32::from(mx) + 8) >> 4) as u8)
            };
            x += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn bilin_v_8bpc_neon(
        top: int16x4_t,
        bottom: int16x4_t,
        my: i16,
        shift: u32,
        round: i32,
    ) -> int16x4_t {
        let sum = vmlal_n_s16(vmull_n_s16(top, 16 - my), bottom, my);
        let sum = vaddq_s32(sum, vdupq_n_s32(round));
        let shifted = match shift {
            0 => sum,
            4 => vshrq_n_s32::<4>(sum),
            8 => vshrq_n_s32::<8>(sum),
            _ => unreachable!(),
        };
        vqmovn_s32(shifted)
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn store_bilin_8bpc_neon(dst: *mut u8, values: int16x4_t) {
        let pixels = vqmovun_s16(vcombine_s16(values, vdup_n_s16(0)));
        unsafe {
            dst.cast::<u32>()
                .write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(pixels)))
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_bilin_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && (0..16).contains(&mx) && (0..16).contains(&my));
        if mx == 0 && my == 0 {
            for y in 0..h {
                let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                let src_row = unsafe { src.offset(y as isize * src_stride) };
                let mut x = 0;
                while x + 8 <= w {
                    unsafe { vst1_u8(dst_row.add(x), vld1_u8(src_row.add(x))) };
                    x += 8;
                }
                while x < w {
                    unsafe { dst_row.add(x).write(src_row.add(x).read()) };
                    x += 1;
                }
            }
        } else if my == 0 {
            for y in 0..h {
                unsafe {
                    put_bilin_h_8bpc_neon(
                        dst.offset(y as isize * dst_stride),
                        src.offset(y as isize * src_stride),
                        w,
                        mx,
                    )
                };
            }
        } else if mx == 0 {
            for y in 0..h {
                let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                let top = unsafe { src.offset(y as isize * src_stride) };
                let bottom = unsafe { top.offset(src_stride) };
                let mut x = 0;
                while x + 4 <= w {
                    let a = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(unsafe {
                        vld1_u8(top.add(x))
                    })));
                    let b = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(unsafe {
                        vld1_u8(bottom.add(x))
                    })));
                    unsafe {
                        store_bilin_8bpc_neon(dst_row.add(x), bilin_v_8bpc_neon(a, b, my, 4, 8))
                    };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(unsafe { top.add(x).read() });
                    let b = i32::from(unsafe { bottom.add(x).read() });
                    unsafe {
                        dst_row
                            .add(x)
                            .write(((a * i32::from(16 - my) + b * i32::from(my) + 8) >> 4) as u8)
                    };
                    x += 1;
                }
            }
        } else {
            let mut mid = [[0i16; MID_STRIDE]; 129];
            for y in 0..=h {
                unsafe {
                    bilin_h_mid_8bpc_neon(
                        mid[y].as_mut_ptr(),
                        src.offset(y as isize * src_stride),
                        w,
                        mx,
                    )
                };
            }
            for y in 0..h {
                let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
                let mut x = 0;
                while x + 4 <= w {
                    let a = unsafe { vld1_s16(mid[y].as_ptr().add(x)) };
                    let b = unsafe { vld1_s16(mid[y + 1].as_ptr().add(x)) };
                    unsafe {
                        store_bilin_8bpc_neon(dst_row.add(x), bilin_v_8bpc_neon(a, b, my, 8, 128))
                    };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(mid[y][x]);
                    let b = i32::from(mid[y + 1][x]);
                    unsafe {
                        dst_row
                            .add(x)
                            .write(((a * i32::from(16 - my) + b * i32::from(my) + 128) >> 8) as u8)
                    };
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_bilin_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        unsafe {
            put_bilin_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as i16,
                my as i16,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_bilin_8bpc_neon_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && (0..16).contains(&mx) && (0..16).contains(&my));
        if mx == 0 && my == 0 {
            for y in 0..h {
                let src_row = unsafe { src.offset(y as isize * src_stride) };
                let tmp_row = unsafe { tmp.add(y * w) };
                let mut x = 0;
                while x + 8 <= w {
                    let pixels =
                        vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(src_row.add(x)) }));
                    unsafe { vst1q_s16(tmp_row.add(x), vshlq_n_s16::<4>(pixels)) };
                    x += 8;
                }
                while x < w {
                    unsafe { tmp_row.add(x).write(i16::from(src_row.add(x).read()) << 4) };
                    x += 1;
                }
            }
        } else if my == 0 {
            for y in 0..h {
                unsafe {
                    bilin_h_mid_8bpc_neon(
                        tmp.add(y * w),
                        src.offset(y as isize * src_stride),
                        w,
                        mx,
                    )
                };
            }
        } else if mx == 0 {
            for y in 0..h {
                let top = unsafe { src.offset(y as isize * src_stride) };
                let bottom = unsafe { top.offset(src_stride) };
                let tmp_row = unsafe { tmp.add(y * w) };
                let mut x = 0;
                while x + 4 <= w {
                    let a = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(unsafe {
                        vld1_u8(top.add(x))
                    })));
                    let b = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(unsafe {
                        vld1_u8(bottom.add(x))
                    })));
                    unsafe { vst1_s16(tmp_row.add(x), bilin_v_8bpc_neon(a, b, my, 0, 0)) };
                    x += 4;
                }
                while x < w {
                    let a = i16::from(unsafe { top.add(x).read() });
                    let b = i16::from(unsafe { bottom.add(x).read() });
                    unsafe { tmp_row.add(x).write(a * (16 - my) + b * my) };
                    x += 1;
                }
            }
        } else {
            let mut mid = [[0i16; MID_STRIDE]; 129];
            for y in 0..=h {
                unsafe {
                    bilin_h_mid_8bpc_neon(
                        mid[y].as_mut_ptr(),
                        src.offset(y as isize * src_stride),
                        w,
                        mx,
                    )
                };
            }
            for y in 0..h {
                let tmp_row = unsafe { tmp.add(y * w) };
                let mut x = 0;
                while x + 4 <= w {
                    let a = unsafe { vld1_s16(mid[y].as_ptr().add(x)) };
                    let b = unsafe { vld1_s16(mid[y + 1].as_ptr().add(x)) };
                    unsafe { vst1_s16(tmp_row.add(x), bilin_v_8bpc_neon(a, b, my, 4, 8)) };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(mid[y][x]);
                    let b = i32::from(mid[y + 1][x]);
                    unsafe {
                        tmp_row
                            .add(x)
                            .write(((a * i32::from(16 - my) + b * i32::from(my) + 8) >> 4) as i16)
                    };
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_bilin_8bpc_neon(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        unsafe {
            prep_bilin_8bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as i16,
                my as i16,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn bilin_h_sum_16bpc_neon(src: *const u16, x: usize, mx: i16) -> int32x4_t {
        let a = vreinterpretq_s32_u32(vmovl_u16(unsafe { vld1_u16(src.add(x)) }));
        let b = vreinterpretq_s32_u32(vmovl_u16(unsafe { vld1_u16(src.add(x + 1)) }));
        vaddq_s32(
            vmulq_n_s32(a, 16 - i32::from(mx)),
            vmulq_n_s32(b, i32::from(mx)),
        )
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn bilin_h_mid_16bpc_neon(dst: *mut i16, src: *const u16, w: usize, mx: i16, ib: u8) {
        let mut x = 0;
        while x + 4 <= w {
            let sum = unsafe { bilin_h_sum_16bpc_neon(src, x, mx) };
            let mid = match ib {
                4 => sum,
                2 => vshrq_n_s32::<2>(vaddq_s32(sum, vdupq_n_s32(2))),
                _ => unreachable!(),
            };
            unsafe { vst1_s16(dst.add(x), vqmovn_s32(mid)) };
            x += 4;
        }
        while x < w {
            let a = i32::from(unsafe { src.add(x).read() });
            let b = i32::from(unsafe { src.add(x + 1).read() });
            let sum = 16 * a + i32::from(mx) * (b - a);
            let mid = match ib {
                4 => sum,
                2 => (sum + 2) >> 2,
                _ => unreachable!(),
            };
            unsafe { dst.add(x).write(mid as i16) };
            x += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn put_bilin_h_16bpc_neon(dst: *mut u16, src: *const u16, w: usize, mx: i16, ib: u8) {
        let mut x = 0;
        while x + 4 <= w {
            let sum = unsafe { bilin_h_sum_16bpc_neon(src, x, mx) };
            let mid = match ib {
                4 => sum,
                2 => vshrq_n_s32::<2>(vaddq_s32(sum, vdupq_n_s32(2))),
                _ => unreachable!(),
            };
            let pixels = match ib {
                4 => vshrq_n_s32::<4>(vaddq_s32(mid, vdupq_n_s32(8))),
                2 => vshrq_n_s32::<2>(vaddq_s32(mid, vdupq_n_s32(2))),
                _ => unreachable!(),
            };
            unsafe { vst1_u16(dst.add(x), vqmovun_s32(pixels)) };
            x += 4;
        }
        while x < w {
            let a = i32::from(unsafe { src.add(x).read() });
            let b = i32::from(unsafe { src.add(x + 1).read() });
            let sum = 16 * a + i32::from(mx) * (b - a);
            let mid = match ib {
                4 => sum,
                2 => (sum + 2) >> 2,
                _ => unreachable!(),
            };
            let pixel = match ib {
                4 => (mid + 8) >> 4,
                2 => (mid + 2) >> 2,
                _ => unreachable!(),
            };
            unsafe { dst.add(x).write(pixel as u16) };
            x += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn bilin_v_sum_16bpc_neon(top: int16x4_t, bottom: int16x4_t, my: i16) -> int32x4_t {
        vmlal_n_s16(vmull_n_s16(top, 16 - my), bottom, my)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_bilin_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
        bitdepth_max: u16,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && (0..16).contains(&mx) && (0..16).contains(&my));
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        if mx == 0 && my == 0 {
            for y in 0..h {
                let dst_row = unsafe {
                    dst.cast::<u8>()
                        .offset(y as isize * dst_stride)
                        .cast::<u16>()
                };
                let src_row = unsafe {
                    src.cast::<u8>()
                        .offset(y as isize * src_stride)
                        .cast::<u16>()
                };
                let mut x = 0;
                while x + 4 <= w {
                    unsafe { vst1_u16(dst_row.add(x), vld1_u16(src_row.add(x))) };
                    x += 4;
                }
                while x < w {
                    unsafe { dst_row.add(x).write(src_row.add(x).read()) };
                    x += 1;
                }
            }
        } else if my == 0 {
            for y in 0..h {
                unsafe {
                    put_bilin_h_16bpc_neon(
                        dst.cast::<u8>()
                            .offset(y as isize * dst_stride)
                            .cast::<u16>(),
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>(),
                        w,
                        mx,
                        ib,
                    )
                };
            }
        } else if mx == 0 {
            for y in 0..h {
                let dst_row = unsafe {
                    dst.cast::<u8>()
                        .offset(y as isize * dst_stride)
                        .cast::<u16>()
                };
                let top = unsafe {
                    src.cast::<u8>()
                        .offset(y as isize * src_stride)
                        .cast::<u16>()
                };
                let bottom = unsafe { top.cast::<u8>().offset(src_stride).cast::<u16>() };
                let mut x = 0;
                while x + 4 <= w {
                    let a = vreinterpret_s16_u16(unsafe { vld1_u16(top.add(x)) });
                    let b = vreinterpret_s16_u16(unsafe { vld1_u16(bottom.add(x)) });
                    let sum = unsafe { bilin_v_sum_16bpc_neon(a, b, my) };
                    unsafe {
                        vst1_u16(
                            dst_row.add(x),
                            vqmovun_s32(vshrq_n_s32::<4>(vaddq_s32(sum, vdupq_n_s32(8)))),
                        )
                    };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(unsafe { top.add(x).read() });
                    let b = i32::from(unsafe { bottom.add(x).read() });
                    unsafe {
                        dst_row
                            .add(x)
                            .write(((16 * a + i32::from(my) * (b - a) + 8) >> 4) as u16)
                    };
                    x += 1;
                }
            }
        } else {
            let mut mid = [[0i16; MID_STRIDE]; 129];
            for y in 0..=h {
                unsafe {
                    bilin_h_mid_16bpc_neon(
                        mid[y].as_mut_ptr(),
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>(),
                        w,
                        mx,
                        ib,
                    )
                };
            }
            for y in 0..h {
                let dst_row = unsafe {
                    dst.cast::<u8>()
                        .offset(y as isize * dst_stride)
                        .cast::<u16>()
                };
                let mut x = 0;
                while x + 4 <= w {
                    let sum = unsafe {
                        bilin_v_sum_16bpc_neon(
                            vld1_s16(mid[y].as_ptr().add(x)),
                            vld1_s16(mid[y + 1].as_ptr().add(x)),
                            my,
                        )
                    };
                    let pixels = match ib {
                        4 => vshrq_n_s32::<8>(vaddq_s32(sum, vdupq_n_s32(128))),
                        2 => vshrq_n_s32::<6>(vaddq_s32(sum, vdupq_n_s32(32))),
                        _ => unreachable!(),
                    };
                    unsafe { vst1_u16(dst_row.add(x), vqmovun_s32(pixels)) };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(mid[y][x]);
                    let b = i32::from(mid[y + 1][x]);
                    let pixel = match ib {
                        4 => (16 * a + i32::from(my) * (b - a) + 128) >> 8,
                        2 => (16 * a + i32::from(my) * (b - a) + 32) >> 6,
                        _ => unreachable!(),
                    };
                    unsafe { dst_row.add(x).write(pixel as u16) };
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_bilin_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            put_bilin_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as i16,
                my as i16,
                bitdepth_max as u16,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_bilin_16bpc_neon_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: i16,
        my: i16,
        bitdepth_max: u16,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && (0..16).contains(&mx) && (0..16).contains(&my));
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let bias = vdup_n_s16(8192);
        if mx == 0 && my == 0 {
            for y in 0..h {
                let src_row = unsafe {
                    src.cast::<u8>()
                        .offset(y as isize * src_stride)
                        .cast::<u16>()
                };
                let tmp_row = unsafe { tmp.add(y * w) };
                let mut x = 0;
                while x + 4 <= w {
                    let pixels =
                        vreinterpretq_s32_u32(vmovl_u16(unsafe { vld1_u16(src_row.add(x)) }));
                    let pixels = match ib {
                        4 => vshlq_n_s32::<4>(pixels),
                        2 => vshlq_n_s32::<2>(pixels),
                        _ => unreachable!(),
                    };
                    unsafe { vst1_s16(tmp_row.add(x), vsub_s16(vqmovn_s32(pixels), bias)) };
                    x += 4;
                }
                while x < w {
                    let pixel = unsafe { src_row.add(x).read() as i16 };
                    unsafe { tmp_row.add(x).write((pixel << ib) - 8192) };
                    x += 1;
                }
            }
        } else if my == 0 {
            for y in 0..h {
                let tmp_row = unsafe { tmp.add(y * w) };
                unsafe {
                    bilin_h_mid_16bpc_neon(
                        tmp_row,
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>(),
                        w,
                        mx,
                        ib,
                    )
                };
                let mut x = 0;
                while x + 4 <= w {
                    unsafe { vst1_s16(tmp_row.add(x), vsub_s16(vld1_s16(tmp_row.add(x)), bias)) };
                    x += 4;
                }
                while x < w {
                    unsafe { tmp_row.add(x).write(tmp_row.add(x).read() - 8192) };
                    x += 1;
                }
            }
        } else if mx == 0 {
            for y in 0..h {
                let top = unsafe {
                    src.cast::<u8>()
                        .offset(y as isize * src_stride)
                        .cast::<u16>()
                };
                let bottom = unsafe { top.cast::<u8>().offset(src_stride).cast::<u16>() };
                let tmp_row = unsafe { tmp.add(y * w) };
                let mut x = 0;
                while x + 4 <= w {
                    let sum = unsafe {
                        bilin_v_sum_16bpc_neon(
                            vreinterpret_s16_u16(vld1_u16(top.add(x))),
                            vreinterpret_s16_u16(vld1_u16(bottom.add(x))),
                            my,
                        )
                    };
                    let value = match ib {
                        4 => sum,
                        2 => vshrq_n_s32::<2>(vaddq_s32(sum, vdupq_n_s32(2))),
                        _ => unreachable!(),
                    };
                    unsafe { vst1_s16(tmp_row.add(x), vsub_s16(vqmovn_s32(value), bias)) };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(unsafe { top.add(x).read() });
                    let b = i32::from(unsafe { bottom.add(x).read() });
                    let value = 16 * a + i32::from(my) * (b - a);
                    let value = match ib {
                        4 => value,
                        2 => (value + 2) >> 2,
                        _ => unreachable!(),
                    };
                    unsafe { tmp_row.add(x).write(value as i16 - 8192) };
                    x += 1;
                }
            }
        } else {
            let mut mid = [[0i16; MID_STRIDE]; 129];
            for y in 0..=h {
                unsafe {
                    bilin_h_mid_16bpc_neon(
                        mid[y].as_mut_ptr(),
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>(),
                        w,
                        mx,
                        ib,
                    )
                };
            }
            for y in 0..h {
                let tmp_row = unsafe { tmp.add(y * w) };
                let mut x = 0;
                while x + 4 <= w {
                    let sum = unsafe {
                        bilin_v_sum_16bpc_neon(
                            vld1_s16(mid[y].as_ptr().add(x)),
                            vld1_s16(mid[y + 1].as_ptr().add(x)),
                            my,
                        )
                    };
                    let value = vshrq_n_s32::<4>(vaddq_s32(sum, vdupq_n_s32(8)));
                    unsafe { vst1_s16(tmp_row.add(x), vsub_s16(vqmovn_s32(value), bias)) };
                    x += 4;
                }
                while x < w {
                    let a = i32::from(mid[y][x]);
                    let b = i32::from(mid[y + 1][x]);
                    unsafe {
                        tmp_row
                            .add(x)
                            .write(((16 * a + i32::from(my) * (b - a) + 8) >> 4) as i16 - 8192)
                    };
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_bilin_16bpc_neon(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..16).contains(&mx) && (0..16).contains(&my));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            prep_bilin_16bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as i16,
                my as i16,
                bitdepth_max as u16,
            )
        };
    }

    fn scaled_bilin_coords(
        w: usize,
        mx: usize,
        dx: usize,
        offsets: &mut [usize; MID_STRIDE],
        fractions: &mut [i16; MID_STRIDE],
    ) {
        let mut imx = mx;
        let mut offset = 0;
        for x in 0..w {
            offsets[x] = offset;
            fractions[x] = (imx >> 6) as i16;
            imx += dx;
            offset += imx >> 10;
            imx &= 1023;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn scaled_bilin_h_mid_8bpc_neon(
        dst: *mut i16,
        src: *const u8,
        offsets: &[usize; MID_STRIDE],
        fractions: &[i16; MID_STRIDE],
        w: usize,
    ) {
        let mut x = 0;
        while x + 8 <= w {
            let a = [
                unsafe { src.add(offsets[x]).read() },
                unsafe { src.add(offsets[x + 1]).read() },
                unsafe { src.add(offsets[x + 2]).read() },
                unsafe { src.add(offsets[x + 3]).read() },
                unsafe { src.add(offsets[x + 4]).read() },
                unsafe { src.add(offsets[x + 5]).read() },
                unsafe { src.add(offsets[x + 6]).read() },
                unsafe { src.add(offsets[x + 7]).read() },
            ];
            let b = [
                unsafe { src.add(offsets[x] + 1).read() },
                unsafe { src.add(offsets[x + 1] + 1).read() },
                unsafe { src.add(offsets[x + 2] + 1).read() },
                unsafe { src.add(offsets[x + 3] + 1).read() },
                unsafe { src.add(offsets[x + 4] + 1).read() },
                unsafe { src.add(offsets[x + 5] + 1).read() },
                unsafe { src.add(offsets[x + 6] + 1).read() },
                unsafe { src.add(offsets[x + 7] + 1).read() },
            ];
            let a = vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(a.as_ptr()) }));
            let b = vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(b.as_ptr()) }));
            let fraction = unsafe { vld1q_s16(fractions.as_ptr().add(x)) };
            let sum = vaddq_s16(vshlq_n_s16::<4>(a), vmulq_s16(fraction, vsubq_s16(b, a)));
            unsafe { vst1q_s16(dst.add(x), sum) };
            x += 8;
        }
        while x < w {
            let a = i16::from(unsafe { src.add(offsets[x]).read() });
            let b = i16::from(unsafe { src.add(offsets[x] + 1).read() });
            unsafe { dst.add(x).write(16 * a + fractions[x] * (b - a)) };
            x += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_bilin_scaled_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let tmp_h = ((h - 1) * dy + my >> 10) + 2;
        assert!(tmp_h <= 257);
        let mut offsets = [0usize; MID_STRIDE];
        let mut fractions = [0i16; MID_STRIDE];
        scaled_bilin_coords(w, mx, dx, &mut offsets, &mut fractions);
        let mut mid = [[0i16; MID_STRIDE]; 257];
        for y in 0..tmp_h {
            unsafe {
                scaled_bilin_h_mid_8bpc_neon(
                    mid[y].as_mut_ptr(),
                    src.offset(y as isize * src_stride),
                    &offsets,
                    &fractions,
                    w,
                )
            };
        }
        let mut row = 0;
        for y in 0..h {
            let fraction = (my >> 6) as i16;
            let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 4 <= w {
                let a = unsafe { vld1_s16(mid[row].as_ptr().add(x)) };
                let b = unsafe { vld1_s16(mid[row + 1].as_ptr().add(x)) };
                unsafe {
                    store_bilin_8bpc_neon(dst_row.add(x), bilin_v_8bpc_neon(a, b, fraction, 8, 128))
                };
                x += 4;
            }
            while x < w {
                let a = i32::from(mid[row][x]);
                let b = i32::from(mid[row + 1][x]);
                unsafe {
                    dst_row
                        .add(x)
                        .write(((16 * a + i32::from(fraction) * (b - a) + 128) >> 8) as u8)
                };
                x += 1;
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_bilin_scaled_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        unsafe {
            put_bilin_scaled_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_bilin_scaled_8bpc_neon_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let tmp_h = ((h - 1) * dy + my >> 10) + 2;
        assert!(tmp_h <= 257);
        let mut offsets = [0usize; MID_STRIDE];
        let mut fractions = [0i16; MID_STRIDE];
        scaled_bilin_coords(w, mx, dx, &mut offsets, &mut fractions);
        let mut mid = [[0i16; MID_STRIDE]; 257];
        for y in 0..tmp_h {
            unsafe {
                scaled_bilin_h_mid_8bpc_neon(
                    mid[y].as_mut_ptr(),
                    src.offset(y as isize * src_stride),
                    &offsets,
                    &fractions,
                    w,
                )
            };
        }
        let mut row = 0;
        for y in 0..h {
            let fraction = (my >> 6) as i16;
            let tmp_row = unsafe { tmp.add(y * w) };
            let mut x = 0;
            while x + 4 <= w {
                let a = unsafe { vld1_s16(mid[row].as_ptr().add(x)) };
                let b = unsafe { vld1_s16(mid[row + 1].as_ptr().add(x)) };
                unsafe { vst1_s16(tmp_row.add(x), bilin_v_8bpc_neon(a, b, fraction, 4, 8)) };
                x += 4;
            }
            while x < w {
                let a = i32::from(mid[row][x]);
                let b = i32::from(mid[row + 1][x]);
                unsafe {
                    tmp_row
                        .add(x)
                        .write(((16 * a + i32::from(fraction) * (b - a) + 8) >> 4) as i16)
                };
                x += 1;
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_bilin_scaled_8bpc_neon(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && mx >= 0 && my >= 0 && dx > 0 && dy > 0);
        unsafe {
            prep_bilin_scaled_8bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn scaled_bilin_h_mid_16bpc_neon(
        dst: *mut i16,
        src: *const u16,
        offsets: &[usize; MID_STRIDE],
        fractions: &[i16; MID_STRIDE],
        w: usize,
        ib: u8,
    ) {
        let mut x = 0;
        while x + 4 <= w {
            let a = [
                unsafe { src.add(offsets[x]).read() },
                unsafe { src.add(offsets[x + 1]).read() },
                unsafe { src.add(offsets[x + 2]).read() },
                unsafe { src.add(offsets[x + 3]).read() },
            ];
            let b = [
                unsafe { src.add(offsets[x] + 1).read() },
                unsafe { src.add(offsets[x + 1] + 1).read() },
                unsafe { src.add(offsets[x + 2] + 1).read() },
                unsafe { src.add(offsets[x + 3] + 1).read() },
            ];
            let a = vreinterpretq_s32_u32(vmovl_u16(unsafe { vld1_u16(a.as_ptr()) }));
            let b = vreinterpretq_s32_u32(vmovl_u16(unsafe { vld1_u16(b.as_ptr()) }));
            let fraction = vmovl_s16(unsafe { vld1_s16(fractions.as_ptr().add(x)) });
            let sum = vaddq_s32(vshlq_n_s32::<4>(a), vmulq_s32(fraction, vsubq_s32(b, a)));
            let sum = match ib {
                4 => sum,
                2 => vshrq_n_s32::<2>(vaddq_s32(sum, vdupq_n_s32(2))),
                _ => unreachable!(),
            };
            unsafe { vst1_s16(dst.add(x), vqmovn_s32(sum)) };
            x += 4;
        }
        while x < w {
            let a = i32::from(unsafe { src.add(offsets[x]).read() });
            let b = i32::from(unsafe { src.add(offsets[x] + 1).read() });
            let sum = 16 * a + i32::from(fractions[x]) * (b - a);
            let sum = if ib == 4 { sum } else { (sum + 2) >> 2 };
            unsafe { dst.add(x).write(sum as i16) };
            x += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_bilin_scaled_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let tmp_h = ((h - 1) * dy + my >> 10) + 2;
        assert!(tmp_h <= 257);
        let mut offsets = [0usize; MID_STRIDE];
        let mut fractions = [0i16; MID_STRIDE];
        scaled_bilin_coords(w, mx, dx, &mut offsets, &mut fractions);
        let mut mid = [[0i16; MID_STRIDE]; 257];
        for y in 0..tmp_h {
            unsafe {
                scaled_bilin_h_mid_16bpc_neon(
                    mid[y].as_mut_ptr(),
                    src.cast::<u8>()
                        .offset(y as isize * src_stride)
                        .cast::<u16>(),
                    &offsets,
                    &fractions,
                    w,
                    ib,
                )
            };
        }
        let mut row = 0;
        for y in 0..h {
            let fraction = (my >> 6) as i16;
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 4 <= w {
                let sum = unsafe {
                    bilin_v_sum_16bpc_neon(
                        vld1_s16(mid[row].as_ptr().add(x)),
                        vld1_s16(mid[row + 1].as_ptr().add(x)),
                        fraction,
                    )
                };
                let value = match ib {
                    4 => vshrq_n_s32::<8>(vaddq_s32(sum, vdupq_n_s32(128))),
                    2 => vshrq_n_s32::<6>(vaddq_s32(sum, vdupq_n_s32(32))),
                    _ => unreachable!(),
                };
                unsafe { vst1_u16(dst_row.add(x), vqmovun_s32(value)) };
                x += 4;
            }
            while x < w {
                let a = i32::from(mid[row][x]);
                let b = i32::from(mid[row + 1][x]);
                let value = if ib == 4 {
                    (16 * a + i32::from(fraction) * (b - a) + 128) >> 8
                } else {
                    (16 * a + i32::from(fraction) * (b - a) + 32) >> 6
                };
                unsafe { dst_row.add(x).write(value as u16) };
                x += 1;
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_bilin_scaled_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(
            w > 0
                && h > 0
                && mx >= 0
                && my >= 0
                && dx > 0
                && dy > 0
                && matches!(bitdepth_max, 1023 | 4095)
        );
        unsafe {
            put_bilin_scaled_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                bitdepth_max as u16,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_bilin_scaled_16bpc_neon_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let tmp_h = ((h - 1) * dy + my >> 10) + 2;
        assert!(tmp_h <= 257);
        let mut offsets = [0usize; MID_STRIDE];
        let mut fractions = [0i16; MID_STRIDE];
        scaled_bilin_coords(w, mx, dx, &mut offsets, &mut fractions);
        let mut mid = [[0i16; MID_STRIDE]; 257];
        for y in 0..tmp_h {
            unsafe {
                scaled_bilin_h_mid_16bpc_neon(
                    mid[y].as_mut_ptr(),
                    src.cast::<u8>()
                        .offset(y as isize * src_stride)
                        .cast::<u16>(),
                    &offsets,
                    &fractions,
                    w,
                    ib,
                )
            };
        }
        let mut row = 0;
        let bias = vdup_n_s16(8192);
        for y in 0..h {
            let fraction = (my >> 6) as i16;
            let tmp_row = unsafe { tmp.add(y * w) };
            let mut x = 0;
            while x + 4 <= w {
                let sum = unsafe {
                    bilin_v_sum_16bpc_neon(
                        vld1_s16(mid[row].as_ptr().add(x)),
                        vld1_s16(mid[row + 1].as_ptr().add(x)),
                        fraction,
                    )
                };
                let value = vshrq_n_s32::<4>(vaddq_s32(sum, vdupq_n_s32(8)));
                unsafe { vst1_s16(tmp_row.add(x), vsub_s16(vqmovn_s32(value), bias)) };
                x += 4;
            }
            while x < w {
                let a = i32::from(mid[row][x]);
                let b = i32::from(mid[row + 1][x]);
                unsafe {
                    tmp_row
                        .add(x)
                        .write(((16 * a + i32::from(fraction) * (b - a) + 8) >> 4) as i16 - 8192)
                };
                x += 1;
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_bilin_scaled_16bpc_neon(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(
            w > 0
                && h > 0
                && mx >= 0
                && my >= 0
                && dx > 0
                && dy > 0
                && matches!(bitdepth_max, 1023 | 4095)
        );
        unsafe {
            prep_bilin_scaled_16bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                bitdepth_max as u16,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn dot_8_i16_neon(samples: int16x8_t, filter: &[i8; 8]) -> i32 {
        let filter = filter.map(i16::from);
        let filter = unsafe { vld1q_s16(filter.as_ptr()) };
        let sum = vaddq_s32(
            vmull_s16(vget_low_s16(samples), vget_low_s16(filter)),
            vmull_s16(vget_high_s16(samples), vget_high_s16(filter)),
        );
        vgetq_lane_s32::<0>(sum)
            + vgetq_lane_s32::<1>(sum)
            + vgetq_lane_s32::<2>(sum)
            + vgetq_lane_s32::<3>(sum)
    }

    /// # Safety
    ///
    /// Must be called by [`resize::Fn::call`].
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn resize_neon_erased<BD: BitDepth>(
        _dst_ptr: *mut DynPixel,
        _dst_stride: isize,
        _src_ptr: *const DynPixel,
        _src_stride: isize,
        dst_w: i32,
        h: i32,
        src_w: i32,
        dx: i32,
        mx0: i32,
        bitdepth_max: i32,
        src: FFISafeRav1dPictureDataComponentOffset,
        dst: WithOffset<*const FFISafe<PicOrBuf<AlignedVec64<u8>>>>,
    ) {
        let dst = unsafe { FFISafe::from_with_offset(dst) };
        let dst = dst.map(|data| *data);
        let src = unsafe { FFISafe::from_with_offset(src) };
        let dst_w = dst_w as usize;
        let h = h as usize;
        let src_w = src_w as usize;
        let bd = BD::from_c(bitdepth_max);
        let max = src_w as i32 - 1;

        for y in 0..h {
            let mut mx = mx0;
            let mut src_x = -4;
            let dst_row = dst + (y as isize * dst.pixel_stride::<BD>());
            let src_row = src + (y as isize * src.pixel_stride::<BD>());
            let src_row = &*src_row.slice::<BD>(src_w);
            let dst_row = match dst_row.data {
                PicOrBuf::Pic(pic) => &mut *pic.slice_mut::<BD, _>((dst_row.offset.., ..dst_w)),
                PicOrBuf::Buf(buf) => &mut *buf.mut_slice_as((dst_row.offset.., ..dst_w)),
            };

            for dst_x in 0..dst_w {
                let filter = &dav1d_resize_filter[(mx >> 8) as usize];
                let samples: [i16; 8] = core::array::from_fn(|tap| {
                    src_row[iclip(src_x + tap as i32, 0, max) as usize].as_::<i32>() as i16
                });
                let sum = unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), filter) };
                dst_row[dst_x] = bd.iclip_pixel((-sum + 64) >> 7);
                mx += dx;
                src_x += mx >> 14;
                mx &= 0x3fff;
            }
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn dot_8_i16_slice_neon(samples: &[i16; 8], filter: &[i8; 8]) -> i32 {
        unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), filter) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn dot_8_u8_neon(src: *const u8, filter: &[i8; 8]) -> i32 {
        let samples = vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(src) }));
        unsafe { dot_8_i16_neon(samples, filter) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn dot_8_u8_vertical_neon(src: *const u8, stride: isize, filter: &[i8; 8]) -> i32 {
        let samples = [
            i16::from(unsafe { src.offset(-3 * stride).read() }),
            i16::from(unsafe { src.offset(-2 * stride).read() }),
            i16::from(unsafe { src.offset(-stride).read() }),
            i16::from(unsafe { src.read() }),
            i16::from(unsafe { src.offset(stride).read() }),
            i16::from(unsafe { src.offset(2 * stride).read() }),
            i16::from(unsafe { src.offset(3 * stride).read() }),
            i16::from(unsafe { src.offset(4 * stride).read() }),
        ];
        unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), filter) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn dot_8_u16_neon(src: *const u16, filter: &[i8; 8]) -> i32 {
        unsafe { dot_8_i16_neon(vreinterpretq_s16_u16(vld1q_u16(src)), filter) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn dot_8_u16_vertical_neon(src: *const u16, stride: isize, filter: &[i8; 8]) -> i32 {
        let samples = [
            unsafe { src.cast::<u8>().offset(-3 * stride).cast::<u16>().read() as i16 },
            unsafe { src.cast::<u8>().offset(-2 * stride).cast::<u16>().read() as i16 },
            unsafe { src.cast::<u8>().offset(-stride).cast::<u16>().read() as i16 },
            unsafe { src.read() as i16 },
            unsafe { src.cast::<u8>().offset(stride).cast::<u16>().read() as i16 },
            unsafe { src.cast::<u8>().offset(2 * stride).cast::<u16>().read() as i16 },
            unsafe { src.cast::<u8>().offset(3 * stride).cast::<u16>().read() as i16 },
            unsafe { src.cast::<u8>().offset(4 * stride).cast::<u16>().read() as i16 },
        ];
        unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), filter) }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_8tap_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 16 && my < 16);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let (hf, vf) = filter.hv();
        let (fh, fv) = (get_filter(mx, w, hf), get_filter(my, h, vf));
        if let (Some(fh), Some(fv)) = (fh, fv) {
            let mut mid = [[0i16; MID_STRIDE]; 135];
            for y in 0..h + 7 {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset((y as isize - 3) * src_stride)
                            .cast::<u16>()
                    };
                    let sum = unsafe { dot_8_u16_neon(row.offset(x as isize - 3), fh) };
                    mid[y][x] = if ib == 4 {
                        sum as i16
                    } else {
                        ((sum + 2) >> 2) as i16
                    };
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let s = [
                        mid[y][x],
                        mid[y + 1][x],
                        mid[y + 2][x],
                        mid[y + 3][x],
                        mid[y + 4][x],
                        mid[y + 5][x],
                        mid[y + 6][x],
                        mid[y + 7][x],
                    ];
                    let sum = unsafe { dot_8_i16_neon(vld1q_s16(s.as_ptr()), fv) };
                    let value = if ib == 4 {
                        (sum + 128) >> 8
                    } else {
                        (sum + 32) >> 6
                    };
                    unsafe {
                        dst.cast::<u8>()
                            .offset(y as isize * dst_stride)
                            .cast::<u16>()
                            .add(x)
                            .write(value.clamp(0, i32::from(bitdepth_max)) as u16)
                    };
                }
            }
        } else if let Some(fh) = fh {
            for y in 0..h {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>()
                    };
                    let sum = unsafe { dot_8_u16_neon(row.offset(x as isize - 3), fh) };
                    let mid = if ib == 4 { sum } else { (sum + 2) >> 2 };
                    let value = if ib == 4 {
                        (mid + 8) >> 4
                    } else {
                        (mid + 2) >> 2
                    };
                    unsafe {
                        dst.cast::<u8>()
                            .offset(y as isize * dst_stride)
                            .cast::<u16>()
                            .add(x)
                            .write(value.clamp(0, i32::from(bitdepth_max)) as u16)
                    };
                }
            }
        } else if let Some(fv) = fv {
            for y in 0..h {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>()
                    };
                    let value =
                        (unsafe { dot_8_u16_vertical_neon(row.add(x), src_stride, fv) } + 32) >> 6;
                    unsafe {
                        dst.cast::<u8>()
                            .offset(y as isize * dst_stride)
                            .cast::<u16>()
                            .add(x)
                            .write(value.clamp(0, i32::from(bitdepth_max)) as u16)
                    };
                }
            }
        } else {
            for y in 0..h {
                for x in 0..w {
                    unsafe {
                        dst.cast::<u8>()
                            .offset(y as isize * dst_stride)
                            .cast::<u16>()
                            .add(x)
                            .write(
                                src.cast::<u8>()
                                    .offset(y as isize * src_stride)
                                    .cast::<u16>()
                                    .add(x)
                                    .read(),
                            )
                    };
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_8tap_16bpc_neon_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 16 && my < 16);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let (hf, vf) = filter.hv();
        let (fh, fv) = (get_filter(mx, w, hf), get_filter(my, h, vf));
        if let (Some(fh), Some(fv)) = (fh, fv) {
            let mut mid = [[0i16; MID_STRIDE]; 135];
            for y in 0..h + 7 {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset((y as isize - 3) * src_stride)
                            .cast::<u16>()
                    };
                    let sum = unsafe { dot_8_u16_neon(row.offset(x as isize - 3), fh) };
                    mid[y][x] = if ib == 4 {
                        sum as i16
                    } else {
                        ((sum + 2) >> 2) as i16
                    };
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let s = [
                        mid[y][x],
                        mid[y + 1][x],
                        mid[y + 2][x],
                        mid[y + 3][x],
                        mid[y + 4][x],
                        mid[y + 5][x],
                        mid[y + 6][x],
                        mid[y + 7][x],
                    ];
                    let sum = unsafe { dot_8_i16_neon(vld1q_s16(s.as_ptr()), fv) };
                    unsafe { tmp.add(y * w + x).write(((sum + 8) >> 4) as i16 - 8192) };
                }
            }
        } else if let Some(fh) = fh {
            for y in 0..h {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>()
                    };
                    let sum = unsafe { dot_8_u16_neon(row.offset(x as isize - 3), fh) };
                    let value = if ib == 4 { sum } else { (sum + 2) >> 2 };
                    unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
                }
            }
        } else if let Some(fv) = fv {
            for y in 0..h {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>()
                    };
                    let sum = unsafe { dot_8_u16_vertical_neon(row.add(x), src_stride, fv) };
                    let value = if ib == 4 { sum } else { (sum + 2) >> 2 };
                    unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
                }
            }
        } else {
            for y in 0..h {
                for x in 0..w {
                    let row = unsafe {
                        src.cast::<u8>()
                            .offset(y as isize * src_stride)
                            .cast::<u16>()
                    };
                    unsafe {
                        tmp.add(y * w + x)
                            .write(((row.add(x).read() as i16) << ib) - 8192)
                    };
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_8tap_16bpc_neon<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && (0..16).contains(&mx)
                && (0..16).contains(&my)
                && matches!(bitdepth_max, 1023 | 4095)
                && filter != Filter2d::Bilinear
        );
        unsafe {
            put_8tap_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                bitdepth_max as u16,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_8tap_16bpc_neon<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && (0..16).contains(&mx)
                && (0..16).contains(&my)
                && matches!(bitdepth_max, 1023 | 4095)
                && filter != Filter2d::Bilinear
        );
        unsafe {
            prep_8tap_16bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                bitdepth_max as u16,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_scaled_8tap_8bpc_neon_mid(
        mid: &mut [[i16; MID_STRIDE]; 263],
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        dx: usize,
        dy: usize,
        filter: Filter2d,
    ) {
        let tmp_h = ((h - 1) * dy + my >> 10) + 8;
        assert!(tmp_h <= mid.len());
        for y in 0..tmp_h {
            let row = unsafe { src.offset((y as isize - 3) * src_stride) };
            let (mut imx, mut ioff) = (mx, 0usize);
            for x in 0..w {
                mid[y][x] = match get_filter(imx >> 6, w, filter.h()) {
                    Some(fh) => {
                        ((unsafe { dot_8_u8_neon(row.offset(ioff as isize - 3), fh) } + 2) >> 2)
                            as i16
                    }
                    None => i16::from(unsafe { row.add(ioff).read() }) << 4,
                };
                imx += dx;
                ioff += imx >> 10;
                imx &= 1023;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_8tap_scaled_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe {
            prep_scaled_8tap_8bpc_neon_mid(&mut mid, src, src_stride, w, h, mx, my, dx, dy, filter)
        };
        let mut row = 0;
        for y in 0..h {
            let fv = get_filter(my >> 6, h, filter.v());
            for x in 0..w {
                let value = match fv {
                    Some(fv) => {
                        let s = [
                            mid[row][x],
                            mid[row + 1][x],
                            mid[row + 2][x],
                            mid[row + 3][x],
                            mid[row + 4][x],
                            mid[row + 5][x],
                            mid[row + 6][x],
                            mid[row + 7][x],
                        ];
                        (unsafe { dot_8_i16_neon(vld1q_s16(s.as_ptr()), fv) } + 128) >> 8
                    }
                    None => (i32::from(mid[row + 3][x]) + 8) >> 4,
                };
                unsafe {
                    dst.offset(y as isize * dst_stride)
                        .add(x)
                        .write(value.clamp(0, 255) as u8)
                };
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_8tap_scaled_8bpc_neon_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe {
            prep_scaled_8tap_8bpc_neon_mid(&mut mid, src, src_stride, w, h, mx, my, dx, dy, filter)
        };
        let mut row = 0;
        for y in 0..h {
            let fv = get_filter(my >> 6, h, filter.v());
            for x in 0..w {
                let value = match fv {
                    Some(fv) => {
                        let s = [
                            mid[row][x],
                            mid[row + 1][x],
                            mid[row + 2][x],
                            mid[row + 3][x],
                            mid[row + 4][x],
                            mid[row + 5][x],
                            mid[row + 6][x],
                            mid[row + 7][x],
                        ];
                        (unsafe { dot_8_i16_neon(vld1q_s16(s.as_ptr()), fv) } + 32) >> 6
                    }
                    None => i32::from(mid[row + 3][x]),
                };
                unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_8tap_scaled_8bpc_neon<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && mx >= 0
                && my >= 0
                && dx > 0
                && dy > 0
                && filter != Filter2d::Bilinear
        );
        unsafe {
            put_8tap_scaled_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_8tap_scaled_8bpc_neon<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && mx >= 0
                && my >= 0
                && dx > 0
                && dy > 0
                && filter != Filter2d::Bilinear
        );
        unsafe {
            prep_8tap_scaled_8bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_scaled_8tap_16bpc_neon_mid(
        mid: &mut [[i16; MID_STRIDE]; 263],
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let tmp_h = ((h - 1) * dy + my >> 10) + 8;
        assert!(tmp_h <= mid.len());
        for y in 0..tmp_h {
            let row = unsafe {
                src.cast::<u8>()
                    .offset((y as isize - 3) * src_stride)
                    .cast::<u16>()
            };
            let (mut imx, mut ioff) = (mx, 0usize);
            for x in 0..w {
                mid[y][x] = match get_filter(imx >> 6, w, filter.h()) {
                    Some(fh) => {
                        let sum = unsafe { dot_8_u16_neon(row.offset(ioff as isize - 3), fh) };
                        match ib {
                            4 => ((sum + 2) >> 2) as i16,
                            2 => ((sum + 8) >> 4) as i16,
                            _ => unreachable!(),
                        }
                    }
                    None => (unsafe { row.add(ioff).read() } as i16) << ib,
                };
                imx += dx;
                ioff += imx >> 10;
                imx &= 1023;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_8tap_scaled_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe {
            prep_scaled_8tap_16bpc_neon_mid(
                &mut mid,
                src,
                src_stride,
                w,
                h,
                mx,
                my,
                dx,
                dy,
                bitdepth_max,
                filter,
            )
        };
        let mut row = 0;
        for y in 0..h {
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let fv = get_filter(my >> 6, h, filter.v());
            for x in 0..w {
                let value = match fv {
                    Some(fv) => {
                        let s = [
                            mid[row][x],
                            mid[row + 1][x],
                            mid[row + 2][x],
                            mid[row + 3][x],
                            mid[row + 4][x],
                            mid[row + 5][x],
                            mid[row + 6][x],
                            mid[row + 7][x],
                        ];
                        let sum = unsafe { dot_8_i16_neon(vld1q_s16(s.as_ptr()), fv) };
                        match ib {
                            4 => (sum + 512) >> 10,
                            2 => (sum + 128) >> 8,
                            _ => unreachable!(),
                        }
                    }
                    None => (i32::from(mid[row + 3][x]) + (1 << (ib - 1))) >> ib,
                };
                unsafe {
                    dst_row
                        .add(x)
                        .write(value.clamp(0, i32::from(bitdepth_max)) as u16)
                };
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_8tap_scaled_16bpc_neon_inner(
        tmp: *mut i16,
        src: *const u16,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        mut my: usize,
        dx: usize,
        dy: usize,
        bitdepth_max: u16,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 1024 && my < 1024);
        let mut mid = [[0i16; MID_STRIDE]; 263];
        unsafe {
            prep_scaled_8tap_16bpc_neon_mid(
                &mut mid,
                src,
                src_stride,
                w,
                h,
                mx,
                my,
                dx,
                dy,
                bitdepth_max,
                filter,
            )
        };
        let mut row = 0;
        for y in 0..h {
            let fv = get_filter(my >> 6, h, filter.v());
            for x in 0..w {
                let value = match fv {
                    Some(fv) => {
                        let s = [
                            mid[row][x],
                            mid[row + 1][x],
                            mid[row + 2][x],
                            mid[row + 3][x],
                            mid[row + 4][x],
                            mid[row + 5][x],
                            mid[row + 6][x],
                            mid[row + 7][x],
                        ];
                        (unsafe { dot_8_i16_neon(vld1q_s16(s.as_ptr()), fv) } + 32) >> 6
                    }
                    None => i32::from(mid[row + 3][x]),
                };
                unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
            }
            my += dy;
            row += my >> 10;
            my &= 1023;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_8tap_scaled_16bpc_neon<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && mx >= 0
                && my >= 0
                && dx > 0
                && dy > 0
                && matches!(bitdepth_max, 1023 | 4095)
                && filter != Filter2d::Bilinear
        );
        unsafe {
            put_8tap_scaled_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                bitdepth_max as u16,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_8tap_scaled_16bpc_neon<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && mx >= 0
                && my >= 0
                && dx > 0
                && dy > 0
                && matches!(bitdepth_max, 1023 | 4095)
                && filter != Filter2d::Bilinear
        );
        unsafe {
            prep_8tap_scaled_16bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                dx as usize,
                dy as usize,
                bitdepth_max as u16,
                filter,
            )
        };
    }

    #[inline]
    fn warp_filter(phase: i32) -> &'static [i8; 8] {
        &dav1d_mc_warp_filter[(64 + ((phase + 512) >> 10)) as usize]
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn dot_8_warp_mid_neon(mid: &[[i16; 8]], x: usize, filter: &[i8; 8]) -> i32 {
        let samples = [
            mid[0][x], mid[1][x], mid[2][x], mid[3][x], mid[4][x], mid[5][x], mid[6][x], mid[7][x],
        ];
        unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), filter) }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn warp_8bpc_mid_neon(
        mid: &mut [[i16; 8]; 15],
        src: *const u8,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
    ) {
        for y in 0..15 {
            let src_row = unsafe { src.offset((y as isize - 3) * src_stride) };
            let row_mx = mx + y as i32 * i32::from(abcd[1]);
            for x in 0..8 {
                let filter = warp_filter(row_mx + x as i32 * i32::from(abcd[0]));
                mid[y][x] = ((unsafe { dot_8_u8_neon(src_row.offset(x as isize - 3), filter) } + 4)
                    >> 3) as i16;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn warp_affine_8x8_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
    ) {
        let mut mid = [[0i16; 8]; 15];
        unsafe { warp_8bpc_mid_neon(&mut mid, src, src_stride, abcd, mx) };
        for y in 0..8 {
            let dst_row = unsafe { dst.offset(y as isize * dst_stride) };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            for x in 0..8 {
                let filter = warp_filter(row_my + x as i32 * i32::from(abcd[2]));
                let value = (unsafe { dot_8_warp_mid_neon(&mid[y..], x, filter) } + 1024) >> 11;
                unsafe { dst_row.add(x).write(value.clamp(0, 255) as u8) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn warp_affine_8x8_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        unsafe {
            warp_affine_8x8_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                abcd,
                mx,
                my,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn warp_affine_8x8t_8bpc_neon_inner(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const u8,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
    ) {
        let mut mid = [[0i16; 8]; 15];
        unsafe { warp_8bpc_mid_neon(&mut mid, src, src_stride, abcd, mx) };
        for y in 0..8 {
            let tmp_row = unsafe { tmp.add(y * tmp_stride) };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            for x in 0..8 {
                let filter = warp_filter(row_my + x as i32 * i32::from(abcd[2]));
                let value = (unsafe { dot_8_warp_mid_neon(&mid[y..], x, filter) } + 64) >> 7;
                unsafe { tmp_row.add(x).write(value as i16 - 8192) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn warp_affine_8x8t_8bpc_neon(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        tmp_len: usize,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(tmp_len >= tmp_stride * 8);
        unsafe {
            warp_affine_8x8t_8bpc_neon_inner(tmp, tmp_stride, src.cast(), src_stride, abcd, mx, my)
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn warp_16bpc_mid_neon(
        mid: &mut [[i16; 8]; 15],
        src: *const u16,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        bitdepth_max: u16,
    ) {
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        for y in 0..15 {
            let src_row = unsafe {
                src.cast::<u8>()
                    .offset((y as isize - 3) * src_stride)
                    .cast::<u16>()
            };
            let row_mx = mx + y as i32 * i32::from(abcd[1]);
            for x in 0..8 {
                let filter = warp_filter(row_mx + x as i32 * i32::from(abcd[0]));
                let value = unsafe { dot_8_u16_neon(src_row.offset(x as isize - 3), filter) };
                mid[y][x] = match ib {
                    4 => ((value + 4) >> 3) as i16,
                    2 => ((value + 16) >> 5) as i16,
                    _ => unreachable!(),
                };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn warp_affine_8x8_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: u16,
    ) {
        let ib = if bitdepth_max == 1023 { 4 } else { 2 };
        let mut mid = [[0i16; 8]; 15];
        unsafe { warp_16bpc_mid_neon(&mut mid, src, src_stride, abcd, mx, bitdepth_max) };
        for y in 0..8 {
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            for x in 0..8 {
                let filter = warp_filter(row_my + x as i32 * i32::from(abcd[2]));
                let value = unsafe { dot_8_warp_mid_neon(&mid[y..], x, filter) };
                let value = match ib {
                    4 => (value + 1024) >> 11,
                    2 => (value + 256) >> 9,
                    _ => unreachable!(),
                };
                unsafe {
                    dst_row
                        .add(x)
                        .write(value.clamp(0, i32::from(bitdepth_max)) as u16)
                };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn warp_affine_8x8_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(matches!(bitdepth_max, 1023 | 4095));
        unsafe {
            warp_affine_8x8_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                abcd,
                mx,
                my,
                bitdepth_max as u16,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn warp_affine_8x8t_16bpc_neon_inner(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const u16,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: u16,
    ) {
        let mut mid = [[0i16; 8]; 15];
        unsafe { warp_16bpc_mid_neon(&mut mid, src, src_stride, abcd, mx, bitdepth_max) };
        for y in 0..8 {
            let tmp_row = unsafe { tmp.add(y * tmp_stride) };
            let row_my = my + y as i32 * i32::from(abcd[3]);
            for x in 0..8 {
                let filter = warp_filter(row_my + x as i32 * i32::from(abcd[2]));
                let value = (unsafe { dot_8_warp_mid_neon(&mid[y..], x, filter) } + 64) >> 7;
                unsafe { tmp_row.add(x).write(value as i16 - 8192) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn warp_affine_8x8t_16bpc_neon(
        tmp: *mut i16,
        tmp_stride: usize,
        src: *const DynPixel,
        src_stride: isize,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bitdepth_max: c_int,
        tmp_len: usize,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(matches!(bitdepth_max, 1023 | 4095));
        assert!(tmp_len >= tmp_stride * 8);
        unsafe {
            warp_affine_8x8t_16bpc_neon_inner(
                tmp,
                tmp_stride,
                src.cast(),
                src_stride,
                abcd,
                mx,
                my,
                bitdepth_max as u16,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn put_8tap_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 16 && my < 16);
        let (hf, vf) = filter.hv();
        let (fh, fv) = (get_filter(mx, w, hf), get_filter(my, h, vf));
        if let (Some(fh), Some(fv)) = (fh, fv) {
            let mut mid = [[0i16; MID_STRIDE]; 135];
            for y in 0..h + 7 {
                for x in 0..w {
                    mid[y][x] = ((unsafe {
                        dot_8_u8_neon(
                            src.offset((y as isize - 3) * src_stride + x as isize - 3),
                            fh,
                        )
                    } + 2)
                        >> 2) as i16;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let samples = [
                        mid[y][x],
                        mid[y + 1][x],
                        mid[y + 2][x],
                        mid[y + 3][x],
                        mid[y + 4][x],
                        mid[y + 5][x],
                        mid[y + 6][x],
                        mid[y + 7][x],
                    ];
                    let value =
                        (unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), fv) } + 128) >> 8;
                    unsafe {
                        dst.offset(y as isize * dst_stride)
                            .add(x)
                            .write(value.clamp(0, 255) as u8)
                    };
                }
            }
        } else if let Some(fh) = fh {
            for y in 0..h {
                for x in 0..w {
                    let value = (unsafe {
                        dot_8_u8_neon(src.offset(y as isize * src_stride + x as isize - 3), fh)
                    } + 34)
                        >> 6;
                    unsafe {
                        dst.offset(y as isize * dst_stride)
                            .add(x)
                            .write(value.clamp(0, 255) as u8)
                    };
                }
            }
        } else if let Some(fv) = fv {
            for y in 0..h {
                for x in 0..w {
                    let value = (unsafe {
                        dot_8_u8_vertical_neon(
                            src.offset(y as isize * src_stride + x as isize),
                            src_stride,
                            fv,
                        )
                    } + 32)
                        >> 6;
                    unsafe {
                        dst.offset(y as isize * dst_stride)
                            .add(x)
                            .write(value.clamp(0, 255) as u8)
                    };
                }
            }
        } else {
            for y in 0..h {
                let mut x = 0;
                while x + 8 <= w {
                    unsafe {
                        vst1_u8(
                            dst.offset(y as isize * dst_stride).add(x),
                            vld1_u8(src.offset(y as isize * src_stride).add(x)),
                        )
                    };
                    x += 8;
                }
                while x < w {
                    unsafe {
                        dst.offset(y as isize * dst_stride)
                            .add(x)
                            .write(src.offset(y as isize * src_stride).add(x).read())
                    };
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn prep_8tap_8bpc_neon_inner(
        tmp: *mut i16,
        src: *const u8,
        src_stride: isize,
        w: usize,
        h: usize,
        mx: usize,
        my: usize,
        filter: Filter2d,
    ) {
        assert!(w <= MID_STRIDE && h <= 128 && mx < 16 && my < 16);
        let (hf, vf) = filter.hv();
        let (fh, fv) = (get_filter(mx, w, hf), get_filter(my, h, vf));
        if let (Some(fh), Some(fv)) = (fh, fv) {
            let mut mid = [[0i16; MID_STRIDE]; 135];
            for y in 0..h + 7 {
                for x in 0..w {
                    mid[y][x] = ((unsafe {
                        dot_8_u8_neon(
                            src.offset((y as isize - 3) * src_stride + x as isize - 3),
                            fh,
                        )
                    } + 2)
                        >> 2) as i16;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let samples = [
                        mid[y][x],
                        mid[y + 1][x],
                        mid[y + 2][x],
                        mid[y + 3][x],
                        mid[y + 4][x],
                        mid[y + 5][x],
                        mid[y + 6][x],
                        mid[y + 7][x],
                    ];
                    let value =
                        (unsafe { dot_8_i16_neon(vld1q_s16(samples.as_ptr()), fv) } + 32) >> 6;
                    unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
                }
            }
        } else if let Some(fh) = fh {
            for y in 0..h {
                for x in 0..w {
                    let value = (unsafe {
                        dot_8_u8_neon(src.offset(y as isize * src_stride + x as isize - 3), fh)
                    } + 2)
                        >> 2;
                    unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
                }
            }
        } else if let Some(fv) = fv {
            for y in 0..h {
                for x in 0..w {
                    let value = (unsafe {
                        dot_8_u8_vertical_neon(
                            src.offset(y as isize * src_stride + x as isize),
                            src_stride,
                            fv,
                        )
                    } + 2)
                        >> 2;
                    unsafe { tmp.add(y * w + x).write(value as i16 - 8192) };
                }
            }
        } else {
            for y in 0..h {
                let mut x = 0;
                while x + 8 <= w {
                    let pixels = vreinterpretq_s16_u16(vmovl_u8(unsafe {
                        vld1_u8(src.offset(y as isize * src_stride).add(x))
                    }));
                    unsafe { vst1q_s16(tmp.add(y * w + x), vshlq_n_s16::<4>(pixels)) };
                    x += 8;
                }
                while x < w {
                    unsafe {
                        tmp.add(y * w + x).write(
                            (i16::from(src.offset(y as isize * src_stride).add(x).read()) << 4)
                                - 8192,
                        )
                    };
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn put_8tap_8bpc_neon<const FILTER: usize>(
        dst: *mut DynPixel,
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && (0..16).contains(&mx)
                && (0..16).contains(&my)
                && filter != Filter2d::Bilinear
        );
        unsafe {
            put_8tap_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                filter,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn prep_8tap_8bpc_neon<const FILTER: usize>(
        tmp: *mut i16,
        src: *const DynPixel,
        src_stride: isize,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        _bitdepth_max: c_int,
        _src: FFISafeRav1dPictureDataComponentOffset,
    ) {
        let filter = Filter2d::from_repr(FILTER).expect("8-tap filter index");
        assert!(
            w > 0
                && h > 0
                && (0..16).contains(&mx)
                && (0..16).contains(&my)
                && filter != Filter2d::Bilinear
        );
        unsafe {
            prep_8tap_8bpc_neon_inner(
                tmp,
                src.cast(),
                src_stride,
                w as usize,
                h as usize,
                mx as usize,
                my as usize,
                filter,
            )
        };
    }

    /// AArch64 NEON implementation of the 8-bit compound average primitive.
    ///
    /// # Safety
    ///
    /// `dst` must address at least `h` rows with `w` writable bytes each, with
    /// `dst_stride` bytes between their starts. `tmp1` and `tmp2` must contain
    /// at least `w * h` values.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn avg_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
    ) {
        let round = vdupq_n_s16(16);
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w and both temporary buffers have w * h values.
                let a = unsafe { vld1q_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { vld1q_s16(tmp2.as_ptr().add(offset)) };
                let sum = vaddq_s16(vaddq_s16(a, b), round);
                let pixels = vqmovun_s16(vshrq_n_s16::<5>(sum));
                // SAFETY: x + 8 <= w, and this is a row-local store.
                unsafe { vst1_u8(dst.add(x), pixels) };
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                // The scalar tail is the exact 8-bit compound-average formula.
                let pixel = ((i32::from(tmp1[offset]) + i32::from(tmp2[offset]) + 16) >> 5)
                    .clamp(0, 255) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `avg` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn avg_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe { avg_8bpc_neon_inner(dst.cast(), dst_stride, tmp1, tmp2, w as usize, h as usize) };
    }

    /// # Safety
    ///
    /// Has the same memory contract as [`avg_8bpc_neon_inner`].
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn w_avg_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        weight: i16,
    ) {
        let other_weight = 16 - weight;
        let round = vdupq_n_s32(128);
        let zero = vdup_n_s16(0);
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                // SAFETY: x + 4 <= w and both temporary buffers have w * h values.
                let a = unsafe { vld1_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { vld1_s16(tmp2.as_ptr().add(offset)) };
                let sum = vmlal_n_s16(vmull_n_s16(b, other_weight), a, weight);
                let shifted = vshrq_n_s32::<8>(vaddq_s32(sum, round));
                let pixels = vqmovun_s16(vcombine_s16(vqmovn_s32(shifted), zero));
                let low = vget_lane_u32::<0>(vreinterpret_u32_u8(pixels));
                // SAFETY: x + 4 <= w, and unaligned output is permitted.
                unsafe { dst.add(x).cast::<u32>().write_unaligned(low) };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) * i32::from(weight)
                    + i32::from(tmp2[offset]) * i32::from(other_weight)
                    + 128)
                    >> 8)
                    .clamp(0, 255) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `w_avg` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn w_avg_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        weight: i32,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..=16).contains(&weight));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            w_avg_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                weight as i16,
            )
        };
    }

    /// # Safety
    ///
    /// Has the same memory contract as [`avg_8bpc_neon_inner`], plus `mask`
    /// must contain at least `w * h` entries in the range 0..=64.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn mask_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        let round = vdupq_n_s32(512);
        let max_weight = vdup_n_s16(64);
        let zero = vdup_n_s16(0);
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 4 <= w and all source arrays have w * h entries.
                let a = unsafe { vld1_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the load from tmp1.
                let b = unsafe { vld1_s16(tmp2.as_ptr().add(offset)) };
                // SAFETY: x + 8 <= w <= mask row length; only the low four lanes are used.
                let weights = unsafe {
                    vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(mask.as_ptr().add(offset)))))
                };
                let sum = vmlal_s16(vmull_s16(a, weights), b, vsub_s16(max_weight, weights));
                let shifted = vshrq_n_s32::<10>(vaddq_s32(sum, round));
                let pixels = vqmovun_s16(vcombine_s16(vqmovn_s32(shifted), zero));
                let low = vget_lane_u32::<0>(vreinterpret_u32_u8(pixels));
                // SAFETY: x + 4 <= w, and unaligned output is permitted.
                unsafe { dst.add(x).cast::<u32>().write_unaligned(low) };
                x += 4;
            }
            while x < w {
                let offset = y * w + x;
                let weight = i32::from(mask[offset]);
                let pixel = ((i32::from(tmp1[offset]) * weight
                    + i32::from(tmp2[offset]) * (64 - weight)
                    + 512)
                    >> 10)
                    .clamp(0, 255) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `mask` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn mask_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        // SAFETY: the raw DSP contract covers w * h mask bytes.
        let mask = unsafe { std::slice::from_raw_parts(mask, w as usize * h as usize) };
        debug_assert!(mask.iter().all(|&weight| weight <= 64));
        // SAFETY: forwards the validated dimensions and the caller contract.
        unsafe {
            mask_8bpc_neon_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                mask,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn blend_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp: &[u8],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        let max_weight = vdup_n_u8(64);
        let round = vdupq_n_u16(32);
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w and source arrays have w * h entries.
                let a = unsafe { vld1_u8(dst.add(x)) };
                // SAFETY: same bounds as the destination load.
                let b = unsafe { vld1_u8(tmp.as_ptr().add(offset)) };
                // SAFETY: same bounds as the temporary load.
                let weights = unsafe { vld1_u8(mask.as_ptr().add(offset)) };
                let sum = vmlal_u8(vmull_u8(a, vsub_u8(max_weight, weights)), b, weights);
                let pixels = vqmovn_u16(vshrq_n_u16::<6>(vaddq_u16(sum, round)));
                // SAFETY: x + 8 <= w and this is a row-local store.
                unsafe { vst1_u8(dst.add(x), pixels) };
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                let weight = u32::from(mask[offset]);
                // SAFETY: x < w and this is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel = ((a * (64 - weight) + u32::from(tmp[offset]) * weight + 32) >> 6) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn blend_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: guaranteed by the raw DSP contract.
        let mask = unsafe { std::slice::from_raw_parts(mask, len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_8bpc_neon_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize, mask) };
    }

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w * 3 / 4` writable bytes. `tmp` must
    /// address `w * h` bytes. This is the vertical OBMC blend DSP contract.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn blend_v_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp: &[u8],
        w: usize,
        h: usize,
    ) {
        let dst_w = w * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[w..];
        let max_weight = vdup_n_u8(64);
        let round = vdupq_n_u16(32);
        for y in 0..h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= dst_w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= dst_w <= w and all sources cover w * h bytes.
                let a = unsafe { vld1_u8(dst.add(x)) };
                // SAFETY: same bounds as the destination load.
                let b = unsafe { vld1_u8(tmp.as_ptr().add(offset)) };
                // SAFETY: x + 8 <= dst_w and the OBMC mask has at least dst_w entries.
                let weights = unsafe { vld1_u8(mask.as_ptr().add(x)) };
                let sum = vmlal_u8(vmull_u8(a, vsub_u8(max_weight, weights)), b, weights);
                let pixels = vqmovn_u16(vshrq_n_u16::<6>(vaddq_u16(sum, round)));
                // SAFETY: x + 8 <= dst_w and this is a row-local store.
                unsafe { vst1_u8(dst.add(x), pixels) };
                x += 8;
            }
            while x < dst_w {
                let weight = u32::from(mask[x]);
                // SAFETY: x < dst_w and this is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u8;
                // SAFETY: x < dst_w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_v` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn blend_v_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_v_8bpc_neon_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    /// # Safety
    ///
    /// `dst` must address `h * 3 / 4` rows of `w` writable bytes. `tmp` must
    /// address `w * (h * 3 / 4)` bytes. This is the horizontal OBMC blend DSP
    /// contract.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn blend_h_8bpc_neon_inner(
        dst: *mut u8,
        dst_stride: isize,
        tmp: &[u8],
        w: usize,
        h: usize,
    ) {
        let out_h = h * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[h..];
        let max_weight = vdup_n_u8(64);
        let round = vdupq_n_u16(32);
        for y in 0..out_h {
            // SAFETY: the caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let weight = mask[y];
            let weights = vdup_n_u8(weight);
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w and all sources cover w * out_h bytes.
                let a = unsafe { vld1_u8(dst.add(x)) };
                // SAFETY: same bounds as the destination load.
                let b = unsafe { vld1_u8(tmp.as_ptr().add(offset)) };
                let sum = vmlal_u8(vmull_u8(a, vsub_u8(max_weight, weights)), b, weights);
                let pixels = vqmovn_u16(vshrq_n_u16::<6>(vaddq_u16(sum, round)));
                // SAFETY: x + 8 <= w and this is a row-local store.
                unsafe { vst1_u8(dst.add(x), pixels) };
                x += 8;
            }
            while x < w {
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel = ((a * u32::from(64 - weight)
                    + u32::from(tmp[y * w + x]) * u32::from(weight)
                    + 32)
                    >> 6) as u8;
                // SAFETY: x < w and this is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_h` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn blend_h_8bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let out_h = h as usize * 3 >> 2;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), w as usize * out_h) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_h_8bpc_neon_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    #[inline]
    pub(super) fn w_mask_weight(a: i16, b: i16) -> u8 {
        (38 + ((a.abs_diff(b).saturating_add(8) >> 8).min(26))) as u8
    }

    #[inline]
    unsafe fn store_w_mask<const SS_HOR: bool, const SS_VER: bool>(
        mask: *mut u8,
        w: usize,
        y: usize,
        x: usize,
        m: u8,
        n: u8,
        sign: u8,
    ) {
        if SS_HOR {
            let index = (y >> SS_VER as usize) * (w >> 1) + (x >> 1);
            let value = if SS_VER {
                if y & 1 == 0 {
                    m + n
                } else {
                    // SAFETY: even row wrote this same mask entry first.
                    ((u16::from(m + n + 2 - sign) + u16::from(unsafe { mask.add(index).read() }))
                        >> 2) as u8
                }
            } else {
                (m + n + 1 - sign) >> 1
            };
            // SAFETY: `index` is within the subsampled mask shape.
            unsafe { mask.add(index).write(value) };
        } else {
            let index = y * w + x;
            // SAFETY: `index` is within the full-resolution mask shape.
            unsafe { mask.add(index).write(m) };
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn w_mask_pixels_4_neon(dst: *mut u8, a: int16x4_t, b: int16x4_t, weights: int16x4_t) {
        let sum = vmlal_s16(vmull_n_s16(b, 64), vsub_s16(a, b), weights);
        let shifted = vshrq_n_s32::<10>(vaddq_s32(sum, vdupq_n_s32(512)));
        let pixels = vqmovun_s16(vcombine_s16(vqmovn_s32(shifted), vdup_n_s16(0)));
        let low = vget_lane_u32::<0>(vreinterpret_u32_u8(pixels));
        // SAFETY: caller provides four writable pixels at `dst`.
        unsafe { dst.cast::<u32>().write_unaligned(low) };
    }

    /// # Safety
    ///
    /// `dst` must provide `h` rows of `w` writable bytes, the temporary
    /// buffers must contain `w * h` entries, and `mask` must have the shape
    /// specified by `SS_HOR` and `SS_VER`.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn w_mask_8bpc_neon_inner<const SS_HOR: bool, const SS_VER: bool>(
        dst: *mut u8,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: *mut u8,
        sign: u8,
    ) {
        debug_assert!(sign <= 1);
        let round = vdupq_n_s16(8);
        let base = vdupq_n_s16(38);
        let max = vdupq_n_s16(64);
        for y in 0..h {
            // SAFETY: caller guarantees every destination row is valid.
            let dst = unsafe { dst.offset(y as isize * dst_stride) };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: this full 8-pixel group lies in both temporary buffers.
                let a = unsafe { vld1q_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the temporary-one load.
                let b = unsafe { vld1q_s16(tmp2.as_ptr().add(offset)) };
                let weights = vminq_s16(
                    vaddq_s16(base, vshrq_n_s16::<8>(vaddq_s16(vabdq_s16(a, b), round))),
                    max,
                );
                let mut raw_weights = [0i16; 8];
                // SAFETY: `raw_weights` has space for all eight lanes.
                unsafe { vst1q_s16(raw_weights.as_mut_ptr(), weights) };
                // SAFETY: the eight-pixel output group is writable.
                unsafe {
                    w_mask_pixels_4_neon(
                        dst.add(x),
                        vget_low_s16(a),
                        vget_low_s16(b),
                        vget_low_s16(weights),
                    )
                };
                // SAFETY: second half of the same eight-pixel output group is writable.
                unsafe {
                    w_mask_pixels_4_neon(
                        dst.add(x + 4),
                        vget_high_s16(a),
                        vget_high_s16(b),
                        vget_high_s16(weights),
                    )
                };
                if SS_HOR {
                    for lane in (0..8).step_by(2) {
                        // SAFETY: each pair belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                raw_weights[lane + 1] as u8,
                                sign,
                            )
                        };
                    }
                } else {
                    for lane in 0..8 {
                        // SAFETY: each lane belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                0,
                                sign,
                            )
                        };
                    }
                }
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                let a = tmp1[offset];
                let b = tmp2[offset];
                let m = w_mask_weight(a, b);
                let pixel = ((i32::from(a - b) * i32::from(m) + i32::from(b) * 64 + 512) >> 10)
                    .clamp(0, 255) as u8;
                // SAFETY: `x < w` is a row-local destination write.
                unsafe { dst.add(x).write(pixel) };
                if SS_HOR {
                    debug_assert!(x + 1 < w);
                    let next_a = tmp1[offset + 1];
                    let next_b = tmp2[offset + 1];
                    let n = w_mask_weight(next_a, next_b);
                    let next_pixel =
                        ((i32::from(next_a - next_b) * i32::from(n) + i32::from(next_b) * 64 + 512)
                            >> 10)
                            .clamp(0, 255) as u8;
                    // SAFETY: `x + 1 < w` is a row-local destination write.
                    unsafe { dst.add(x + 1).write(next_pixel) };
                    // SAFETY: this pair belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, n, sign) };
                    x += 2;
                } else {
                    // SAFETY: this pixel belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, 0, sign) };
                    x += 1;
                }
            }
        }
    }

    macro_rules! w_mask_8bpc_neon {
        ($name:ident, $ss_hor:literal, $ss_ver:literal) => {
            /// # Safety
            ///
            /// Has the same contract as the corresponding `w_mask` DSP raw
            /// function pointer.
            #[target_feature(enable = "neon")]
            #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
            pub(super) unsafe extern "C" fn $name(
                dst: *mut DynPixel,
                dst_stride: isize,
                tmp1: &[i16; COMPINTER_LEN],
                tmp2: &[i16; COMPINTER_LEN],
                w: i32,
                h: i32,
                mask: &mut [u8; SEG_MASK_LEN],
                sign: i32,
                _bitdepth_max: c_int,
                _dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                assert!(w > 0 && h > 0 && (0..=1).contains(&sign));
                // SAFETY: forwards the validated dimensions and DSP contract.
                unsafe {
                    w_mask_8bpc_neon_inner::<$ss_hor, $ss_ver>(
                        dst.cast(),
                        dst_stride,
                        tmp1,
                        tmp2,
                        w as usize,
                        h as usize,
                        mask.as_mut_ptr(),
                        sign as u8,
                    )
                };
            }
        };
    }

    w_mask_8bpc_neon!(w_mask_444_8bpc_neon, false, false);
    w_mask_8bpc_neon!(w_mask_422_8bpc_neon, true, false);
    w_mask_8bpc_neon!(w_mask_420_8bpc_neon, true, true);

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn avg_16bpc_neon_pixels(dst: *mut u16, a: int16x4_t, b: int16x4_t, bitdepth_max: u16) {
        let sum = vaddq_s32(vmovl_s16(a), vmovl_s16(b));
        let pixels = if bitdepth_max == 1023 {
            vqmovun_s32(vshrq_n_s32::<5>(vaddq_s32(sum, vdupq_n_s32(16_400))))
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            vqmovun_s32(vshrq_n_s32::<3>(vaddq_s32(sum, vdupq_n_s32(16_388))))
        };
        // SAFETY: caller provides four writable destination pixels.
        unsafe { vst1_u16(dst, vmin_u16(pixels, vdup_n_u16(bitdepth_max))) };
    }

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w` writable u16 pixels at the given
    /// byte stride, and both temporary buffers must contain `w * h` entries.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn avg_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        bitdepth_max: u16,
    ) {
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: the next eight values are valid in both temporary buffers.
                let a = unsafe { vld1q_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the temporary-one load.
                let b = unsafe { vld1q_s16(tmp2.as_ptr().add(offset)) };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    avg_16bpc_neon_pixels(
                        dst.add(x),
                        vget_low_s16(a),
                        vget_low_s16(b),
                        bitdepth_max,
                    )
                };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    avg_16bpc_neon_pixels(
                        dst.add(x + 4),
                        vget_high_s16(a),
                        vget_high_s16(b),
                        bitdepth_max,
                    )
                };
                x += 8;
            }
            let (round, shift) = if bitdepth_max == 1023 {
                (16_400, 5)
            } else {
                (16_388, 3)
            };
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) + i32::from(tmp2[offset]) + round) >> shift)
                    .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `avg` DSP raw function pointer at 16-bit
    /// pixel depth.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn avg_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            avg_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                bitdepth_max as u16,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn w_avg_16bpc_neon_pixels(
        dst: *mut u16,
        a: int16x4_t,
        b: int16x4_t,
        weight: i16,
        bitdepth_max: u16,
    ) {
        let sum = vmlal_n_s16(vmull_n_s16(b, 16 - weight), a, weight);
        let pixels = if bitdepth_max == 1023 {
            vqmovun_s32(vshrq_n_s32::<8>(vaddq_s32(sum, vdupq_n_s32(131_200))))
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            vqmovun_s32(vshrq_n_s32::<6>(vaddq_s32(sum, vdupq_n_s32(131_104))))
        };
        // SAFETY: caller provides four writable destination pixels.
        unsafe { vst1_u16(dst, vmin_u16(pixels, vdup_n_u16(bitdepth_max))) };
    }

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w` writable u16 pixels at the given
    /// byte stride, and both temporary buffers must contain `w * h` entries.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn w_avg_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        weight: i16,
        bitdepth_max: u16,
    ) {
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: the next eight values are valid in both temporary buffers.
                let a = unsafe { vld1q_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the temporary-one load.
                let b = unsafe { vld1q_s16(tmp2.as_ptr().add(offset)) };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    w_avg_16bpc_neon_pixels(
                        dst.add(x),
                        vget_low_s16(a),
                        vget_low_s16(b),
                        weight,
                        bitdepth_max,
                    )
                };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    w_avg_16bpc_neon_pixels(
                        dst.add(x + 4),
                        vget_high_s16(a),
                        vget_high_s16(b),
                        weight,
                        bitdepth_max,
                    )
                };
                x += 8;
            }
            let (round, shift) = if bitdepth_max == 1023 {
                (131_200, 8)
            } else {
                (131_104, 6)
            };
            while x < w {
                let offset = y * w + x;
                let pixel = ((i32::from(tmp1[offset]) * i32::from(weight)
                    + i32::from(tmp2[offset]) * i32::from(16 - weight)
                    + round)
                    >> shift)
                    .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `w_avg` DSP raw function pointer at
    /// 16-bit pixel depth.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn w_avg_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        weight: i32,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && (0..=16).contains(&weight));
        assert!(matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            w_avg_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                weight as i16,
                bitdepth_max as u16,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn mask_16bpc_neon_pixels(
        dst: *mut u16,
        a: int16x4_t,
        b: int16x4_t,
        weights: int16x4_t,
        bitdepth_max: u16,
    ) {
        let sum = vmlal_s16(vmull_s16(a, weights), b, vsub_s16(vdup_n_s16(64), weights));
        let pixels = if bitdepth_max == 1023 {
            vqmovun_s32(vshrq_n_s32::<10>(vaddq_s32(sum, vdupq_n_s32(524_800))))
        } else {
            debug_assert_eq!(bitdepth_max, 4095);
            vqmovun_s32(vshrq_n_s32::<8>(vaddq_s32(sum, vdupq_n_s32(524_416))))
        };
        // SAFETY: caller provides four writable destination pixels.
        unsafe { vst1_u16(dst, vmin_u16(pixels, vdup_n_u16(bitdepth_max))) };
    }

    /// # Safety
    ///
    /// `dst` must address `h` rows of `w` writable u16 pixels at the given
    /// byte stride; source buffers and `mask` must contain `w * h` entries.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn mask_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: &[u8],
        bitdepth_max: u16,
    ) {
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w provides all mask weights.
                let weights =
                    vreinterpretq_s16_u16(vmovl_u8(unsafe { vld1_u8(mask.as_ptr().add(offset)) }));
                // SAFETY: the next eight values are valid in both temporary buffers.
                let a = unsafe { vld1q_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the temporary-one load.
                let b = unsafe { vld1q_s16(tmp2.as_ptr().add(offset)) };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    mask_16bpc_neon_pixels(
                        dst.add(x),
                        vget_low_s16(a),
                        vget_low_s16(b),
                        vget_low_s16(weights),
                        bitdepth_max,
                    )
                };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    mask_16bpc_neon_pixels(
                        dst.add(x + 4),
                        vget_high_s16(a),
                        vget_high_s16(b),
                        vget_high_s16(weights),
                        bitdepth_max,
                    )
                };
                x += 8;
            }
            let (round, shift) = if bitdepth_max == 1023 {
                (524_800, 10)
            } else {
                (524_416, 8)
            };
            while x < w {
                let offset = y * w + x;
                let weight = i32::from(mask[offset]);
                let pixel = ((i32::from(tmp1[offset]) * weight
                    + i32::from(tmp2[offset]) * (64 - weight)
                    + round)
                    >> shift)
                    .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `mask` DSP raw function pointer at 16-bit
    /// pixel depth.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn mask_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0 && matches!(bitdepth_max, 1023 | 4095));
        // SAFETY: the raw DSP contract covers w * h mask bytes.
        let mask = unsafe { std::slice::from_raw_parts(mask, w as usize * h as usize) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            mask_16bpc_neon_inner(
                dst.cast(),
                dst_stride,
                tmp1,
                tmp2,
                w as usize,
                h as usize,
                mask,
                bitdepth_max as u16,
            )
        };
    }

    #[inline]
    pub(super) fn w_mask_16bpc_weight(a: i16, b: i16) -> u8 {
        (38 + ((a.abs_diff(b).saturating_add(32) >> 10).min(26))) as u8
    }

    /// # Safety
    ///
    /// `dst` must provide `h` rows of `w` writable u16 pixels, the temporary
    /// buffers must contain `w * h` entries, and `mask` must have the shape
    /// specified by `SS_HOR` and `SS_VER`.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn w_mask_16bpc_neon_inner<const SS_HOR: bool, const SS_VER: bool>(
        dst: *mut u16,
        dst_stride: isize,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: usize,
        h: usize,
        mask: *mut u8,
        sign: u8,
        bitdepth_max: u16,
    ) {
        debug_assert!(sign <= 1);
        let round = vdupq_n_s16(32);
        let base = vdupq_n_s16(38);
        let max = vdupq_n_s16(64);
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: the next eight values are valid in both temporary buffers.
                let a = unsafe { vld1q_s16(tmp1.as_ptr().add(offset)) };
                // SAFETY: same bounds as the temporary-one load.
                let b = unsafe { vld1q_s16(tmp2.as_ptr().add(offset)) };
                let weights = vminq_s16(
                    vaddq_s16(base, vshrq_n_s16::<10>(vaddq_s16(vabdq_s16(a, b), round))),
                    max,
                );
                let mut raw_weights = [0i16; 8];
                // SAFETY: `raw_weights` has room for all eight lanes.
                unsafe { vst1q_s16(raw_weights.as_mut_ptr(), weights) };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    mask_16bpc_neon_pixels(
                        dst.add(x),
                        vget_low_s16(a),
                        vget_low_s16(b),
                        vget_low_s16(weights),
                        bitdepth_max,
                    )
                };
                // SAFETY: each half is a valid four-pixel destination group.
                unsafe {
                    mask_16bpc_neon_pixels(
                        dst.add(x + 4),
                        vget_high_s16(a),
                        vget_high_s16(b),
                        vget_high_s16(weights),
                        bitdepth_max,
                    )
                };
                if SS_HOR {
                    for lane in (0..8).step_by(2) {
                        // SAFETY: each pair belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                raw_weights[lane + 1] as u8,
                                sign,
                            )
                        };
                    }
                } else {
                    for lane in 0..8 {
                        // SAFETY: each lane belongs to the current mask row.
                        unsafe {
                            store_w_mask::<SS_HOR, SS_VER>(
                                mask,
                                w,
                                y,
                                x + lane,
                                raw_weights[lane] as u8,
                                0,
                                sign,
                            )
                        };
                    }
                }
                x += 8;
            }
            let (round, shift) = if bitdepth_max == 1023 {
                (524_800, 10)
            } else {
                (524_416, 8)
            };
            while x < w {
                let offset = y * w + x;
                let a = tmp1[offset];
                let b = tmp2[offset];
                let m = w_mask_16bpc_weight(a, b);
                let pixel =
                    ((i32::from(a) * i32::from(m) + i32::from(b) * i32::from(64 - m) + round)
                        >> shift)
                        .clamp(0, i32::from(bitdepth_max)) as u16;
                // SAFETY: `x < w` is a row-local destination store.
                unsafe { dst.add(x).write(pixel) };
                if SS_HOR {
                    debug_assert!(x + 1 < w);
                    let next_a = tmp1[offset + 1];
                    let next_b = tmp2[offset + 1];
                    let n = w_mask_16bpc_weight(next_a, next_b);
                    let next_pixel = ((i32::from(next_a) * i32::from(n)
                        + i32::from(next_b) * i32::from(64 - n)
                        + round)
                        >> shift)
                        .clamp(0, i32::from(bitdepth_max))
                        as u16;
                    // SAFETY: `x + 1 < w` is a row-local destination store.
                    unsafe { dst.add(x + 1).write(next_pixel) };
                    // SAFETY: this pair belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, n, sign) };
                    x += 2;
                } else {
                    // SAFETY: this pixel belongs to the current mask row.
                    unsafe { store_w_mask::<SS_HOR, SS_VER>(mask, w, y, x, m, 0, sign) };
                    x += 1;
                }
            }
        }
    }

    macro_rules! w_mask_16bpc_neon {
        ($name:ident, $ss_hor:literal, $ss_ver:literal) => {
            /// # Safety
            ///
            /// Has the same contract as the corresponding `w_mask` DSP raw
            /// function pointer at 16-bit pixel depth.
            #[target_feature(enable = "neon")]
            #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
            pub(super) unsafe extern "C" fn $name(
                dst: *mut DynPixel,
                dst_stride: isize,
                tmp1: &[i16; COMPINTER_LEN],
                tmp2: &[i16; COMPINTER_LEN],
                w: i32,
                h: i32,
                mask: &mut [u8; SEG_MASK_LEN],
                sign: i32,
                bitdepth_max: c_int,
                _dst: FFISafeRav1dPictureDataComponentOffset,
            ) {
                assert!(w > 0 && h > 0 && (0..=1).contains(&sign));
                assert!(matches!(bitdepth_max, 1023 | 4095));
                // SAFETY: forwards the validated dimensions and DSP contract.
                unsafe {
                    w_mask_16bpc_neon_inner::<$ss_hor, $ss_ver>(
                        dst.cast(),
                        dst_stride,
                        tmp1,
                        tmp2,
                        w as usize,
                        h as usize,
                        mask.as_mut_ptr(),
                        sign as u8,
                        bitdepth_max as u16,
                    )
                };
            }
        };
    }

    w_mask_16bpc_neon!(w_mask_444_16bpc_neon, false, false);
    w_mask_16bpc_neon!(w_mask_422_16bpc_neon, true, false);
    w_mask_16bpc_neon!(w_mask_420_16bpc_neon, true, true);

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn blend_16bpc_neon_pixels(dst: *mut u16, tmp: *const u16, weights: uint16x4_t) {
        // SAFETY: caller provides four readable pixels in both input rows.
        let a = unsafe { vld1_u16(dst) };
        // SAFETY: caller provides four readable temporary values.
        let b = unsafe { vld1_u16(tmp) };
        let sum = vmlal_u16(vmull_u16(a, vsub_u16(vdup_n_u16(64), weights)), b, weights);
        let pixels = vqmovn_u32(vshrq_n_u32::<6>(vaddq_u32(sum, vdupq_n_u32(32))));
        // SAFETY: caller provides four writable pixels in the destination row.
        unsafe { vst1_u16(dst, pixels) };
    }

    /// # Safety
    ///
    /// `dst` must address at least `h` rows with `w` writable u16 pixels, and
    /// both source arrays must contain `w * h` entries.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn blend_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
        mask: &[u8],
    ) {
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 8 <= w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= w provides all eight mask values.
                let weights = vmovl_u8(unsafe { vld1_u8(mask.as_ptr().add(offset)) });
                // SAFETY: each half is a valid four-pixel group.
                unsafe {
                    blend_16bpc_neon_pixels(
                        dst.add(x),
                        tmp.as_ptr().add(offset),
                        vget_low_u16(weights),
                    )
                };
                // SAFETY: each half is a valid four-pixel group.
                unsafe {
                    blend_16bpc_neon_pixels(
                        dst.add(x + 4),
                        tmp.as_ptr().add(offset + 4),
                        vget_high_u16(weights),
                    )
                };
                x += 8;
            }
            while x < w {
                let offset = y * w + x;
                let weight = u32::from(mask[offset]);
                // SAFETY: `x < w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[offset]) * weight + 32) >> 6) as u16;
                // SAFETY: `x < w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn blend_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
        w: i32,
        h: i32,
        mask: *const u8,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: guaranteed by the raw DSP contract.
        let mask = unsafe { std::slice::from_raw_parts(mask, len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            blend_16bpc_neon_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize, mask)
        };
    }

    /// # Safety
    ///
    /// Has the vertical-OBMC `blend_v` memory contract at 16-bit pixel depth.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn blend_v_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
    ) {
        let dst_w = w * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[w..];
        for y in 0..h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let mut x = 0;
            while x + 8 <= dst_w {
                let offset = y * w + x;
                // SAFETY: x + 8 <= dst_w provides all eight mask values.
                let weights = vmovl_u8(unsafe { vld1_u8(mask.as_ptr().add(x)) });
                // SAFETY: each half is a valid four-pixel group.
                unsafe {
                    blend_16bpc_neon_pixels(
                        dst.add(x),
                        tmp.as_ptr().add(offset),
                        vget_low_u16(weights),
                    )
                };
                // SAFETY: each half is a valid four-pixel group.
                unsafe {
                    blend_16bpc_neon_pixels(
                        dst.add(x + 4),
                        tmp.as_ptr().add(offset + 4),
                        vget_high_u16(weights),
                    )
                };
                x += 8;
            }
            while x < dst_w {
                let weight = u32::from(mask[x]);
                // SAFETY: `x < dst_w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u16;
                // SAFETY: `x < dst_w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_v` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn blend_v_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let len = w as usize * h as usize;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), len) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_v_16bpc_neon_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    /// # Safety
    ///
    /// Has the horizontal-OBMC `blend_h` memory contract at 16-bit pixel depth.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn blend_h_16bpc_neon_inner(
        dst: *mut u16,
        dst_stride: isize,
        tmp: &[u16],
        w: usize,
        h: usize,
    ) {
        let out_h = h * 3 >> 2;
        let mask = &dav1d_obmc_masks.0[h..];
        for y in 0..out_h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst = unsafe {
                dst.cast::<u8>()
                    .offset(y as isize * dst_stride)
                    .cast::<u16>()
            };
            let weights = vdup_n_u16(u16::from(mask[y]));
            let mut x = 0;
            while x + 4 <= w {
                let offset = y * w + x;
                // SAFETY: the next four values are valid in both source rows.
                unsafe { blend_16bpc_neon_pixels(dst.add(x), tmp.as_ptr().add(offset), weights) };
                x += 4;
            }
            while x < w {
                let weight = u32::from(mask[y]);
                // SAFETY: `x < w` is a row-local load.
                let a = u32::from(unsafe { dst.add(x).read() });
                let pixel =
                    ((a * (64 - weight) + u32::from(tmp[y * w + x]) * weight + 32) >> 6) as u16;
                // SAFETY: `x < w` is a row-local store.
                unsafe { dst.add(x).write(pixel) };
                x += 1;
            }
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `blend_h` DSP raw function pointer.
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn blend_h_16bpc_neon(
        dst: *mut DynPixel,
        dst_stride: isize,
        tmp: *const [DynPixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
        _dst: FFISafeRav1dPictureDataComponentOffset,
    ) {
        assert!(w > 0 && h > 0);
        let out_h = h as usize * 3 >> 2;
        // SAFETY: guaranteed by the raw DSP contract.
        let tmp = unsafe { std::slice::from_raw_parts(tmp.cast(), w as usize * out_h) };
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe { blend_h_16bpc_neon_inner(dst.cast(), dst_stride, tmp, w as usize, h as usize) };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn copy_bytes_neon(dst: *mut u8, src: *const u8, len: usize) {
        let mut offset = 0;
        while offset + 16 <= len {
            // SAFETY: each iteration operates on the next in-bounds 16-byte chunk.
            let pixels = unsafe { vld1q_u8(src.add(offset)) };
            // SAFETY: each iteration operates on the next in-bounds 16-byte chunk.
            unsafe { vst1q_u8(dst.add(offset), pixels) };
            offset += 16;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided ranges.
            unsafe { dst.add(offset).write(src.add(offset).read()) };
            offset += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn fill_bytes_neon(dst: *mut u8, value: u8, len: usize) {
        let pixels = vdupq_n_u8(value);
        let mut offset = 0;
        while offset + 16 <= len {
            // SAFETY: each iteration operates on the next in-bounds 16-byte chunk.
            unsafe { vst1q_u8(dst.add(offset), pixels) };
            offset += 16;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided destination range.
            unsafe { dst.add(offset).write(value) };
            offset += 1;
        }
    }

    /// # Safety
    ///
    /// Has the same byte-level memory contract as the 8-bit `emu_edge` DSP
    /// function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn emu_edge_8bpc_neon_inner(
        bw: usize,
        bh: usize,
        iw: usize,
        ih: usize,
        x: isize,
        y: isize,
        dst: *mut u8,
        dst_stride: isize,
        src: *const u8,
        src_stride: isize,
    ) {
        let ref_x = x.clamp(0, iw as isize - 1);
        let ref_y = y.clamp(0, ih as isize - 1);
        // SAFETY: the DSP contract guarantees this reference position is valid.
        let src = unsafe { src.offset(ref_y * src_stride + ref_x) };

        let left_ext = (-x).clamp(0, bw as isize - 1) as usize;
        let right_ext = (x + bw as isize - iw as isize).clamp(0, bw as isize - 1) as usize;
        let top_ext = (-y).clamp(0, bh as isize - 1) as usize;
        let bottom_ext = (y + bh as isize - ih as isize).clamp(0, bh as isize - 1) as usize;
        let center_w = bw - left_ext - right_ext;
        let center_h = bh - top_ext - bottom_ext;

        for row in 0..center_h {
            // SAFETY: all row origins are valid under the DSP contract.
            let dst_row = unsafe { dst.offset((top_ext + row) as isize * dst_stride) };
            // SAFETY: `row < center_h` selects one visible source row.
            let src_row = unsafe { src.offset(row as isize * src_stride) };
            // SAFETY: the visible center is in-bounds in both rows.
            unsafe { copy_bytes_neon(dst_row.add(left_ext), src_row, center_w) };
            if left_ext != 0 {
                // SAFETY: the copied center has at least one byte.
                let value = unsafe { dst_row.add(left_ext).read() };
                // SAFETY: the left extension lies in this destination row.
                unsafe { fill_bytes_neon(dst_row, value, left_ext) };
            }
            if right_ext != 0 {
                // SAFETY: the copied center has at least one byte.
                let value = unsafe { dst_row.add(left_ext + center_w - 1).read() };
                // SAFETY: the right extension lies in this destination row.
                unsafe { fill_bytes_neon(dst_row.add(left_ext + center_w), value, right_ext) };
            }
        }

        // The first and last fully-populated rows are duplicated into the top
        // and bottom extensions, respectively.
        // SAFETY: `center_h > 0` by the edge-emulation contract.
        let first_row = unsafe { dst.offset(top_ext as isize * dst_stride) };
        for row in 0..top_ext {
            // SAFETY: both rows are within the caller-provided destination buffer.
            unsafe { copy_bytes_neon(dst.offset(row as isize * dst_stride), first_row, bw) };
        }
        // SAFETY: `center_h > 0` and this identifies its final row.
        let last_row = unsafe { dst.offset((top_ext + center_h - 1) as isize * dst_stride) };
        for row in 0..bottom_ext {
            // SAFETY: both rows are within the caller-provided destination buffer.
            unsafe {
                copy_bytes_neon(
                    dst.offset((top_ext + center_h + row) as isize * dst_stride),
                    last_row,
                    bw,
                )
            };
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `emu_edge` DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn emu_edge_8bpc_neon(
        bw: isize,
        bh: isize,
        iw: isize,
        ih: isize,
        x: isize,
        y: isize,
        dst: *mut [DynPixel; EMU_EDGE_LEN],
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        _src: *const FFISafe<Rav1dPictureDataComponent>,
    ) {
        assert!(bw > 0 && bh > 0 && iw > 0 && ih > 0);
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            emu_edge_8bpc_neon_inner(
                bw as usize,
                bh as usize,
                iw as usize,
                ih as usize,
                x,
                y,
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
            )
        };
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn copy_u16_neon(dst: *mut u16, src: *const u16, len: usize) {
        let mut offset = 0;
        while offset + 8 <= len {
            // SAFETY: each iteration operates on the next in-bounds eight-pixel chunk.
            let pixels = unsafe { vld1q_u16(src.add(offset)) };
            // SAFETY: each iteration operates on the next in-bounds eight-pixel chunk.
            unsafe { vst1q_u16(dst.add(offset), pixels) };
            offset += 8;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided ranges.
            unsafe { dst.add(offset).write(src.add(offset).read()) };
            offset += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    unsafe fn fill_u16_neon(dst: *mut u16, value: u16, len: usize) {
        let pixels = vdupq_n_u16(value);
        let mut offset = 0;
        while offset + 8 <= len {
            // SAFETY: each iteration operates on the next in-bounds eight-pixel chunk.
            unsafe { vst1q_u16(dst.add(offset), pixels) };
            offset += 8;
        }
        while offset < len {
            // SAFETY: `offset < len` and points into the caller-provided destination range.
            unsafe { dst.add(offset).write(value) };
            offset += 1;
        }
    }

    /// # Safety
    ///
    /// Has the same pixel-level memory contract as the 16-bit `emu_edge` DSP
    /// function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe fn emu_edge_16bpc_neon_inner(
        bw: usize,
        bh: usize,
        iw: usize,
        ih: usize,
        x: isize,
        y: isize,
        dst: *mut u16,
        dst_stride: isize,
        src: *const u16,
        src_stride: isize,
    ) {
        let ref_x = x.clamp(0, iw as isize - 1);
        let ref_y = y.clamp(0, ih as isize - 1);
        // SAFETY: strides are expressed in bytes by the raw DSP interface.
        let src = unsafe {
            src.cast::<u8>()
                .offset(ref_y * src_stride)
                .cast::<u16>()
                .add(ref_x as usize)
        };
        let left_ext = (-x).clamp(0, bw as isize - 1) as usize;
        let right_ext = (x + bw as isize - iw as isize).clamp(0, bw as isize - 1) as usize;
        let top_ext = (-y).clamp(0, bh as isize - 1) as usize;
        let bottom_ext = (y + bh as isize - ih as isize).clamp(0, bh as isize - 1) as usize;
        let center_w = bw - left_ext - right_ext;
        let center_h = bh - top_ext - bottom_ext;

        for row in 0..center_h {
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let dst_row = unsafe {
                dst.cast::<u8>()
                    .offset((top_ext + row) as isize * dst_stride)
                    .cast::<u16>()
            };
            // SAFETY: strides are expressed in bytes by the raw DSP interface.
            let src_row = unsafe {
                src.cast::<u8>()
                    .offset(row as isize * src_stride)
                    .cast::<u16>()
            };
            // SAFETY: the visible center is in-bounds in both rows.
            unsafe { copy_u16_neon(dst_row.add(left_ext), src_row, center_w) };
            if left_ext != 0 {
                // SAFETY: the copied center has at least one pixel.
                let value = unsafe { dst_row.add(left_ext).read() };
                // SAFETY: the left extension lies in this destination row.
                unsafe { fill_u16_neon(dst_row, value, left_ext) };
            }
            if right_ext != 0 {
                // SAFETY: the copied center has at least one pixel.
                let value = unsafe { dst_row.add(left_ext + center_w - 1).read() };
                // SAFETY: the right extension lies in this destination row.
                unsafe { fill_u16_neon(dst_row.add(left_ext + center_w), value, right_ext) };
            }
        }

        // SAFETY: `center_h > 0` by the edge-emulation contract.
        let first_row = unsafe {
            dst.cast::<u8>()
                .offset(top_ext as isize * dst_stride)
                .cast::<u16>()
        };
        for row in 0..top_ext {
            // SAFETY: both rows lie within the caller-provided destination buffer.
            unsafe {
                copy_u16_neon(
                    dst.cast::<u8>()
                        .offset(row as isize * dst_stride)
                        .cast::<u16>(),
                    first_row,
                    bw,
                )
            };
        }
        // SAFETY: `center_h > 0` and this identifies its final row.
        let last_row = unsafe {
            dst.cast::<u8>()
                .offset((top_ext + center_h - 1) as isize * dst_stride)
                .cast::<u16>()
        };
        for row in 0..bottom_ext {
            // SAFETY: both rows lie within the caller-provided destination buffer.
            unsafe {
                copy_u16_neon(
                    dst.cast::<u8>()
                        .offset((top_ext + center_h + row) as isize * dst_stride)
                        .cast::<u16>(),
                    last_row,
                    bw,
                )
            };
        }
    }

    /// # Safety
    ///
    /// Has the same contract as the `emu_edge` DSP raw function pointer.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
    pub(super) unsafe extern "C" fn emu_edge_16bpc_neon(
        bw: isize,
        bh: isize,
        iw: isize,
        ih: isize,
        x: isize,
        y: isize,
        dst: *mut [DynPixel; EMU_EDGE_LEN],
        dst_stride: isize,
        src: *const DynPixel,
        src_stride: isize,
        _src: *const FFISafe<Rav1dPictureDataComponent>,
    ) {
        assert!(bw > 0 && bh > 0 && iw > 0 && ih > 0);
        // SAFETY: forwards the validated dimensions and DSP contract.
        unsafe {
            emu_edge_16bpc_neon_inner(
                bw as usize,
                bh as usize,
                iw as usize,
                ih as usize,
                x,
                y,
                dst.cast(),
                dst_stride,
                src.cast(),
                src_stride,
            )
        };
    }
}

#[cfg(all(test, feature = "rust_simd", target_arch = "aarch64"))]
mod neon_tests {
    use super::*;

    fn w_mask_expected<const SS_HOR: bool, const SS_VER: bool>(
        tmp1: &[i16],
        tmp2: &[i16],
        w: usize,
        h: usize,
        stride: usize,
        sign: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        let mut dst = vec![0xa5; stride * h];
        let mut mask = vec![0xa5; (w >> SS_HOR as usize) * (h >> SS_VER as usize)];
        for y in 0..h {
            let mut x = 0;
            while x < w {
                let offset = y * w + x;
                let m = neon::w_mask_weight(tmp1[offset], tmp2[offset]);
                dst[y * stride + x] = ((i32::from(tmp1[offset]) - i32::from(tmp2[offset]))
                    * i32::from(m)
                    + i32::from(tmp2[offset]) * 64
                    + 512
                    >> 10)
                    .clamp(0, 255) as u8;
                if SS_HOR {
                    let n = neon::w_mask_weight(tmp1[offset + 1], tmp2[offset + 1]);
                    dst[y * stride + x + 1] =
                        ((i32::from(tmp1[offset + 1]) - i32::from(tmp2[offset + 1])) * i32::from(n)
                            + i32::from(tmp2[offset + 1]) * 64
                            + 512
                            >> 10)
                            .clamp(0, 255) as u8;
                    let index = (y >> SS_VER as usize) * (w >> 1) + (x >> 1);
                    mask[index] = if SS_VER {
                        if y & 1 == 0 {
                            m + n
                        } else {
                            ((u16::from(m + n + 2 - sign) + u16::from(mask[index])) >> 2) as u8
                        }
                    } else {
                        (m + n + 1 - sign) >> 1
                    };
                    x += 2;
                } else {
                    mask[y * w + x] = m;
                    x += 1;
                }
            }
        }
        (dst, mask)
    }

    fn test_w_mask<const SS_HOR: bool, const SS_VER: bool>() {
        const STRIDE: usize = 20;
        const W: usize = 12;
        const H: usize = 8;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        for i in 0..W * H {
            tmp1[i] = ((i * 251 % 14_345) as i32 - 5_132) as i16;
            tmp2[i] = ((i * 79 % 14_345) as i32 - 5_132) as i16;
        }
        for sign in 0..=1 {
            let mut got_dst = vec![0xa5; STRIDE * H];
            let mut got_mask = [0xa5; SEG_MASK_LEN];
            let (expected_dst, expected_mask) =
                w_mask_expected::<SS_HOR, SS_VER>(&tmp1, &tmp2, W, H, STRIDE, sign);
            // SAFETY: test buffers provide H rows of W writable bytes and enough mask entries.
            unsafe {
                neon::w_mask_8bpc_neon_inner::<SS_HOR, SS_VER>(
                    got_dst.as_mut_ptr(),
                    STRIDE as isize,
                    &tmp1,
                    &tmp2,
                    W,
                    H,
                    got_mask.as_mut_ptr(),
                    sign,
                )
            };
            assert_eq!(got_dst, expected_dst);
            assert_eq!(
                &got_mask[..expected_mask.len()],
                expected_mask.as_slice(),
                "sign={sign}"
            );
        }
    }

    fn test_w_mask_16bpc<const SS_HOR: bool, const SS_VER: bool>() {
        const STRIDE: usize = 20;
        const W: usize = 12;
        const H: usize = 8;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        for i in 0..W * H {
            tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
            tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
        }
        for bitdepth_max in [1023u16, 4095] {
            for sign in 0..=1 {
                let mut got_dst = vec![0xa5a5; STRIDE * H];
                let mut expected_dst = got_dst.clone();
                let mut got_mask = [0xa5; SEG_MASK_LEN];
                let mut expected_mask = vec![0xa5; (W >> SS_HOR as usize) * (H >> SS_VER as usize)];
                let (round, shift) = if bitdepth_max == 1023 {
                    (524_800, 10)
                } else {
                    (524_416, 8)
                };
                for y in 0..H {
                    let mut x = 0;
                    while x < W {
                        let offset = y * W + x;
                        let m = neon::w_mask_16bpc_weight(tmp1[offset], tmp2[offset]);
                        expected_dst[y * STRIDE + x] = ((i32::from(tmp1[offset]) * i32::from(m)
                            + i32::from(tmp2[offset]) * i32::from(64 - m)
                            + round)
                            >> shift)
                            .clamp(0, i32::from(bitdepth_max))
                            as u16;
                        if SS_HOR {
                            let n = neon::w_mask_16bpc_weight(tmp1[offset + 1], tmp2[offset + 1]);
                            expected_dst[y * STRIDE + x + 1] = ((i32::from(tmp1[offset + 1])
                                * i32::from(n)
                                + i32::from(tmp2[offset + 1]) * i32::from(64 - n)
                                + round)
                                >> shift)
                                .clamp(0, i32::from(bitdepth_max))
                                as u16;
                            let index = (y >> SS_VER as usize) * (W >> 1) + (x >> 1);
                            expected_mask[index] = if SS_VER {
                                if y & 1 == 0 {
                                    m + n
                                } else {
                                    ((u16::from(m + n + 2 - sign)
                                        + u16::from(expected_mask[index]))
                                        >> 2) as u8
                                }
                            } else {
                                (m + n + 1 - sign) >> 1
                            };
                            x += 2;
                        } else {
                            expected_mask[y * W + x] = m;
                            x += 1;
                        }
                    }
                }
                // SAFETY: test buffers provide H rows of W writable u16 pixels and enough mask entries.
                unsafe {
                    neon::w_mask_16bpc_neon_inner::<SS_HOR, SS_VER>(
                        got_dst.as_mut_ptr(),
                        (STRIDE * size_of::<u16>()) as isize,
                        &tmp1,
                        &tmp2,
                        W,
                        H,
                        got_mask.as_mut_ptr(),
                        sign,
                        bitdepth_max,
                    )
                };
                assert_eq!(
                    got_dst, expected_dst,
                    "bitdepth_max={bitdepth_max}, sign={sign}"
                );
                assert_eq!(
                    &got_mask[..expected_mask.len()],
                    expected_mask.as_slice(),
                    "bitdepth_max={bitdepth_max}, sign={sign}"
                );
            }
        }
    }

    #[test]
    fn avg_8bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 80;
        const W: usize = 52;
        const H: usize = 60;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        for i in 0..W * H {
            tmp1[i] = ((i * 97 % 14345) as i32 - 5132) as i16;
            tmp2[i] = ((i * 43 % 14345) as i32 - 5132) as i16;
        }
        let mut got = vec![0xa5; STRIDE * H];
        let mut expected = got.clone();
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                expected[y * STRIDE + x] =
                    ((i32::from(tmp1[i]) + i32::from(tmp2[i]) + 16) >> 5).clamp(0, 255) as u8;
            }
        }

        // SAFETY: `got` has H rows of at least W bytes at the given stride.
        unsafe { neon::avg_8bpc_neon_inner(got.as_mut_ptr(), STRIDE as isize, &tmp1, &tmp2, W, H) };
        assert_eq!(got, expected);
    }

    #[test]
    fn avg_16bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 12;
        const H: usize = 8;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        for i in 0..W * H {
            tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
            tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
        }
        for bitdepth_max in [1023u16, 4095] {
            let mut got = vec![0xa5a5; STRIDE * H];
            let mut expected = got.clone();
            let (round, shift) = if bitdepth_max == 1023 {
                (16_400, 5)
            } else {
                (16_388, 3)
            };
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    expected[y * STRIDE + x] =
                        ((i32::from(tmp1[i]) + i32::from(tmp2[i]) + round) >> shift)
                            .clamp(0, i32::from(bitdepth_max)) as u16;
                }
            }
            // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
            unsafe {
                neon::avg_16bpc_neon_inner(
                    got.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    &tmp1,
                    &tmp2,
                    W,
                    H,
                    bitdepth_max,
                )
            };
            assert_eq!(got, expected, "bitdepth_max={bitdepth_max}");
        }
    }

    #[test]
    fn w_avg_16bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 12;
        const H: usize = 8;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        for i in 0..W * H {
            tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
            tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
        }
        for bitdepth_max in [1023u16, 4095] {
            for weight in [0i16, 5, 16] {
                let mut got = vec![0xa5a5; STRIDE * H];
                let mut expected = got.clone();
                let (round, shift) = if bitdepth_max == 1023 {
                    (131_200, 8)
                } else {
                    (131_104, 6)
                };
                for y in 0..H {
                    for x in 0..W {
                        let i = y * W + x;
                        expected[y * STRIDE + x] = ((i32::from(tmp1[i]) * i32::from(weight)
                            + i32::from(tmp2[i]) * i32::from(16 - weight)
                            + round)
                            >> shift)
                            .clamp(0, i32::from(bitdepth_max))
                            as u16;
                    }
                }
                // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
                unsafe {
                    neon::w_avg_16bpc_neon_inner(
                        got.as_mut_ptr(),
                        (STRIDE * size_of::<u16>()) as isize,
                        &tmp1,
                        &tmp2,
                        W,
                        H,
                        weight,
                        bitdepth_max,
                    )
                };
                assert_eq!(
                    got, expected,
                    "bitdepth_max={bitdepth_max}, weight={weight}"
                );
            }
        }
    }

    #[test]
    fn mask_16bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 12;
        const H: usize = 8;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        let mut mask = vec![0u8; W * H];
        for i in 0..W * H {
            tmp1[i] = ((i * 191 % 57_572) as i32 - 28_780) as i16;
            tmp2[i] = ((i * 457 % 57_572) as i32 - 28_780) as i16;
            mask[i] = (i * 29 % 65) as u8;
        }
        for bitdepth_max in [1023u16, 4095] {
            let mut got = vec![0xa5a5; STRIDE * H];
            let mut expected = got.clone();
            let (round, shift) = if bitdepth_max == 1023 {
                (524_800, 10)
            } else {
                (524_416, 8)
            };
            for y in 0..H {
                for x in 0..W {
                    let i = y * W + x;
                    let weight = i32::from(mask[i]);
                    expected[y * STRIDE + x] =
                        ((i32::from(tmp1[i]) * weight + i32::from(tmp2[i]) * (64 - weight) + round)
                            >> shift)
                            .clamp(0, i32::from(bitdepth_max)) as u16;
                }
            }
            // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
            unsafe {
                neon::mask_16bpc_neon_inner(
                    got.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    &tmp1,
                    &tmp2,
                    W,
                    H,
                    &mask,
                    bitdepth_max,
                )
            };
            assert_eq!(got, expected, "bitdepth_max={bitdepth_max}");
        }
    }

    #[test]
    fn w_mask_444_8bpc_neon_matches_scalar_formula() {
        test_w_mask::<false, false>();
    }

    #[test]
    fn w_mask_422_8bpc_neon_matches_scalar_formula() {
        test_w_mask::<true, false>();
    }

    #[test]
    fn w_mask_420_8bpc_neon_matches_scalar_formula() {
        test_w_mask::<true, true>();
    }

    #[test]
    fn w_mask_444_16bpc_neon_matches_scalar_formula() {
        test_w_mask_16bpc::<false, false>();
    }

    #[test]
    fn w_mask_422_16bpc_neon_matches_scalar_formula() {
        test_w_mask_16bpc::<true, false>();
    }

    #[test]
    fn w_mask_420_16bpc_neon_matches_scalar_formula() {
        test_w_mask_16bpc::<true, true>();
    }

    #[test]
    fn w_avg_8bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 80;
        const W: usize = 52;
        const H: usize = 60;
        const WEIGHT: i16 = 5;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        for i in 0..W * H {
            tmp1[i] = ((i * 97 % 14345) as i32 - 5132) as i16;
            tmp2[i] = ((i * 43 % 14345) as i32 - 5132) as i16;
        }
        let mut got = vec![0xa5; STRIDE * H];
        let mut expected = got.clone();
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                expected[y * STRIDE + x] = ((i32::from(tmp1[i]) * i32::from(WEIGHT)
                    + i32::from(tmp2[i]) * i32::from(16 - WEIGHT)
                    + 128)
                    >> 8)
                    .clamp(0, 255) as u8;
            }
        }

        // SAFETY: `got` has H rows of at least W bytes at the given stride.
        unsafe {
            neon::w_avg_8bpc_neon_inner(
                got.as_mut_ptr(),
                STRIDE as isize,
                &tmp1,
                &tmp2,
                W,
                H,
                WEIGHT,
            )
        };
        assert_eq!(got, expected);
    }

    #[test]
    fn mask_8bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 80;
        const W: usize = 52;
        const H: usize = 60;
        let mut tmp1 = [0i16; COMPINTER_LEN];
        let mut tmp2 = [0i16; COMPINTER_LEN];
        let mut mask = vec![0u8; W * H];
        for i in 0..W * H {
            tmp1[i] = ((i * 97 % 14345) as i32 - 5132) as i16;
            tmp2[i] = ((i * 43 % 14345) as i32 - 5132) as i16;
            mask[i] = (i * 29 % 65) as u8;
        }
        let mut got = vec![0xa5; STRIDE * H];
        let mut expected = got.clone();
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                let weight = i32::from(mask[i]);
                expected[y * STRIDE + x] = ((i32::from(tmp1[i]) * weight
                    + i32::from(tmp2[i]) * (64 - weight)
                    + 512)
                    >> 10)
                    .clamp(0, 255) as u8;
            }
        }

        // SAFETY: `got` has H rows of at least W bytes at the given stride.
        unsafe {
            neon::mask_8bpc_neon_inner(got.as_mut_ptr(), STRIDE as isize, &tmp1, &tmp2, W, H, &mask)
        };
        assert_eq!(got, expected);
    }

    #[test]
    fn blend_8bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 16;
        const W: usize = 8;
        const H: usize = 4;
        let tmp = (0..W * H).map(|i| (i * 97) as u8).collect::<Vec<_>>();
        let mask = (0..W * H).map(|i| (i * 29 % 65) as u8).collect::<Vec<_>>();
        let mut got = (0..STRIDE * H).map(|i| (i * 43) as u8).collect::<Vec<_>>();
        let mut expected = got.clone();
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                let m = u32::from(mask[i]);
                expected[y * STRIDE + x] =
                    ((u32::from(expected[y * STRIDE + x]) * (64 - m) + u32::from(tmp[i]) * m + 32)
                        >> 6) as u8;
            }
        }
        // SAFETY: `got` has H rows of W writable bytes at the given stride.
        unsafe {
            neon::blend_8bpc_neon_inner(got.as_mut_ptr(), STRIDE as isize, &tmp, W, H, &mask)
        };
        assert_eq!(got, expected);
    }

    #[test]
    fn blend_16bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 16;
        const W: usize = 8;
        const H: usize = 4;
        let tmp = (0..W * H).map(|i| (i * 977) as u16).collect::<Vec<_>>();
        let mask = (0..W * H).map(|i| (i * 29 % 65) as u8).collect::<Vec<_>>();
        let mut got = (0..STRIDE * H)
            .map(|i| (i * 379) as u16)
            .collect::<Vec<_>>();
        let mut expected = got.clone();
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                let m = u32::from(mask[i]);
                expected[y * STRIDE + x] =
                    ((u32::from(expected[y * STRIDE + x]) * (64 - m) + u32::from(tmp[i]) * m + 32)
                        >> 6) as u16;
            }
        }
        // SAFETY: `got` has H rows of W writable u16 pixels at the byte stride.
        unsafe {
            neon::blend_16bpc_neon_inner(
                got.as_mut_ptr(),
                (STRIDE * size_of::<u16>()) as isize,
                &tmp,
                W,
                H,
                &mask,
            )
        };
        assert_eq!(got, expected);
    }

    #[test]
    fn blend_v_8bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 16;
        const H: usize = 8;
        const DST_W: usize = W * 3 / 4;
        let tmp = (0..W * H).map(|i| (i * 97) as u8).collect::<Vec<_>>();
        let mut got = (0..STRIDE * H).map(|i| (i * 43) as u8).collect::<Vec<_>>();
        let mut expected = got.clone();
        let mask = &dav1d_obmc_masks.0[W..];
        for y in 0..H {
            for x in 0..DST_W {
                let m = u32::from(mask[x]);
                expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                    + u32::from(tmp[y * W + x]) * m
                    + 32)
                    >> 6) as u8;
            }
        }
        // SAFETY: `got` has H rows of DST_W writable bytes at the given stride.
        unsafe { neon::blend_v_8bpc_neon_inner(got.as_mut_ptr(), STRIDE as isize, &tmp, W, H) };
        assert_eq!(got, expected);
    }

    #[test]
    fn blend_v_16bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 16;
        const H: usize = 8;
        const DST_W: usize = W * 3 / 4;
        let tmp = (0..W * H).map(|i| (i * 977) as u16).collect::<Vec<_>>();
        let mut got = (0..STRIDE * H)
            .map(|i| (i * 379) as u16)
            .collect::<Vec<_>>();
        let mut expected = got.clone();
        let mask = &dav1d_obmc_masks.0[W..];
        for y in 0..H {
            for x in 0..DST_W {
                let m = u32::from(mask[x]);
                expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                    + u32::from(tmp[y * W + x]) * m
                    + 32)
                    >> 6) as u16;
            }
        }
        // SAFETY: `got` has H rows of DST_W writable u16 pixels at the byte stride.
        unsafe {
            neon::blend_v_16bpc_neon_inner(
                got.as_mut_ptr(),
                (STRIDE * size_of::<u16>()) as isize,
                &tmp,
                W,
                H,
            )
        };
        assert_eq!(got, expected);
    }

    #[test]
    fn blend_h_8bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 16;
        const H: usize = 8;
        const OUT_H: usize = H * 3 / 4;
        let tmp = (0..W * OUT_H).map(|i| (i * 97) as u8).collect::<Vec<_>>();
        let mut got = (0..STRIDE * OUT_H)
            .map(|i| (i * 43) as u8)
            .collect::<Vec<_>>();
        let mut expected = got.clone();
        let mask = &dav1d_obmc_masks.0[H..];
        for y in 0..OUT_H {
            let m = u32::from(mask[y]);
            for x in 0..W {
                expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                    + u32::from(tmp[y * W + x]) * m
                    + 32)
                    >> 6) as u8;
            }
        }
        // SAFETY: `got` has OUT_H rows of W writable bytes at the given stride.
        unsafe { neon::blend_h_8bpc_neon_inner(got.as_mut_ptr(), STRIDE as isize, &tmp, W, H) };
        assert_eq!(got, expected);
    }

    #[test]
    fn blend_h_16bpc_neon_matches_scalar_formula() {
        const STRIDE: usize = 24;
        const W: usize = 16;
        const H: usize = 8;
        const OUT_H: usize = H * 3 / 4;
        let tmp = (0..W * OUT_H).map(|i| (i * 977) as u16).collect::<Vec<_>>();
        let mut got = (0..STRIDE * OUT_H)
            .map(|i| (i * 379) as u16)
            .collect::<Vec<_>>();
        let mut expected = got.clone();
        let mask = &dav1d_obmc_masks.0[H..];
        for y in 0..OUT_H {
            let m = u32::from(mask[y]);
            for x in 0..W {
                expected[y * STRIDE + x] = ((u32::from(expected[y * STRIDE + x]) * (64 - m)
                    + u32::from(tmp[y * W + x]) * m
                    + 32)
                    >> 6) as u16;
            }
        }
        // SAFETY: `got` has OUT_H rows of W writable u16 pixels at the byte stride.
        unsafe {
            neon::blend_h_16bpc_neon_inner(
                got.as_mut_ptr(),
                (STRIDE * size_of::<u16>()) as isize,
                &tmp,
                W,
                H,
            )
        };
        assert_eq!(got, expected);
    }

    #[test]
    fn emu_edge_8bpc_neon_matches_clamped_source() {
        const SRC_STRIDE: usize = 24;
        const DST_STRIDE: usize = 32;
        const IW: usize = 19;
        const IH: usize = 11;
        const BW: usize = 23;
        const BH: usize = 15;
        let src = (0..SRC_STRIDE * IH)
            .map(|i| (i * 97) as u8)
            .collect::<Vec<_>>();
        for (x, y) in [(-5, -4), (6, 3)] {
            let mut got = vec![0xa5; DST_STRIDE * BH];
            let mut expected = got.clone();
            for row in 0..BH {
                for col in 0..BW {
                    let src_y = (y + row as isize).clamp(0, IH as isize - 1) as usize;
                    let src_x = (x + col as isize).clamp(0, IW as isize - 1) as usize;
                    expected[row * DST_STRIDE + col] = src[src_y * SRC_STRIDE + src_x];
                }
            }
            // SAFETY: all dimensions and strides describe the allocated test buffers.
            unsafe {
                neon::emu_edge_8bpc_neon_inner(
                    BW,
                    BH,
                    IW,
                    IH,
                    x,
                    y,
                    got.as_mut_ptr(),
                    DST_STRIDE as isize,
                    src.as_ptr(),
                    SRC_STRIDE as isize,
                )
            };
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn emu_edge_16bpc_neon_matches_clamped_source() {
        const SRC_STRIDE: usize = 24;
        const DST_STRIDE: usize = 32;
        const IW: usize = 19;
        const IH: usize = 11;
        const BW: usize = 23;
        const BH: usize = 15;
        let src = (0..SRC_STRIDE * IH)
            .map(|i| (i * 977) as u16)
            .collect::<Vec<_>>();
        for (x, y) in [(-5, -4), (6, 3)] {
            let mut got = vec![0xa5a5; DST_STRIDE * BH];
            let mut expected = got.clone();
            for row in 0..BH {
                for col in 0..BW {
                    let src_y = (y + row as isize).clamp(0, IH as isize - 1) as usize;
                    let src_x = (x + col as isize).clamp(0, IW as isize - 1) as usize;
                    expected[row * DST_STRIDE + col] = src[src_y * SRC_STRIDE + src_x];
                }
            }
            // SAFETY: all dimensions and byte strides describe the allocated test buffers.
            unsafe {
                neon::emu_edge_16bpc_neon_inner(
                    BW,
                    BH,
                    IW,
                    IH,
                    x,
                    y,
                    got.as_mut_ptr(),
                    (DST_STRIDE * size_of::<u16>()) as isize,
                    src.as_ptr(),
                    (SRC_STRIDE * size_of::<u16>()) as isize,
                )
            };
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn bilin_8bpc_neon_matches_scalar_formula() {
        const W: usize = 13;
        const H: usize = 8;
        const SRC_STRIDE: usize = 20;
        const DST_STRIDE: usize = 24;
        let src = (0..SRC_STRIDE * (H + 1))
            .map(|i| ((i * 73 + 19) & 255) as u8)
            .collect::<Vec<_>>();

        for (mx, my) in [(0, 0), (7, 0), (0, 5), (7, 5)] {
            let mut got_dst = vec![0xa5; DST_STRIDE * H];
            let mut expected_dst = got_dst.clone();
            let mut got_tmp = vec![0xa5a5u16 as i16; W * H];
            let mut expected_tmp = got_tmp.clone();
            for y in 0..H {
                for x in 0..W {
                    let a = i32::from(src[y * SRC_STRIDE + x]);
                    let b = i32::from(src[y * SRC_STRIDE + x + 1]);
                    let below = i32::from(src[(y + 1) * SRC_STRIDE + x]);
                    let below_right = i32::from(src[(y + 1) * SRC_STRIDE + x + 1]);
                    let h0 = 16 * a + mx * (b - a);
                    let h1 = 16 * below + mx * (below_right - below);
                    let (put, prep) = match (mx, my) {
                        (0, 0) => (a, a << 4),
                        (_, 0) => ((h0 + 8) >> 4, h0),
                        (0, _) => (
                            (16 * a + my * (below - a) + 8) >> 4,
                            16 * a + my * (below - a),
                        ),
                        _ => (
                            (16 * h0 + my * (h1 - h0) + 128) >> 8,
                            (16 * h0 + my * (h1 - h0) + 8) >> 4,
                        ),
                    };
                    expected_dst[y * DST_STRIDE + x] = put as u8;
                    expected_tmp[y * W + x] = prep as i16;
                }
            }
            // SAFETY: source has the one extra row and column required by bilinear MC.
            unsafe {
                neon::put_bilin_8bpc_neon_inner(
                    got_dst.as_mut_ptr(),
                    DST_STRIDE as isize,
                    src.as_ptr(),
                    SRC_STRIDE as isize,
                    W,
                    H,
                    mx as i16,
                    my as i16,
                );
                neon::prep_bilin_8bpc_neon_inner(
                    got_tmp.as_mut_ptr(),
                    src.as_ptr(),
                    SRC_STRIDE as isize,
                    W,
                    H,
                    mx as i16,
                    my as i16,
                );
            }
            assert_eq!(got_dst, expected_dst, "mx={mx}, my={my}");
            assert_eq!(got_tmp, expected_tmp, "mx={mx}, my={my}");
        }
    }

    #[test]
    fn bilin_16bpc_neon_matches_scalar_formula() {
        const W: usize = 13;
        const H: usize = 8;
        const SRC_STRIDE: usize = 20;
        const DST_STRIDE: usize = 24;
        for bitdepth_max in [1023u16, 4095] {
            let ib = if bitdepth_max == 1023 { 4 } else { 2 };
            let src = (0..SRC_STRIDE * (H + 1))
                .map(|i| ((i * 997 + 113) as u16) & bitdepth_max)
                .collect::<Vec<_>>();
            for (mx, my) in [(0, 0), (7, 0), (0, 5), (7, 5)] {
                let mut got_dst = vec![0xa5a5; DST_STRIDE * H];
                let mut expected_dst = got_dst.clone();
                let mut got_tmp = vec![0xa5a5u16 as i16; W * H];
                let mut expected_tmp = got_tmp.clone();
                for y in 0..H {
                    for x in 0..W {
                        let a = i32::from(src[y * SRC_STRIDE + x]);
                        let b = i32::from(src[y * SRC_STRIDE + x + 1]);
                        let below = i32::from(src[(y + 1) * SRC_STRIDE + x]);
                        let below_right = i32::from(src[(y + 1) * SRC_STRIDE + x + 1]);
                        let h0 = 16 * a + mx * (b - a);
                        let h1 = 16 * below + mx * (below_right - below);
                        let h0 = if ib == 4 { h0 } else { (h0 + 2) >> 2 };
                        let h1 = if ib == 4 { h1 } else { (h1 + 2) >> 2 };
                        let (put, prep) = match (mx, my) {
                            (0, 0) => (a, (a << ib) - 8192),
                            (_, 0) => {
                                let put = if ib == 4 {
                                    (h0 + 8) >> 4
                                } else {
                                    (h0 + 2) >> 2
                                };
                                (put, h0 - 8192)
                            }
                            (0, _) => {
                                let sum = 16 * a + my * (below - a);
                                let prep = if ib == 4 { sum } else { (sum + 2) >> 2 };
                                ((sum + 8) >> 4, prep - 8192)
                            }
                            _ => {
                                let sum = 16 * h0 + my * (h1 - h0);
                                let put = if ib == 4 {
                                    (sum + 128) >> 8
                                } else {
                                    (sum + 32) >> 6
                                };
                                (put, ((sum + 8) >> 4) - 8192)
                            }
                        };
                        expected_dst[y * DST_STRIDE + x] = put as u16;
                        expected_tmp[y * W + x] = prep as i16;
                    }
                }
                // SAFETY: source has the one extra row and column required by bilinear MC.
                unsafe {
                    neon::put_bilin_16bpc_neon_inner(
                        got_dst.as_mut_ptr(),
                        (DST_STRIDE * size_of::<u16>()) as isize,
                        src.as_ptr(),
                        (SRC_STRIDE * size_of::<u16>()) as isize,
                        W,
                        H,
                        mx as i16,
                        my as i16,
                        bitdepth_max,
                    );
                    neon::prep_bilin_16bpc_neon_inner(
                        got_tmp.as_mut_ptr(),
                        src.as_ptr(),
                        (SRC_STRIDE * size_of::<u16>()) as isize,
                        W,
                        H,
                        mx as i16,
                        my as i16,
                        bitdepth_max,
                    );
                }
                assert_eq!(
                    got_dst, expected_dst,
                    "bdmax={bitdepth_max}, mx={mx}, my={my}"
                );
                assert_eq!(
                    got_tmp, expected_tmp,
                    "bdmax={bitdepth_max}, mx={mx}, my={my}"
                );
            }
        }
    }

    #[test]
    fn scaled_bilin_8bpc_neon_matches_scalar_formula() {
        const W: usize = 13;
        const H: usize = 8;
        const SRC_STRIDE: usize = 64;
        const DST_STRIDE: usize = 24;
        const MX: usize = 341;
        const MY: usize = 527;
        const DX: usize = 723;
        const DY: usize = 901;
        let tmp_h = ((H - 1) * DY + MY >> 10) + 2;
        let src = (0..SRC_STRIDE * tmp_h)
            .map(|i| ((i * 53 + 37) & 255) as u8)
            .collect::<Vec<_>>();
        let mut mid = [[0i16; MID_STRIDE]; 257];
        for y in 0..tmp_h {
            let mut imx = MX;
            let mut offset = 0;
            for x in 0..W {
                let a = i16::from(src[y * SRC_STRIDE + offset]);
                let b = i16::from(src[y * SRC_STRIDE + offset + 1]);
                mid[y][x] = 16 * a + ((imx >> 6) as i16) * (b - a);
                imx += DX;
                offset += imx >> 10;
                imx &= 1023;
            }
        }
        let mut expected_dst = vec![0xa5; DST_STRIDE * H];
        let mut expected_tmp = vec![0xa5a5u16 as i16; W * H];
        let mut my = MY;
        let mut row = 0;
        for y in 0..H {
            let fraction = (my >> 6) as i32;
            for x in 0..W {
                let a = i32::from(mid[row][x]);
                let b = i32::from(mid[row + 1][x]);
                expected_dst[y * DST_STRIDE + x] = ((16 * a + fraction * (b - a) + 128) >> 8) as u8;
                expected_tmp[y * W + x] = ((16 * a + fraction * (b - a) + 8) >> 4) as i16;
            }
            my += DY;
            row += my >> 10;
            my &= 1023;
        }
        let mut got_dst = vec![0xa5; DST_STRIDE * H];
        let mut got_tmp = vec![0xa5a5u16 as i16; W * H];
        // SAFETY: source dimensions cover all scaled source rows and positions.
        unsafe {
            neon::put_bilin_scaled_8bpc_neon_inner(
                got_dst.as_mut_ptr(),
                DST_STRIDE as isize,
                src.as_ptr(),
                SRC_STRIDE as isize,
                W,
                H,
                MX,
                MY,
                DX,
                DY,
            );
            neon::prep_bilin_scaled_8bpc_neon_inner(
                got_tmp.as_mut_ptr(),
                src.as_ptr(),
                SRC_STRIDE as isize,
                W,
                H,
                MX,
                MY,
                DX,
                DY,
            );
        }
        assert_eq!(got_dst, expected_dst);
        assert_eq!(got_tmp, expected_tmp);
    }

    #[test]
    fn scaled_bilin_16bpc_neon_matches_scalar_formula() {
        const W: usize = 13;
        const H: usize = 8;
        const STRIDE: usize = 64;
        const MX: usize = 341;
        const MY: usize = 527;
        const DX: usize = 723;
        const DY: usize = 901;
        let tmp_h = ((H - 1) * DY + MY >> 10) + 2;
        for bitdepth_max in [1023u16, 4095] {
            let ib = if bitdepth_max == 1023 { 4 } else { 2 };
            let src = (0..STRIDE * tmp_h)
                .map(|i| ((i * 997 + 113) as u16) & bitdepth_max)
                .collect::<Vec<_>>();
            let mut mid = [[0i16; MID_STRIDE]; 257];
            for y in 0..tmp_h {
                let (mut imx, mut offset) = (MX, 0);
                for x in 0..W {
                    let a = i32::from(src[y * STRIDE + offset]);
                    let b = i32::from(src[y * STRIDE + offset + 1]);
                    let sum = 16 * a + ((imx >> 6) as i32) * (b - a);
                    mid[y][x] = if ib == 4 { sum } else { (sum + 2) >> 2 } as i16;
                    imx += DX;
                    offset += imx >> 10;
                    imx &= 1023;
                }
            }
            let mut expected_dst = vec![0xa5a5; STRIDE * H];
            let mut expected_tmp = vec![0xa5a5u16 as i16; W * H];
            let (mut my, mut row) = (MY, 0);
            for y in 0..H {
                let fraction = (my >> 6) as i32;
                for x in 0..W {
                    let a = i32::from(mid[row][x]);
                    let b = i32::from(mid[row + 1][x]);
                    let sum = 16 * a + fraction * (b - a);
                    expected_dst[y * STRIDE + x] = if ib == 4 {
                        ((sum + 128) >> 8) as u16
                    } else {
                        ((sum + 32) >> 6) as u16
                    };
                    expected_tmp[y * W + x] = ((sum + 8) >> 4) as i16 - 8192;
                }
                my += DY;
                row += my >> 10;
                my &= 1023;
            }
            let mut got_dst = vec![0xa5a5; STRIDE * H];
            let mut got_tmp = vec![0xa5a5u16 as i16; W * H];
            // SAFETY: source dimensions cover all scaled source rows and positions.
            unsafe {
                neon::put_bilin_scaled_16bpc_neon_inner(
                    got_dst.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    src.as_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    W,
                    H,
                    MX,
                    MY,
                    DX,
                    DY,
                    bitdepth_max,
                );
                neon::prep_bilin_scaled_16bpc_neon_inner(
                    got_tmp.as_mut_ptr(),
                    src.as_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    W,
                    H,
                    MX,
                    MY,
                    DX,
                    DY,
                    bitdepth_max,
                );
            }
            assert_eq!(got_dst, expected_dst, "bdmax={bitdepth_max}");
            assert_eq!(got_tmp, expected_tmp, "bdmax={bitdepth_max}");
        }
    }

    #[test]
    fn dot_8_neon_matches_scalar_filters() {
        let samples = [3u8, 17, 59, 101, 149, 203, 227, 251];
        for filters in &dav1d_mc_subpel_filters.0 {
            for filter in filters {
                let expected = samples
                    .iter()
                    .zip(filter.iter())
                    .map(|(&sample, &coeff)| i32::from(sample) * i32::from(coeff))
                    .sum::<i32>();
                // SAFETY: `samples` provides the eight consecutive input values.
                assert_eq!(
                    unsafe { neon::dot_8_u8_neon(samples.as_ptr(), &filter) },
                    expected
                );
            }
        }
    }

    #[test]
    fn dot_8_highbd_neon_matches_scalar_filters() {
        let samples = [3u16, 17, 59, 101, 149, 203, 227, 1023];
        for filters in &dav1d_mc_subpel_filters.0 {
            for filter in filters {
                let expected = samples
                    .iter()
                    .zip(filter.iter())
                    .map(|(&s, &c)| i32::from(s) * i32::from(c))
                    .sum::<i32>();
                // SAFETY: `samples` provides exactly eight 10-bit values.
                assert_eq!(
                    unsafe { neon::dot_8_u16_neon(samples.as_ptr(), filter) },
                    expected
                );
            }
        }
    }

    #[test]
    fn scaled_8tap_8bpc_neon_matches_scalar_formula() {
        const W: usize = 13;
        const H: usize = 8;
        const STRIDE: usize = 80;
        const MX: usize = 341;
        const MY: usize = 527;
        const DX: usize = 723;
        const DY: usize = 901;
        let tmp_h = ((H - 1) * DY + MY >> 10) + 8;
        let src = (0..STRIDE * tmp_h)
            .map(|i| ((i * 53 + 37) & 255) as u8)
            .collect::<Vec<_>>();
        let filter = Filter2d::Regular8Tap;
        let (hf, vf) = filter.hv();
        let mut mid = [[0i16; MID_STRIDE]; 263];
        for y in 0..tmp_h {
            let (mut imx, mut ioff) = (MX, 0usize);
            for x in 0..W {
                mid[y][x] = match get_filter(imx >> 6, W, hf) {
                    Some(f) => {
                        ((0..8)
                            .map(|tap| i32::from(src[y * STRIDE + ioff + tap]) * i32::from(f[tap]))
                            .sum::<i32>()
                            + 2
                            >> 2) as i16
                    }
                    None => i16::from(src[y * STRIDE + ioff + 3]) << 4,
                };
                imx += DX;
                ioff += imx >> 10;
                imx &= 1023;
            }
        }
        let mut expected_dst = vec![0xa5; STRIDE * H];
        let mut expected_tmp = vec![0xa5a5u16 as i16; W * H];
        let mut got_mid = [[0i16; MID_STRIDE]; 263];
        // SAFETY: the source has every scaled 8-tap row and horizontal window needed.
        unsafe {
            neon::prep_scaled_8tap_8bpc_neon_mid(
                &mut got_mid,
                src.as_ptr().add(3 * STRIDE + 3),
                STRIDE as isize,
                W,
                H,
                MX,
                MY,
                DX,
                DY,
                filter,
            )
        };
        assert_eq!(&got_mid[..tmp_h], &mid[..tmp_h]);
        let (mut my, mut row) = (MY, 0);
        for y in 0..H {
            let fv = get_filter(my >> 6, H, vf);
            for x in 0..W {
                let value = match fv {
                    Some(f) => (0..8)
                        .map(|tap| i32::from(mid[row + tap][x]) * i32::from(f[tap]))
                        .sum::<i32>(),
                    None => i32::from(mid[row + 3][x]),
                };
                if let Some(f) = fv {
                    let s = [
                        mid[row][x],
                        mid[row + 1][x],
                        mid[row + 2][x],
                        mid[row + 3][x],
                        mid[row + 4][x],
                        mid[row + 5][x],
                        mid[row + 6][x],
                        mid[row + 7][x],
                    ];
                    // SAFETY: `s` contains the eight prepared vertical samples.
                    assert_eq!(unsafe { neon::dot_8_i16_slice_neon(&s, f) }, value);
                }
                expected_dst[y * STRIDE + x] = match fv {
                    Some(_) => ((value + 128) >> 8).clamp(0, 255) as u8,
                    None => ((value + 8) >> 4).clamp(0, 255) as u8,
                };
                expected_tmp[y * W + x] = match fv {
                    Some(_) => ((value + 32) >> 6) as i16 - 8192,
                    None => value as i16 - 8192,
                };
            }
            my += DY;
            row += my >> 10;
            my &= 1023;
        }
        let mut got_dst = vec![0xa5; STRIDE * H];
        let mut got_tmp = vec![0xa5a5u16 as i16; W * H];
        // SAFETY: the source has every scaled 8-tap row and horizontal window needed.
        unsafe {
            neon::put_8tap_scaled_8bpc_neon_inner(
                got_dst.as_mut_ptr(),
                STRIDE as isize,
                src.as_ptr().add(3 * STRIDE + 3),
                STRIDE as isize,
                W,
                H,
                MX,
                MY,
                DX,
                DY,
                filter,
            );
            neon::prep_8tap_scaled_8bpc_neon_inner(
                got_tmp.as_mut_ptr(),
                src.as_ptr().add(3 * STRIDE + 3),
                STRIDE as isize,
                W,
                H,
                MX,
                MY,
                DX,
                DY,
                filter,
            );
        }
        assert_eq!(got_dst, expected_dst);
        assert_eq!(got_tmp, expected_tmp);
    }

    #[test]
    fn scaled_8tap_16bpc_neon_matches_scalar_formula() {
        const W: usize = 13;
        const H: usize = 8;
        const STRIDE: usize = 80;
        const MX: usize = 341;
        const MY: usize = 527;
        const DX: usize = 723;
        const DY: usize = 901;
        let tmp_h = ((H - 1) * DY + MY >> 10) + 8;
        let filter = Filter2d::Regular8Tap;
        let (hf, vf) = filter.hv();
        for bitdepth_max in [1023u16, 4095] {
            let ib = if bitdepth_max == 1023 { 4 } else { 2 };
            let src = (0..STRIDE * tmp_h)
                .map(|i| ((i * 997 + 113) as u16) & bitdepth_max)
                .collect::<Vec<_>>();
            let mut mid = [[0i16; MID_STRIDE]; 263];
            for y in 0..tmp_h {
                let (mut imx, mut ioff) = (MX, 0usize);
                for x in 0..W {
                    mid[y][x] = match get_filter(imx >> 6, W, hf) {
                        Some(f) => {
                            let sum = (0..8)
                                .map(|tap| {
                                    i32::from(src[y * STRIDE + ioff + tap]) * i32::from(f[tap])
                                })
                                .sum::<i32>();
                            match ib {
                                4 => ((sum + 2) >> 2) as i16,
                                2 => ((sum + 8) >> 4) as i16,
                                _ => unreachable!(),
                            }
                        }
                        None => i16::try_from(src[y * STRIDE + ioff + 3]).unwrap() << ib,
                    };
                    imx += DX;
                    ioff += imx >> 10;
                    imx &= 1023;
                }
            }
            let mut got_mid = [[0i16; MID_STRIDE]; 263];
            // SAFETY: the source has every scaled 8-tap row and horizontal window needed.
            unsafe {
                neon::prep_scaled_8tap_16bpc_neon_mid(
                    &mut got_mid,
                    src.as_ptr().add(3 * STRIDE + 3),
                    (STRIDE * size_of::<u16>()) as isize,
                    W,
                    H,
                    MX,
                    MY,
                    DX,
                    DY,
                    bitdepth_max,
                    filter,
                )
            };
            assert_eq!(&got_mid[..tmp_h], &mid[..tmp_h], "bdmax={bitdepth_max}");

            let mut expected_dst = vec![0xa5a5; STRIDE * H];
            let mut expected_tmp = vec![0xa5a5u16 as i16; W * H];
            let (mut my, mut row) = (MY, 0usize);
            for y in 0..H {
                let fv = get_filter(my >> 6, H, vf);
                for x in 0..W {
                    let value = match fv {
                        Some(f) => (0..8)
                            .map(|tap| i32::from(mid[row + tap][x]) * i32::from(f[tap]))
                            .sum::<i32>(),
                        None => i32::from(mid[row + 3][x]),
                    };
                    expected_dst[y * STRIDE + x] = match fv {
                        Some(_) => match ib {
                            4 => ((value + 512) >> 10).clamp(0, i32::from(bitdepth_max)) as u16,
                            2 => ((value + 128) >> 8).clamp(0, i32::from(bitdepth_max)) as u16,
                            _ => unreachable!(),
                        },
                        None => ((value + (1 << (ib - 1))) >> ib).clamp(0, i32::from(bitdepth_max))
                            as u16,
                    };
                    expected_tmp[y * W + x] = match fv {
                        Some(_) => ((value + 32) >> 6) as i16 - 8192,
                        None => value as i16 - 8192,
                    };
                }
                my += DY;
                row += my >> 10;
                my &= 1023;
            }
            let mut got_dst = vec![0xa5a5; STRIDE * H];
            let mut got_tmp = vec![0xa5a5u16 as i16; W * H];
            // SAFETY: the source has every scaled 8-tap row and horizontal window needed.
            unsafe {
                neon::put_8tap_scaled_16bpc_neon_inner(
                    got_dst.as_mut_ptr(),
                    (STRIDE * size_of::<u16>()) as isize,
                    src.as_ptr().add(3 * STRIDE + 3),
                    (STRIDE * size_of::<u16>()) as isize,
                    W,
                    H,
                    MX,
                    MY,
                    DX,
                    DY,
                    bitdepth_max,
                    filter,
                );
                neon::prep_8tap_scaled_16bpc_neon_inner(
                    got_tmp.as_mut_ptr(),
                    src.as_ptr().add(3 * STRIDE + 3),
                    (STRIDE * size_of::<u16>()) as isize,
                    W,
                    H,
                    MX,
                    MY,
                    DX,
                    DY,
                    bitdepth_max,
                    filter,
                );
            }
            assert_eq!(got_dst, expected_dst, "bdmax={bitdepth_max}");
            assert_eq!(got_tmp, expected_tmp, "bdmax={bitdepth_max}");
        }
    }

    #[test]
    fn warp_8bpc_neon_matches_scalar_formula() {
        const SRC_STRIDE: usize = 32;
        const DST_STRIDE: usize = 12;
        const TMP_STRIDE: usize = 11;
        const ABCD: [i16; 4] = [99, -57, 73, 51];
        let src = (0..SRC_STRIDE * 15)
            .map(|i| ((i * 53 + 37) & 255) as u8)
            .collect::<Vec<_>>();
        let mut mid = [[0i16; 8]; 15];
        for y in 0..15 {
            let row_mx = y as i32 * i32::from(ABCD[1]);
            for x in 0..8 {
                let filter = &dav1d_mc_warp_filter
                    [(64 + ((row_mx + x as i32 * i32::from(ABCD[0]) + 512) >> 10)) as usize];
                let sum = (0..8)
                    .map(|tap| i32::from(src[y * SRC_STRIDE + x + tap]) * i32::from(filter[tap]))
                    .sum::<i32>();
                mid[y][x] = ((sum + 4) >> 3) as i16;
            }
        }
        let mut expected_dst = vec![0xa5; DST_STRIDE * 8];
        let mut expected_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
        for y in 0..8 {
            let row_my = y as i32 * i32::from(ABCD[3]);
            for x in 0..8 {
                let filter = &dav1d_mc_warp_filter
                    [(64 + ((row_my + x as i32 * i32::from(ABCD[2]) + 512) >> 10)) as usize];
                let sum = (0..8)
                    .map(|tap| i32::from(mid[y + tap][x]) * i32::from(filter[tap]))
                    .sum::<i32>();
                expected_dst[y * DST_STRIDE + x] = ((sum + 1024) >> 11).clamp(0, 255) as u8;
                expected_tmp[y * TMP_STRIDE + x] = ((sum + 64) >> 7) as i16 - 8192;
            }
        }
        let mut got_dst = vec![0xa5; DST_STRIDE * 8];
        let mut got_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
        // SAFETY: the source has 3-pixel padding on all sides of the 8x8 warp block.
        unsafe {
            neon::warp_affine_8x8_8bpc_neon_inner(
                got_dst.as_mut_ptr(),
                DST_STRIDE as isize,
                src.as_ptr().add(3 * SRC_STRIDE + 3),
                SRC_STRIDE as isize,
                &ABCD,
                0,
                0,
            );
            neon::warp_affine_8x8t_8bpc_neon_inner(
                got_tmp.as_mut_ptr(),
                TMP_STRIDE,
                src.as_ptr().add(3 * SRC_STRIDE + 3),
                SRC_STRIDE as isize,
                &ABCD,
                0,
                0,
            );
        }
        assert_eq!(got_dst, expected_dst);
        assert_eq!(got_tmp, expected_tmp);
    }

    #[test]
    fn warp_16bpc_neon_matches_scalar_formula() {
        const SRC_STRIDE: usize = 32;
        const DST_STRIDE: usize = 12;
        const TMP_STRIDE: usize = 11;
        const ABCD: [i16; 4] = [99, -57, 73, 51];
        for bitdepth_max in [1023u16, 4095] {
            let ib = if bitdepth_max == 1023 { 4 } else { 2 };
            let src = (0..SRC_STRIDE * 15)
                .map(|i| ((i * 997 + 113) as u16) & bitdepth_max)
                .collect::<Vec<_>>();
            let mut mid = [[0i16; 8]; 15];
            for y in 0..15 {
                let row_mx = y as i32 * i32::from(ABCD[1]);
                for x in 0..8 {
                    let filter = &dav1d_mc_warp_filter
                        [(64 + ((row_mx + x as i32 * i32::from(ABCD[0]) + 512) >> 10)) as usize];
                    let sum = (0..8)
                        .map(|tap| {
                            i32::from(src[y * SRC_STRIDE + x + tap]) * i32::from(filter[tap])
                        })
                        .sum::<i32>();
                    mid[y][x] = match ib {
                        4 => ((sum + 4) >> 3) as i16,
                        2 => ((sum + 16) >> 5) as i16,
                        _ => unreachable!(),
                    };
                }
            }
            let mut expected_dst = vec![0xa5a5; DST_STRIDE * 8];
            let mut expected_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
            for y in 0..8 {
                let row_my = y as i32 * i32::from(ABCD[3]);
                for x in 0..8 {
                    let filter = &dav1d_mc_warp_filter
                        [(64 + ((row_my + x as i32 * i32::from(ABCD[2]) + 512) >> 10)) as usize];
                    let sum = (0..8)
                        .map(|tap| i32::from(mid[y + tap][x]) * i32::from(filter[tap]))
                        .sum::<i32>();
                    expected_dst[y * DST_STRIDE + x] = match ib {
                        4 => ((sum + 1024) >> 11).clamp(0, i32::from(bitdepth_max)) as u16,
                        2 => ((sum + 256) >> 9).clamp(0, i32::from(bitdepth_max)) as u16,
                        _ => unreachable!(),
                    };
                    expected_tmp[y * TMP_STRIDE + x] = ((sum + 64) >> 7) as i16 - 8192;
                }
            }
            let mut got_dst = vec![0xa5a5; DST_STRIDE * 8];
            let mut got_tmp = vec![0xa5a5u16 as i16; TMP_STRIDE * 8];
            // SAFETY: the source has 3-pixel padding on all sides of the 8x8 warp block.
            unsafe {
                neon::warp_affine_8x8_16bpc_neon_inner(
                    got_dst.as_mut_ptr(),
                    (DST_STRIDE * size_of::<u16>()) as isize,
                    src.as_ptr().add(3 * SRC_STRIDE + 3),
                    (SRC_STRIDE * size_of::<u16>()) as isize,
                    &ABCD,
                    0,
                    0,
                    bitdepth_max,
                );
                neon::warp_affine_8x8t_16bpc_neon_inner(
                    got_tmp.as_mut_ptr(),
                    TMP_STRIDE,
                    src.as_ptr().add(3 * SRC_STRIDE + 3),
                    (SRC_STRIDE * size_of::<u16>()) as isize,
                    &ABCD,
                    0,
                    0,
                    bitdepth_max,
                );
            }
            assert_eq!(got_dst, expected_dst, "bdmax={bitdepth_max}");
            assert_eq!(got_tmp, expected_tmp, "bdmax={bitdepth_max}");
        }
    }

    #[test]
    fn resize_neon_matches_scalar() {
        use crate::include::common::bitdepth::{BitDepth16, BitDepth8};

        #[repr(align(64))]
        struct Aligned8([u8; 128]);
        #[repr(align(64))]
        struct Aligned16([u16; 64]);

        let mut src_pixels = Aligned8(core::array::from_fn(|i| (i * 37 + 11) as u8));
        let mut scalar_pixels = Aligned8(core::array::from_fn(|i| (i * 19 + 23) as u8));
        let mut neon_pixels = Aligned8(scalar_pixels.0);
        let src = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut src_pixels.0, 32);
        let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar_pixels.0, 32);
        let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut neon_pixels.0, 32);
        let bd = BitDepth8::new(());
        let src = src.with_offset::<BitDepth8>();
        let scalar_dst = WithOffset::pic(scalar.with_offset::<BitDepth8>());
        let neon_dst = WithOffset::pic(neon_dst.with_offset::<BitDepth8>());

        resize_rust(scalar_dst, src, 19, 2, 16, 17_531, 7_319, bd);
        resize::Fn::new(neon::resize_neon_erased::<BitDepth8>)
            .call(neon_dst, src, 19, 2, 16, 17_531, 7_319, bd);
        assert_eq!(scalar_pixels.0, neon_pixels.0);

        let mut src_pixels = Aligned16(core::array::from_fn(|i| ((i * 977 + 113) & 4095) as u16));
        let mut scalar_pixels = Aligned16(core::array::from_fn(|i| ((i * 503 + 71) & 4095) as u16));
        let mut neon_pixels = Aligned16(scalar_pixels.0);
        let src = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut src_pixels.0, 32);
        let scalar = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar_pixels.0, 32);
        let neon_dst = Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut neon_pixels.0, 32);
        let bd = BitDepth16::new(4095);
        let src = src.with_offset::<BitDepth16>();
        let scalar_dst = WithOffset::pic(scalar.with_offset::<BitDepth16>());
        let neon_dst = WithOffset::pic(neon_dst.with_offset::<BitDepth16>());

        resize_rust(scalar_dst, src, 19, 2, 16, 17_531, 7_319, bd);
        resize::Fn::new(neon::resize_neon_erased::<BitDepth16>)
            .call(neon_dst, src, 19, 2, 16, 17_531, 7_319, bd);
        assert_eq!(scalar_pixels.0, neon_pixels.0);
    }
}

fn w_avg_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: usize,
    h: usize,
    weight: i32,
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let sh = intermediate_bits + 4;
    let rnd = (8 << intermediate_bits) + i32::from(BD::PREP_BIAS) * 16;
    let tmp1 = &tmp1[..w * h];
    let tmp2 = &tmp2[..w * h];
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = bd.iclip_pixel(
                (tmp1[y * w + x] as i32 * weight + tmp2[y * w + x] as i32 * (16 - weight) + rnd)
                    >> sh,
            );
        }
    }
}

fn mask_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: usize,
    h: usize,
    mask: &[u8],
    bd: BD,
) {
    let intermediate_bits = bd.get_intermediate_bits();
    let sh = intermediate_bits + 6;
    let rnd = (32 << intermediate_bits) + i32::from(BD::PREP_BIAS) * 64;
    let tmp1 = &tmp1[..w * h];
    let tmp2 = &tmp2[..w * h];
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = bd.iclip_pixel(
                (tmp1[y * w + x] as i32 * mask[y * w + x] as i32
                    + tmp2[y * w + x] as i32 * (64 - mask[y * w + x] as i32)
                    + rnd)
                    >> sh,
            );
        }
    }
}

fn blend_px<BD: BitDepth>(a: BD::Pixel, b: BD::Pixel, m: u8) -> BD::Pixel {
    let m = m as u32;
    ((a.as_::<u32>() * (64 - m) + b.as_::<u32>() * m + 32) >> 6).as_::<BD::Pixel>()
}

fn blend_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tmp: &[BD::Pixel; SCRATCH_INTER_INTRA_BUF_LEN],
    w: usize,
    h: usize,
    mask: &[u8],
) {
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = blend_px::<BD>(dst[x], tmp[y * w + x], mask[y * w + x]);
        }
    }
}

fn blend_v_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tmp: &[BD::Pixel; SCRATCH_LAP_LEN],
    w: usize,
    h: usize,
) {
    let mask = &dav1d_obmc_masks.0[w..];
    let tmp = &tmp[..w * h];
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst_w = w * 3 >> 2;
        let dst = &mut *dst.slice_mut::<BD>(dst_w);
        for x in 0..dst_w {
            dst[x] = blend_px::<BD>(dst[x], tmp[y * w + x], mask[x]);
        }
    }
}

fn blend_h_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    tmp: &[BD::Pixel; SCRATCH_LAP_LEN],
    w: usize,
    h: usize,
) {
    let mask = &dav1d_obmc_masks.0[h..];
    let h = h * 3 >> 2;
    let tmp = &tmp[..w * h];
    for y in 0..h {
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let dst = &mut *dst.slice_mut::<BD>(w);
        for x in 0..w {
            dst[x] = blend_px::<BD>(dst[x], tmp[y * w + x], mask[y]);
        }
    }
}

fn w_mask_rust<BD: BitDepth>(
    mut dst: Rav1dPictureDataComponentOffset,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: usize,
    h: usize,
    mask: &mut [u8; SEG_MASK_LEN],
    sign: bool,
    ss_hor: bool,
    ss_ver: bool,
    bd: BD,
) {
    let mut mask = &mut mask[..(w >> ss_hor as usize) * (h >> ss_ver as usize)];
    let sign = sign as u8;

    // store mask at 2x2 resolution, i.e. store 2x1 sum for even rows,
    // and then load this intermediate to calculate final value for odd rows
    let intermediate_bits = bd.get_intermediate_bits();
    let bitdepth = bd.bitdepth();
    let sh = intermediate_bits + 6;
    let rnd = (32 << intermediate_bits) + i32::from(BD::PREP_BIAS) * 64;
    let mask_sh = bitdepth + intermediate_bits - 4;
    let mask_rnd = 1 << (mask_sh - 5);
    for (h, (tmp1, tmp2)) in iter::zip(tmp1.chunks_exact(w), tmp2.chunks_exact(w))
        .take(h)
        .enumerate()
    {
        let dst_slice = &mut *dst.slice_mut::<BD>(w);
        let mut x = 0;
        while x < w {
            let m = cmp::min(
                38 + (tmp1[x].abs_diff(tmp2[x]).saturating_add(mask_rnd) >> mask_sh),
                64,
            ) as u8;
            dst_slice[x] = bd.iclip_pixel(
                ((tmp1[x] as i32 - tmp2[x] as i32) * m as i32 + tmp2[x] as i32 * 64 + rnd) >> sh,
            );

            if ss_hor {
                x += 1;

                let n = cmp::min(
                    38 + (tmp1[x].abs_diff(tmp2[x]).saturating_add(mask_rnd) >> mask_sh),
                    64,
                ) as u8;
                dst_slice[x] = bd.iclip_pixel(
                    ((tmp1[x] as i32 - tmp2[x] as i32) * n as i32 + tmp2[x] as i32 * 64 + rnd)
                        >> sh,
                );

                mask[x >> 1] = if h & ss_ver as usize != 0 {
                    (((m + n + 2 - sign) as u16 + mask[x >> 1] as u16) >> 2) as u8
                } else if ss_ver {
                    m + n
                } else {
                    (m + n + 1 - sign) >> 1
                };
            } else {
                mask[x] = m;
            }
            x += 1;
        }

        dst += dst.pixel_stride::<BD>();
        if !ss_ver || h & 1 != 0 {
            mask = &mut mask[w >> ss_hor as usize..];
        }
    }
}

fn warp_affine_8x8_rust<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    src: Rav1dPictureDataComponentOffset,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bd: BD,
) {
    const W: usize = 8;
    const H: usize = 15;

    let intermediate_bits = bd.get_intermediate_bits();
    let mut mid = [[0; W]; H];

    for y in 0..H {
        let src = src + (y as isize - 3) * src.pixel_stride::<BD>();
        let mx = mx + y as i32 * abcd[1] as i32;
        for x in 0..W {
            let tmx = mx + x as i32 * abcd[0] as i32;
            let filter = &dav1d_mc_warp_filter[(64 + (tmx + 512 >> 10)) as usize];
            let n = filter.len();
            let src = &*(src + x - 3usize).slice::<BD>(n);
            mid[y][x] = ((0..n)
                .map(|i| filter[i] as i32 * src[i].as_::<i32>())
                .sum::<i32>()
                + (1 << 7 - intermediate_bits >> 1)
                >> 7 - intermediate_bits) as i16;
        }
    }

    for y in 0..H - 7 {
        let my = my + y as i32 * abcd[3] as i32;
        let dst = dst + y as isize * dst.pixel_stride::<BD>();
        let dst = &mut *dst.slice_mut::<BD>(W);
        for x in 0..W {
            let tmy = my + x as i32 * abcd[2] as i32;
            let filter = &dav1d_mc_warp_filter[(64 + (tmy + 512 >> 10)) as usize];
            let n = filter.len();
            let mid = &mid[y..][..n];
            dst[x] = bd.iclip_pixel(
                (0..n)
                    .map(|i| filter[i] as i32 * mid[i][x] as i32)
                    .sum::<i32>()
                    + (1 << 7 + intermediate_bits >> 1)
                    >> 7 + intermediate_bits,
            );
        }
    }
}

fn warp_affine_8x8t_rust<BD: BitDepth>(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: Rav1dPictureDataComponentOffset,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bd: BD,
) {
    const W: usize = 8;
    const H: usize = 15;

    let intermediate_bits = bd.get_intermediate_bits();
    let mut mid = [[0; W]; H];

    for y in 0..H {
        let src = src + (y as isize - 3) * src.pixel_stride::<BD>();
        let mx = mx + y as i32 * abcd[1] as i32;
        for x in 0..W {
            let tmx = mx + x as i32 * abcd[0] as i32;
            let filter = &dav1d_mc_warp_filter[(64 + (tmx + 512 >> 10)) as usize];
            let n = filter.len();
            let src = &*(src + x - 3usize).slice::<BD>(n);
            mid[y][x] = ((0..n)
                .map(|i| filter[i] as i32 * src[i].as_::<i32>())
                .sum::<i32>()
                + (1 << 7 - intermediate_bits >> 1)
                >> 7 - intermediate_bits) as i16;
        }
    }

    for y in 0..H - 7 {
        let tmp = &mut tmp[y * tmp_stride..][..W];
        let my = my + y as i32 * abcd[3] as i32;
        for x in 0..W {
            let tmy = my + x as i32 * abcd[2] as i32;
            let filter = &dav1d_mc_warp_filter[(64 + (tmy + 512 >> 10)) as usize];
            let n = filter.len();
            let mid = &mid[y..][..n];
            tmp[x] = BD::sub_prep_bias(
                (0..n)
                    .map(|i| filter[i] as i32 * mid[i][x] as i32)
                    .sum::<i32>()
                    + (1 << 7 >> 1)
                    >> 7,
            );
        }
    }
}

fn emu_edge_rust<BD: BitDepth>(
    bw: isize,
    bh: isize,
    iw: isize,
    ih: isize,
    x: isize,
    y: isize,
    dst: &mut [BD::Pixel; EMU_EDGE_LEN],
    dst_stride: usize,
    r#ref: &Rav1dPictureDataComponent,
) {
    let dst_stride = BD::pxstride(dst_stride);
    let ref_stride = r#ref.pixel_stride::<BD>();

    // find offset in reference of visible block to copy
    let mut r#ref =
        r#ref.with_offset::<BD>() + (clip(y, 0, ih - 1) * ref_stride + clip(x, 0, iw - 1));

    // number of pixels to extend (left, right, top, bottom)
    let left_ext = clip(-x, 0, bw - 1) as usize;
    let right_ext = clip(x + bw - iw, 0, bw - 1) as usize;
    assert!(((left_ext + right_ext) as isize) < bw);
    let top_ext = clip(-y, 0, bh - 1) as usize;
    let bottom_ext = clip(y + bh - ih, 0, bh - 1) as usize;
    assert!(((top_ext + bottom_ext) as isize) < bh);

    let bw = bw as usize;
    let bh = bh as usize;

    // copy visible portion first
    let mut blk = top_ext * dst_stride;
    let center_w = bw - left_ext - right_ext;
    let center_h = bh - top_ext - bottom_ext;
    for _ in 0..center_h {
        BD::pixel_copy(
            &mut dst[blk + left_ext..][..center_w],
            &r#ref.slice::<BD>(center_w),
            center_w,
        );
        // extend left edge for this line
        if left_ext != 0 {
            let val = dst[blk + left_ext];
            BD::pixel_set(&mut dst[blk..], val, left_ext);
        }
        // extend right edge for this line
        if right_ext != 0 {
            let val = dst[blk + left_ext + center_w - 1];
            BD::pixel_set(&mut dst[blk + left_ext + center_w..], val, right_ext);
        }
        r#ref += ref_stride;
        blk += dst_stride;
    }

    // copy top
    let mut dst_off = 0;
    let blk = top_ext * dst_stride;
    let (front, back) = dst.split_at_mut(blk);
    for _ in 0..top_ext {
        BD::pixel_copy(&mut front[dst_off..][..bw], &back[..bw], bw);
        dst_off += dst_stride;
    }

    // copy bottom
    dst_off += center_h * dst_stride;
    for _ in 0..bottom_ext {
        let (front, back) = dst.split_at_mut(dst_off);
        BD::pixel_copy(&mut back[..bw], &front[dst_off - dst_stride..][..bw], bw);
        dst_off += dst_stride;
    }
}

fn resize_rust<BD: BitDepth>(
    dst: WithOffset<PicOrBuf<AlignedVec64<u8>>>,
    src: Rav1dPictureDataComponentOffset,
    dst_w: usize,
    h: usize,
    src_w: usize,
    dx: i32,
    mx0: i32,
    bd: BD,
) {
    let max = src_w as i32 - 1;
    for y in 0..h {
        let mut mx = mx0;
        let mut src_x = -1 - 3;
        let dst = dst + (y as isize * dst.pixel_stride::<BD>());
        let src = src + (y as isize * src.pixel_stride::<BD>());
        let src = &*src.slice::<BD>(src_w);
        let dst = match dst.data {
            PicOrBuf::Pic(pic) => &mut *pic.slice_mut::<BD, _>((dst.offset.., ..dst_w)),
            PicOrBuf::Buf(buf) => &mut *buf.mut_slice_as((dst.offset.., ..dst_w)),
        };
        for dst_x in 0..dst_w {
            let f = &dav1d_resize_filter[(mx >> 8) as usize];
            dst[dst_x] = bd.iclip_pixel(
                -(0..f.len())
                    .map(|i| {
                        f[i] as i32 * src[iclip(src_x + i as i32, 0, max) as usize].to::<i32>()
                    })
                    .sum::<i32>()
                    + 64
                    >> 7,
            );
            mx += dx;
            src_x += mx >> 14;
            mx &= 0x3fff;
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn mc(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    src_ptr: *const DynPixel,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _src: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl mc::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        src: Rav1dPictureDataComponentOffset,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        let src = src.into_ffi_safe();
        // SAFETY: Fallbacks `fn put_{8tpap,bilin}_rust` are safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, dst_stride, src_ptr, src_stride, w, h, mx, my, bd, dst, src,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn mc_scaled(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    src_ptr: *const DynPixel,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _src: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl mc_scaled::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        src: Rav1dPictureDataComponentOffset,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        let src = src.into_ffi_safe();
        // SAFETY: Fallbacks `fn put_{8tpap,bilin}_scaled_rust` are safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, dst_stride, src_ptr, src_stride, w, h, mx, my, dx, dy, bd, dst, src,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn warp8x8(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    src_ptr: *const DynPixel,
    src_stride: isize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _src: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl warp8x8::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        src: Rav1dPictureDataComponentOffset,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        let src = src.into_ffi_safe();
        // SAFETY: Fallback `fn prep_c_rust` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, dst_stride, src_ptr, src_stride, abcd, mx, my, bd, dst, src,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn mct(
    tmp: *mut i16,
    src_ptr: *const DynPixel,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    _src: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl mct::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        tmp: &mut [i16],
        src: Rav1dPictureDataComponentOffset,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        bd: BD,
    ) {
        let tmp = tmp[..(w * h) as usize].as_mut_ptr();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let bd = bd.into_c();
        let src = src.into_ffi_safe();
        // SAFETY: Fallbacks `fn prep_{8tpap,bilin}_rust` are safe; asm is supposed to do the same.
        unsafe { self.get()(tmp, src_ptr, src_stride, w, h, mx, my, bd, src) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn mct_scaled(
    tmp: *mut i16,
    src_ptr: *const DynPixel,
    src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bitdepth_max: i32,
    _src: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl mct_scaled::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        tmp: &mut [i16],
        src: Rav1dPictureDataComponentOffset,
        w: i32,
        h: i32,
        mx: i32,
        my: i32,
        dx: i32,
        dy: i32,
        bd: BD,
    ) {
        let tmp = tmp[..(w * h) as usize].as_mut_ptr();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let bd = bd.into_c();
        let src = src.into_ffi_safe();
        // SAFETY: Fallbacks `fn prep_{8tpap,bilin}_scaled_rust` are safe; asm is supposed to do the same.
        unsafe { self.get()(tmp, src_ptr, src_stride, w, h, mx, my, dx, dy, bd, src) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn warp8x8t(
    tmp: *mut i16,
    tmp_stride: usize,
    src_ptr: *const DynPixel,
    src_stride: isize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    _tmp_len: usize,
    _src: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl warp8x8t::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        tmp: &mut [i16],
        tmp_stride: usize,
        src: Rav1dPictureDataComponentOffset,
        abcd: &[i16; 4],
        mx: i32,
        my: i32,
        bd: BD,
    ) {
        let tmp_len = tmp.len();
        let tmp = tmp.as_mut_ptr();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let bd = bd.into_c();
        let src = src.into_ffi_safe();
        // SAFETY: Fallback `fn warp_affine_8x8t_rust` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                tmp, tmp_stride, src_ptr, src_stride, abcd, mx, my, bd, tmp_len, src,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn avg(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl avg::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn avg_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, tmp1, tmp2, w, h, bd, dst) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn w_avg(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    weight: i32,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl w_avg::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        weight: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn w_avg_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, tmp1, tmp2, w, h, weight, bd, dst) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn mask(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    mask: *const u8,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl mask::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: &[u8],
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let mask = mask[..(w * h) as usize].as_ptr();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn mask_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, tmp1, tmp2, w, h, mask, bd, dst) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn w_mask(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    mask: &mut [u8; SEG_MASK_LEN],
    sign: i32,
    bitdepth_max: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl w_mask::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        tmp1: &[i16; COMPINTER_LEN],
        tmp2: &[i16; COMPINTER_LEN],
        w: i32,
        h: i32,
        mask: &mut [u8; SEG_MASK_LEN],
        sign: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn w_mask_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, tmp1, tmp2, w, h, mask, sign, bd, dst) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn blend(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
    w: i32,
    h: i32,
    mask: *const u8,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl blend::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        tmp: &[BD::Pixel; SCRATCH_INTER_INTRA_BUF_LEN],
        w: i32,
        h: i32,
        mask: &[u8],
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let tmp = ptr::from_ref(tmp).cast();
        let mask = mask[..(w * h) as usize].as_ptr();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn blend_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, tmp, w, h, mask, dst) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn blend_dir(
    dst_ptr: *mut DynPixel,
    dst_stride: isize,
    tmp: *const [DynPixel; SCRATCH_LAP_LEN],
    w: i32,
    h: i32,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> ());

impl blend_dir::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        tmp: &[BD::Pixel; SCRATCH_LAP_LEN],
        w: i32,
        h: i32,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let tmp = ptr::from_ref(tmp).cast();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn blend_{h,v}_rust` are safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, tmp, w, h, dst) }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn emu_edge(
    bw: isize,
    bh: isize,
    iw: isize,
    ih: isize,
    x: isize,
    y: isize,
    dst: *mut [DynPixel; EMU_EDGE_LEN],
    dst_stride: isize,
    src_ptr: *const DynPixel,
    src_stride: isize,
    _src: *const FFISafe<Rav1dPictureDataComponent>,
) -> ());

impl emu_edge::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        bw: isize,
        bh: isize,
        iw: isize,
        ih: isize,
        x: isize,
        y: isize,
        dst: &mut [BD::Pixel; EMU_EDGE_LEN],
        dst_pxstride: usize,
        src: &Rav1dPictureDataComponent,
    ) {
        let dst = dst.as_mut_ptr().cast();
        let dst_stride = (dst_pxstride * mem::size_of::<BD::Pixel>()) as isize;
        let src_ptr = src.as_strided_ptr::<BD>().cast();
        let src_stride = src.stride();
        let src = FFISafe::new(src);
        // SAFETY: Fallback `fn emu_edge_rust` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                bw, bh, iw, ih, x, y, dst, dst_stride, src_ptr, src_stride, src,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn resize(
    dst: *mut DynPixel,
    dst_stride: isize,
    src_ptr: *const DynPixel,
    src_stride: isize,
    dst_w: i32,
    h: i32,
    src_w: i32,
    dx: i32,
    mx: i32,
    bitdepth_max: i32,
    _src: FFISafeRav1dPictureDataComponentOffset,
    _dst: WithOffset<*const FFISafe<PicOrBuf<AlignedVec64<u8>>>>,
) -> ());

impl resize::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: WithOffset<PicOrBuf<AlignedVec64<u8>>>,
        src: Rav1dPictureDataComponentOffset,
        dst_w: usize,
        h: usize,
        src_w: usize,
        dx: i32,
        mx: i32,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let src_ptr = src.as_ptr::<BD>().cast();
        let src_stride = src.stride();
        let dst_w = dst_w as c_int;
        let h = h as c_int;
        let src_w = src_w as c_int;
        let bd = bd.into_c();
        let src = src.into_ffi_safe();
        let dst = dst.as_ref().into_ffi_safe();
        // SAFETY: Fallback `fn resize_rust` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, dst_stride, src_ptr, src_stride, dst_w, h, src_w, dx, mx, bd, src, dst,
            )
        }
    }
}

pub struct Rav1dMCDSPContext {
    pub mc: enum_map_ty!(Filter2d, mc::Fn),
    pub mc_scaled: enum_map_ty!(Filter2d, mc_scaled::Fn),
    pub mct: enum_map_ty!(Filter2d, mct::Fn),
    pub mct_scaled: enum_map_ty!(Filter2d, mct_scaled::Fn),
    pub avg: avg::Fn,
    pub w_avg: w_avg::Fn,
    pub mask: mask::Fn,
    pub w_mask: enum_map_ty!(Rav1dPixelLayoutSubSampled, w_mask::Fn),
    pub blend: blend::Fn,
    pub blend_v: blend_dir::Fn,
    pub blend_h: blend_dir::Fn,
    pub warp8x8: warp8x8::Fn,
    pub warp8x8t: warp8x8t::Fn,
    pub emu_edge: emu_edge::Fn,
    pub resize: resize::Fn,
}

/// # Safety
///
/// Must be called by [`mc::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn put_c_erased<BD: BitDepth, const FILTER: usize>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
    src: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mc::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mc::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let w = w as usize;
    let h = h as usize;
    let mx = mx as usize;
    let my = my as usize;
    let filter = Filter2d::from_repr(FILTER).unwrap();
    let hv = filter.hv();
    let bd = BD::from_c(bitdepth_max);
    match filter {
        Filter2d::Bilinear => put_bilin_rust(dst, src, w, h, mx, my, bd),
        _ => put_8tap_rust(dst, src, w, h, mx, my, hv, bd),
    }
}

/// # Safety
///
/// Must be called by [`mc_scaled::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn put_scaled_c_erased<BD: BitDepth, const FILTER: usize>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
    src: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mc_scaled::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mc_scaled::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let w = w as usize;
    let h = h as usize;
    let mx = mx as usize;
    let my = my as usize;
    let dx = dx as usize;
    let dy = dy as usize;
    let filter = Filter2d::from_repr(FILTER).unwrap();
    let hv = filter.hv();
    let bd = BD::from_c(bitdepth_max);
    match filter {
        Filter2d::Bilinear => put_bilin_scaled_rust(dst, src, w, h, mx, my, dx, dy, bd),
        _ => put_8tap_scaled_rust(dst, src, w, h, mx, my, dx, dy, hv, bd),
    }
}

/// # Safety
///
/// Must be called by [`mct::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn prep_c_erased<BD: BitDepth, const FILTER: usize>(
    tmp: *mut i16,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    src: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mct::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let w = w as usize;
    let h = h as usize;
    // SAFETY: Length sliced in `mct::Fn::call`.
    let tmp = unsafe { slice::from_raw_parts_mut(tmp, w * h) };
    let mx = mx as usize;
    let my = my as usize;
    let filter = Filter2d::from_repr(FILTER).unwrap();
    let hv = filter.hv();
    let bd = BD::from_c(bitdepth_max);
    match filter {
        Filter2d::Bilinear => prep_bilin_rust(tmp, src, w, h, mx, my, bd),
        _ => prep_8tap_rust(tmp, src, w, h, mx, my, hv, bd),
    }
}

/// # Safety
///
/// Must be called by [`mct_scaled::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn prep_scaled_c_erased<BD: BitDepth, const FILTER: usize>(
    tmp: *mut i16,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    w: i32,
    h: i32,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bitdepth_max: i32,
    src: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mct_scaled::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let w = w as usize;
    let h = h as usize;
    // SAFETY: Length sliced in `mct_scaled::Fn::call`.
    let tmp = unsafe { slice::from_raw_parts_mut(tmp, w * h) };
    let mx = mx as usize;
    let my = my as usize;
    let dx = dx as usize;
    let dy = dy as usize;
    let filter = Filter2d::from_repr(FILTER).unwrap();
    let hv = filter.hv();
    let bd = BD::from_c(bitdepth_max);
    match filter {
        Filter2d::Bilinear => prep_bilin_scaled_rust(tmp, src, w, h, mx, my, dx, dy, bd),
        _ => prep_8tap_scaled_rust(tmp, src, w, h, mx, my, dx, dy, hv, bd),
    }
}

/// # Safety
///
/// Must be called by [`avg::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn avg_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `avg::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let w = w as usize;
    let h = h as usize;
    let bd = BD::from_c(bitdepth_max);
    avg_rust(dst, tmp1, tmp2, w, h, bd)
}

/// # Safety
///
/// Must be called by [`w_avg::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn w_avg_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    weight: i32,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `w_avg::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let w = w as usize;
    let h = h as usize;
    let bd = BD::from_c(bitdepth_max);
    w_avg_rust(dst, tmp1, tmp2, w, h, weight, bd)
}

/// # Safety
///
/// Must be called by [`mask::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn mask_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    mask: *const u8,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `mask::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let w = w as usize;
    let h = h as usize;
    // SAFETY: Length sliced in `mask::Fn::call`.
    let mask = unsafe { slice::from_raw_parts(mask, w * h) };
    let bd = BD::from_c(bitdepth_max);
    mask_rust(dst, tmp1, tmp2, w, h, mask, bd)
}

/// # Safety
///
/// Must be called by [`w_mask::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn w_mask_c_erased<const SS_HOR: bool, const SS_VER: bool, BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp1: &[i16; COMPINTER_LEN],
    tmp2: &[i16; COMPINTER_LEN],
    w: i32,
    h: i32,
    mask: &mut [u8; SEG_MASK_LEN],
    sign: i32,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `w_mask::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let w = w as usize;
    let h = h as usize;
    debug_assert!(sign == 1 || sign == 0);
    let sign = sign != 0;
    let bd = BD::from_c(bitdepth_max);
    w_mask_rust(dst, tmp1, tmp2, w, h, mask, sign, SS_HOR, SS_VER, bd)
}

/// # Safety
///
/// Must be called by [`blend::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn blend_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp: *const [DynPixel; SCRATCH_INTER_INTRA_BUF_LEN],
    w: i32,
    h: i32,
    mask: *const u8,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `blend::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Reverse of cast in `blend::Fn::call`.
    let tmp = unsafe { &*tmp.cast() };
    let w = w as usize;
    let h = h as usize;
    // SAFETY: Length sliced in `blend::Fn::call`.
    let mask = unsafe { slice::from_raw_parts(mask, w * h) };
    blend_rust::<BD>(dst, tmp, w, h, mask)
}

/// # Safety
///
/// Must be called by [`blend_dir::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn blend_v_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp: *const [DynPixel; SCRATCH_LAP_LEN],
    w: i32,
    h: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `blend_dir::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Reverse of cast in `blend_dir::Fn::call`.
    let tmp = unsafe { &*tmp.cast() };
    let w = w as usize;
    let h = h as usize;
    blend_v_rust::<BD>(dst, tmp, w, h)
}

/// # Safety
///
/// Must be called by [`blend_dir::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn blend_h_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    tmp: *const [DynPixel; SCRATCH_LAP_LEN],
    w: i32,
    h: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `blend_dir::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Reverse of cast in `blend_dir::Fn::call`.
    let tmp = unsafe { &*tmp.cast() };
    let w = w as usize;
    let h = h as usize;
    blend_h_rust::<BD>(dst, tmp, w, h)
}

/// # Safety
///
/// Must be called by [`warp8x8::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn warp_affine_8x8_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    dst: FFISafeRav1dPictureDataComponentOffset,
    src: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `warp_8x8::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `warp_8x8::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let bd = BD::from_c(bitdepth_max);
    warp_affine_8x8_rust(dst, src, abcd, mx, my, bd)
}

/// # Safety
///
/// Must be called by [`warp8x8t::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn warp_affine_8x8t_c_erased<BD: BitDepth>(
    tmp: *mut i16,
    tmp_stride: usize,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth_max: i32,
    tmp_len: usize,
    src: FFISafeRav1dPictureDataComponentOffset,
) {
    // SAFETY: `warp8x8t::Fn::call` passed `tmp.len()` as `tmp_len`.
    let tmp = unsafe { slice::from_raw_parts_mut(tmp, tmp_len) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `warp8x8t::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let bd = BD::from_c(bitdepth_max);
    warp_affine_8x8t_rust(tmp, tmp_stride, src, abcd, mx, my, bd)
}

#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn emu_edge_c_erased<BD: BitDepth>(
    bw: isize,
    bh: isize,
    iw: isize,
    ih: isize,
    x: isize,
    y: isize,
    dst: *mut [DynPixel; EMU_EDGE_LEN],
    dst_stride: isize,
    _ref_ptr: *const DynPixel,
    _ref_stride: isize,
    r#ref: *const FFISafe<Rav1dPictureDataComponent>,
) {
    // SAFETY: Reverse cast is done in `fn emu_edge::Fn::call`.
    let dst = unsafe { &mut *dst.cast() };
    // Is `usize` in `fn emu_edge::Fn::call`.
    let dst_stride = dst_stride as usize;
    // SAFETY: Was passed as `FFISafe::new(_)` in `fn emu_edge::Fn::call`.
    let r#ref = unsafe { FFISafe::get(r#ref) };
    emu_edge_rust::<BD>(bw, bh, iw, ih, x, y, dst, dst_stride, r#ref)
}

unsafe extern "C" fn resize_c_erased<BD: BitDepth>(
    _dst_ptr: *mut DynPixel,
    _dst_stride: isize,
    _src_ptr: *const DynPixel,
    _src_stride: isize,
    dst_w: i32,
    h: i32,
    src_w: i32,
    dx: i32,
    mx0: i32,
    bitdepth_max: i32,
    src: FFISafeRav1dPictureDataComponentOffset,
    dst: WithOffset<*const FFISafe<PicOrBuf<AlignedVec64<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `resize::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    let dst = dst.map(|data| *data);
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `resize::Fn::call`.
    let src = unsafe { FFISafe::from_with_offset(src) };
    let dst_w = dst_w as usize;
    let h = h as usize;
    let src_w = src_w as usize;
    let bd = BD::from_c(bitdepth_max);
    resize_rust(dst, src, dst_w, h, src_w, dx, mx0, bd)
}

impl Rav1dMCDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        Self {
            mc: enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => mc::Fn::new(put_c_erased::<BD, {Regular8Tap as _}>),
                RegularSmooth8Tap => mc::Fn::new(put_c_erased::<BD, {RegularSmooth8Tap as _}>),
                RegularSharp8Tap => mc::Fn::new(put_c_erased::<BD, {RegularSharp8Tap as _}>),
                SharpRegular8Tap => mc::Fn::new(put_c_erased::<BD, {SharpRegular8Tap as _}>),
                SharpSmooth8Tap => mc::Fn::new(put_c_erased::<BD, {SharpSmooth8Tap as _}>),
                Sharp8Tap => mc::Fn::new(put_c_erased::<BD, {Sharp8Tap as _}>),
                SmoothRegular8Tap => mc::Fn::new(put_c_erased::<BD, {SmoothRegular8Tap as _}>),
                Smooth8Tap => mc::Fn::new(put_c_erased::<BD, {Smooth8Tap as _}>),
                SmoothSharp8Tap => mc::Fn::new(put_c_erased::<BD, {SmoothSharp8Tap as _}>),
                Bilinear => mc::Fn::new(put_c_erased::<BD, {Bilinear as _}>),
            }),
            mct: enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => mct::Fn::new(prep_c_erased::<BD, {Regular8Tap as _}>),
                RegularSmooth8Tap => mct::Fn::new(prep_c_erased::<BD, {RegularSmooth8Tap as _}>),
                RegularSharp8Tap => mct::Fn::new(prep_c_erased::<BD, {RegularSharp8Tap as _}>),
                SharpRegular8Tap => mct::Fn::new(prep_c_erased::<BD, {SharpRegular8Tap as _}>),
                SharpSmooth8Tap => mct::Fn::new(prep_c_erased::<BD, {SharpSmooth8Tap as _}>),
                Sharp8Tap => mct::Fn::new(prep_c_erased::<BD, {Sharp8Tap as _}>),
                SmoothRegular8Tap => mct::Fn::new(prep_c_erased::<BD, {SmoothRegular8Tap as _}>),
                Smooth8Tap => mct::Fn::new(prep_c_erased::<BD, {Smooth8Tap as _}>),
                SmoothSharp8Tap => mct::Fn::new(prep_c_erased::<BD, {SmoothSharp8Tap as _}>),
                Bilinear => mct::Fn::new(prep_c_erased::<BD, {Bilinear as _}>),
            }),
            mc_scaled: enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {Regular8Tap as _}>),
                RegularSmooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {RegularSmooth8Tap as _}>),
                RegularSharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {RegularSharp8Tap as _}>),
                SharpRegular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {SharpRegular8Tap as _}>),
                SharpSmooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {SharpSmooth8Tap as _}>),
                Sharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {Sharp8Tap as _}>),
                SmoothRegular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {SmoothRegular8Tap as _}>),
                Smooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {Smooth8Tap as _}>),
                SmoothSharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {SmoothSharp8Tap as _}>),
                Bilinear => mc_scaled::Fn::new(put_scaled_c_erased::<BD, {Bilinear as _}>),
            }),
            mct_scaled: enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {Regular8Tap as _}>),
                RegularSmooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {RegularSmooth8Tap as _}>),
                RegularSharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {RegularSharp8Tap as _}>),
                SharpRegular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {SharpRegular8Tap as _}>),
                SharpSmooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {SharpSmooth8Tap as _}>),
                Sharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {Sharp8Tap as _}>),
                SmoothRegular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {SmoothRegular8Tap as _}>),
                Smooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {Smooth8Tap as _}>),
                SmoothSharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {SmoothSharp8Tap as _}>),
                Bilinear => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, {Bilinear as _}>),
            }),
            avg: avg::Fn::new(avg_c_erased::<BD>),
            w_avg: w_avg::Fn::new(w_avg_c_erased::<BD>),
            mask: mask::Fn::new(mask_c_erased::<BD>),
            w_mask: enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(w_mask_c_erased::<true, true, BD>),
                I422 => w_mask::Fn::new(w_mask_c_erased::<true, false, BD>),
                I444 => w_mask::Fn::new(w_mask_c_erased::<false, false, BD>),
            }),
            blend: blend::Fn::new(blend_c_erased::<BD>),
            blend_v: blend_dir::Fn::new(blend_v_c_erased::<BD>),
            blend_h: blend_dir::Fn::new(blend_h_c_erased::<BD>),
            warp8x8: warp8x8::Fn::new(warp_affine_8x8_c_erased::<BD>),
            warp8x8t: warp8x8t::Fn::new(warp_affine_8x8t_c_erased::<BD>),
            emu_edge: emu_edge::Fn::new(emu_edge_c_erased::<BD>),
            resize: resize::Fn::new(resize_c_erased::<BD>),
        }
    }

    #[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
    #[allow(dead_code)]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.mc = enum_map!(Filter2d => mc::Fn; match key {
            Regular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular, ssse3),
            RegularSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_smooth, ssse3),
            RegularSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_sharp, ssse3),
            SmoothRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_regular, ssse3),
            Smooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth, ssse3),
            SmoothSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_sharp, ssse3),
            SharpRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_regular, ssse3),
            SharpSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_smooth, ssse3),
            Sharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp, ssse3),
            Bilinear => bd_fn!(mc::decl_fn, BD, put_bilin, ssse3),
        });
        self.mct = enum_map!(Filter2d => mct::Fn; match key {
            Regular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular, ssse3),
            RegularSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_smooth, ssse3),
            RegularSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_sharp, ssse3),
            SmoothRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_regular, ssse3),
            Smooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth, ssse3),
            SmoothSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_sharp, ssse3),
            SharpRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_regular, ssse3),
            SharpSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_smooth, ssse3),
            Sharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp, ssse3),
            Bilinear => bd_fn!(mct::decl_fn, BD, prep_bilin, ssse3),
        });
        self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
            Regular8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_regular, ssse3),
            RegularSmooth8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_regular_smooth, ssse3),
            RegularSharp8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_regular_sharp, ssse3),
            SmoothRegular8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_smooth_regular, ssse3),
            Smooth8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_smooth, ssse3),
            SmoothSharp8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_smooth_sharp, ssse3),
            SharpRegular8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_sharp_regular, ssse3),
            SharpSmooth8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_sharp_smooth, ssse3),
            Sharp8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_sharp, ssse3),
            Bilinear => bd_fn!(mc_scaled::decl_fn, BD, put_bilin_scaled, ssse3),
        });
        self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
            Regular8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_regular, ssse3),
            RegularSmooth8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_regular_smooth, ssse3),
            RegularSharp8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_regular_sharp, ssse3),
            SmoothRegular8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_smooth_regular, ssse3),
            Smooth8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_smooth, ssse3),
            SmoothSharp8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_smooth_sharp, ssse3),
            SharpRegular8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_sharp_regular, ssse3),
            SharpSmooth8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_sharp_smooth, ssse3),
            Sharp8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_sharp, ssse3),
            Bilinear => bd_fn!(mct_scaled::decl_fn, BD, prep_bilin_scaled, ssse3),
        });

        self.avg = bd_fn!(avg::decl_fn, BD, avg, ssse3);
        self.w_avg = bd_fn!(w_avg::decl_fn, BD, w_avg, ssse3);
        self.mask = bd_fn!(mask::decl_fn, BD, mask, ssse3);

        self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
            I420 => bd_fn!(w_mask::decl_fn, BD, w_mask_420, ssse3),
            I422 => bd_fn!(w_mask::decl_fn, BD, w_mask_422, ssse3),
            I444 => bd_fn!(w_mask::decl_fn, BD, w_mask_444, ssse3),
        });

        self.blend = bd_fn!(blend::decl_fn, BD, blend, ssse3);
        self.blend_v = bd_fn!(blend_dir::decl_fn, BD, blend_v, ssse3);
        self.blend_h = bd_fn!(blend_dir::decl_fn, BD, blend_h, ssse3);
        self.warp8x8 = bd_fn!(warp8x8::decl_fn, BD, warp_affine_8x8, ssse3);
        self.warp8x8t = bd_fn!(warp8x8t::decl_fn, BD, warp_affine_8x8t, ssse3);
        self.emu_edge = bd_fn!(emu_edge::decl_fn, BD, emu_edge, ssse3);
        self.resize = bd_fn!(resize::decl_fn, BD, resize, ssse3);

        if !flags.contains(CpuFlags::SSE41) {
            return self;
        }

        if let BPC::BPC8 = BD::BPC {
            self.warp8x8 = bpc_fn!(warp8x8::decl_fn, 8 bpc, warp_affine_8x8, sse4);
            self.warp8x8t = bpc_fn!(warp8x8t::decl_fn, 8 bpc, warp_affine_8x8t, sse4);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular, avx2),
                RegularSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_smooth, avx2),
                RegularSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_sharp, avx2),
                SmoothRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_regular, avx2),
                Smooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth, avx2),
                SmoothSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_sharp, avx2),
                SharpRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_regular, avx2),
                SharpSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_smooth, avx2),
                Sharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp, avx2),
                Bilinear => bd_fn!(mc::decl_fn, BD, put_bilin, avx2),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular, avx2),
                RegularSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_smooth, avx2),
                RegularSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_sharp, avx2),
                SmoothRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_regular, avx2),
                Smooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth, avx2),
                SmoothSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_sharp, avx2),
                SharpRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_regular, avx2),
                SharpSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_smooth, avx2),
                Sharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp, avx2),
                Bilinear => bd_fn!(mct::decl_fn, BD, prep_bilin, avx2),
            });
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_regular, avx2),
                RegularSmooth8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_regular_smooth, avx2),
                RegularSharp8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_regular_sharp, avx2),
                SmoothRegular8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_smooth_regular, avx2),
                Smooth8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_smooth, avx2),
                SmoothSharp8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_smooth_sharp, avx2),
                SharpRegular8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_sharp_regular, avx2),
                SharpSmooth8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_sharp_smooth, avx2),
                Sharp8Tap => bd_fn!(mc_scaled::decl_fn, BD, put_8tap_scaled_sharp, avx2),
                Bilinear => bd_fn!(mc_scaled::decl_fn, BD, put_bilin_scaled, avx2),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_regular, avx2),
                RegularSmooth8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_regular_smooth, avx2),
                RegularSharp8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_regular_sharp, avx2),
                SmoothRegular8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_smooth_regular, avx2),
                Smooth8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_smooth, avx2),
                SmoothSharp8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_smooth_sharp, avx2),
                SharpRegular8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_sharp_regular, avx2),
                SharpSmooth8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_sharp_smooth, avx2),
                Sharp8Tap => bd_fn!(mct_scaled::decl_fn, BD, prep_8tap_scaled_sharp, avx2),
                Bilinear => bd_fn!(mct_scaled::decl_fn, BD, prep_bilin_scaled, avx2),
            });

            self.avg = bd_fn!(avg::decl_fn, BD, avg, avx2);
            self.w_avg = bd_fn!(w_avg::decl_fn, BD, w_avg, avx2);
            self.mask = bd_fn!(mask::decl_fn, BD, mask, avx2);

            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => bd_fn!(w_mask::decl_fn, BD, w_mask_420, avx2),
                I422 => bd_fn!(w_mask::decl_fn, BD, w_mask_422, avx2),
                I444 => bd_fn!(w_mask::decl_fn, BD, w_mask_444, avx2),
            });

            self.blend = bd_fn!(blend::decl_fn, BD, blend, avx2);
            self.blend_v = bd_fn!(blend_dir::decl_fn, BD, blend_v, avx2);
            self.blend_h = bd_fn!(blend_dir::decl_fn, BD, blend_h, avx2);
            self.warp8x8 = bd_fn!(warp8x8::decl_fn, BD, warp_affine_8x8, avx2);
            self.warp8x8t = bd_fn!(warp8x8t::decl_fn, BD, warp_affine_8x8t, avx2);
            self.emu_edge = bd_fn!(emu_edge::decl_fn, BD, emu_edge, avx2);
            self.resize = bd_fn!(resize::decl_fn, BD, resize, avx2);

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular, avx512icl),
                RegularSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_smooth, avx512icl),
                RegularSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_sharp, avx512icl),
                SmoothRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_regular, avx512icl),
                Smooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth, avx512icl),
                SmoothSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_sharp, avx512icl),
                SharpRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_regular, avx512icl),
                SharpSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_smooth, avx512icl),
                Sharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp, avx512icl),
                Bilinear => bd_fn!(mc::decl_fn, BD, put_bilin, avx512icl),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular, avx512icl),
                RegularSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_smooth, avx512icl),
                RegularSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_sharp, avx512icl),
                SmoothRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_regular, avx512icl),
                Smooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth, avx512icl),
                SmoothSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_sharp, avx512icl),
                SharpRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_regular, avx512icl),
                SharpSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_smooth, avx512icl),
                Sharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp, avx512icl),
                Bilinear => bd_fn!(mct::decl_fn, BD, prep_bilin, avx512icl),
            });

            self.avg = bd_fn!(avg::decl_fn, BD, avg, avx512icl);
            self.w_avg = bd_fn!(w_avg::decl_fn, BD, w_avg, avx512icl);
            self.mask = bd_fn!(mask::decl_fn, BD, mask, avx512icl);

            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => bd_fn!(w_mask::decl_fn, BD, w_mask_420, avx512icl),
                I422 => bd_fn!(w_mask::decl_fn, BD, w_mask_422, avx512icl),
                I444 => bd_fn!(w_mask::decl_fn, BD, w_mask_444, avx512icl),
            });

            self.blend = bd_fn!(blend::decl_fn, BD, blend, avx512icl);
            self.blend_v = bd_fn!(blend_dir::decl_fn, BD, blend_v, avx512icl);
            self.blend_h = bd_fn!(blend_dir::decl_fn, BD, blend_h, avx512icl);

            if !flags.contains(CpuFlags::SLOW_GATHER) {
                self.resize = bd_fn!(resize::decl_fn, BD, resize, avx512icl);
                self.warp8x8 = bd_fn!(warp8x8::decl_fn, BD, warp_affine_8x8, avx512icl);
                self.warp8x8t = bd_fn!(warp8x8t::decl_fn, BD, warp_affine_8x8t, avx512icl);
            }
        }

        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.mc = enum_map!(Filter2d => mc::Fn; match key {
            Regular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular, neon),
            RegularSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_smooth, neon),
            RegularSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_regular_sharp, neon),
            SmoothRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_regular, neon),
            Smooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth, neon),
            SmoothSharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_smooth_sharp, neon),
            SharpRegular8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_regular, neon),
            SharpSmooth8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp_smooth, neon),
            Sharp8Tap => bd_fn!(mc::decl_fn, BD, put_8tap_sharp, neon),
            Bilinear => bd_fn!(mc::decl_fn, BD, put_bilin, neon),
        });
        self.mct = enum_map!(Filter2d => mct::Fn; match key {
            Regular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular, neon),
            RegularSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_smooth, neon),
            RegularSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_regular_sharp, neon),
            SmoothRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_regular, neon),
            Smooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth, neon),
            SmoothSharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_smooth_sharp, neon),
            SharpRegular8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_regular, neon),
            SharpSmooth8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp_smooth, neon),
            Sharp8Tap => bd_fn!(mct::decl_fn, BD, prep_8tap_sharp, neon),
            Bilinear => bd_fn!(mct::decl_fn, BD, prep_bilin, neon),
        });

        self.warp8x8 = bd_fn!(warp8x8::decl_fn, BD, warp_affine_8x8, neon);
        self.warp8x8t = bd_fn!(warp8x8t::decl_fn, BD, warp_affine_8x8t, neon);

        #[cfg(all(target_arch = "aarch64", feature = "asm_arm64_dotprod"))]
        if BD::BITDEPTH == 8 && flags.contains(CpuFlags::DOTPROD) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_regular, neon_dotprod),
                RegularSmooth8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_regular_smooth, neon_dotprod),
                RegularSharp8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_regular_sharp, neon_dotprod),
                SmoothRegular8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_smooth_regular, neon_dotprod),
                Smooth8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_smooth, neon_dotprod),
                SmoothSharp8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_smooth_sharp, neon_dotprod),
                SharpRegular8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_sharp_regular, neon_dotprod),
                SharpSmooth8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_sharp_smooth, neon_dotprod),
                Sharp8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_sharp, neon_dotprod),
                Bilinear => bpc_fn!(mc::decl_fn, 8 bpc, put_bilin, neon),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_regular, neon_dotprod),
                RegularSmooth8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_regular_smooth, neon_dotprod),
                RegularSharp8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_regular_sharp, neon_dotprod),
                SmoothRegular8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_smooth_regular, neon_dotprod),
                Smooth8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_smooth, neon_dotprod),
                SmoothSharp8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_smooth_sharp, neon_dotprod),
                SharpRegular8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_sharp_regular, neon_dotprod),
                SharpSmooth8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_sharp_smooth, neon_dotprod),
                Sharp8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_sharp, neon_dotprod),
                Bilinear => bpc_fn!(mct::decl_fn, 8 bpc, prep_bilin, neon),
            });
        }

        #[cfg(all(target_arch = "aarch64", feature = "asm_arm64_i8mm"))]
        if BD::BITDEPTH == 8 && flags.contains(CpuFlags::I8MM) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_regular, neon_i8mm),
                RegularSmooth8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_regular_smooth, neon_i8mm),
                RegularSharp8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_regular_sharp, neon_i8mm),
                SmoothRegular8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_smooth_regular, neon_i8mm),
                Smooth8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_smooth, neon_i8mm),
                SmoothSharp8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_smooth_sharp, neon_i8mm),
                SharpRegular8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_sharp_regular, neon_i8mm),
                SharpSmooth8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_sharp_smooth, neon_i8mm),
                Sharp8Tap => bpc_fn!(mc::decl_fn, 8 bpc, put_8tap_sharp, neon_i8mm),
                Bilinear => bpc_fn!(mc::decl_fn, 8 bpc, put_bilin, neon),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_regular, neon_i8mm),
                RegularSmooth8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_regular_smooth, neon_i8mm),
                RegularSharp8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_regular_sharp, neon_i8mm),
                SmoothRegular8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_smooth_regular, neon_i8mm),
                Smooth8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_smooth, neon_i8mm),
                SmoothSharp8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_smooth_sharp, neon_i8mm),
                SharpRegular8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_sharp_regular, neon_i8mm),
                SharpSmooth8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_sharp_smooth, neon_i8mm),
                Sharp8Tap => bpc_fn!(mct::decl_fn, 8 bpc, prep_8tap_sharp, neon_i8mm),
                Bilinear => bpc_fn!(mct::decl_fn, 8 bpc, prep_bilin, neon),
            });
        }

        #[cfg(all(target_arch = "aarch64", feature = "asm_arm64_sve2"))]
        if BD::BITDEPTH == 16 && flags.contains(CpuFlags::SVE2) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_regular, sve2),
                RegularSmooth8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_regular_smooth, sve2),
                RegularSharp8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_regular_sharp, sve2),
                SmoothRegular8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_smooth_regular, sve2),
                Smooth8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_smooth, sve2),
                SmoothSharp8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_smooth_sharp, sve2),
                SharpRegular8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_sharp_regular, sve2),
                SharpSmooth8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_sharp_smooth, sve2),
                Sharp8Tap => bpc_fn!(mc::decl_fn, 16 bpc, put_8tap_sharp, sve2),
                Bilinear => bpc_fn!(mc::decl_fn, 16 bpc, put_bilin, neon),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_regular, sve2),
                RegularSmooth8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_regular_smooth, sve2),
                RegularSharp8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_regular_sharp, sve2),
                SmoothRegular8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_smooth_regular, sve2),
                Smooth8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_smooth, sve2),
                SmoothSharp8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_smooth_sharp, sve2),
                SharpRegular8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_sharp_regular, sve2),
                SharpSmooth8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_sharp_smooth, sve2),
                Sharp8Tap => bpc_fn!(mct::decl_fn, 16 bpc, prep_8tap_sharp, sve2),
                Bilinear => bpc_fn!(mct::decl_fn, 16 bpc, prep_bilin, neon),
            });
        }

        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if BD::BITDEPTH == 8 && flags.contains(CpuFlags::NEON) {
            self.mc = self
                .mc
                .with_index(
                    Filter2d::Regular8Tap as usize,
                    mc::Fn::new(neon::put_8tap_8bpc_neon::<{ Filter2d::Regular8Tap as usize }>),
                )
                .with_index(
                    Filter2d::RegularSmooth8Tap as usize,
                    mc::Fn::new(
                        neon::put_8tap_8bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::RegularSharp8Tap as usize,
                    mc::Fn::new(
                        neon::put_8tap_8bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::SmoothRegular8Tap as usize,
                    mc::Fn::new(
                        neon::put_8tap_8bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::Smooth8Tap as usize,
                    mc::Fn::new(neon::put_8tap_8bpc_neon::<{ Filter2d::Smooth8Tap as usize }>),
                )
                .with_index(
                    Filter2d::SmoothSharp8Tap as usize,
                    mc::Fn::new(neon::put_8tap_8bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                )
                .with_index(
                    Filter2d::SharpRegular8Tap as usize,
                    mc::Fn::new(
                        neon::put_8tap_8bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::SharpSmooth8Tap as usize,
                    mc::Fn::new(neon::put_8tap_8bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>),
                )
                .with_index(
                    Filter2d::Sharp8Tap as usize,
                    mc::Fn::new(neon::put_8tap_8bpc_neon::<{ Filter2d::Sharp8Tap as usize }>),
                );
            self.mct = self
                .mct
                .with_index(
                    Filter2d::Regular8Tap as usize,
                    mct::Fn::new(neon::prep_8tap_8bpc_neon::<{ Filter2d::Regular8Tap as usize }>),
                )
                .with_index(
                    Filter2d::RegularSmooth8Tap as usize,
                    mct::Fn::new(
                        neon::prep_8tap_8bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::RegularSharp8Tap as usize,
                    mct::Fn::new(
                        neon::prep_8tap_8bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::SmoothRegular8Tap as usize,
                    mct::Fn::new(
                        neon::prep_8tap_8bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::Smooth8Tap as usize,
                    mct::Fn::new(neon::prep_8tap_8bpc_neon::<{ Filter2d::Smooth8Tap as usize }>),
                )
                .with_index(
                    Filter2d::SmoothSharp8Tap as usize,
                    mct::Fn::new(
                        neon::prep_8tap_8bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::SharpRegular8Tap as usize,
                    mct::Fn::new(
                        neon::prep_8tap_8bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::SharpSmooth8Tap as usize,
                    mct::Fn::new(
                        neon::prep_8tap_8bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>,
                    ),
                )
                .with_index(
                    Filter2d::Sharp8Tap as usize,
                    mct::Fn::new(neon::prep_8tap_8bpc_neon::<{ Filter2d::Sharp8Tap as usize }>),
                );
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::Regular8Tap as usize }>), RegularSmooth8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>), RegularSharp8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>),
                SmoothRegular8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>), Smooth8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::Smooth8Tap as usize }>), SmoothSharp8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                SharpRegular8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>), SharpSmooth8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>), Sharp8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_8bpc_neon::<{ Filter2d::Sharp8Tap as usize }>), Bilinear => mc_scaled::Fn::new(neon::put_bilin_scaled_8bpc_neon),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::Regular8Tap as usize }>), RegularSmooth8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>), RegularSharp8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>),
                SmoothRegular8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>), Smooth8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::Smooth8Tap as usize }>), SmoothSharp8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                SharpRegular8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>), SharpSmooth8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>), Sharp8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_8bpc_neon::<{ Filter2d::Sharp8Tap as usize }>), Bilinear => mct_scaled::Fn::new(neon::prep_bilin_scaled_8bpc_neon),
            });
            self.warp8x8 = warp8x8::Fn::new(neon::warp_affine_8x8_8bpc_neon);
            self.warp8x8t = warp8x8t::Fn::new(neon::warp_affine_8x8t_8bpc_neon);
            self.mc = self.mc.with_index(
                Filter2d::Bilinear as usize,
                mc::Fn::new(neon::put_bilin_8bpc_neon),
            );
            self.mct = self.mct.with_index(
                Filter2d::Bilinear as usize,
                mct::Fn::new(neon::prep_bilin_8bpc_neon),
            );
            self.mc_scaled = self.mc_scaled.with_index(
                Filter2d::Bilinear as usize,
                mc_scaled::Fn::new(neon::put_bilin_scaled_8bpc_neon),
            );
            self.mct_scaled = self.mct_scaled.with_index(
                Filter2d::Bilinear as usize,
                mct_scaled::Fn::new(neon::prep_bilin_scaled_8bpc_neon),
            );
            self.avg = avg::Fn::new(neon::avg_8bpc_neon);
            self.w_avg = w_avg::Fn::new(neon::w_avg_8bpc_neon);
            self.mask = mask::Fn::new(neon::mask_8bpc_neon);
            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(neon::w_mask_420_8bpc_neon),
                I422 => w_mask::Fn::new(neon::w_mask_422_8bpc_neon),
                I444 => w_mask::Fn::new(neon::w_mask_444_8bpc_neon),
            });
            self.blend = blend::Fn::new(neon::blend_8bpc_neon);
            self.blend_v = blend_dir::Fn::new(neon::blend_v_8bpc_neon);
            self.blend_h = blend_dir::Fn::new(neon::blend_h_8bpc_neon);
            self.emu_edge = emu_edge::Fn::new(neon::emu_edge_8bpc_neon);
        }
        if BD::BITDEPTH == 16 && flags.contains(CpuFlags::NEON) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::Regular8Tap as usize }>), RegularSmooth8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>), RegularSharp8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>),
                SmoothRegular8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>), Smooth8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::Smooth8Tap as usize }>), SmoothSharp8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                SharpRegular8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>), SharpSmooth8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>), Sharp8Tap => mc::Fn::new(neon::put_8tap_16bpc_neon::<{ Filter2d::Sharp8Tap as usize }>), Bilinear => mc::Fn::new(neon::put_bilin_16bpc_neon),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::Regular8Tap as usize }>), RegularSmooth8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>), RegularSharp8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>),
                SmoothRegular8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>), Smooth8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::Smooth8Tap as usize }>), SmoothSharp8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                SharpRegular8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>), SharpSmooth8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>), Sharp8Tap => mct::Fn::new(neon::prep_8tap_16bpc_neon::<{ Filter2d::Sharp8Tap as usize }>), Bilinear => mct::Fn::new(neon::prep_bilin_16bpc_neon),
            });
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::Regular8Tap as usize }>), RegularSmooth8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>), RegularSharp8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>),
                SmoothRegular8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>), Smooth8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::Smooth8Tap as usize }>), SmoothSharp8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                SharpRegular8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>), SharpSmooth8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>), Sharp8Tap => mc_scaled::Fn::new(neon::put_8tap_scaled_16bpc_neon::<{ Filter2d::Sharp8Tap as usize }>), Bilinear => mc_scaled::Fn::new(neon::put_bilin_scaled_16bpc_neon),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::Regular8Tap as usize }>), RegularSmooth8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::RegularSmooth8Tap as usize }>), RegularSharp8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::RegularSharp8Tap as usize }>),
                SmoothRegular8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::SmoothRegular8Tap as usize }>), Smooth8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::Smooth8Tap as usize }>), SmoothSharp8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::SmoothSharp8Tap as usize }>),
                SharpRegular8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::SharpRegular8Tap as usize }>), SharpSmooth8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::SharpSmooth8Tap as usize }>), Sharp8Tap => mct_scaled::Fn::new(neon::prep_8tap_scaled_16bpc_neon::<{ Filter2d::Sharp8Tap as usize }>), Bilinear => mct_scaled::Fn::new(neon::prep_bilin_scaled_16bpc_neon),
            });
            self.warp8x8 = warp8x8::Fn::new(neon::warp_affine_8x8_16bpc_neon);
            self.warp8x8t = warp8x8t::Fn::new(neon::warp_affine_8x8t_16bpc_neon);
            self.mc = self.mc.with_index(
                Filter2d::Bilinear as usize,
                mc::Fn::new(neon::put_bilin_16bpc_neon),
            );
            self.mct = self.mct.with_index(
                Filter2d::Bilinear as usize,
                mct::Fn::new(neon::prep_bilin_16bpc_neon),
            );
            self.mc_scaled = self.mc_scaled.with_index(
                Filter2d::Bilinear as usize,
                mc_scaled::Fn::new(neon::put_bilin_scaled_16bpc_neon),
            );
            self.mct_scaled = self.mct_scaled.with_index(
                Filter2d::Bilinear as usize,
                mct_scaled::Fn::new(neon::prep_bilin_scaled_16bpc_neon),
            );
            self.avg = avg::Fn::new(neon::avg_16bpc_neon);
            self.w_avg = w_avg::Fn::new(neon::w_avg_16bpc_neon);
            self.mask = mask::Fn::new(neon::mask_16bpc_neon);
            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(neon::w_mask_420_16bpc_neon),
                I422 => w_mask::Fn::new(neon::w_mask_422_16bpc_neon),
                I444 => w_mask::Fn::new(neon::w_mask_444_16bpc_neon),
            });
            self.blend = blend::Fn::new(neon::blend_16bpc_neon);
            self.blend_v = blend_dir::Fn::new(neon::blend_v_16bpc_neon);
            self.blend_h = blend_dir::Fn::new(neon::blend_h_16bpc_neon);
            self.emu_edge = emu_edge::Fn::new(neon::emu_edge_16bpc_neon);
        }
        if flags.contains(CpuFlags::NEON) {
            self.resize = resize::Fn::new(neon::resize_neon_erased::<BD>);
        }
        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_x86_64<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if BD::BITDEPTH == 8 && flags.contains(CpuFlags::SSE2) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc::Fn::new(put_c_erased::<BD, { Filter2d::Bilinear as usize }>),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Bilinear as _ }>),
            });
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Bilinear as usize }>),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Bilinear as usize }>),
            });
            self.warp8x8 = warp8x8::Fn::new(warp_affine_8x8_c_erased::<BD>);
            self.warp8x8t = warp8x8t::Fn::new(warp_affine_8x8t_c_erased::<BD>);
            self.avg = avg::Fn::new(sse2::avg_8bpc_sse2);
            self.w_avg = w_avg::Fn::new(sse2::w_avg_8bpc_sse2);
            self.mask = mask::Fn::new(sse2::mask_8bpc_sse2);
            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(sse2::w_mask_420_8bpc_sse2),
                I422 => w_mask::Fn::new(sse2::w_mask_422_8bpc_sse2),
                I444 => w_mask::Fn::new(sse2::w_mask_444_8bpc_sse2),
            });
            self.emu_edge = emu_edge::Fn::new(sse2::emu_edge_8bpc_sse2);
        }
        if BD::BITDEPTH == 8 && flags.contains(CpuFlags::SSSE3) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc::Fn::new(sse2::put_8tap_8bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc::Fn::new(sse2::put_bilin_8bpc_ssse3),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct::Fn::new(sse2::prep_8tap_8bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct::Fn::new(sse2::prep_bilin_8bpc_ssse3),
            });
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_8bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc_scaled::Fn::new(sse2::put_bilin_scaled_8bpc_ssse3),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_8bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct_scaled::Fn::new(sse2::prep_bilin_scaled_8bpc_ssse3),
            });
            self.avg = avg::Fn::new(sse2::avg_8bpc_ssse3);
            self.w_avg = w_avg::Fn::new(sse2::w_avg_8bpc_ssse3);
            self.mask = mask::Fn::new(sse2::mask_8bpc_ssse3);
            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(sse2::w_mask_420_8bpc_ssse3),
                I422 => w_mask::Fn::new(sse2::w_mask_422_8bpc_ssse3),
                I444 => w_mask::Fn::new(sse2::w_mask_444_8bpc_ssse3),
            });
            self.blend = blend::Fn::new(sse2::blend_8bpc_ssse3);
            self.blend_v = blend_dir::Fn::new(sse2::blend_v_8bpc_ssse3);
            self.blend_h = blend_dir::Fn::new(sse2::blend_h_8bpc_ssse3);
            self.warp8x8 = warp8x8::Fn::new(sse2::warp_affine_8x8_8bpc_ssse3);
            self.warp8x8t = warp8x8t::Fn::new(sse2::warp_affine_8x8t_8bpc_ssse3);
        }
        if BD::BITDEPTH == 16 && flags.contains(CpuFlags::SSE2) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc::Fn::new(put_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc::Fn::new(put_c_erased::<BD, { Filter2d::Bilinear as _ }>),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct::Fn::new(prep_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                // `prep_bilin_16bpc` is an SSSE3 implementation; retain the generic
                // fallback until the SSSE3 block below selects its exact port.
                Bilinear => mct::Fn::new(prep_c_erased::<BD, { Filter2d::Bilinear as _ }>),
            });
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc_scaled::Fn::new(put_scaled_c_erased::<BD, { Filter2d::Bilinear as usize }>),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct_scaled::Fn::new(prep_scaled_c_erased::<BD, { Filter2d::Bilinear as usize }>),
            });
            self.warp8x8 = warp8x8::Fn::new(warp_affine_8x8_c_erased::<BD>);
            self.warp8x8t = warp8x8t::Fn::new(warp_affine_8x8t_c_erased::<BD>);
            self.avg = avg::Fn::new(sse2::avg_16bpc_sse2);
            self.w_avg = w_avg::Fn::new(sse2::w_avg_16bpc_sse2);
            self.mask = mask::Fn::new(sse2::mask_16bpc_sse2);
            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(sse2::w_mask_420_16bpc_sse2),
                I422 => w_mask::Fn::new(sse2::w_mask_422_16bpc_sse2),
                I444 => w_mask::Fn::new(sse2::w_mask_444_16bpc_sse2),
            });
            self.blend = blend::Fn::new(sse2::blend_16bpc_sse2);
            self.blend_v = blend_dir::Fn::new(sse2::blend_v_16bpc_sse2);
            self.blend_h = blend_dir::Fn::new(sse2::blend_h_16bpc_sse2);
            self.emu_edge = emu_edge::Fn::new(sse2::emu_edge_16bpc_sse2);
        }
        if BD::BITDEPTH == 16 && flags.contains(CpuFlags::SSSE3) {
            self.mc = enum_map!(Filter2d => mc::Fn; match key {
                Regular8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc::Fn::new(sse2::put_8tap_16bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc::Fn::new(sse2::put_bilin_16bpc_ssse3),
            });
            self.mct = enum_map!(Filter2d => mct::Fn; match key {
                Regular8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct::Fn::new(sse2::prep_8tap_16bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct::Fn::new(sse2::prep_bilin_16bpc_ssse3),
            });
            self.w_mask = enum_map!(Rav1dPixelLayoutSubSampled => w_mask::Fn; match key {
                I420 => w_mask::Fn::new(sse2::w_mask_420_16bpc_ssse3),
                I422 => w_mask::Fn::new(sse2::w_mask_422_16bpc_ssse3),
                I444 => w_mask::Fn::new(sse2::w_mask_444_16bpc_ssse3),
            });
            self.blend = blend::Fn::new(sse2::blend_16bpc_ssse3);
            self.blend_v = blend_dir::Fn::new(sse2::blend_v_16bpc_ssse3);
            self.blend_h = blend_dir::Fn::new(sse2::blend_h_16bpc_ssse3);
            self.warp8x8 = warp8x8::Fn::new(sse2::warp_affine_8x8_16bpc_ssse3);
            self.warp8x8t = warp8x8t::Fn::new(sse2::warp_affine_8x8t_16bpc_ssse3);
            self.mc = self.mc.with_index(
                Filter2d::Bilinear as usize,
                mc::Fn::new(sse2::put_bilin_16bpc_ssse3),
            );
            self.mct = self.mct.with_index(
                Filter2d::Bilinear as usize,
                mct::Fn::new(sse2::prep_bilin_16bpc_ssse3),
            );
            self.mc_scaled = enum_map!(Filter2d => mc_scaled::Fn; match key {
                Regular8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mc_scaled::Fn::new(sse2::put_8tap_scaled_16bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mc_scaled::Fn::new(sse2::put_bilin_scaled_16bpc_ssse3),
            });
            self.mct_scaled = enum_map!(Filter2d => mct_scaled::Fn; match key {
                Regular8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::Regular8Tap as usize }>),
                RegularSmooth8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::RegularSmooth8Tap as usize }>),
                RegularSharp8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::RegularSharp8Tap as usize }>),
                SharpRegular8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::SharpRegular8Tap as usize }>),
                SharpSmooth8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::SharpSmooth8Tap as usize }>),
                Sharp8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::Sharp8Tap as usize }>),
                SmoothRegular8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::SmoothRegular8Tap as usize }>),
                Smooth8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::Smooth8Tap as usize }>),
                SmoothSharp8Tap => mct_scaled::Fn::new(sse2::prep_8tap_scaled_16bpc_ssse3::<{ Filter2d::SmoothSharp8Tap as usize }>),
                Bilinear => mct_scaled::Fn::new(sse2::prep_bilin_scaled_16bpc_ssse3),
            });
        }
        if flags.contains(CpuFlags::SSE2) {
            self.resize = resize::Fn::new(sse2::resize_sse2_erased::<BD>);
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
                {
                    return self.init_rust_simd_x86_64::<BD>(flags);
                }
                #[allow(unreachable_code)] // Unreachable when Rust SIMD is enabled on x86_64.
                return self;
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                let context = self.init_arm::<BD>(flags);
                #[cfg(all(
                    feature = "rust_simd",
                    any(target_arch = "arm", target_arch = "aarch64")
                ))]
                {
                    return context.init_rust_simd_arm::<BD>(flags);
                }
                #[allow(unreachable_code)] // Unreachable when Rust SIMD is enabled on ARM.
                return context;
            }
        }

        #[cfg(all(
            not(feature = "asm"),
            feature = "rust_simd",
            any(target_arch = "arm", target_arch = "aarch64")
        ))]
        {
            return self.init_rust_simd_arm::<BD>(flags);
        }

        #[cfg(all(
            not(feature = "asm"),
            feature = "rust_simd",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        {
            return self.init_rust_simd_x86_64::<BD>(flags);
        }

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
