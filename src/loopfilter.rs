#![deny(unsafe_op_in_unsafe_fn)]

use std::cmp;
use std::ffi::c_int;

use libc::ptrdiff_t;
use strum::FromRepr;

use crate::align::{Align16, AlignedVec2};
use crate::cpu::CpuFlags;
use crate::disjoint_mut::DisjointMut;
use crate::ffi_safe::FFISafe;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynPixel};
use crate::include::common::intops::iclip;
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
use crate::internal::Rav1dFrameData;
use crate::lf_mask::Av1FilterLUT;
use crate::strided::Strided as _;
use crate::with_offset::WithOffset;
use crate::wrap_fn_ptr::wrap_fn_ptr;

wrap_fn_ptr!(pub unsafe extern "C" fn loopfilter_sb(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    mask: &[u32; 3],
    lvl_ptr: *const [u8; 4],
    b4_stride: ptrdiff_t,
    lut: &Align16<Av1FilterLUT>,
    w: c_int,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) -> ());

impl loopfilter_sb::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        f: &Rav1dFrameData,
        dst: Rav1dPictureDataComponentOffset,
        mask: &[u32; 3],
        lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
        w: usize,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        assert!(lvl.offset <= lvl.data.len());
        // SAFETY: `lvl.offset` is in bounds, just checked above.
        let lvl_ptr = unsafe { lvl.data.as_mut_ptr().add(lvl.offset) };
        let lvl_ptr = lvl_ptr.cast::<[u8; 4]>();
        let b4_stride = f.b4_stride;
        let lut = &f.lf.lim_lut;
        let w = w as c_int;
        let bd = f.bitdepth_max;
        let dst = dst.into_ffi_safe();
        let lvl = lvl.into_ffi_safe();
        // SAFETY: Fallback `fn loop_filter_sb128_rust` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, stride, mask, lvl_ptr, b4_stride, lut, w, bd, dst, lvl,
            )
        }
    }

    const fn default<BD: BitDepth, const HV: usize, const YUV: usize>() -> Self {
        Self::new(loop_filter_sb128_c_erased::<BD, { HV }, { YUV }>)
    }
}

pub struct LoopFilterHVDSPContext {
    pub h: loopfilter_sb::Fn,
    pub v: loopfilter_sb::Fn,
}

pub struct LoopFilterYUVDSPContext {
    pub y: LoopFilterHVDSPContext,
    pub uv: LoopFilterHVDSPContext,
}

pub struct Rav1dLoopFilterDSPContext {
    pub loop_filter_sb: LoopFilterYUVDSPContext,
}

#[inline(never)]
fn loop_filter<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    e: u8,
    i: u8,
    h: u8,
    stridea: ptrdiff_t,
    strideb: ptrdiff_t,
    wd: c_int,
    bd: BD,
) {
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let [f, e, i, h] = [1, e, i, h].map(|n| (n as i32) << bitdepth_min_8);

    for idx in 0..4 {
        let dst = dst + (idx * stridea);
        let dst = |stride_index: isize| (dst + (strideb * stride_index)).index_mut::<BD>();

        let get_dst = |stride_index| (*dst(stride_index)).as_::<i32>();
        let set_dst = |stride_index, pixel: i32| {
            *dst(stride_index) = pixel.as_::<BD::Pixel>();
        };
        let set_dst_clipped = |stride_index, pixel: i32| {
            *dst(stride_index) = bd.iclip_pixel(pixel);
        };

        let mut p6 = 0;
        let mut p5 = 0;
        let mut p4 = 0;
        let mut p3 = 0;
        let mut p2 = 0;
        let p1 = get_dst(-2);
        let p0 = get_dst(-1);
        let q0 = get_dst(0);
        let q1 = get_dst(1);
        let mut q2 = 0;
        let mut q3 = 0;
        let mut q4 = 0;
        let mut q5 = 0;
        let mut q6 = 0;
        let mut flat8out = false;
        let mut flat8in = false;

        let mut fm = (p1 - p0).abs() <= i
            && (q1 - q0).abs() <= i
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;

        if wd > 4 {
            p2 = get_dst(-3);
            q2 = get_dst(2);

            fm &= (p2 - p1).abs() <= i && (q2 - q1).abs() <= i;

            if wd > 6 {
                p3 = get_dst(-4);
                q3 = get_dst(3);

                fm &= (p3 - p2).abs() <= i && (q3 - q2).abs() <= i;
            }
        }
        if !fm {
            continue;
        }

        if wd >= 16 {
            p6 = get_dst(-7);
            p5 = get_dst(-6);
            p4 = get_dst(-5);
            q4 = get_dst(4);
            q5 = get_dst(5);
            q6 = get_dst(6);

            flat8out = (p6 - p0).abs() <= f
                && (p5 - p0).abs() <= f
                && (p4 - p0).abs() <= f
                && (q4 - q0).abs() <= f
                && (q5 - q0).abs() <= f
                && (q6 - q0).abs() <= f;
        }

        if wd >= 6 {
            flat8in = (p2 - p0).abs() <= f
                && (p1 - p0).abs() <= f
                && (q1 - q0).abs() <= f
                && (q2 - q0).abs() <= f;
        }

        if wd >= 8 {
            flat8in &= (p3 - p0).abs() <= f && (q3 - q0).abs() <= f;
        }

        if wd >= 16 && flat8out && flat8in {
            set_dst(
                -6,
                p6 + p6 + p6 + p6 + p6 + p6 * 2 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8 >> 4,
            );
            set_dst(
                -5,
                p6 + p6 + p6 + p6 + p6 + p5 * 2 + p4 * 2 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + 8 >> 4,
            );
            set_dst(
                -4,
                p6 + p6 + p6 + p6 + p5 + p4 * 2 + p3 * 2 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + 8 >> 4,
            );
            set_dst(
                -3,
                p6 + p6 + p6 + p5 + p4 + p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + 8 >> 4,
            );
            set_dst(
                -2,
                p6 + p6 + p5 + p4 + p3 + p2 * 2 + p1 * 2 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + 8 >> 4,
            );
            set_dst(
                -1,
                p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + 8 >> 4,
            );
            set_dst(
                0,
                p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + 8 >> 4,
            );
            set_dst(
                1,
                p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 * 2 + q2 * 2 + q3 + q4 + q5 + q6 + q6 + 8 >> 4,
            );
            set_dst(
                2,
                p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + q4 + q5 + q6 + q6 + q6 + 8 >> 4,
            );
            set_dst(
                3,
                p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 * 2 + q4 * 2 + q5 + q6 + q6 + q6 + q6 + 8 >> 4,
            );
            set_dst(
                4,
                p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 * 2 + q5 * 2 + q6 + q6 + q6 + q6 + q6 + 8 >> 4,
            );
            set_dst(
                5,
                p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 * 2 + q6 * 2 + q6 + q6 + q6 + q6 + q6 + 8 >> 4,
            );
        } else if wd >= 8 && flat8in {
            set_dst(-3, p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4 >> 3);
            set_dst(-2, p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4 >> 3);
            set_dst(-1, p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4 >> 3);
            set_dst(0, p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4 >> 3);
            set_dst(1, p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4 >> 3);
            set_dst(2, p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4 >> 3);
        } else if wd == 6 && flat8in {
            set_dst(-2, p2 + 2 * p2 + 2 * p1 + 2 * p0 + q0 + 4 >> 3);
            set_dst(-1, p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4 >> 3);
            set_dst(0, p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4 >> 3);
            set_dst(1, p0 + 2 * q0 + 2 * q1 + 2 * q2 + q2 + 4 >> 3);
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;

            fn iclip_diff(v: c_int, bitdepth_min_8: u8) -> i32 {
                iclip(
                    v,
                    -128 * (1 << bitdepth_min_8),
                    128 * (1 << bitdepth_min_8) - 1,
                )
            }

            if hev {
                let f = iclip_diff(p1 - q1, bitdepth_min_8);
                let f = iclip_diff(3 * (q0 - p0) + f, bitdepth_min_8);

                let f1 = cmp::min(f + 4, (128 << bitdepth_min_8) - 1) >> 3;
                let f2 = cmp::min(f + 3, (128 << bitdepth_min_8) - 1) >> 3;

                set_dst_clipped(-1, p0 + f2);
                set_dst_clipped(0, q0 - f1);
            } else {
                let f = iclip_diff(3 * (q0 - p0), bitdepth_min_8);

                let f1 = cmp::min(f + 4, (128 << bitdepth_min_8) - 1) >> 3;
                let f2 = cmp::min(f + 3, (128 << bitdepth_min_8) - 1) >> 3;

                set_dst_clipped(-1, p0 + f2);
                set_dst_clipped(0, q0 - f1);

                let f = (f1 + 1) >> 1;
                set_dst_clipped(-2, p1 + f);
                set_dst_clipped(1, q1 - f);
            }
        }
    }
}

#[derive(FromRepr)]
enum HV {
    H,
    V,
}

#[derive(FromRepr)]
enum YUV {
    Y,
    UV,
}

fn loop_filter_sb128<BD: BitDepth, const HV: usize, const YUV: usize>(
    mut dst: Rav1dPictureDataComponentOffset,
    vmask: &[u32; 3],
    mut lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    b4_stride: usize,
    lut: &Align16<Av1FilterLUT>,
    _wh: c_int,
    bd: BD,
    mut filter: impl FnMut(Rav1dPictureDataComponentOffset, u8, u8, u8, ptrdiff_t, ptrdiff_t, c_int, BD),
) {
    let hv = HV::from_repr(HV).unwrap();
    let yuv = YUV::from_repr(YUV).unwrap();

    let stride = dst.pixel_stride::<BD>();
    let (stridea, strideb) = match hv {
        HV::H => (stride, 1),
        HV::V => (1, stride),
    };
    let (b4_stridea, b4_strideb) = match hv {
        HV::H => (b4_stride, 1),
        HV::V => (1, b4_stride),
    };

    let vm = match yuv {
        YUV::Y => vmask[0] | vmask[1] | vmask[2],
        YUV::UV => vmask[0] | vmask[1],
    };
    let mut xy = 1u32;
    while vm & !xy.wrapping_sub(1) != 0 {
        'block: {
            if vm & xy == 0 {
                break 'block;
            }
            let l = *lvl.data.index(lvl.offset);
            let l = if l != 0 {
                l
            } else {
                let lvl = lvl - 4 * b4_strideb;
                *lvl.data.index(lvl.offset)
            };
            if l == 0 {
                break 'block;
            }
            let h = l >> 4;
            let e = lut.0.e[l as usize];
            let i = lut.0.i[l as usize];
            let idx = match yuv {
                YUV::Y => {
                    let idx = if vmask[2] & xy != 0 {
                        2
                    } else {
                        (vmask[1] & xy != 0) as c_int
                    };
                    4 << idx
                }
                YUV::UV => {
                    let idx = (vmask[1] & xy != 0) as c_int;
                    4 + 2 * idx
                }
            };
            filter(dst, e, i, h, stridea, strideb, idx, bd);
        }
        xy <<= 1;
        dst += 4 * stridea;
        lvl += 4 * b4_stridea;
    }
}

/// # Safety
///
/// Must be called by [`loopfilter_sb::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn loop_filter_sb128_c_erased<BD: BitDepth, const HV: usize, const YUV: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    vmask: &[u32; 3],
    _lvl_ptr: *const [u8; 4],
    b4_stride: isize,
    lut: &Align16<Av1FilterLUT>,
    wh: c_int,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let lvl = unsafe { FFISafe::from_with_offset(lvl) };
    let b4_stride = b4_stride as usize;
    let bd = BD::from_c(bitdepth_max);
    loop_filter_sb128::<BD, { HV }, { YUV }>(
        dst,
        vmask,
        lvl,
        b4_stride,
        lut,
        wh,
        bd,
        loop_filter::<BD>,
    )
}

// The x86 routines operate on four independent pixels along an edge.  SSE2
// lacks gather/scatter, so the edge loads and stores are scalar, but every
// filter predicate and every filtering equation below executes in four i32
// lanes. This is a direct lane-for-lane port of the SSSE3 filter kernel.
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[deny(unsafe_op_in_unsafe_fn)]
mod sse2 {
    use super::*;
    use crate::x86_intrinsics::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi32, _mm_cmpgt_epi32,
        _mm_loadu_si128, _mm_or_si128, _mm_set1_epi32, _mm_setzero_si128, _mm_srai_epi32,
        _mm_storeu_si128, _mm_sub_epi32, _mm_xor_si128,
    };

    #[target_feature(enable = "sse2")]
    unsafe fn select(mask: __m128i, yes: __m128i, no: __m128i) -> __m128i {
        _mm_or_si128(_mm_and_si128(mask, yes), _mm_andnot_si128(mask, no))
    }

    #[target_feature(enable = "sse2")]
    unsafe fn absdiff(a: __m128i, b: __m128i) -> __m128i {
        let d = _mm_sub_epi32(a, b);
        let sign = _mm_srai_epi32::<31>(d);
        _mm_sub_epi32(_mm_xor_si128(d, sign), sign)
    }

    #[target_feature(enable = "sse2")]
    unsafe fn le(a: __m128i, b: __m128i) -> __m128i {
        _mm_or_si128(_mm_cmpgt_epi32(b, a), _mm_cmpeq_epi32(a, b))
    }

    #[target_feature(enable = "sse2")]
    unsafe fn min(a: __m128i, b: __m128i) -> __m128i {
        unsafe { select(_mm_cmpgt_epi32(a, b), b, a) }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn max(a: __m128i, b: __m128i) -> __m128i {
        unsafe { select(_mm_cmpgt_epi32(a, b), a, b) }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn clamp(a: __m128i, lo: i32, hi: i32) -> __m128i {
        unsafe { max(min(a, _mm_set1_epi32(hi)), _mm_set1_epi32(lo)) }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn sum(values: &[__m128i]) -> __m128i {
        values
            .iter()
            .copied()
            .fold(_mm_setzero_si128(), |sum, value| _mm_add_epi32(sum, value))
    }

    #[target_feature(enable = "sse2")]
    unsafe fn load4<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        stridea: ptrdiff_t,
        strideb: ptrdiff_t,
        offset: isize,
    ) -> __m128i {
        let values: [i32; 4] = core::array::from_fn(|lane| {
            let row = dst + lane as isize * stridea;
            (*((row + strideb * offset).index_mut::<BD>())).as_::<i32>()
        });
        unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn store4<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        stridea: ptrdiff_t,
        strideb: ptrdiff_t,
        offset: isize,
        values: __m128i,
        mask: __m128i,
        bitdepth_max: BD::Pixel,
    ) {
        let old = unsafe { load4::<BD>(dst, stridea, strideb, offset) };
        let values = unsafe { clamp(values, 0, bitdepth_max.as_::<i32>()) };
        let values = unsafe { select(mask, values, old) };
        let mut values_out = [0i32; 4];
        unsafe { _mm_storeu_si128(values_out.as_mut_ptr().cast(), values) };
        for (lane, value) in values_out.into_iter().enumerate() {
            let row = dst + lane as isize * stridea;
            *((row + strideb * offset).index_mut::<BD>()) = value.as_::<BD::Pixel>();
        }
    }

    #[target_feature(enable = "sse2")]
    #[allow(unused_unsafe)] // One block covers the complete data-parallel filter pipeline.
    pub(super) unsafe fn loop_filter4_sse2<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        e: u8,
        i: u8,
        h: u8,
        stridea: ptrdiff_t,
        strideb: ptrdiff_t,
        wd: c_int,
        bd: BD,
    ) {
        let scale = 1i32 << (bd.bitdepth() - 8);
        let p0 = unsafe { load4::<BD>(dst, stridea, strideb, -1) };
        let p1 = unsafe { load4::<BD>(dst, stridea, strideb, -2) };
        let q0 = unsafe { load4::<BD>(dst, stridea, strideb, 0) };
        let q1 = unsafe { load4::<BD>(dst, stridea, strideb, 1) };
        let p2 = if wd > 4 {
            unsafe { load4::<BD>(dst, stridea, strideb, -3) }
        } else {
            _mm_setzero_si128()
        };
        let q2 = if wd > 4 {
            unsafe { load4::<BD>(dst, stridea, strideb, 2) }
        } else {
            _mm_setzero_si128()
        };
        let p3 = if wd > 6 {
            unsafe { load4::<BD>(dst, stridea, strideb, -4) }
        } else {
            _mm_setzero_si128()
        };
        let q3 = if wd > 6 {
            unsafe { load4::<BD>(dst, stridea, strideb, 3) }
        } else {
            _mm_setzero_si128()
        };
        let p4 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, -5) }
        } else {
            _mm_setzero_si128()
        };
        let p5 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, -6) }
        } else {
            _mm_setzero_si128()
        };
        let p6 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, -7) }
        } else {
            _mm_setzero_si128()
        };
        let q4 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, 4) }
        } else {
            _mm_setzero_si128()
        };
        let q5 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, 5) }
        } else {
            _mm_setzero_si128()
        };
        let q6 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, 6) }
        } else {
            _mm_setzero_si128()
        };

        // Process the complete four-lane filter pipeline in NEON vectors.
        unsafe {
            let i = _mm_set1_epi32(i as i32 * scale);
            let e = _mm_set1_epi32(e as i32 * scale);
            let h = _mm_set1_epi32(h as i32 * scale);
            let one = _mm_set1_epi32(1);
            let mut fm = unsafe { _mm_and_si128(le(absdiff(p1, p0), i), le(absdiff(q1, q0), i)) };
            let edge = _mm_add_epi32(
                _mm_add_epi32(absdiff(p0, q0), absdiff(p0, q0)),
                _mm_srai_epi32::<1>(absdiff(p1, q1)),
            );
            fm = _mm_and_si128(fm, unsafe { le(edge, e) });
            if wd > 4 {
                fm = _mm_and_si128(
                    fm,
                    _mm_and_si128(le(absdiff(p2, p1), i), le(absdiff(q2, q1), i)),
                );
            }
            if wd > 6 {
                fm = _mm_and_si128(
                    fm,
                    _mm_and_si128(le(absdiff(p3, p2), i), le(absdiff(q3, q2), i)),
                );
            }

            let flat_inner = if wd >= 6 {
                let mut flat = _mm_and_si128(
                    _mm_and_si128(le(absdiff(p2, p0), one), le(absdiff(p1, p0), one)),
                    _mm_and_si128(le(absdiff(q1, q0), one), le(absdiff(q2, q0), one)),
                );
                if wd >= 8 {
                    flat = _mm_and_si128(
                        flat,
                        _mm_and_si128(le(absdiff(p3, p0), one), le(absdiff(q3, q0), one)),
                    );
                }
                flat
            } else {
                _mm_setzero_si128()
            };
            let flat_outer = if wd >= 16 {
                _mm_and_si128(
                    _mm_and_si128(le(absdiff(p6, p0), one), le(absdiff(p5, p0), one)),
                    _mm_and_si128(
                        _mm_and_si128(le(absdiff(p4, p0), one), le(absdiff(q4, q0), one)),
                        _mm_and_si128(le(absdiff(q5, q0), one), le(absdiff(q6, q0), one)),
                    ),
                )
            } else {
                _mm_setzero_si128()
            };
            let mask16 = if wd >= 16 {
                _mm_and_si128(fm, _mm_and_si128(flat_inner, flat_outer))
            } else {
                _mm_setzero_si128()
            };
            let mask8 = if wd >= 8 {
                _mm_andnot_si128(mask16, _mm_and_si128(fm, flat_inner))
            } else {
                _mm_setzero_si128()
            };
            let mask6 = if wd == 6 {
                _mm_and_si128(fm, flat_inner)
            } else {
                _mm_setzero_si128()
            };
            let simple = _mm_andnot_si128(_mm_or_si128(_mm_or_si128(mask16, mask8), mask6), fm);

            let r8 = |values: &[__m128i]| unsafe {
                _mm_srai_epi32::<3>(_mm_add_epi32(sum(values), _mm_set1_epi32(4)))
            };
            let r16 = |values: &[__m128i]| unsafe {
                _mm_srai_epi32::<4>(_mm_add_epi32(sum(values), _mm_set1_epi32(8)))
            };
            if wd >= 16 {
                unsafe {
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -6,
                        r16(&[
                            p6, p6, p6, p6, p6, p6, p6, p5, p5, p4, p4, p3, p2, p1, p0, q0,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -5,
                        r16(&[
                            p6, p6, p6, p6, p6, p5, p5, p4, p4, p3, p3, p2, p1, p0, q0, q1,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -4,
                        r16(&[
                            p6, p6, p6, p6, p5, p4, p4, p3, p3, p2, p2, p1, p0, q0, q1, q2,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -3,
                        r16(&[
                            p6, p6, p6, p5, p4, p3, p3, p2, p2, p1, p1, p0, q0, q1, q2, q3,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -2,
                        r16(&[
                            p6, p6, p5, p4, p3, p2, p2, p1, p1, p0, p0, q0, q1, q2, q3, q4,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -1,
                        r16(&[
                            p6, p5, p4, p3, p2, p1, p1, p0, p0, q0, q0, q1, q2, q3, q4, q5,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        0,
                        r16(&[
                            p5, p4, p3, p2, p1, p0, p0, q0, q0, q1, q1, q2, q3, q4, q5, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        1,
                        r16(&[
                            p4, p3, p2, p1, p0, q0, q0, q1, q1, q2, q2, q3, q4, q5, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        2,
                        r16(&[
                            p3, p2, p1, p0, q0, q1, q1, q2, q2, q3, q3, q4, q5, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        3,
                        r16(&[
                            p2, p1, p0, q0, q1, q2, q2, q3, q3, q4, q4, q5, q6, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        4,
                        r16(&[
                            p1, p0, q0, q1, q2, q3, q3, q4, q4, q5, q5, q6, q6, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        5,
                        r16(&[
                            p0, q0, q1, q2, q3, q4, q4, q5, q5, q6, q6, q6, q6, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                }
            }
            if wd >= 8 {
                unsafe {
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -3,
                        r8(&[p3, p3, p3, p2, p2, p1, p0, q0]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -2,
                        r8(&[p3, p3, p2, p1, p1, p0, q0, q1]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -1,
                        r8(&[p3, p2, p1, p0, p0, q0, q1, q2]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        0,
                        r8(&[p2, p1, p0, q0, q0, q1, q2, q3]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        1,
                        r8(&[p1, p0, q0, q1, q1, q2, q3, q3]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        2,
                        r8(&[p0, q0, q1, q2, q2, q3, q3, q3]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                }
            }
            if wd == 6 {
                unsafe {
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -2,
                        r8(&[p2, p2, p2, p1, p1, p0, p0, q0]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -1,
                        r8(&[p2, p1, p1, p0, p0, q0, q0, q1]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        0,
                        r8(&[p1, p0, p0, q0, q0, q1, q1, q2]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        1,
                        r8(&[p0, q0, q0, q1, q1, q2, q2, q2]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                }
            }

            let hev = _mm_or_si128(
                _mm_cmpgt_epi32(absdiff(p1, p0), h),
                _mm_cmpgt_epi32(absdiff(q1, q0), h),
            );
            let clip_limit = 128 * scale - 1;
            let edge_delta = _mm_sub_epi32(q0, p0);
            let f_hev = unsafe {
                clamp(
                    _mm_add_epi32(_mm_add_epi32(edge_delta, edge_delta), edge_delta),
                    -128 * scale,
                    clip_limit,
                )
            };
            let f_hev = unsafe {
                clamp(
                    _mm_add_epi32(f_hev, _mm_sub_epi32(p1, q1)),
                    -128 * scale,
                    clip_limit,
                )
            };
            let f_nohev = unsafe {
                clamp(
                    _mm_add_epi32(_mm_add_epi32(edge_delta, edge_delta), edge_delta),
                    -128 * scale,
                    clip_limit,
                )
            };
            let f1_hev = _mm_srai_epi32::<3>(unsafe {
                min(
                    _mm_add_epi32(f_hev, _mm_set1_epi32(4)),
                    _mm_set1_epi32(clip_limit),
                )
            });
            let f2_hev = _mm_srai_epi32::<3>(unsafe {
                min(
                    _mm_add_epi32(f_hev, _mm_set1_epi32(3)),
                    _mm_set1_epi32(clip_limit),
                )
            });
            let f1_nohev = _mm_srai_epi32::<3>(unsafe {
                min(
                    _mm_add_epi32(f_nohev, _mm_set1_epi32(4)),
                    _mm_set1_epi32(clip_limit),
                )
            });
            let f2_nohev = _mm_srai_epi32::<3>(unsafe {
                min(
                    _mm_add_epi32(f_nohev, _mm_set1_epi32(3)),
                    _mm_set1_epi32(clip_limit),
                )
            });
            let p0_simple =
                unsafe { select(hev, _mm_add_epi32(p0, f2_hev), _mm_add_epi32(p0, f2_nohev)) };
            let q0_simple =
                unsafe { select(hev, _mm_sub_epi32(q0, f1_hev), _mm_sub_epi32(q0, f1_nohev)) };
            let f_half = _mm_srai_epi32::<1>(_mm_add_epi32(f1_nohev, _mm_set1_epi32(1)));
            unsafe {
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    -1,
                    p0_simple,
                    simple,
                    bd.bitdepth_max(),
                );
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    0,
                    q0_simple,
                    simple,
                    bd.bitdepth_max(),
                );
                let no_hev_simple = _mm_andnot_si128(hev, simple);
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    -2,
                    _mm_add_epi32(p1, f_half),
                    no_hev_simple,
                    bd.bitdepth_max(),
                );
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    1,
                    _mm_sub_epi32(q1, f_half),
                    no_hev_simple,
                    bd.bitdepth_max(),
                );
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::BitDepth8;
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        const STRIDE: usize = 32;
        const EXTENT: usize = STRIDE * STRIDE;

        #[repr(align(64))]
        struct Aligned([u8; EXTENT]);

        #[repr(align(64))]
        struct Aligned16([u16; EXTENT]);

        fn set_edge(buf: &mut [u8; EXTENT], horizontal: bool, values: [[u8; 14]; 4]) {
            for lane in 0..4 {
                for (sample, value) in (-7isize..=6).zip(values[lane]) {
                    let (x, y) = if horizontal {
                        ((8isize + sample) as usize, 8 + lane)
                    } else {
                        (8 + lane, (8isize + sample) as usize)
                    };
                    buf[y * STRIDE + x] = value;
                }
            }
        }

        #[test]
        fn loopfilter_sse2_matches_scalar_for_all_widths_and_orientations() {
            if !is_x86_feature_detected!("sse2") {
                return;
            }
            let profiles = [
                [100; 14],
                [
                    97, 98, 99, 100, 100, 101, 102, 104, 105, 106, 107, 108, 109, 110,
                ],
                [
                    92, 94, 96, 98, 100, 100, 100, 108, 110, 110, 110, 112, 114, 116,
                ],
                [
                    99, 100, 99, 100, 101, 100, 100, 101, 100, 101, 100, 101, 100, 101,
                ],
            ];
            for horizontal in [false, true] {
                for wd in [4, 6, 8, 16] {
                    for (profile, values) in profiles.into_iter().enumerate() {
                        let mut scalar = Aligned([128; EXTENT]);
                        let mut simd = Aligned(scalar.0);
                        set_edge(&mut scalar.0, horizontal, [values; 4]);
                        set_edge(&mut simd.0, horizontal, [values; 4]);
                        let scalar_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar.0, STRIDE);
                        let scalar_dst =
                            scalar_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let simd_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd.0, STRIDE);
                        let simd_dst =
                            simd_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let bd = BitDepth8::new(());
                        let (stridea, strideb) = if horizontal {
                            (STRIDE as isize, 1)
                        } else {
                            (1, STRIDE as isize)
                        };
                        super::super::loop_filter(scalar_dst, 40, 10, 4, stridea, strideb, wd, bd);
                        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                        unsafe { loop_filter4_sse2(simd_dst, 40, 10, 4, stridea, strideb, wd, bd) };
                        assert_eq!(
                            simd.0, scalar.0,
                            "horizontal={horizontal}, wd={wd}, profile={profile}"
                        );
                    }
                    for seed in 0..32i32 {
                        let values = core::array::from_fn(|lane| {
                            core::array::from_fn(|sample| {
                                let wave = (seed * 17 + lane as i32 * 11 + sample as i32 * 7) % 13;
                                (100 + (sample as i32 - 7) * 2 + wave - 6) as u8
                            })
                        });
                        let mut scalar = Aligned([128; EXTENT]);
                        let mut simd = Aligned(scalar.0);
                        set_edge(&mut scalar.0, horizontal, values);
                        set_edge(&mut simd.0, horizontal, values);
                        let scalar_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar.0, STRIDE);
                        let scalar_dst =
                            scalar_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let simd_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd.0, STRIDE);
                        let simd_dst =
                            simd_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let bd = BitDepth8::new(());
                        let (stridea, strideb) = if horizontal {
                            (STRIDE as isize, 1)
                        } else {
                            (1, STRIDE as isize)
                        };
                        super::super::loop_filter(scalar_dst, 48, 16, 4, stridea, strideb, wd, bd);
                        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                        unsafe { loop_filter4_sse2(simd_dst, 48, 16, 4, stridea, strideb, wd, bd) };
                        assert_eq!(
                            simd.0, scalar.0,
                            "horizontal={horizontal}, wd={wd}, seed={seed}"
                        );
                    }
                }
            }
        }

        #[test]
        fn loopfilter_sse2_16bpc_matches_scalar() {
            use crate::include::common::bitdepth::BitDepth16;

            if !is_x86_feature_detected!("sse2") {
                return;
            }
            for horizontal in [false, true] {
                for wd in [4, 6, 8, 16] {
                    let values: [[u16; 14]; 4] = core::array::from_fn(|lane| {
                        core::array::from_fn(|sample| {
                            (400 + (sample as i32 - 7) * 9 + lane as i32 * 3) as u16
                        })
                    });
                    let mut scalar = Aligned16([512; EXTENT]);
                    let mut simd = Aligned16(scalar.0);
                    for lane in 0..4 {
                        for (sample, value) in (-7isize..=6).zip(values[lane]) {
                            let (x, y) = if horizontal {
                                ((8isize + sample) as usize, 8 + lane)
                            } else {
                                (8 + lane, (8isize + sample) as usize)
                            };
                            scalar.0[y * STRIDE + x] = value;
                            simd.0[y * STRIDE + x] = value;
                        }
                    }
                    let scalar_picture =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar.0, STRIDE);
                    let scalar_dst =
                        scalar_picture.with_offset::<BitDepth16>() + (8 * STRIDE + 8) as isize;
                    let simd_picture =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd.0, STRIDE);
                    let simd_dst =
                        simd_picture.with_offset::<BitDepth16>() + (8 * STRIDE + 8) as isize;
                    let bd = BitDepth16::new(1023);
                    let (stridea, strideb) = if horizontal {
                        (STRIDE as isize, 1)
                    } else {
                        (1, STRIDE as isize)
                    };
                    super::super::loop_filter(scalar_dst, 48, 16, 4, stridea, strideb, wd, bd);
                    // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                    unsafe { loop_filter4_sse2(simd_dst, 48, 16, 4, stridea, strideb, wd, bd) };
                    assert_eq!(simd.0, scalar.0, "horizontal={horizontal}, wd={wd}");
                }
            }
        }
    }
}

// Like the SSE2 implementation, this keeps the strided edge transfer scalar
// and evaluates the complete four-pixel filter in vector lanes.
#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
#[allow(unsafe_op_in_unsafe_fn)]
mod neon {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64 as neon_arch;
    #[cfg(target_arch = "arm")]
    use std::arch::arm as neon_arch;

    use neon_arch::{
        int32x4_t, vabsq_s32, vaddq_s32, vandq_s32, vbslq_s32, vceqq_s32, vcgtq_s32, vdupq_n_s32,
        vld1q_s32, vmaxq_s32, vminq_s32, vmvnq_s32, vorrq_s32, vreinterpretq_s32_u32,
        vreinterpretq_u32_s32, vshrq_n_s32, vst1q_s32, vsubq_s32,
    };

    use super::*;

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    #[inline]
    unsafe fn gt(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vreinterpretq_s32_u32(vcgtq_s32(a, b))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    #[inline]
    unsafe fn eq(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vreinterpretq_s32_u32(vceqq_s32(a, b))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    #[inline]
    unsafe fn andnot(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vandq_s32(b, vmvnq_s32(a))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    #[inline]
    unsafe fn select(mask: int32x4_t, yes: int32x4_t, no: int32x4_t) -> int32x4_t {
        vbslq_s32(vreinterpretq_u32_s32(mask), yes, no)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn absdiff(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vabsq_s32(vsubq_s32(a, b))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn le(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vorrq_s32(gt(b, a), eq(a, b))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn min(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vminq_s32(a, b)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn max(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        vmaxq_s32(a, b)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn clamp(a: int32x4_t, lo: i32, hi: i32) -> int32x4_t {
        unsafe { max(min(a, vdupq_n_s32(hi)), vdupq_n_s32(lo)) }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn sum(values: &[int32x4_t]) -> int32x4_t {
        values
            .iter()
            .copied()
            .fold(vdupq_n_s32(0), |sum, value| vaddq_s32(sum, value))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn load4<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        stridea: ptrdiff_t,
        strideb: ptrdiff_t,
        offset: isize,
    ) -> int32x4_t {
        let values: [i32; 4] = core::array::from_fn(|lane| {
            let row = dst + lane as isize * stridea;
            (*((row + strideb * offset).index_mut::<BD>())).as_::<i32>()
        });
        vld1q_s32(values.as_ptr())
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn store4<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        stridea: ptrdiff_t,
        strideb: ptrdiff_t,
        offset: isize,
        values: int32x4_t,
        mask: int32x4_t,
        bitdepth_max: BD::Pixel,
    ) {
        let old = unsafe { load4::<BD>(dst, stridea, strideb, offset) };
        let values = unsafe { clamp(values, 0, bitdepth_max.as_::<i32>()) };
        let values = unsafe { select(mask, values, old) };
        let mut values_out = [0i32; 4];
        unsafe { vst1q_s32(values_out.as_mut_ptr(), values) };
        for (lane, value) in values_out.into_iter().enumerate() {
            let row = dst + lane as isize * stridea;
            *((row + strideb * offset).index_mut::<BD>()) = value.as_::<BD::Pixel>();
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    #[allow(unused_unsafe)] // One block covers the complete data-parallel filter pipeline.
    pub(super) unsafe fn loop_filter4_neon<BD: BitDepth>(
        dst: Rav1dPictureDataComponentOffset,
        e: u8,
        i: u8,
        h: u8,
        stridea: ptrdiff_t,
        strideb: ptrdiff_t,
        wd: c_int,
        bd: BD,
    ) {
        let scale = 1i32 << (bd.bitdepth() - 8);
        let p0 = unsafe { load4::<BD>(dst, stridea, strideb, -1) };
        let p1 = unsafe { load4::<BD>(dst, stridea, strideb, -2) };
        let q0 = unsafe { load4::<BD>(dst, stridea, strideb, 0) };
        let q1 = unsafe { load4::<BD>(dst, stridea, strideb, 1) };
        let p2 = if wd > 4 {
            unsafe { load4::<BD>(dst, stridea, strideb, -3) }
        } else {
            vdupq_n_s32(0)
        };
        let q2 = if wd > 4 {
            unsafe { load4::<BD>(dst, stridea, strideb, 2) }
        } else {
            vdupq_n_s32(0)
        };
        let p3 = if wd > 6 {
            unsafe { load4::<BD>(dst, stridea, strideb, -4) }
        } else {
            vdupq_n_s32(0)
        };
        let q3 = if wd > 6 {
            unsafe { load4::<BD>(dst, stridea, strideb, 3) }
        } else {
            vdupq_n_s32(0)
        };
        let p4 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, -5) }
        } else {
            vdupq_n_s32(0)
        };
        let p5 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, -6) }
        } else {
            vdupq_n_s32(0)
        };
        let p6 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, -7) }
        } else {
            vdupq_n_s32(0)
        };
        let q4 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, 4) }
        } else {
            vdupq_n_s32(0)
        };
        let q5 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, 5) }
        } else {
            vdupq_n_s32(0)
        };
        let q6 = if wd >= 16 {
            unsafe { load4::<BD>(dst, stridea, strideb, 6) }
        } else {
            vdupq_n_s32(0)
        };

        // Process the complete four-lane filter pipeline in NEON vectors.
        unsafe {
            let i = vdupq_n_s32(i as i32 * scale);
            let e = vdupq_n_s32(e as i32 * scale);
            let h = vdupq_n_s32(h as i32 * scale);
            let flatness_limit = vdupq_n_s32(scale);
            let mut fm = unsafe { vandq_s32(le(absdiff(p1, p0), i), le(absdiff(q1, q0), i)) };
            let edge = vaddq_s32(
                vaddq_s32(absdiff(p0, q0), absdiff(p0, q0)),
                vshrq_n_s32::<1>(absdiff(p1, q1)),
            );
            fm = vandq_s32(fm, unsafe { le(edge, e) });
            if wd > 4 {
                fm = vandq_s32(
                    fm,
                    vandq_s32(le(absdiff(p2, p1), i), le(absdiff(q2, q1), i)),
                );
            }
            if wd > 6 {
                fm = vandq_s32(
                    fm,
                    vandq_s32(le(absdiff(p3, p2), i), le(absdiff(q3, q2), i)),
                );
            }

            let flat_inner = if wd >= 6 {
                let mut flat = vandq_s32(
                    vandq_s32(
                        le(absdiff(p2, p0), flatness_limit),
                        le(absdiff(p1, p0), flatness_limit),
                    ),
                    vandq_s32(
                        le(absdiff(q1, q0), flatness_limit),
                        le(absdiff(q2, q0), flatness_limit),
                    ),
                );
                if wd >= 8 {
                    flat = vandq_s32(
                        flat,
                        vandq_s32(
                            le(absdiff(p3, p0), flatness_limit),
                            le(absdiff(q3, q0), flatness_limit),
                        ),
                    );
                }
                flat
            } else {
                vdupq_n_s32(0)
            };
            let flat_outer = if wd >= 16 {
                vandq_s32(
                    vandq_s32(
                        le(absdiff(p6, p0), flatness_limit),
                        le(absdiff(p5, p0), flatness_limit),
                    ),
                    vandq_s32(
                        vandq_s32(
                            le(absdiff(p4, p0), flatness_limit),
                            le(absdiff(q4, q0), flatness_limit),
                        ),
                        vandq_s32(
                            le(absdiff(q5, q0), flatness_limit),
                            le(absdiff(q6, q0), flatness_limit),
                        ),
                    ),
                )
            } else {
                vdupq_n_s32(0)
            };
            let mask16 = if wd >= 16 {
                vandq_s32(fm, vandq_s32(flat_inner, flat_outer))
            } else {
                vdupq_n_s32(0)
            };
            let mask8 = if wd >= 8 {
                andnot(mask16, vandq_s32(fm, flat_inner))
            } else {
                vdupq_n_s32(0)
            };
            let mask6 = if wd == 6 {
                vandq_s32(fm, flat_inner)
            } else {
                vdupq_n_s32(0)
            };
            let simple = andnot(vorrq_s32(vorrq_s32(mask16, mask8), mask6), fm);

            let r8 = |values: &[int32x4_t]| unsafe {
                vshrq_n_s32::<3>(vaddq_s32(sum(values), vdupq_n_s32(4)))
            };
            let r16 = |values: &[int32x4_t]| unsafe {
                vshrq_n_s32::<4>(vaddq_s32(sum(values), vdupq_n_s32(8)))
            };
            if wd >= 16 {
                unsafe {
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -6,
                        r16(&[
                            p6, p6, p6, p6, p6, p6, p6, p5, p5, p4, p4, p3, p2, p1, p0, q0,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -5,
                        r16(&[
                            p6, p6, p6, p6, p6, p5, p5, p4, p4, p3, p3, p2, p1, p0, q0, q1,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -4,
                        r16(&[
                            p6, p6, p6, p6, p5, p4, p4, p3, p3, p2, p2, p1, p0, q0, q1, q2,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -3,
                        r16(&[
                            p6, p6, p6, p5, p4, p3, p3, p2, p2, p1, p1, p0, q0, q1, q2, q3,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -2,
                        r16(&[
                            p6, p6, p5, p4, p3, p2, p2, p1, p1, p0, p0, q0, q1, q2, q3, q4,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -1,
                        r16(&[
                            p6, p5, p4, p3, p2, p1, p1, p0, p0, q0, q0, q1, q2, q3, q4, q5,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        0,
                        r16(&[
                            p5, p4, p3, p2, p1, p0, p0, q0, q0, q1, q1, q2, q3, q4, q5, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        1,
                        r16(&[
                            p4, p3, p2, p1, p0, q0, q0, q1, q1, q2, q2, q3, q4, q5, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        2,
                        r16(&[
                            p3, p2, p1, p0, q0, q1, q1, q2, q2, q3, q3, q4, q5, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        3,
                        r16(&[
                            p2, p1, p0, q0, q1, q2, q2, q3, q3, q4, q4, q5, q6, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        4,
                        r16(&[
                            p1, p0, q0, q1, q2, q3, q3, q4, q4, q5, q5, q6, q6, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        5,
                        r16(&[
                            p0, q0, q1, q2, q3, q4, q4, q5, q5, q6, q6, q6, q6, q6, q6, q6,
                        ]),
                        mask16,
                        bd.bitdepth_max(),
                    );
                }
            }
            if wd >= 8 {
                unsafe {
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -3,
                        r8(&[p3, p3, p3, p2, p2, p1, p0, q0]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -2,
                        r8(&[p3, p3, p2, p1, p1, p0, q0, q1]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -1,
                        r8(&[p3, p2, p1, p0, p0, q0, q1, q2]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        0,
                        r8(&[p2, p1, p0, q0, q0, q1, q2, q3]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        1,
                        r8(&[p1, p0, q0, q1, q1, q2, q3, q3]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        2,
                        r8(&[p0, q0, q1, q2, q2, q3, q3, q3]),
                        mask8,
                        bd.bitdepth_max(),
                    );
                }
            }
            if wd == 6 {
                unsafe {
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -2,
                        r8(&[p2, p2, p2, p1, p1, p0, p0, q0]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        -1,
                        r8(&[p2, p1, p1, p0, p0, q0, q0, q1]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        0,
                        r8(&[p1, p0, p0, q0, q0, q1, q1, q2]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                    store4::<BD>(
                        dst,
                        stridea,
                        strideb,
                        1,
                        r8(&[p0, q0, q0, q1, q1, q2, q2, q2]),
                        mask6,
                        bd.bitdepth_max(),
                    );
                }
            }

            let hev = vorrq_s32(gt(absdiff(p1, p0), h), gt(absdiff(q1, q0), h));
            let clip_limit = 128 * scale - 1;
            let edge_delta = vsubq_s32(q0, p0);
            let f_hev = unsafe { clamp(vsubq_s32(p1, q1), -128 * scale, clip_limit) };
            let f_hev = unsafe {
                clamp(
                    vaddq_s32(
                        vaddq_s32(vaddq_s32(edge_delta, edge_delta), edge_delta),
                        f_hev,
                    ),
                    -128 * scale,
                    clip_limit,
                )
            };
            let f_nohev = unsafe {
                clamp(
                    vaddq_s32(vaddq_s32(edge_delta, edge_delta), edge_delta),
                    -128 * scale,
                    clip_limit,
                )
            };
            let f1_hev = vshrq_n_s32::<3>(unsafe {
                min(vaddq_s32(f_hev, vdupq_n_s32(4)), vdupq_n_s32(clip_limit))
            });
            let f2_hev = vshrq_n_s32::<3>(unsafe {
                min(vaddq_s32(f_hev, vdupq_n_s32(3)), vdupq_n_s32(clip_limit))
            });
            let f1_nohev = vshrq_n_s32::<3>(unsafe {
                min(vaddq_s32(f_nohev, vdupq_n_s32(4)), vdupq_n_s32(clip_limit))
            });
            let f2_nohev = vshrq_n_s32::<3>(unsafe {
                min(vaddq_s32(f_nohev, vdupq_n_s32(3)), vdupq_n_s32(clip_limit))
            });
            let p0_simple = unsafe { select(hev, vaddq_s32(p0, f2_hev), vaddq_s32(p0, f2_nohev)) };
            let q0_simple = unsafe { select(hev, vsubq_s32(q0, f1_hev), vsubq_s32(q0, f1_nohev)) };
            let f_half = vshrq_n_s32::<1>(vaddq_s32(f1_nohev, vdupq_n_s32(1)));
            unsafe {
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    -1,
                    p0_simple,
                    simple,
                    bd.bitdepth_max(),
                );
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    0,
                    q0_simple,
                    simple,
                    bd.bitdepth_max(),
                );
                let no_hev_simple = andnot(hev, simple);
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    -2,
                    vaddq_s32(p1, f_half),
                    no_hev_simple,
                    bd.bitdepth_max(),
                );
                store4::<BD>(
                    dst,
                    stridea,
                    strideb,
                    1,
                    vsubq_s32(q1, f_half),
                    no_hev_simple,
                    bd.bitdepth_max(),
                );
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::include::common::bitdepth::BitDepth8;
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        const STRIDE: usize = 32;
        const EXTENT: usize = STRIDE * STRIDE;

        #[repr(align(64))]
        struct Aligned([u8; EXTENT]);

        #[repr(align(64))]
        struct Aligned16([u16; EXTENT]);

        fn set_edge(buf: &mut [u8; EXTENT], horizontal: bool, values: [[u8; 14]; 4]) {
            for lane in 0..4 {
                for (sample, value) in (-7isize..=6).zip(values[lane]) {
                    let (x, y) = if horizontal {
                        ((8isize + sample) as usize, 8 + lane)
                    } else {
                        (8 + lane, (8isize + sample) as usize)
                    };
                    buf[y * STRIDE + x] = value;
                }
            }
        }

        #[test]
        fn loopfilter_neon_matches_scalar_for_all_widths_and_orientations() {
            let profiles = [
                [100; 14],
                [
                    97, 98, 99, 100, 100, 101, 102, 104, 105, 106, 107, 108, 109, 110,
                ],
                [
                    92, 94, 96, 98, 100, 100, 100, 108, 110, 110, 110, 112, 114, 116,
                ],
                [
                    99, 100, 99, 100, 101, 100, 100, 101, 100, 101, 100, 101, 100, 101,
                ],
            ];
            for horizontal in [false, true] {
                for wd in [4, 6, 8, 16] {
                    for (profile, values) in profiles.into_iter().enumerate() {
                        let mut scalar = Aligned([128; EXTENT]);
                        let mut simd = Aligned(scalar.0);
                        set_edge(&mut scalar.0, horizontal, [values; 4]);
                        set_edge(&mut simd.0, horizontal, [values; 4]);
                        let scalar_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar.0, STRIDE);
                        let scalar_dst =
                            scalar_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let simd_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd.0, STRIDE);
                        let simd_dst =
                            simd_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let bd = BitDepth8::new(());
                        let (stridea, strideb) = if horizontal {
                            (STRIDE as isize, 1)
                        } else {
                            (1, STRIDE as isize)
                        };
                        super::super::loop_filter(scalar_dst, 40, 10, 4, stridea, strideb, wd, bd);
                        // SAFETY: Runtime feature detection establishes the NEON requirement.
                        unsafe { loop_filter4_neon(simd_dst, 40, 10, 4, stridea, strideb, wd, bd) };
                        assert_eq!(
                            simd.0, scalar.0,
                            "horizontal={horizontal}, wd={wd}, profile={profile}"
                        );
                    }
                    for seed in 0..32i32 {
                        let values = core::array::from_fn(|lane| {
                            core::array::from_fn(|sample| {
                                let wave = (seed * 17 + lane as i32 * 11 + sample as i32 * 7) % 13;
                                (100 + (sample as i32 - 7) * 2 + wave - 6) as u8
                            })
                        });
                        let mut scalar = Aligned([128; EXTENT]);
                        let mut simd = Aligned(scalar.0);
                        set_edge(&mut scalar.0, horizontal, values);
                        set_edge(&mut simd.0, horizontal, values);
                        let scalar_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar.0, STRIDE);
                        let scalar_dst =
                            scalar_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let simd_picture =
                            Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd.0, STRIDE);
                        let simd_dst =
                            simd_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                        let bd = BitDepth8::new(());
                        let (stridea, strideb) = if horizontal {
                            (STRIDE as isize, 1)
                        } else {
                            (1, STRIDE as isize)
                        };
                        super::super::loop_filter(scalar_dst, 48, 16, 4, stridea, strideb, wd, bd);
                        // SAFETY: Runtime feature detection establishes the NEON requirement.
                        unsafe { loop_filter4_neon(simd_dst, 48, 16, 4, stridea, strideb, wd, bd) };
                        assert_eq!(
                            simd.0, scalar.0,
                            "horizontal={horizontal}, wd={wd}, seed={seed}"
                        );
                    }
                }
            }
        }

        #[test]
        fn loopfilter_neon_16bpc_matches_scalar() {
            use crate::include::common::bitdepth::BitDepth16;

            for horizontal in [false, true] {
                for wd in [4, 6, 8, 16] {
                    let values: [[u16; 14]; 4] = core::array::from_fn(|lane| {
                        core::array::from_fn(|sample| {
                            (400 + (sample as i32 - 7) * 9 + lane as i32 * 3) as u16
                        })
                    });
                    let mut scalar = Aligned16([512; EXTENT]);
                    let mut simd = Aligned16(scalar.0);
                    for lane in 0..4 {
                        for (sample, value) in (-7isize..=6).zip(values[lane]) {
                            let (x, y) = if horizontal {
                                ((8isize + sample) as usize, 8 + lane)
                            } else {
                                (8 + lane, (8isize + sample) as usize)
                            };
                            scalar.0[y * STRIDE + x] = value;
                            simd.0[y * STRIDE + x] = value;
                        }
                    }
                    let scalar_picture =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar.0, STRIDE);
                    let scalar_dst =
                        scalar_picture.with_offset::<BitDepth16>() + (8 * STRIDE + 8) as isize;
                    let simd_picture =
                        Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd.0, STRIDE);
                    let simd_dst =
                        simd_picture.with_offset::<BitDepth16>() + (8 * STRIDE + 8) as isize;
                    let bd = BitDepth16::new(1023);
                    let (stridea, strideb) = if horizontal {
                        (STRIDE as isize, 1)
                    } else {
                        (1, STRIDE as isize)
                    };
                    super::super::loop_filter(scalar_dst, 48, 16, 4, stridea, strideb, wd, bd);
                    // SAFETY: Runtime feature detection establishes the NEON requirement.
                    unsafe { loop_filter4_neon(simd_dst, 48, 16, 4, stridea, strideb, wd, bd) };
                    assert_eq!(simd.0, scalar.0, "horizontal={horizontal}, wd={wd}");
                }
            }
        }

        #[test]
        fn loopfilter_neon_randomized_matches_scalar() {
            let mut state = 0x53c1_9a47u32;
            for case in 0..100_000 {
                let horizontal = case & 1 != 0;
                let wd = [4, 6, 8, 16][(case >> 1) & 3];
                let mut scalar = Aligned([128; EXTENT]);
                let mut simd = Aligned(scalar.0);
                let values = core::array::from_fn(|_| {
                    core::array::from_fn(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (state >> 24) as u8
                    })
                });
                set_edge(&mut scalar.0, horizontal, values);
                set_edge(&mut simd.0, horizontal, values);
                let e = {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                };
                let i = {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                };
                let h = {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                };
                let scalar_picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut scalar.0, STRIDE);
                let scalar_dst =
                    scalar_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                let simd_picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut simd.0, STRIDE);
                let simd_dst = simd_picture.with_offset::<BitDepth8>() + (8 * STRIDE + 8) as isize;
                let (stridea, strideb) = if horizontal {
                    (STRIDE as isize, 1)
                } else {
                    (1, STRIDE as isize)
                };
                let bd = BitDepth8::new(());
                super::super::loop_filter(scalar_dst, e, i, h, stridea, strideb, wd, bd);
                // SAFETY: The test module is built only for ARM NEON targets.
                unsafe { loop_filter4_neon(simd_dst, e, i, h, stridea, strideb, wd, bd) };
                let differences: Vec<_> = scalar
                    .0
                    .iter()
                    .zip(simd.0)
                    .enumerate()
                    .filter_map(|(index, (&scalar, simd))| {
                        (scalar != simd).then_some((index, scalar, simd))
                    })
                    .collect();
                assert!(differences.is_empty(), "case={case}, horizontal={horizontal}, wd={wd}, e={e}, i={i}, h={h}, values={values:?}, differences={differences:?}");
            }
        }

        #[test]
        fn loopfilter_neon_randomized_16bpc_matches_scalar() {
            use crate::include::common::bitdepth::BitDepth16;

            let mut state = 0x9e37_79b9u32;
            for case in 0..20_000 {
                let horizontal = case & 1 != 0;
                let wd = [4, 6, 8, 16][(case >> 1) & 3];
                let mut scalar = Aligned16([512; EXTENT]);
                let mut simd = Aligned16(scalar.0);
                let values: [[u16; 14]; 4] = core::array::from_fn(|_| {
                    core::array::from_fn(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (512 + ((state >> 29) as i32 - 4)) as u16
                    })
                });
                for lane in 0..4 {
                    for (sample, value) in (-7isize..=6).zip(values[lane]) {
                        let (x, y) = if horizontal {
                            ((8isize + sample) as usize, 8 + lane)
                        } else {
                            (8 + lane, (8isize + sample) as usize)
                        };
                        scalar.0[y * STRIDE + x] = value;
                        simd.0[y * STRIDE + x] = value;
                    }
                }
                let e = 255;
                let i = 255;
                let h = {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                };
                let scalar_picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut scalar.0, STRIDE);
                let scalar_dst =
                    scalar_picture.with_offset::<BitDepth16>() + (8 * STRIDE + 8) as isize;
                let simd_picture =
                    Rav1dPictureDataComponent::wrap_buf::<BitDepth16>(&mut simd.0, STRIDE);
                let simd_dst = simd_picture.with_offset::<BitDepth16>() + (8 * STRIDE + 8) as isize;
                let (stridea, strideb) = if horizontal {
                    (STRIDE as isize, 1)
                } else {
                    (1, STRIDE as isize)
                };
                let bd = BitDepth16::new(1023);
                super::super::loop_filter(scalar_dst, e, i, h, stridea, strideb, wd, bd);
                // SAFETY: The test module is built only for ARM NEON targets.
                unsafe { loop_filter4_neon(simd_dst, e, i, h, stridea, strideb, wd, bd) };
                let differences: Vec<_> = scalar
                    .0
                    .iter()
                    .zip(simd.0)
                    .enumerate()
                    .filter_map(|(index, (&scalar, simd))| {
                        (scalar != simd).then_some((index, scalar, simd))
                    })
                    .collect();
                assert!(differences.is_empty(), "case={case}, horizontal={horizontal}, wd={wd}, e={e}, i={i}, h={h}, values={values:?}, differences={differences:?}");
            }
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn loop_filter_sb128_sse2_erased<
    BD: BitDepth,
    const HV: usize,
    const YUV: usize,
>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    vmask: &[u32; 3],
    _lvl_ptr: *const [u8; 4],
    b4_stride: isize,
    lut: &Align16<Av1FilterLUT>,
    wh: c_int,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let lvl = unsafe { FFISafe::from_with_offset(lvl) };
    let bd = BD::from_c(bitdepth_max);
    loop_filter_sb128::<BD, { HV }, { YUV }>(
        dst,
        vmask,
        lvl,
        b4_stride as usize,
        lut,
        wh,
        bd,
        |dst, e, i, h, stridea, strideb, wd, bd| {
            // SAFETY: this erased entry point is only installed after SSE2 feature detection.
            unsafe { sse2::loop_filter4_sse2(dst, e, i, h, stridea, strideb, wd, bd) }
        },
    );
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn loop_filter_sb128_neon_erased<
    BD: BitDepth,
    const HV: usize,
    const YUV: usize,
>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    vmask: &[u32; 3],
    _lvl_ptr: *const [u8; 4],
    b4_stride: isize,
    lut: &Align16<Av1FilterLUT>,
    wh: c_int,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let lvl = unsafe { FFISafe::from_with_offset(lvl) };
    let bd = BD::from_c(bitdepth_max);
    loop_filter_sb128::<BD, { HV }, { YUV }>(
        dst,
        vmask,
        lvl,
        b4_stride as usize,
        lut,
        wh,
        bd,
        |dst, e, i, h, stridea, strideb, wd, bd| {
            // SAFETY: this entry point is installed only after NEON feature detection.
            unsafe { neon::loop_filter4_neon(dst, e, i, h, stridea, strideb, wd, bd) }
        },
    );
}

impl Rav1dLoopFilterDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        use HV::*;
        use YUV::*;
        Self {
            loop_filter_sb: LoopFilterYUVDSPContext {
                y: LoopFilterHVDSPContext {
                    h: loopfilter_sb::Fn::default::<BD, { H as _ }, { Y as _ }>(),
                    v: loopfilter_sb::Fn::default::<BD, { V as _ }, { Y as _ }>(),
                },
                uv: LoopFilterHVDSPContext {
                    h: loopfilter_sb::Fn::default::<BD, { H as _ }, { UV as _ }>(),
                    v: loopfilter_sb::Fn::default::<BD, { V as _ }, { UV as _ }>(),
                },
            },
        }
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    #[inline(always)]
    const fn init_arm_neon<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.loop_filter_sb.y.h = loopfilter_sb::Fn::new(
            loop_filter_sb128_neon_erased::<BD, { HV::H as usize }, { YUV::Y as usize }>,
        );
        self.loop_filter_sb.y.v = loopfilter_sb::Fn::new(
            loop_filter_sb128_neon_erased::<BD, { HV::V as usize }, { YUV::Y as usize }>,
        );
        self.loop_filter_sb.uv.h = loopfilter_sb::Fn::new(
            loop_filter_sb128_neon_erased::<BD, { HV::H as usize }, { YUV::UV as usize }>,
        );
        self.loop_filter_sb.uv.v = loopfilter_sb::Fn::new(
            loop_filter_sb128_neon_erased::<BD, { HV::V as usize }, { YUV::UV as usize }>,
        );
        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[inline(always)]
    const fn init_x86_sse2<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSE2) {
            return self;
        }

        self.loop_filter_sb.y.h = loopfilter_sb::Fn::new(
            loop_filter_sb128_sse2_erased::<BD, { HV::H as usize }, { YUV::Y as usize }>,
        );
        self.loop_filter_sb.y.v = loopfilter_sb::Fn::new(
            loop_filter_sb128_sse2_erased::<BD, { HV::V as usize }, { YUV::Y as usize }>,
        );
        self.loop_filter_sb.uv.h = loopfilter_sb::Fn::new(
            loop_filter_sb128_sse2_erased::<BD, { HV::H as usize }, { YUV::UV as usize }>,
        );
        self.loop_filter_sb.uv.v = loopfilter_sb::Fn::new(
            loop_filter_sb128_sse2_erased::<BD, { HV::V as usize }, { YUV::UV as usize }>,
        );
        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags) -> Self {
        #[cfg(all(
            feature = "rust_simd",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        {
            return self.init_x86_sse2::<BD>(flags);
        }
        #[cfg(all(
            feature = "rust_simd",
            any(target_arch = "arm", target_arch = "aarch64")
        ))]
        {
            return self.init_arm_neon::<BD>(flags);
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
