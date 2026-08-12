#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_int;
use std::slice;

use crate::cpu::CpuFlags;
use crate::wrap_fn_ptr::wrap_fn_ptr;

wrap_fn_ptr!(pub unsafe extern "C" fn pal_idx_finish(
    dst: *mut u8,
    src: *const u8,
    bw: c_int,
    bh: c_int,
    w: c_int,
    h: c_int,
) -> ());

impl pal_idx_finish::Fn {
    /// If `dst` is [`None`], `tmp` is used as `dst`.
    /// This is why `tmp` must be `&mut`, too.
    /// `tmp` is always used as `src`.
    pub fn call(
        &self,
        dst: Option<&mut [u8]>,
        tmp: &mut [u8],
        bw: usize,
        bh: usize,
        w: usize,
        h: usize,
    ) {
        let dst = dst.map(|dst| &mut dst[..(bw / 2) * bh]);
        let tmp = &mut tmp[..bw * bh];
        // SAFETY: Note that `dst` and `src` may be the same.
        // This is safe because they are raw ptrs for now,
        // and in the fallback `fn pal_idx_finish_rust`, this is checked for
        // before creating `&mut`s from them.
        let dst = dst.unwrap_or(tmp).as_mut_ptr();
        let src = tmp.as_ptr();
        let [bw, bh, w, h] = [bw, bh, w, h].map(|it| it as c_int);
        // SAFETY: Fallback `fn pal_idx_finish_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst, src, bw, bh, w, h) }
    }
}

pub struct Rav1dPalDSPContext {
    pub pal_idx_finish: pal_idx_finish::Fn,
}

enum PalIdx<'a> {
    Idx { dst: &'a mut [u8], src: &'a [u8] },
    Tmp(&'a mut [u8]),
}

/// # Safety
///
/// Must be called by [`pal_idx_finish::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn pal_idx_finish_c(
    dst: *mut u8,
    src: *const u8,
    bw: c_int,
    bh: c_int,
    w: c_int,
    h: c_int,
) {
    let [bw, bh, w, h] = [bw, bh, w, h].map(|it| it as usize);

    assert!(bw >= 4 && bw <= 64 && bw.is_power_of_two());
    assert!(bh >= 4 && bh <= 64 && bh.is_power_of_two());
    assert!(w >= 4 && w <= bw && (w & 3) == 0);
    assert!(h >= 4 && h <= bh && (h & 3) == 0);

    let idx = if src == dst {
        // SAFETY: `src` length sliced in `pal_idx_finish::Fn::call` and `src == dst`.
        let tmp = unsafe { slice::from_raw_parts_mut(dst, bw * bh) };
        PalIdx::Tmp(tmp)
    } else {
        // SAFETY: `src` length sliced in `pal_idx_finish::Fn::call`.
        let src = unsafe { slice::from_raw_parts(src, bw * bh) };
        // SAFETY: `dst` length sliced in `pal_idx_finish::Fn::call`.
        let dst = unsafe { slice::from_raw_parts_mut(dst, (bw / 2) * bh) };
        PalIdx::Idx { dst, src }
    };

    pal_idx_finish_rust(idx, bw, bh, w, h)
}

/// Fill invisible edges and pack to 4-bit (2 pixels per byte).
fn pal_idx_finish_rust(idx: PalIdx, bw: usize, bh: usize, w: usize, h: usize) {
    let dst_w = w / 2;
    let dst_bw = bw / 2;

    let dst = match idx {
        PalIdx::Tmp(tmp) => {
            for y in 0..h {
                let src = y * bw;
                let dst = y * dst_bw;
                for x in 0..dst_w {
                    let src = &tmp[src + 2 * x..][..2];
                    tmp[dst + x] = src[0] | (src[1] << 4)
                }
                if dst_w < dst_bw {
                    let src = tmp[src + w];
                    tmp[dst..][dst_w..dst_bw].fill(0x11 * src);
                }
            }

            &mut tmp[..dst_bw * bh]
        }
        PalIdx::Idx { dst, src } => {
            for y in 0..h {
                let src = &src[y * bw..];
                let dst = &mut dst[y * dst_bw..];
                for x in 0..dst_w {
                    dst[x] = src[2 * x] | (src[2 * x + 1] << 4)
                }
                if dst_w < dst_bw {
                    dst[dst_w..dst_bw].fill(0x11 * src[w]);
                }
            }

            dst
        }
    };

    if h < bh {
        let (last_row, dst) = dst[(h - 1) * dst_bw..].split_at_mut(dst_bw);

        for row in dst.chunks_exact_mut(dst_bw) {
            row.copy_from_slice(last_row);
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m128i, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_maddubs_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi8,
        _mm_setzero_si128, _mm_storel_epi64, _mm_storeu_si128,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m128i, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_maddubs_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi8,
        _mm_setzero_si128, _mm_storel_epi64, _mm_storeu_si128,
    };
    use std::ffi::c_int;
    use std::ptr;

    /// Direct Rust-intrinsic translation of the SSSE3 palette packer.
    ///
    /// # Safety
    ///
    /// This has the same caller contract as [`pal_idx_finish_c`]. In particular,
    /// `src` and `dst` cover `bw * bh` and `(bw / 2) * bh` bytes respectively.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe extern "C" fn pal_idx_finish_ssse3(
        dst: *mut u8,
        src: *const u8,
        bw: c_int,
        bh: c_int,
        w: c_int,
        h: c_int,
    ) {
        let [bw, bh, w, h] = [bw, bh, w, h].map(|it| it as usize);
        assert!(bw >= 4 && bw <= 64 && bw.is_power_of_two());
        assert!(bh >= 4 && bh <= 64 && bh.is_power_of_two());
        assert!(w >= 4 && w <= bw && (w & 3) == 0);
        assert!(h >= 4 && h <= bh && (h & 3) == 0);

        // `pmaddubsw` with byte weights [1, 16] is the assembly packer's
        // actual arithmetic: it produces `index[0] | index[1] << 4` in each
        // 16-bit lane before `packuswb` narrows those lanes to bytes.
        let pack_weights = _mm_set1_epi16(0x1001);
        let zero = _mm_setzero_si128();
        let dst_bw = bw / 2;
        let dst_w = w / 2;

        let pack = |indexes: __m128i| {
            _mm_packus_epi16(_mm_maddubs_epi16(indexes, pack_weights), zero)
        };
        let write_repeat = |mut dst: *mut u8, mut len: usize, value: __m128i| {
            while len >= 16 {
                // SAFETY: The caller guarantees `len` writable bytes.
                unsafe { _mm_storeu_si128(dst.cast::<__m128i>(), value) };
                dst = unsafe { dst.add(16) };
                len -= 16;
            }
            if len >= 8 {
                // SAFETY: The caller guarantees at least eight writable bytes.
                unsafe { _mm_storel_epi64(dst.cast::<__m128i>(), value) };
                dst = unsafe { dst.add(8) };
                len -= 8;
            }
            if len >= 4 {
                // SAFETY: The caller guarantees at least four writable bytes.
                unsafe {
                    dst.cast::<u32>()
                        .write_unaligned(_mm_cvtsi128_si32(value) as u32)
                };
                dst = unsafe { dst.add(4) };
                len -= 4;
            }
            if len >= 2 {
                // SAFETY: The caller guarantees at least two writable bytes.
                unsafe {
                    dst.cast::<u16>()
                        .write_unaligned(_mm_cvtsi128_si32(value) as u16)
                };
            }
        };
        let copy = |mut dst: *mut u8, mut src: *const u8, mut len: usize| {
            while len >= 16 {
                // SAFETY: The caller gives two non-overlapping regions of at least sixteen bytes.
                let value = unsafe { _mm_loadu_si128(src.cast::<__m128i>()) };
                unsafe { _mm_storeu_si128(dst.cast::<__m128i>(), value) };
                dst = unsafe { dst.add(16) };
                src = unsafe { src.add(16) };
                len -= 16;
            }
            if len >= 8 {
                // SAFETY: The caller gives two non-overlapping regions of at least eight bytes.
                let value = unsafe { _mm_loadl_epi64(src.cast::<__m128i>()) };
                unsafe { _mm_storel_epi64(dst.cast::<__m128i>(), value) };
                dst = unsafe { dst.add(8) };
                src = unsafe { src.add(8) };
                len -= 8;
            }
            if len >= 4 {
                // SAFETY: The caller gives two non-overlapping regions of at least four bytes.
                let value = unsafe { _mm_cvtsi32_si128(ptr::read_unaligned(src.cast::<i32>())) };
                unsafe {
                    dst.cast::<u32>()
                        .write_unaligned(_mm_cvtsi128_si32(value) as u32)
                };
                dst = unsafe { dst.add(4) };
                src = unsafe { src.add(4) };
                len -= 4;
            }
            if len >= 2 {
                // SAFETY: The caller gives two non-overlapping regions of at least two bytes.
                unsafe {
                    dst.cast::<u16>()
                        .write_unaligned(ptr::read_unaligned(src.cast::<u16>()))
                };
            }
        };

        for y in 0..h {
            // Forward packing is valid when `dst == src`: a compressed store only overwrites
            // source bytes from an already-consumed pair.
            let src = unsafe { src.add(y * bw) };
            let dst = unsafe { dst.add(y * dst_bw) };
            let mut x = 0;
            while x + 16 <= w {
                // SAFETY: Sixteen source indexes and eight output bytes are in their rows.
                let packed = pack(unsafe { _mm_loadu_si128(src.add(x).cast::<__m128i>()) });
                unsafe { _mm_storel_epi64(dst.add(x / 2).cast::<__m128i>(), packed) };
                x += 16;
            }
            if w - x >= 8 {
                // SAFETY: Eight source indexes and four output bytes are in their rows.
                let packed = pack(unsafe { _mm_loadl_epi64(src.add(x).cast::<__m128i>()) });
                unsafe {
                    dst.add(x / 2)
                        .cast::<u32>()
                        .write_unaligned(_mm_cvtsi128_si32(packed) as u32)
                };
                x += 8;
            }
            if w - x == 4 {
                // SAFETY: Four source indexes and two output bytes are in their rows.
                let indexes =
                    unsafe { _mm_cvtsi32_si128(ptr::read_unaligned(src.add(x).cast::<i32>())) };
                let packed = pack(indexes);
                unsafe {
                    dst.add(x / 2)
                        .cast::<u16>()
                        .write_unaligned(_mm_cvtsi128_si32(packed) as u16)
                };
            }
            if dst_w < dst_bw {
                // SAFETY: The source edge byte remains unread until after the packed prefix.
                let edge = unsafe { src.add(w - 1).read() };
                write_repeat(
                    unsafe { dst.add(dst_w) },
                    dst_bw - dst_w,
                    _mm_set1_epi8((0x11u8.wrapping_mul(edge)) as i8),
                );
            }
        }

        if h < bh {
            let last_row = unsafe { dst.add((h - 1) * dst_bw) };
            for y in h..bh {
                copy(unsafe { dst.add(y * dst_bw) }, last_row, dst_bw);
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod tests {
    use super::*;

    #[test]
    fn ssse3_palette_packing_matches_assembly_formula() {
        if !is_x86_feature_detected!("ssse3") {
            return;
        }

        for &(bw, bh, w, h) in &[
            (4, 4, 4, 4),
            (16, 4, 12, 4),
            (32, 16, 32, 16),
            (64, 64, 52, 60),
        ] {
            let input = (0..bw * bh).map(|i| (i & 15) as u8).collect::<Vec<_>>();
            let dst_bw = bw / 2;
            let dst_w = w / 2;
            let mut expected = vec![0xa5; dst_bw * bh];
            for y in 0..h {
                for x in 0..dst_w {
                    expected[y * dst_bw + x] =
                        input[y * bw + 2 * x] | (input[y * bw + 2 * x + 1] << 4);
                }
                expected[y * dst_bw + dst_w..(y + 1) * dst_bw]
                    .fill(0x11 * input[y * bw + w - 1]);
            }
            let last_row = expected[(h - 1) * dst_bw..h * dst_bw].to_vec();
            for y in h..bh {
                expected[y * dst_bw..(y + 1) * dst_bw]
                    .copy_from_slice(&last_row);
            }
            let mut simd = vec![0xa5; dst_bw * bh];

            // SAFETY: buffers have the dimensions required by both functions.
            unsafe {
                x86::pal_idx_finish_ssse3(
                    simd.as_mut_ptr(),
                    input.as_ptr(),
                    bw as c_int,
                    bh as c_int,
                    w as c_int,
                    h as c_int,
                );
            }
            assert_eq!(simd, expected, "bw={bw}, bh={bh}, w={w}, h={h}");

            let mut inplace = input;
            // SAFETY: The input allocation is at least as large as the packed output, and the
            // DSP contract explicitly permits these pointers to alias.
            unsafe {
                x86::pal_idx_finish_ssse3(
                    inplace.as_mut_ptr(),
                    inplace.as_ptr(),
                    bw as c_int,
                    bh as c_int,
                    w as c_int,
                    h as c_int,
                );
            }
            assert_eq!(
                &inplace[..bw / 2 * bh],
                expected.as_slice(),
                "in-place bw={bw}, bh={bh}, w={w}, h={h}"
            );
        }
    }
}

impl Rav1dPalDSPContext {
    pub const fn default() -> Self {
        Self {
            pal_idx_finish: pal_idx_finish::Fn::new(pal_idx_finish_c),
        }
    }

    #[cfg(all(
        feature = "asm",
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "rust_simd")
    ))]
    #[inline(always)]
    const fn init_x86(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.pal_idx_finish = pal_idx_finish::decl_fn!(fn dav1d_pal_idx_finish_ssse3);

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.pal_idx_finish = pal_idx_finish::decl_fn!(fn dav1d_pal_idx_finish_avx2);

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            self.pal_idx_finish = pal_idx_finish::decl_fn!(fn dav1d_pal_idx_finish_avx512icl);
        }

        self
    }

    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[inline(always)]
    const fn init_rust_simd_x86(mut self, flags: CpuFlags) -> Self {
        if flags.contains(CpuFlags::SSSE3) {
            self.pal_idx_finish = pal_idx_finish::Fn::new(x86::pal_idx_finish_ssse3);
        }
        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm(self, _flags: CpuFlags) -> Self {
        self
    }

    #[inline(always)]
    const fn init(self, flags: CpuFlags) -> Self {
        #[cfg(all(
            feature = "rust_simd",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        {
            return self.init_rust_simd_x86(flags);
        }

        #[cfg(all(
            feature = "asm",
            not(all(
                feature = "rust_simd",
                any(target_arch = "x86", target_arch = "x86_64")
            ))
        ))]
        {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                return self.init_x86(flags);
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                return self.init_arm(flags);
            }
        }

        #[allow(unreachable_code)] // Reachable on some #[cfg]s.
        {
            let _ = flags;
            self
        }
    }

    pub const fn new(flags: CpuFlags) -> Self {
        Self::default().init(flags)
    }
}

impl Default for Rav1dPalDSPContext {
    fn default() -> Self {
        Self::default()
    }
}
