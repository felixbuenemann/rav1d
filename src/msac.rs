#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_uint};
use std::ops::{Deref, DerefMut, Range};
use std::{mem, ptr};

use crate::c_arc::CArc;
use crate::include::common::attributes::clz;
use crate::include::common::intops::{inv_recenter, ulog2};

pub type EcWin = usize;

/// # Safety
///
/// [`Self`] must be the first field of [`MsacAsmContext`] for asm layout purposes,
/// and that [`MsacAsmContext`] must be a field of [`MsacContext`].
/// And [`Self::pos`] and [`Self::end`] must be either [`ptr::null`],
/// or [`Self::pos`] must point into (or the end of) [`MsacContext::data`],
/// and [`Self::end`] must point to the end of [`MsacContext::data`],
/// where [`MsacContext::data`] is part of the [`MsacContext`]
/// containing [`MsacAsmContext`] and thus also [`Self`].
#[repr(C)]
struct MsacAsmContextBuf {
    pos: *const u8,
    end: *const u8,
}

/// SAFETY: [`MsacAsmContextBuf`] is always contained in [`MsacAsmContext::buf`],
/// which is always contained in [`MsacContext::asm`], whose [`MsacContext::data`] field
/// is what is stored in [`MsacAsmContextBuf::pos`] and [`MsacAsmContextBuf::end`].
/// Since [`MsacContext::data`] is [`Send`], [`MsacAsmContextBuf`] is also [`Send`].
unsafe impl Send for MsacAsmContextBuf {}

/// SAFETY: [`MsacAsmContextBuf`] is always contained in [`MsacAsmContext::buf`],
/// which is always contained in [`MsacContext::asm`], whose [`MsacContext::data`] field
/// is what is stored in [`MsacAsmContextBuf::pos`] and [`MsacAsmContextBuf::end`].
/// Since [`MsacContext::data`] is [`Sync`], [`MsacAsmContextBuf`] is also [`Sync`].
unsafe impl Sync for MsacAsmContextBuf {}

impl Default for MsacAsmContextBuf {
    fn default() -> Self {
        Self {
            pos: ptr::null(),
            end: ptr::null(),
        }
    }
}

impl From<&[u8]> for MsacAsmContextBuf {
    fn from(value: &[u8]) -> Self {
        let Range { start, end } = value.as_ptr_range();
        Self { pos: start, end }
    }
}

#[repr(C)]
pub struct MsacAsmContext {
    buf: MsacAsmContextBuf,
    pub dif: EcWin,
    pub rng: c_uint,
    pub cnt: c_int,
    allow_update_cdf: c_int,
}

impl Default for MsacAsmContext {
    fn default() -> Self {
        Self {
            buf: Default::default(),
            dif: Default::default(),
            rng: Default::default(),
            cnt: Default::default(),
            allow_update_cdf: Default::default(),
        }
    }
}

impl MsacAsmContext {
    fn allow_update_cdf(&self) -> bool {
        self.allow_update_cdf != 0
    }
}

#[derive(Default)]
pub struct MsacContext {
    asm: MsacAsmContext,
    data: Option<CArc<[u8]>>,
}

impl Deref for MsacContext {
    type Target = MsacAsmContext;

    fn deref(&self) -> &Self::Target {
        &self.asm
    }
}

impl DerefMut for MsacContext {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.asm
    }
}

impl MsacContext {
    pub fn data(&self) -> &[u8] {
        &**self.data.as_ref().unwrap()
    }

    pub fn buf_index(&self) -> usize {
        // We safely subtract instead of unsafely use `ptr::offset_from`
        // as asm sets `buf_pos`, so we don't need to rely on its safety,
        // and because codegen is no less optimal this way.
        self.buf.pos as usize - self.data().as_ptr() as usize
    }

    fn with_buf(&mut self, mut f: impl FnMut(&[u8]) -> &[u8]) {
        let data = &**self.data.as_ref().unwrap();
        let buf = &data[self.buf_index()..];
        let buf = f(buf);
        self.buf.pos = buf.as_ptr();
        // We don't actually need to set `self.buf_end` since it has not changed.
    }
}

/// Return value uses `n` bits.
#[inline]
pub fn rav1d_msac_decode_bools(s: &mut MsacContext, n: u8) -> c_uint {
    let mut v = 0;
    for _ in 0..n {
        v = v << 1 | rav1d_msac_decode_bool_equi(s) as c_uint;
    }
    v
}

#[inline]
pub fn rav1d_msac_decode_uniform(s: &mut MsacContext, n: c_uint) -> c_int {
    assert!(n > 0);
    let l = ulog2(n) as u8 + 1;
    assert!(l > 1);
    let m = (1 << l) - n;
    let v = rav1d_msac_decode_bools(s, l - 1);
    (if v < m {
        v
    } else {
        (v << 1) - m + rav1d_msac_decode_bool_equi(s) as c_uint
    }) as c_int
}

const EC_PROB_SHIFT: c_uint = 6;
const EC_MIN_PROB: c_uint = 4;
const _: () = assert!(EC_MIN_PROB <= (1 << EC_PROB_SHIFT) / 16);

const EC_WIN_SIZE: usize = mem::size_of::<EcWin>() << 3;

#[inline]
fn ctx_refill(s: &mut MsacContext) {
    let mut c = (EC_WIN_SIZE as c_int) - 24 - s.cnt;
    let mut dif = s.dif;
    s.with_buf(|mut buf| {
        loop {
            if buf.is_empty() {
                // set remaining bits to 1;
                dif |= !(!(0xff as EcWin) << c);
                break;
            }
            dif |= ((buf[0] ^ 0xff) as EcWin) << c;
            buf = &buf[1..];
            c -= 8;
            if c < 0 {
                break;
            }
        }
        buf
    });
    s.dif = dif;
    s.cnt = (EC_WIN_SIZE as c_int) - 24 - c;
}

#[inline]
fn ctx_norm(s: &mut MsacContext, dif: EcWin, rng: c_uint) {
    let d = 15 ^ (31 ^ clz(rng));
    let cnt = s.cnt;
    assert!(rng <= 65535);
    s.dif = dif << d;
    s.rng = rng << d;
    s.cnt = cnt - d;
    // unsigned compare avoids redundant refills at eob
    if (cnt as u32) < (d as u32) {
        ctx_refill(s);
    }
}

fn rav1d_msac_decode_bool_equi_rust(s: &mut MsacContext) -> bool {
    let r = s.rng;
    let mut dif = s.dif;
    assert!(dif >> (EC_WIN_SIZE - 16) < r as EcWin);
    let mut v = (r >> 8 << 7) + EC_MIN_PROB;
    let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
    let ret = dif >= vw;
    dif -= (ret as EcWin) * vw;
    v = v.wrapping_add((ret as c_uint) * (r.wrapping_sub(2 * v)));
    ctx_norm(s, dif, v);
    !ret
}

fn rav1d_msac_decode_bool_rust(s: &mut MsacContext, f: c_uint) -> bool {
    let r = s.rng;
    let mut dif = s.dif;
    assert!(dif >> (EC_WIN_SIZE - 16) < r as EcWin);
    let mut v = ((r >> 8) * (f >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
    let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
    let ret = dif >= vw;
    dif -= (ret as EcWin) * vw;
    v = v.wrapping_add((ret as c_uint) * (r.wrapping_sub(2 * v)));
    ctx_norm(s, dif, v);
    !ret
}

pub fn rav1d_msac_decode_subexp(s: &mut MsacContext, r#ref: c_uint, n: c_uint, mut k: u8) -> c_int {
    assert!(n >> k == 8);
    let mut a = 0;
    if rav1d_msac_decode_bool_equi(s) {
        if rav1d_msac_decode_bool_equi(s) {
            k += rav1d_msac_decode_bool_equi(s) as u8 + 1;
        }
        a = 1 << k;
    }
    let v = rav1d_msac_decode_bools(s, k) + a;
    (if r#ref * 2 <= n {
        inv_recenter(r#ref, v)
    } else {
        n - 1 - inv_recenter(n - 1 - r#ref, v)
    }) as c_int
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..16`, so it is really a `u4`.
fn rav1d_msac_decode_symbol_adapt_rust(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    let c = (s.dif >> (EC_WIN_SIZE - 16)) as c_uint;
    let r = s.rng >> 8;
    let mut u;
    let mut v = s.rng;
    let mut val = 0;
    assert!(n_symbols < 16);
    assert!(cdf[n_symbols as usize] <= 32);
    loop {
        u = v;
        v = r * ((cdf[val as usize] >> EC_PROB_SHIFT) as c_uint);
        v >>= 7 - EC_PROB_SHIFT;
        v += EC_MIN_PROB * ((n_symbols as c_uint) - val);
        if !(c < v) {
            break;
        }
        val += 1;
    }
    assert!(u <= s.rng);
    ctx_norm(
        s,
        s.dif.wrapping_sub((v as EcWin) << (EC_WIN_SIZE - 16)),
        u - v,
    );
    if s.allow_update_cdf() {
        let count = cdf[n_symbols as usize];
        let rate = 4 + (count >> 4) + (n_symbols > 2) as u16;
        let val = val as usize;
        for cdf in &mut cdf[..val] {
            *cdf += (1 << 15) - *cdf >> rate;
        }
        for cdf in &mut cdf[val..n_symbols as usize] {
            *cdf -= *cdf >> rate;
        }
        cdf[n_symbols as usize] = count + (count < 32) as u16;
    }
    debug_assert!(val <= n_symbols as _);
    val as u8
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[deny(unsafe_op_in_unsafe_fn)]
mod sse2 {
    use super::{ctx_norm, EcWin, MsacContext, EC_MIN_PROB, EC_PROB_SHIFT, EC_WIN_SIZE};
    use crate::x86_intrinsics::{
        __m128i, _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_avg_epu16, _mm_cmpeq_epi16,
        _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_movemask_epi8, _mm_mul_epu32,
        _mm_mulhi_epu16, _mm_set1_epi16, _mm_set1_epi32, _mm_setzero_si128, _mm_sll_epi16,
        _mm_sll_epi32, _mm_sra_epi16, _mm_sra_epi32, _mm_srl_epi16, _mm_srli_epi32,
        _mm_storeu_si128, _mm_sub_epi16, _mm_sub_epi32, _mm_subs_epu16,
    };

    /// SSE2 port of the adaptive-symbol CDF threshold and update kernel.
    ///
    /// Refill and normalization deliberately stay in the shared Rust control path;
    /// they are scalar in the original assembly as well. The CDF threshold search
    /// and all CDF updates execute in sixteen 16-bit SIMD lanes.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn decode_symbol_adapt_sse2(
        s: &mut MsacContext,
        cdf: &mut [u16],
        n_symbols: u8,
    ) -> u8 {
        let n = n_symbols as usize;
        assert!(n_symbols < 16);
        assert!(cdf[n] <= 32);

        // CDF slices are not guaranteed to have the padding that the old assembly
        // ABI required, so copy only their defined entries before vector loading.
        let cdf_lanes: [u16; 16] = core::array::from_fn(|i| cdf.get(i).copied().unwrap_or(0));
        let cdf0 = unsafe { _mm_loadu_si128(cdf_lanes[..8].as_ptr().cast::<__m128i>()) };
        let cdf1 = unsafe { _mm_loadu_si128(cdf_lanes[8..].as_ptr().cast::<__m128i>()) };
        let rng = _mm_set1_epi16((s.rng & 0xff00) as i16);
        let shift_probability = _mm_cvtsi32_si128(EC_PROB_SHIFT as i32);
        let shift_scale = _mm_cvtsi32_si128(7);
        let threshold = |cdf: __m128i| {
            let cdf = _mm_srl_epi16(cdf, shift_probability);
            let cdf = _mm_sll_epi16(cdf, shift_scale);
            _mm_mulhi_epu16(cdf, rng)
        };
        // The per-symbol minimum probability term decreases by four for each
        // following CDF entry, exactly as the assembly's `min_prob` lookup table.
        let bias: [i16; 16] = core::array::from_fn(|i| {
            if i <= n {
                (EC_MIN_PROB * (n - i) as u32) as i16
            } else {
                0
            }
        });
        let first_bias = unsafe { _mm_loadu_si128(bias[..8].as_ptr().cast::<__m128i>()) };
        let second_bias = unsafe { _mm_loadu_si128(bias[8..].as_ptr().cast::<__m128i>()) };
        let threshold0 = _mm_add_epi16(threshold(cdf0), first_bias);
        let threshold1 = _mm_add_epi16(threshold(cdf1), second_bias);
        let mut thresholds = [0u16; 16];
        unsafe {
            _mm_storeu_si128(thresholds[..8].as_mut_ptr().cast::<__m128i>(), threshold0);
            _mm_storeu_si128(thresholds[8..].as_mut_ptr().cast::<__m128i>(), threshold1);
        }

        let c = (s.dif >> (EC_WIN_SIZE - 16)) as u16;
        let comparison = _mm_set1_epi16(c as i16);
        let matches = |threshold: __m128i| {
            _mm_movemask_epi8(_mm_cmpeq_epi16(
                _mm_subs_epu16(threshold, comparison),
                _mm_setzero_si128(),
            )) as u32
        };
        // Each matching 16-bit lane produces two set bits. This is the
        // `pmovmskb`/`tzcnt` selection sequence from the original assembly.
        let first_matches = matches(threshold0);
        let val = if first_matches != 0 {
            (first_matches.trailing_zeros() / 2) as usize
        } else {
            8 + (matches(threshold1).trailing_zeros() / 2) as usize
        };
        debug_assert!(val <= n);
        let u = if val == 0 {
            s.rng
        } else {
            thresholds[val - 1] as u32
        };
        let v = thresholds[val] as u32;
        assert!(u <= s.rng);
        ctx_norm(
            s,
            s.dif.wrapping_sub((v as EcWin) << (EC_WIN_SIZE - 16)),
            u - v,
        );

        if s.allow_update_cdf() {
            let count = cdf[n];
            let rate = 4 + (count >> 4) + (n_symbols > 2) as u16;
            let zero = _mm_setzero_si128();
            let ones = _mm_cmpeq_epi16(zero, zero);
            let rate = _mm_cvtsi32_si128(rate as i32);
            let update = |cdf: __m128i, threshold: __m128i| {
                // `mask` is all ones where `c >= v` (the lower CDF portion).
                let mask = _mm_cmpeq_epi16(_mm_subs_epu16(threshold, comparison), zero);
                let delta = _mm_sra_epi16(_mm_sub_epi16(_mm_avg_epu16(ones, mask), cdf), rate);
                _mm_add_epi16(_mm_sub_epi16(cdf, mask), delta)
            };
            let updated0 = update(cdf0, threshold0);
            let updated1 = update(cdf1, threshold1);
            let mut updated = [0u16; 16];
            unsafe {
                _mm_storeu_si128(updated[..8].as_mut_ptr().cast::<__m128i>(), updated0);
                _mm_storeu_si128(updated[8..].as_mut_ptr().cast::<__m128i>(), updated1);
            }
            cdf[..n].copy_from_slice(&updated[..n]);
            cdf[n] = count + (count < 32) as u16;
        }
        val as u8
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn decode_bool_equi_sse2(s: &mut MsacContext) -> bool {
        let r = _mm_cvtsi32_si128(s.rng as i32);
        let v = _mm_sll_epi32(_mm_srli_epi32::<8>(r), _mm_cvtsi32_si128(7));
        let v = _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_set1_epi32(4))) as u32;
        let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
        let ret = s.dif >= vw;
        let dif = s.dif.wrapping_sub((ret as EcWin) * vw);
        let range = v.wrapping_add((ret as u32) * (s.rng.wrapping_sub(2 * v)));
        ctx_norm(s, dif, range);
        !ret
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn decode_bool_sse2(s: &mut MsacContext, f: u32) -> bool {
        let probability = _mm_cvtsi32_si128((f >> EC_PROB_SHIFT) as i32);
        let range = _mm_cvtsi32_si128((s.rng >> 8) as i32);
        let product = _mm_mul_epu32(range, probability);
        let v =
            _mm_cvtsi128_si32(_mm_srli_epi32::<1>(product)).wrapping_add(EC_MIN_PROB as i32) as u32;
        let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
        let ret = s.dif >= vw;
        let dif = s.dif.wrapping_sub((ret as EcWin) * vw);
        let range = v.wrapping_add((ret as u32) * (s.rng.wrapping_sub(2 * v)));
        ctx_norm(s, dif, range);
        !ret
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn decode_bool_adapt_sse2(s: &mut MsacContext, cdf: &mut [u16; 2]) -> bool {
        let bit = unsafe { decode_bool_sse2(s, cdf[0] as u32) };
        if s.allow_update_cdf() {
            let count = cdf[1];
            let rate = _mm_cvtsi32_si128((4 + (count >> 4)) as i32);
            let cdf_v = _mm_cvtsi32_si128(cdf[0] as i32);
            let zero = _mm_setzero_si128();
            let bit_v = _mm_cvtsi32_si128(bit as i32);
            let bit_mask = if bit {
                _mm_cmpeq_epi16(zero, zero)
            } else {
                zero
            };
            // This is the assembly's signed 32-bit form of the specialized
            // boolean CDF update. `bit` selects -32769 before the arithmetic
            // right shift, which gives the exact Q15 rounding behavior.
            let signed_bit = _mm_and_si128(bit_mask, _mm_set1_epi32(-32_769));
            let delta = _mm_sra_epi32(_mm_add_epi32(cdf_v, signed_bit), rate);
            let base = _mm_sub_epi32(cdf_v, bit_v);
            cdf[0] = _mm_cvtsi128_si32(_mm_sub_epi32(base, delta)) as u16;
            cdf[1] = count + (count < 32) as u16;
        }
        bit
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn decode_hi_tok_sse2(s: &mut MsacContext, cdf: &mut [u16; 4]) -> u8 {
        let mut tok_br = unsafe { decode_symbol_adapt_sse2(s, cdf, 3) };
        let mut tok = 3 + tok_br;
        if tok_br == 3 {
            tok_br = unsafe { decode_symbol_adapt_sse2(s, cdf, 3) };
            tok = 6 + tok_br;
            if tok_br == 3 {
                tok_br = unsafe { decode_symbol_adapt_sse2(s, cdf, 3) };
                tok = 9 + tok_br;
                if tok_br == 3 {
                    tok = 12 + unsafe { decode_symbol_adapt_sse2(s, cdf, 3) };
                }
            }
        }
        tok
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::c_arc::CArc;

        fn assert_same_state(simd: &MsacContext, scalar: &MsacContext, context: &str) {
            assert_eq!(simd.dif, scalar.dif, "{context}: dif");
            assert_eq!(simd.rng, scalar.rng, "{context}: rng");
            assert_eq!(simd.cnt, scalar.cnt, "{context}: cnt");
            assert_eq!(simd.buf_index(), scalar.buf_index(), "{context}: buf index");
        }

        #[test]
        fn symbol_adapt_sse2_matches_scalar_state_and_cdf_updates() {
            if !is_x86_feature_detected!("sse2") {
                return;
            }
            for n_symbols in [1u8, 2, 3, 4, 7, 10, 15] {
                let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
                let mut scalar = MsacContext::new(data.clone(), false);
                let mut simd = MsacContext::new(data, false);
                let mut scalar_cdf: Vec<u16> = (0..=n_symbols as usize)
                    .map(|i| {
                        if i == n_symbols as usize {
                            0
                        } else {
                            ((n_symbols as u32 - i as u32) * 32_767 / n_symbols as u32) as u16
                        }
                    })
                    .collect();
                let mut simd_cdf = scalar_cdf.clone();

                for step in 0..64 {
                    let expected = super::super::rav1d_msac_decode_symbol_adapt_rust(
                        &mut scalar,
                        &mut scalar_cdf,
                        n_symbols,
                    );
                    // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                    let actual =
                        unsafe { decode_symbol_adapt_sse2(&mut simd, &mut simd_cdf, n_symbols) };
                    assert_eq!(actual, expected, "n={n_symbols}, step={step}");
                    assert_eq!(simd_cdf, scalar_cdf, "n={n_symbols}, step={step}");
                    assert_same_state(&simd, &scalar, &format!("n={n_symbols}, step={step}"));
                }
            }
        }

        #[test]
        fn bool_sse2_matches_scalar_state_and_cdf_updates() {
            if !is_x86_feature_detected!("sse2") {
                return;
            }

            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            for (step, probability) in [4u32, 128, 1_024, 8_192, 16_384, 32_704]
                .into_iter()
                .cycle()
                .take(64)
                .enumerate()
            {
                let expected = super::super::rav1d_msac_decode_bool_rust(&mut scalar, probability);
                // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                let actual = unsafe { decode_bool_sse2(&mut simd, probability) };
                assert_eq!(actual, expected, "step={step}");
                assert_same_state(&simd, &scalar, &format!("step={step}"));
            }

            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            for step in 0..64 {
                let expected = super::super::rav1d_msac_decode_bool_equi_rust(&mut scalar);
                // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                let actual = unsafe { decode_bool_equi_sse2(&mut simd) };
                assert_eq!(actual, expected, "equi step={step}");
                assert_same_state(&simd, &scalar, &format!("equi step={step}"));
            }

            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            let mut scalar_cdf = [16_000, 0];
            let mut simd_cdf = scalar_cdf;
            for step in 0..64 {
                let expected =
                    super::super::rav1d_msac_decode_bool_adapt_rust(&mut scalar, &mut scalar_cdf);
                // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                let actual = unsafe { decode_bool_adapt_sse2(&mut simd, &mut simd_cdf) };
                assert_eq!(actual, expected, "adaptive step={step}");
                assert_eq!(simd_cdf, scalar_cdf, "adaptive step={step}");
                assert_same_state(&simd, &scalar, &format!("adaptive step={step}"));
            }
        }

        #[test]
        fn hi_tok_sse2_matches_scalar_state_and_cdf_updates() {
            if !is_x86_feature_detected!("sse2") {
                return;
            }
            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            let mut scalar_cdf = [24_000, 16_000, 8_000, 0];
            let mut simd_cdf = scalar_cdf;
            for step in 0..64 {
                let expected =
                    super::super::rav1d_msac_decode_hi_tok_rust(&mut scalar, &mut scalar_cdf);
                // SAFETY: Runtime feature detection establishes the SSE2 requirement.
                let actual = unsafe { decode_hi_tok_sse2(&mut simd, &mut simd_cdf) };
                assert_eq!(actual, expected, "step={step}");
                assert_eq!(simd_cdf, scalar_cdf, "step={step}");
                assert_same_state(&simd, &scalar, &format!("step={step}"));
            }
        }
    }
}

#[cfg(all(
    feature = "rust_simd",
    any(target_arch = "arm", target_arch = "aarch64")
))]
#[allow(unsafe_op_in_unsafe_fn)]
mod neon {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::{
        uint16x8_t, vadd_s32, vadd_u32, vaddq_s16, vaddq_u16, vcleq_u16, vcombine_u16, vdup_n_s32,
        vdup_n_u32, vdupq_n_s16, vdupq_n_u16, vget_high_u16, vget_lane_s32, vget_lane_u32,
        vget_low_u16, vld1q_u16, vmull_u16, vmull_u32, vreinterpretq_s16_u16,
        vreinterpretq_u16_s16, vrhaddq_u16, vshl_n_u32, vshl_s32, vshlq_n_u16, vshlq_s16,
        vshr_n_u32, vshrn_n_u32, vshrn_n_u64, vshrq_n_u16, vst1q_u16, vsub_s32, vsubq_s16,
        vsubq_u16,
    };
    #[cfg(target_arch = "arm")]
    use std::arch::arm::{
        uint16x8_t, vadd_s32, vadd_u32, vaddq_s16, vaddq_u16, vcleq_u16, vcombine_u16, vdup_n_s32,
        vdup_n_u32, vdupq_n_s16, vdupq_n_u16, vget_high_u16, vget_lane_s32, vget_lane_u32,
        vget_low_u16, vld1q_u16, vmull_u16, vmull_u32, vreinterpretq_s16_u16,
        vreinterpretq_u16_s16, vrhaddq_u16, vshl_n_u32, vshl_s32, vshlq_n_u16, vshlq_s16,
        vshr_n_u32, vshrn_n_u32, vshrn_n_u64, vshrq_n_u16, vst1q_u16, vsub_s32, vsubq_s16,
        vsubq_u16,
    };

    use super::{ctx_norm, EcWin, MsacContext, EC_MIN_PROB, EC_PROB_SHIFT, EC_WIN_SIZE};

    #[inline(always)]
    pub(super) fn is_available() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            true
        }
        #[cfg(target_arch = "arm")]
        {
            std::arch::is_arm_feature_detected!("neon")
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn thresholds(cdf: uint16x8_t, rng: uint16x8_t, bias: uint16x8_t) -> uint16x8_t {
        let cdf = vshlq_n_u16::<7>(vshrq_n_u16::<6>(cdf));
        let low = vmull_u16(vget_low_u16(cdf), vget_low_u16(rng));
        let high = vmull_u16(vget_high_u16(cdf), vget_high_u16(rng));
        vaddq_u16(
            vcombine_u16(vshrn_n_u32::<16>(low), vshrn_n_u32::<16>(high)),
            bias,
        )
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe fn decode_symbol_adapt_neon(
        s: &mut MsacContext,
        cdf: &mut [u16],
        n_symbols: u8,
    ) -> u8 {
        let n = n_symbols as usize;
        assert!(n_symbols < 16);
        assert!(cdf[n] <= 32);

        let cdf_lanes: [u16; 16] = core::array::from_fn(|i| cdf.get(i).copied().unwrap_or(0));
        let cdf0 = vld1q_u16(cdf_lanes[..8].as_ptr());
        let cdf1 = vld1q_u16(cdf_lanes[8..].as_ptr());
        let rng = vdupq_n_u16((s.rng & 0xff00) as u16);
        let bias: [u16; 16] = core::array::from_fn(|i| {
            if i <= n {
                (EC_MIN_PROB * (n - i) as u32) as u16
            } else {
                0
            }
        });
        let threshold0 = thresholds(cdf0, rng, vld1q_u16(bias[..8].as_ptr()));
        let threshold1 = thresholds(cdf1, rng, vld1q_u16(bias[8..].as_ptr()));
        let mut values = [0u16; 16];
        vst1q_u16(values[..8].as_mut_ptr(), threshold0);
        vst1q_u16(values[8..].as_mut_ptr(), threshold1);

        let c = (s.dif >> (EC_WIN_SIZE - 16)) as u16;
        let compare = vdupq_n_u16(c);
        let matches0 = vcleq_u16(threshold0, compare);
        let matches1 = vcleq_u16(threshold1, compare);
        let mut matches = [0u16; 16];
        vst1q_u16(matches[..8].as_mut_ptr(), matches0);
        vst1q_u16(matches[8..].as_mut_ptr(), matches1);
        let val = matches.iter().position(|&lane| lane != 0).unwrap_or(n);
        debug_assert!(val <= n);
        let u = if val == 0 {
            s.rng
        } else {
            values[val - 1] as u32
        };
        let v = values[val] as u32;
        assert!(u <= s.rng);
        ctx_norm(
            s,
            s.dif.wrapping_sub((v as EcWin) << (EC_WIN_SIZE - 16)),
            u - v,
        );

        if s.allow_update_cdf() {
            let count = cdf[n];
            let rate = 4 + (count >> 4) + (n_symbols > 2) as u16;
            let ones = vdupq_n_u16(u16::MAX);
            let shift = vdupq_n_s16(-(rate as i16));
            let update = |cdf: uint16x8_t, threshold: uint16x8_t| {
                let mask = vcleq_u16(threshold, compare);
                let avg = vrhaddq_u16(ones, mask);
                let delta = vshlq_s16(
                    vsubq_s16(vreinterpretq_s16_u16(avg), vreinterpretq_s16_u16(cdf)),
                    shift,
                );
                vreinterpretq_u16_s16(vaddq_s16(
                    vreinterpretq_s16_u16(vsubq_u16(cdf, mask)),
                    delta,
                ))
            };
            let updated0 = update(cdf0, threshold0);
            let updated1 = update(cdf1, threshold1);
            let mut updated = [0u16; 16];
            vst1q_u16(updated[..8].as_mut_ptr(), updated0);
            vst1q_u16(updated[8..].as_mut_ptr(), updated1);
            cdf[..n].copy_from_slice(&updated[..n]);
            cdf[n] = count + (count < 32) as u16;
        }
        val as u8
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    unsafe fn normalise_bool(s: &mut MsacContext, v: u32) -> bool {
        let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
        let ret = s.dif >= vw;
        let dif = s.dif.wrapping_sub((ret as EcWin) * vw);
        let range = v.wrapping_add((ret as u32) * (s.rng.wrapping_sub(2 * v)));
        ctx_norm(s, dif, range);
        !ret
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe fn decode_bool_equi_neon(s: &mut MsacContext) -> bool {
        let range = vdup_n_u32(s.rng);
        let v = vadd_u32(
            vshl_n_u32::<7>(vshr_n_u32::<8>(range)),
            vdup_n_u32(EC_MIN_PROB),
        );
        normalise_bool(s, vget_lane_u32::<0>(v))
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe fn decode_bool_neon(s: &mut MsacContext, f: u32) -> bool {
        let product = vmull_u32(vdup_n_u32(s.rng >> 8), vdup_n_u32(f >> EC_PROB_SHIFT));
        let v = vget_lane_u32::<0>(vshrn_n_u64::<1>(product)) + EC_MIN_PROB;
        normalise_bool(s, v)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe fn decode_bool_adapt_neon(s: &mut MsacContext, cdf: &mut [u16; 2]) -> bool {
        let bit = decode_bool_neon(s, cdf[0] as u32);
        if s.allow_update_cdf() {
            let count = cdf[1];
            let rate = 4 + (count >> 4);
            let cdf_value = vdup_n_s32(cdf[0] as i32);
            let shift = vdup_n_s32(-(rate as i32));
            let delta = if bit {
                vshl_s32(vsub_s32(vdup_n_s32(1 << 15), cdf_value), shift)
            } else {
                vsub_s32(vdup_n_s32(0), vshl_s32(cdf_value, shift))
            };
            cdf[0] = vget_lane_s32::<0>(vadd_s32(cdf_value, delta)) as u16;
            cdf[1] = count + (count < 32) as u16;
        }
        bit
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "arm", target_feature(enable = "neon,v7"))]
    pub(super) unsafe fn decode_hi_tok_neon(s: &mut MsacContext, cdf: &mut [u16; 4]) -> u8 {
        let mut tok_br = decode_symbol_adapt_neon(s, cdf, 3);
        let mut tok = 3 + tok_br;
        if tok_br == 3 {
            tok_br = decode_symbol_adapt_neon(s, cdf, 3);
            tok = 6 + tok_br;
            if tok_br == 3 {
                tok_br = decode_symbol_adapt_neon(s, cdf, 3);
                tok = 9 + tok_br;
                if tok_br == 3 {
                    tok = 12 + decode_symbol_adapt_neon(s, cdf, 3);
                }
            }
        }
        tok
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::c_arc::CArc;

        fn assert_same_state(simd: &MsacContext, scalar: &MsacContext, context: &str) {
            assert_eq!(simd.dif, scalar.dif, "{context}: dif");
            assert_eq!(simd.rng, scalar.rng, "{context}: rng");
            assert_eq!(simd.cnt, scalar.cnt, "{context}: cnt");
            assert_eq!(simd.buf_index(), scalar.buf_index(), "{context}: buf index");
        }

        #[test]
        fn symbol_adapt_neon_matches_scalar_state_and_cdf_updates() {
            if !is_available() {
                return;
            }
            for n_symbols in [1u8, 2, 3, 4, 7, 10, 15] {
                let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
                let mut scalar = MsacContext::new(data.clone(), false);
                let mut simd = MsacContext::new(data, false);
                let mut scalar_cdf: Vec<u16> = (0..=n_symbols as usize)
                    .map(|i| {
                        if i == n_symbols as usize {
                            0
                        } else {
                            ((n_symbols as u32 - i as u32) * 32_767 / n_symbols as u32) as u16
                        }
                    })
                    .collect();
                let mut simd_cdf = scalar_cdf.clone();
                for step in 0..64 {
                    let expected = super::super::rav1d_msac_decode_symbol_adapt_rust(
                        &mut scalar,
                        &mut scalar_cdf,
                        n_symbols,
                    );
                    let actual =
                        unsafe { decode_symbol_adapt_neon(&mut simd, &mut simd_cdf, n_symbols) };
                    assert_eq!(actual, expected, "n={n_symbols}, step={step}");
                    assert_eq!(simd_cdf, scalar_cdf, "n={n_symbols}, step={step}");
                    assert_same_state(&simd, &scalar, &format!("n={n_symbols}, step={step}"));
                }
            }
        }

        #[test]
        fn bool_neon_matches_scalar_state_and_cdf_updates() {
            if !is_available() {
                return;
            }
            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            for (step, probability) in [4u32, 128, 1_024, 8_192, 16_384, 32_704]
                .into_iter()
                .cycle()
                .take(64)
                .enumerate()
            {
                let expected = super::super::rav1d_msac_decode_bool_rust(&mut scalar, probability);
                let actual = unsafe { decode_bool_neon(&mut simd, probability) };
                assert_eq!(actual, expected, "step={step}");
                assert_same_state(&simd, &scalar, &format!("step={step}"));
            }

            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            for step in 0..64 {
                let expected = super::super::rav1d_msac_decode_bool_equi_rust(&mut scalar);
                let actual = unsafe { decode_bool_equi_neon(&mut simd) };
                assert_eq!(actual, expected, "equi step={step}");
                assert_same_state(&simd, &scalar, &format!("equi step={step}"));
            }

            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            let mut scalar_cdf = [16_000, 0];
            let mut simd_cdf = scalar_cdf;
            for step in 0..64 {
                let expected =
                    super::super::rav1d_msac_decode_bool_adapt_rust(&mut scalar, &mut scalar_cdf);
                let actual = unsafe { decode_bool_adapt_neon(&mut simd, &mut simd_cdf) };
                assert_eq!(actual, expected, "adapt step={step}");
                assert_eq!(simd_cdf, scalar_cdf, "adapt step={step}");
                assert_same_state(&simd, &scalar, &format!("adapt step={step}"));
            }
        }

        #[test]
        fn hi_tok_neon_matches_scalar_state_and_cdf_updates() {
            if !is_available() {
                return;
            }
            let data = CArc::<[u8]>::zeroed_slice(256).unwrap();
            let mut scalar = MsacContext::new(data.clone(), false);
            let mut simd = MsacContext::new(data, false);
            let mut scalar_cdf = [24_000, 16_000, 8_000, 0];
            let mut simd_cdf = scalar_cdf;
            for step in 0..64 {
                let expected =
                    super::super::rav1d_msac_decode_hi_tok_rust(&mut scalar, &mut scalar_cdf);
                let actual = unsafe { decode_hi_tok_neon(&mut simd, &mut simd_cdf) };
                assert_eq!(actual, expected, "step={step}");
                assert_eq!(simd_cdf, scalar_cdf, "step={step}");
                assert_same_state(&simd, &scalar, &format!("step={step}"));
            }
        }
    }
}

fn rav1d_msac_decode_bool_adapt_rust(s: &mut MsacContext, cdf: &mut [u16; 2]) -> bool {
    let bit = rav1d_msac_decode_bool_rust(s, cdf[0] as c_uint);
    if s.allow_update_cdf() {
        let count = cdf[1];
        let rate = 4 + (count >> 4);
        if bit {
            cdf[0] += (1 << 15) - cdf[0] >> rate;
        } else {
            cdf[0] -= cdf[0] >> rate;
        }
        cdf[1] = count + (count < 32) as u16;
    }
    bit
}

/// Return value is in the range `0..=15`.
fn rav1d_msac_decode_hi_tok_rust(s: &mut MsacContext, cdf: &mut [u16; 4]) -> u8 {
    let mut tok_br = rav1d_msac_decode_symbol_adapt_rust(s, cdf, 3);
    let mut tok = 3 + tok_br;
    if tok_br == 3 {
        tok_br = rav1d_msac_decode_symbol_adapt_rust(s, cdf, 3);
        tok = 6 + tok_br;
        if tok_br == 3 {
            tok_br = rav1d_msac_decode_symbol_adapt_rust(s, cdf, 3);
            tok = 9 + tok_br;
            if tok_br == 3 {
                tok = 12 + rav1d_msac_decode_symbol_adapt_rust(s, cdf, 3);
            }
        }
    }
    tok
}

impl MsacContext {
    pub fn new(data: CArc<[u8]>, disable_cdf_update_flag: bool) -> Self {
        let asm = MsacAsmContext {
            buf: data.as_ref().into(),
            dif: 0,
            rng: 0x8000,
            cnt: -15,
            allow_update_cdf: (!disable_cdf_update_flag).into(),
        };
        let mut s = Self {
            asm,
            data: Some(data),
        };
        ctx_refill(&mut s);
        s
    }
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..4`.
#[inline(always)]
pub fn rav1d_msac_decode_symbol_adapt4(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    debug_assert!(n_symbols < 4);
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        let ret = unsafe { neon::decode_symbol_adapt_neon(s, cdf, n_symbols) };
        debug_assert!(ret < 4);
        return ret;
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        let ret = unsafe { sse2::decode_symbol_adapt_sse2(s, cdf, n_symbols) };
        debug_assert!(ret < 4);
        return ret % 4;
    }
    let ret = rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols);
    debug_assert!(ret < 4);
    ret as u8 % 4
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..8`.
#[inline(always)]
pub fn rav1d_msac_decode_symbol_adapt8(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    debug_assert!(n_symbols < 8);
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        let ret = unsafe { neon::decode_symbol_adapt_neon(s, cdf, n_symbols) };
        debug_assert!(ret < 8);
        return ret;
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        let ret = unsafe { sse2::decode_symbol_adapt_sse2(s, cdf, n_symbols) };
        debug_assert!(ret < 8);
        return ret % 8;
    }
    let ret = rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols);
    debug_assert!(ret < 8);
    ret as u8 % 8
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..16`.
#[inline(always)]
pub fn rav1d_msac_decode_symbol_adapt16(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    debug_assert!(n_symbols < 16);
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        let ret = unsafe { neon::decode_symbol_adapt_neon(s, cdf, n_symbols) };
        debug_assert!(ret < 16);
        return ret;
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        let ret = unsafe { sse2::decode_symbol_adapt_sse2(s, cdf, n_symbols) };
        debug_assert!(ret < 16);
        return ret % 16;
    }
    let ret = rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols);
    debug_assert!(ret < 16);
    ret as u8 % 16
}

pub fn rav1d_msac_decode_bool_adapt(s: &mut MsacContext, cdf: &mut [u16; 2]) -> bool {
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        return unsafe { neon::decode_bool_adapt_neon(s, cdf) };
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        return unsafe { sse2::decode_bool_adapt_sse2(s, cdf) };
    }
    rav1d_msac_decode_bool_adapt_rust(s, cdf)
}

pub fn rav1d_msac_decode_bool_equi(s: &mut MsacContext) -> bool {
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        return unsafe { neon::decode_bool_equi_neon(s) };
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        return unsafe { sse2::decode_bool_equi_sse2(s) };
    }
    rav1d_msac_decode_bool_equi_rust(s)
}

pub fn rav1d_msac_decode_bool(s: &mut MsacContext, f: c_uint) -> bool {
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        return unsafe { neon::decode_bool_neon(s, f) };
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        return unsafe { sse2::decode_bool_sse2(s, f) };
    }
    rav1d_msac_decode_bool_rust(s, f)
}

/// Return value is in the range `0..16`.
#[inline(always)]
pub fn rav1d_msac_decode_hi_tok(s: &mut MsacContext, cdf: &mut [u16; 4]) -> u8 {
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "arm", target_arch = "aarch64")
    ))]
    if neon::is_available() {
        // SAFETY: Runtime feature detection establishes the NEON requirement.
        let ret = unsafe { neon::decode_hi_tok_neon(s, cdf) };
        debug_assert!(ret < 16);
        return ret;
    }
    #[cfg(all(
        feature = "rust_simd",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: Runtime feature detection establishes the SSE2 requirement.
        let ret = unsafe { sse2::decode_hi_tok_sse2(s, cdf) };
        debug_assert!(ret < 16);
        return ret % 16;
    }
    let ret = rav1d_msac_decode_hi_tok_rust(s, cdf);
    debug_assert!(ret < 16);
    ret % 16
}
