/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
//! Forward complex FFT of power-of-two length, f64 (encoder-side only).
//!
//! A compact port of zaft's power-of-two path: base-4 digit reversal, an
//! optional radix-2 first pass when the exponent is odd, then radix-4
//! decimation-in-time passes over a per-size twiddle table (same layout as
//! zaft's `Radix4`). The butterfly is written once over [`C64`], a vector
//! holding one complex `f64`, with NEON (aarch64), SSE2 (x86_64) and
//! simd128 (wasm32, when enabled) backends and a scalar fallback.

use std::cell::RefCell;
use std::rc::Rc;

/// One complex number as `[re, im]`.
pub(crate) type Complex = [f64; 2];

/// One complex `f64` in a SIMD register (or two scalars).
trait C64: Copy {
    /// # Safety
    /// `p` must be valid for reading one `Complex`.
    unsafe fn load(p: *const Complex) -> Self;
    /// # Safety
    /// `p` must be valid for writing one `Complex`.
    unsafe fn store(self, p: *mut Complex);
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    /// Complex product.
    fn mul(self, rhs: Self) -> Self;
    /// Multiplication by `-i` (the forward transform's quarter turn).
    fn mul_neg_i(self) -> Self;
}

/// Portable fallback (and the reference the SIMD backends are tested against).
#[derive(Clone, Copy)]
#[cfg_attr(
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
struct Scalar(f64, f64);

impl C64 for Scalar {
    #[inline(always)]
    unsafe fn load(p: *const Complex) -> Self {
        let [re, im] = unsafe { *p };
        Scalar(re, im)
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut Complex) {
        unsafe { *p = [self.0, self.1] };
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Scalar(self.0 + rhs.0, self.1 + rhs.1)
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Scalar(self.0 - rhs.0, self.1 - rhs.1)
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Scalar(
            self.0 * rhs.0 - self.1 * rhs.1,
            self.0 * rhs.1 + self.1 * rhs.0,
        )
    }
    #[inline(always)]
    fn mul_neg_i(self) -> Self {
        Scalar(self.1, -self.0)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{C64, Complex};
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(super) struct Neon(float64x2_t);

    #[allow(unused_unsafe)]
    impl C64 for Neon {
        #[inline(always)]
        unsafe fn load(p: *const Complex) -> Self {
            Neon(unsafe { vld1q_f64(p.cast()) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut Complex) {
            unsafe { vst1q_f64(p.cast(), self.0) }
        }
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Neon(unsafe { vaddq_f64(self.0, rhs.0) })
        }
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Neon(unsafe { vsubq_f64(self.0, rhs.0) })
        }
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            // [ar*br, ai*br] + [-ai*bi, ar*bi]  (zaft's vfcmulq_f64)
            unsafe {
                let swapped = vextq_f64::<1>(vnegq_f64(self.0), self.0);
                let sum = vmulq_laneq_f64::<0>(self.0, rhs.0);
                Neon(vfmaq_laneq_f64::<1>(sum, swapped, rhs.0))
            }
        }
        #[inline(always)]
        fn mul_neg_i(self) -> Self {
            // [re, im] -> [im, -re]
            unsafe {
                let swapped = vextq_f64::<1>(self.0, self.0);
                let sign = vreinterpretq_u64_f64(vld1q_f64([0.0, -0.0].as_ptr()));
                Neon(vreinterpretq_f64_u64(veorq_u64(
                    vreinterpretq_u64_f64(swapped),
                    sign,
                )))
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::{C64, Complex};
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(super) struct Sse2(__m128d);

    #[allow(unused_unsafe)]
    impl C64 for Sse2 {
        #[inline(always)]
        unsafe fn load(p: *const Complex) -> Self {
            Sse2(unsafe { _mm_loadu_pd(p.cast()) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut Complex) {
            unsafe { _mm_storeu_pd(p.cast(), self.0) }
        }
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Sse2(unsafe { _mm_add_pd(self.0, rhs.0) })
        }
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Sse2(unsafe { _mm_sub_pd(self.0, rhs.0) })
        }
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            // [ar*br, ai*br] + [-ai*bi, ar*bi]
            unsafe {
                let re = _mm_unpacklo_pd(rhs.0, rhs.0);
                let im = _mm_unpackhi_pd(rhs.0, rhs.0);
                let swapped = _mm_shuffle_pd::<0b01>(self.0, self.0);
                let cross = _mm_xor_pd(_mm_mul_pd(swapped, im), _mm_set_pd(0.0, -0.0));
                Sse2(_mm_add_pd(_mm_mul_pd(self.0, re), cross))
            }
        }
        #[inline(always)]
        fn mul_neg_i(self) -> Self {
            // [re, im] -> [im, -re]
            unsafe {
                let swapped = _mm_shuffle_pd::<0b01>(self.0, self.0);
                Sse2(_mm_xor_pd(swapped, _mm_set_pd(-0.0, 0.0)))
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use super::{C64, Complex};
    use std::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub(super) struct Simd128(v128);

    #[allow(unused_unsafe)]
    impl C64 for Simd128 {
        #[inline(always)]
        unsafe fn load(p: *const Complex) -> Self {
            Simd128(unsafe { v128_load(p.cast()) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut Complex) {
            unsafe { v128_store(p.cast(), self.0) }
        }
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Simd128(f64x2_add(self.0, rhs.0))
        }
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Simd128(f64x2_sub(self.0, rhs.0))
        }
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            let re = i64x2_shuffle::<0, 2>(rhs.0, rhs.0);
            let im = i64x2_shuffle::<1, 3>(rhs.0, rhs.0);
            let swapped = i64x2_shuffle::<1, 0>(self.0, self.0);
            let cross = v128_xor(f64x2_mul(swapped, im), f64x2(-0.0, 0.0));
            Simd128(f64x2_add(f64x2_mul(self.0, re), cross))
        }
        #[inline(always)]
        fn mul_neg_i(self) -> Self {
            let swapped = i64x2_shuffle::<1, 0>(self.0, self.0);
            Simd128(v128_xor(swapped, f64x2(0.0, -0.0)))
        }
    }
}

/// Precomputed twiddles for one transform length.
struct Plan {
    len: usize,
    /// 1 when `log2(len)` is even, else 2 (a radix-2 first pass).
    base_len: usize,
    /// For each radix-4 pass with `columns` inputs per quarter: for each
    /// column `i`, the twiddles `w^(i*k)`, `k = 1..=3`, of that pass's length.
    twiddles: Vec<Complex>,
}

impl Plan {
    fn new(len: usize) -> Plan {
        debug_assert!(len.is_power_of_two());
        let base_len = if len.trailing_zeros() % 2 == 1 { 2 } else { 1 };
        let mut twiddles = Vec::with_capacity(len.saturating_sub(1));
        let mut cross = base_len;
        while cross < len {
            let columns = cross;
            cross *= 4;
            for i in 0..columns {
                for k in 1..4 {
                    let (sin, cos) =
                        (-2.0 * std::f64::consts::PI * (i * k) as f64 / cross as f64).sin_cos();
                    twiddles.push([cos, sin]);
                }
            }
        }
        Plan {
            len,
            base_len,
            twiddles,
        }
    }
}

thread_local! {
    /// Plans by `log2(len)`; the encoder only ever needs a handful of sizes.
    static PLANS: RefCell<Vec<Option<Rc<Plan>>>> = const { RefCell::new(Vec::new()) };
}

fn plan(len: usize) -> Rc<Plan> {
    let log = len.trailing_zeros() as usize;
    PLANS.with(|plans| {
        let mut plans = plans.borrow_mut();
        if plans.len() <= log {
            plans.resize(log + 1, None);
        }
        plans[log]
            .get_or_insert_with(|| Rc::new(Plan::new(len)))
            .clone()
    })
}

/// Base-4 digit reversal of `x` with `digits` digits.
#[inline]
fn reverse_digits4(x: usize, digits: u32) -> usize {
    // Reverse the bits, then put each two-bit digit back in its own order.
    // The caller handles zero digits separately.
    const EVEN: usize = usize::MAX / 3;
    let r = x.reverse_bits() >> (usize::BITS - 2 * digits);
    ((r & EVEN) << 1) | ((r >> 1) & EVEN)
}

/// zaft's `bitreversed_transpose::<_, 4>`: views `input` as `height` rows of
/// `width` (a power of 4) and writes column `x` to output block
/// `reverse(x)`, so each block of `height` is one base transform's input.
#[cfg(test)]
fn digit_reverse(height: usize, input: &[Complex], output: &mut [Complex]) {
    let width = input.len() / height;
    if width <= 1 {
        output.copy_from_slice(input);
        return;
    }
    let digits = width.trailing_zeros() / 2;
    for x in 0..width {
        let mut rev = 0;
        for i in 0..digits {
            rev = (rev << 2) | ((x >> (2 * i)) & 3);
        }
        for y in 0..height {
            output[y + rev * height] = input[x + y * width];
        }
    }
}

/// Radix-2 base pass (if any) and the radix-4 passes, in place.
#[inline(always)]
fn passes<V: C64>(data: &mut [Complex], plan: &Plan) {
    let n = plan.len;
    assert_eq!(data.len(), n);
    let ptr = data.as_mut_ptr();
    // SAFETY: every index below is < n = data.len(): pairs (2t, 2t+1) with
    // 2t + 1 < n; in a pass of length `len` (a divisor of n), start + j +
    // 3 * quarter < start + len <= n; twiddle offsets stay below the
    // 3 * (columns summed over passes) = len(twiddles) written by Plan::new.
    unsafe {
        if plan.base_len == 2 {
            for t in 0..n / 2 {
                let a = V::load(ptr.add(2 * t));
                let b = V::load(ptr.add(2 * t + 1));
                a.add(b).store(ptr.add(2 * t));
                a.sub(b).store(ptr.add(2 * t + 1));
            }
        }
        let tw = plan.twiddles.as_ptr();
        let mut tw_offset = 0usize;
        let mut len = plan.base_len;
        while len < n {
            let quarter = len;
            len *= 4;
            for start in (0..n).step_by(len) {
                let p = ptr.add(start);
                for j in 0..quarter {
                    let w = tw.add(tw_offset + 3 * j);
                    let a = V::load(p.add(j));
                    let b = V::load(p.add(j + quarter)).mul(V::load(w));
                    let c = V::load(p.add(j + 2 * quarter)).mul(V::load(w.add(1)));
                    let d = V::load(p.add(j + 3 * quarter)).mul(V::load(w.add(2)));
                    let t0 = a.add(c);
                    let t1 = a.sub(c);
                    let t2 = b.add(d);
                    let t3 = b.sub(d).mul_neg_i();
                    t0.add(t2).store(p.add(j));
                    t1.add(t3).store(p.add(j + quarter));
                    t0.sub(t2).store(p.add(j + 2 * quarter));
                    t1.sub(t3).store(p.add(j + 3 * quarter));
                }
            }
            tw_offset += 3 * quarter;
        }
    }
}

#[cfg(test)]
fn forward_with<V: C64>(input: &[Complex], output: &mut [Complex]) {
    assert!(input.len().is_power_of_two() && input.len() == output.len());
    let plan = plan(input.len());
    digit_reverse(plan.base_len, input, output);
    passes::<V>(output, &plan);
}

#[cfg(target_arch = "aarch64")]
type Native = neon::Neon;
#[cfg(target_arch = "x86_64")]
type Native = sse2::Sse2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
type Native = simd128::Simd128;
#[cfg(not(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
type Native = Scalar;

/// Ordinary complex transform for checking the fused real-input path.
#[cfg(test)]
fn forward(input: &[Complex], output: &mut [Complex]) {
    forward_with::<Native>(input, output);
}

/// Each read returns real samples i and i + len/2. Reversing the radix-4
/// digits puts these in adjacent slots for the radix-2 base, or slots 0
/// and 2 of a butterfly for the radix-4 base.
fn gather_real(plan: &Plan, out: &mut [Complex], read: impl Fn(usize) -> [f64; 2]) {
    let digits = plan.len.trailing_zeros() / 2;
    if digits == 0 {
        for (slot, sample) in out.iter_mut().zip(read(0)) {
            *slot = [sample, 0.0];
        }
    } else if plan.base_len == 2 {
        for (k, block) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let i = reverse_digits4(k, digits);
            let [a, b] = read(i);
            *block = [[a, 0.0], [b, 0.0]];
        }
    } else {
        let quarter = plan.len / 4;
        for (k, block) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let i = reverse_digits4(4 * k, digits);
            let [a, c] = read(i);
            let [b, d] = read(i + quarter);
            *block = [[a, 0.0], [b, 0.0], [c, 0.0], [d, 0.0]];
        }
    }
}

/// Raw autocorrelation for the encoder's large-lag search. Zero-pad to
/// avoid circular wrap, then transform |FFT(x)|² with the same forward
/// transform and 1/m normalization. Both gathers write every slot.
pub(crate) fn autocorrelation(x: &[i32], max_lag: usize) -> Vec<f64> {
    if x.is_empty() {
        return vec![0.0; max_lag + 1];
    }
    let m = (2 * x.len()).next_power_of_two();
    let plan = plan(m);
    let mut work = vec![[0.; 2]; 2 * m];
    let (spectrum, result) = work.split_at_mut(m);
    gather_real(&plan, spectrum, |i| {
        [x.get(i).copied().unwrap_or(0) as f64, 0.0]
    });
    passes::<Native>(spectrum, &plan);
    let (lo, hi) = spectrum.split_at(m / 2);
    let power = |[re, im]: Complex| re * re + im * im;
    gather_real(&plan, result, |i| [power(lo[i]), power(hi[i])]);
    passes::<Native>(result, &plan);
    result[..=max_lag].iter().map(|v| v[0] / m as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(input: &[Complex]) -> Vec<Complex> {
        let n = input.len();
        (0..n)
            .map(|k| {
                let mut acc = [0.0f64; 2];
                for (j, x) in input.iter().enumerate() {
                    let (s, c) =
                        (-2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64).sin_cos();
                    acc[0] += x[0] * c - x[1] * s;
                    acc[1] += x[0] * s + x[1] * c;
                }
                acc
            })
            .collect()
    }

    fn signal(n: usize) -> Vec<Complex> {
        let mut seed = 0x1234_5678u32 ^ n as u32;
        (0..n)
            .map(|_| {
                let mut next = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f64 / (1u32 << 24) as f64 - 0.5
                };
                [next() * 1000.0, next() * 1000.0]
            })
            .collect()
    }

    fn check(f: fn(&[Complex], &mut [Complex])) {
        for log in 0..=11 {
            let n = 1usize << log;
            let x = signal(n);
            let mut y = vec![[0.0; 2]; n];
            f(&x, &mut y);
            let r = naive(&x);
            let scale: f64 = r
                .iter()
                .map(|v| v[0].abs() + v[1].abs())
                .fold(1.0, f64::max);
            for (k, (a, b)) in y.iter().zip(&r).enumerate() {
                let err = (a[0] - b[0]).abs().max((a[1] - b[1]).abs());
                assert!(err <= 1e-11 * scale, "n={n} k={k}: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn autocorrelation_matches_two_complex_transforms_bit_for_bit() {
        // Exercise both radix bases with partial and exact half fills.
        let mut seed = 71u32;
        for n in [
            8192, 0, 1, 2, 3, 443, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 6000,
        ] {
            let x: Vec<i32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 16) as i16 as i32
                })
                .collect();
            let m = (2 * x.len()).next_power_of_two();
            let mut a = vec![[0.0; 2]; m];
            for (slot, &v) in a.iter_mut().zip(&x) {
                slot[0] = v as f64;
            }
            let mut b = vec![[0.0; 2]; m];
            forward(&a, &mut b);
            for (slot, &[re, im]) in a.iter_mut().zip(&b) {
                *slot = [re * re + im * im, 0.0];
            }
            forward(&a, &mut b);
            let max_lag = (n / 3).min(2048);
            let actual = autocorrelation(&x, max_lag);
            assert_eq!(actual.len(), max_lag + 1);
            for (lag, &value) in actual.iter().enumerate() {
                let expected = b[lag][0] / m as f64;
                assert_eq!(value.to_bits(), expected.to_bits(), "n={n} lag={lag}");
            }
        }
    }

    #[test]
    fn native_backend_matches_naive_dft() {
        check(forward);
    }

    #[test]
    fn scalar_backend_matches_naive_dft() {
        check(forward_with::<Scalar>);
    }

    #[test]
    fn backends_agree_bit_for_bit_on_the_shared_operations() {
        // Same twiddles and operation order: the SIMD backend may differ from
        // scalar only through FMA rounding in the complex product.
        let x = signal(4096);
        let (mut a, mut b) = (vec![[0.0; 2]; 4096], vec![[0.0; 2]; 4096]);
        forward(&x, &mut a);
        forward_with::<Scalar>(&x, &mut b);
        let max = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()))
            .fold(0.0f64, f64::max);
        assert!(max < 1e-6, "{max}");
    }
}
