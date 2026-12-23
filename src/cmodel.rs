/*
 * // Copyright (c) Radzivon Bartoshyk 5/2026. All rights reserved.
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

//! Coefficient-aware entropy coder for quantized DWT subbands, built on an
//! adaptive binary rANS shared with `arans.rs`.
//!
//! Two payload layouts are understood by the decoder; the encoder always
//! writes the newest one.
//!
//! **Version 1** (tagged, current):
//! ```text
//! [0x80 | 1][nsub:u8]
//! per subband, in storage order:
//!     [mode:u8] = k0 + 21 * (order + 5 * ltp), with k0 <= 20, order <= 4
//!     and ltp in {0, 1}; then `order` Q7 AR coefficients
//!     [a1:i8]..[a_order:i8]; then, if ltp, [lag:u16 LE][b0:i8][b1:i8][b2:i8]
//! [rANS bytes]
//! ```
//! Subbands are coded coarse→fine (approximation, coarsest detail, ...,
//! finest detail) so every detail coefficient can use its parent (the
//! coefficient at `i / 2` in the next-coarser detail subband) as context.
//! The approximation is DPCM-coded; detail subbands of at least AR_MIN_LEN
//! coefficients may use an AR predictor of order 0..=AR_MAX_ORDER, chosen by
//! the encoder from the residual magnitudes (no trial encoding), whose Q7
//! coefficients are transmitted. Before that, a detail subband of at least
//! LTP_MIN_LEN coefficients may subtract a long-term (beat-to-beat)
//! prediction: a 3-tap Q7 filter at lags `lag - 1 ..= lag + 1`, with `lag`
//! taken from the subband's autocorrelation peak; the AR stage then models
//! what remains. Prediction residuals
//! are binarised Golomb–Rice style: `k` comes from a blend of the previous
//! residual magnitude, the parent magnitude and a running mean (seeded from
//! `k0`); the unary prefix and the top remainder bit are context coded, the
//! remaining low bits bypass coded, and the sign is coded with a
//! (previous sign × parent sign) context.
//!
//! **Legacy** (untagged): `[nsub:u8][nbits per subband: u8 * nsub][rANS]`
//! with a per-subband significance / sign / magnitude bit-tree model.
//! `nsub` never exceeds 11 for real streams, so its high bit is clear.
//!
//! Subband lengths are never stored: the decoder derives them from the DWT
//! geometry, as the decompressor already does.

use crate::arans::{P_INIT, PROB_BITS, STATE_LO, enc_put, update};

const VERSIONED_PAYLOAD_FLAG: u8 = 0x80;
const CURRENT_PAYLOAD_VERSION: u8 = 1;
/// More coefficients than one payload byte can ever code. Each takes at least
/// one modelled bit of probability <= 4081/4096, so a 16-bit refill lasts for
/// fewer than 3300 of them.
const MAX_COEFFS_PER_BYTE: usize = 2048;

#[derive(Debug)]
pub(crate) enum CModelError {
    Truncated,
    BadLength,
    UnsupportedVersion(u8),
    Corrupt,
}
impl std::fmt::Display for CModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CModelError::Truncated => f.write_str("Stream truncated"),
            CModelError::BadLength => f.write_str("Inconsistent length in coefficient stream"),
            CModelError::UnsupportedVersion(version) => {
                write!(f, "Unsupported coefficient payload version {version}")
            }
            CModelError::Corrupt => f.write_str("Corrupt coefficient stream"),
        }
    }
}
impl std::error::Error for CModelError {}

// A bypass decision has frequency 2^11. It inserts a bit above the
// low 11 state bits. At most one 16-bit flush can occur in a 12-bit run.
const BYPASS_SHIFT: u32 = PROB_BITS - 1;
const BYPASS_MASK: u32 = (1 << BYPASS_SHIFT) - 1;

#[inline(always)]
fn put_bypass_run(x: &mut u32, record: u16, rev: &mut Vec<u8>) {
    let mut len = (record as u32 >> PROB_BITS) - 1;
    let bits = record as u32 & ((1 << PROB_BITS) - 1);
    let free = x.leading_zeros();
    if len > free {
        // Stop exactly where the scalar coder would flush before its next bit.
        len -= free;
        let full =
            (*x & BYPASS_MASK) | ((*x & !BYPASS_MASK) << free) | ((bits >> len) << BYPASS_SHIFT);
        rev.extend_from_slice(&(full as u16).to_be_bytes());
        *x = full >> 16;
    }
    *x = (*x & BYPASS_MASK)
        | ((*x & !BYPASS_MASK) << len)
        | ((bits & ((1 << len) - 1)) << BYPASS_SHIFT);
}

struct BinEnc {
    model: Vec<u16>,
    // Upper nibble 0 or 1 denotes a modelled bit over its 12-bit p0.
    // Larger tags encode a bypass run of length tag - 1 in the low bits.
    recs: Vec<u16>,
}
impl BinEnc {
    fn new(nctx: usize) -> Self {
        BinEnc {
            model: vec![P_INIT; nctx],
            recs: Vec::new(),
        }
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize, bit: u8) {
        let p0 = self.model[ctx];
        self.recs.push(p0 | ((bit as u16) << PROB_BITS));
        update(&mut self.model[ctx], bit);
    }
    #[inline(always)]
    fn bypass(&mut self, bit: u8) {
        self.recs.push(P_INIT | ((bit as u16) << PROB_BITS));
    }
    fn finish(self) -> Vec<u8> {
        let mut x = STATE_LO;
        let mut rev = Vec::with_capacity(self.recs.len() / 4 + 4);
        for &record in self.recs.iter().rev() {
            if record >> PROB_BITS < 2 {
                enc_put(&mut x, record, &mut rev);
            } else {
                put_bypass_run(&mut x, record, &mut rev);
            }
        }
        rev.push((x >> 24) as u8);
        rev.push((x >> 16) as u8);
        rev.push((x >> 8) as u8);
        rev.push(x as u8);
        rev.reverse();
        rev
    }
}

#[inline(always)]
fn dec_get(x: &mut u32, p0: u32) -> u8 {
    let slot = *x & ((1 << PROB_BITS) - 1);
    let base = p0 * (*x >> PROB_BITS);
    // Start the multiply independently of the slot comparison.
    if slot < p0 {
        *x = base + slot;
        0
    } else {
        *x -= base + p0;
        1
    }
}

struct BinDec<'a> {
    model: Vec<u16>,
    x: u32,
    payload: &'a [u8],
    pp: usize,
}
impl<'a> BinDec<'a> {
    fn new(nctx: usize, payload: &'a [u8]) -> Result<Self, CModelError> {
        if payload.len() < 4 {
            return Err(CModelError::Truncated);
        }
        let x = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        Ok(BinDec {
            model: vec![P_INIT; nctx],
            x,
            payload,
            pp: 4,
        })
    }
    #[inline(always)]
    fn decode_with(&mut self, p0: u32) -> Result<u8, CModelError> {
        let bit = dec_get(&mut self.x, p0);
        self.renorm()?;
        Ok(bit)
    }
    #[inline(always)]
    fn renorm(&mut self) -> Result<(), CModelError> {
        while self.x < STATE_LO {
            if self.pp + 2 > self.payload.len() {
                return Err(CModelError::Truncated);
            }
            let lo = self.payload[self.pp] as u32;
            let hi = self.payload[self.pp + 1] as u32;
            self.pp += 2;
            self.x = (self.x << 16) | (lo | (hi << 8));
        }
        Ok(())
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize) -> Result<u8, CModelError> {
        let bit = self.decode_with(self.model[ctx] as u32)?;
        update(&mut self.model[ctx], bit);
        Ok(bit)
    }
}

// ---------------------------------------------------------------------------
// Version 1 model
// ---------------------------------------------------------------------------

/// Golomb parameter buckets with their own contexts.
const NK: usize = 18;
/// Unary prefix positions with their own contexts (later ones share the last).
const NQ: usize = 12;
/// Unary prefix length after which an Exp-Golomb escape follows.
const ESC: u32 = 20;
/// Longest Exp-Golomb prefix a valid stream can contain.
const MAX_EG_PREFIX: u32 = 24;
/// Largest residual magnitude a valid stream can contain: the long-term stage
/// output is bounded by LTP_LIMIT and the AR stage adds at most 4x that.
const MAX_RESIDUAL: u64 = 1 << 20;

const UNARY_CTX: usize = NK * 2 * NQ;
const SIGN_CTX: usize = 9;
const REM_CTX: usize = NK * 2;
const SET_CTX: usize = UNARY_CTX + SIGN_CTX + REM_CTX;
/// Context sets: approximation, long detail subbands, short detail subbands.
const NUM_SETS: usize = 3;
const LONG_SUBBAND: usize = 256;

/// Detail subbands at least this long may carry an AR predictor.
const AR_MIN_LEN: usize = 32;
const AR_MAX_ORDER: usize = 4;
const AR_SHIFT: u32 = 7;
/// Encoder's estimated cost, in bits, of one transmitted AR coefficient when
/// choosing the order (slightly above its 8 raw bits to favour lower orders).
const AR_ORDER_PENALTY: f64 = 12.0;
/// Detail subbands at least this long may carry a long-term predictor.
const LTP_MIN_LEN: usize = 96;
/// Smallest and largest lag the long-term predictor searches.
const LTP_MIN_LAG: usize = 3;
const LTP_MAX_LAG: usize = 2048;
/// Side information of one long-term predictor: lag and 3 taps.
const LTP_SIDE_BITS: f64 = 40.0;
/// Extra saving the estimate must show before the encoder trusts it; keeps
/// signals without beat structure from paying for marginal predictors.
const LTP_MARGIN_BITS: f64 = 16.0;
/// Longest prefix of a subband used for the encoder's lag search.
const LTP_SEARCH_LEN: usize = 8192;
/// Pre-check threshold (bits) on the Gaussian single-tap saving estimate.
const LTP_PRECHECK_BITS: f64 = 16.0;
/// Bound on long-term residuals: |x| + 3 * 128 * 2^15 / 128 < 2^17.
const LTP_LIMIT: i32 = 1 << 17;
const MAX_K0: u8 = 20;

/// Packs a subband's Golomb seed, AR order and long-term flag into one byte.
fn pack_mode(k0: u8, order: usize, ltp: bool) -> u8 {
    debug_assert!(k0 <= MAX_K0 && order <= AR_MAX_ORDER);
    let radix = MAX_K0 as usize + 1;
    (k0 as usize + radix * (order + (AR_MAX_ORDER + 1) * ltp as usize)) as u8
}

/// Inverse of [`pack_mode`]; `None` for bytes no encoder writes.
fn unpack_mode(mode: u8) -> Option<(u8, usize, bool)> {
    let radix = MAX_K0 as usize + 1;
    let (k0, rest) = (mode as usize % radix, mode as usize / radix);
    let (order, ltp) = (rest % (AR_MAX_ORDER + 1), rest / (AR_MAX_ORDER + 1));
    (ltp <= 1).then_some((k0 as u8, order, ltp == 1))
}

// Magnitude-estimate weights, jointly tuned on camera/fingertip PPG and
// 125 Hz..5 kHz ECG (PTB-XL, MIT-BIH, BIDMC and others), validated by
// leaving each dataset out of the tuning.
const W_PREV: u64 = 4;
const W_PARENT: u64 = 3;
const W_MEAN: u64 = 3;
const MEAN_INIT_COUNT: u32 = 16;
const MEAN_MAX_COUNT: u32 = 512;

// The running sum is bounded by count * MAX_RESIDUAL (at most 2^29),
// and the scaled weighted numerator by 16 * 10 * MAX_RESIDUAL (< 2^28).
// With denominators <= 512 the rounded reciprocal adds less than 1/d
// before truncation. The largest quotient is 2^24, so u64 suffices.
#[inline(always)]
fn estimate_div(n: u64, d: u64) -> u64 {
    const SHIFT: u32 = 38;
    static RECIP: [u64; MEAN_MAX_COUNT as usize] = {
        let mut table = [0; MEAN_MAX_COUNT as usize];
        let mut d = 1;
        while d < table.len() {
            table[d] = (1u64 << SHIFT).div_ceil(d as u64);
            d += 1;
        }
        table
    };
    (n * RECIP[d as usize]) >> SHIFT
}

#[inline(always)]
fn bit_len(x: u64) -> u32 {
    64 - x.leading_zeros()
}

/// One binary-decision sink/source, so the binarisation is written once and
/// shared by the encoder and the decoder. The encoder returns the bit it was
/// given; the decoder ignores it and returns the decoded bit.
trait BitIo {
    fn bit(&mut self, ctx: usize, bit: u8) -> Result<u8, CModelError>;
    fn bypass(&mut self, bit: u8) -> Result<u8, CModelError>;
    fn bypass_bits(&mut self, value: u32, n: u32) -> Result<u32, CModelError>;
}

impl BitIo for BinEnc {
    #[inline(always)]
    fn bit(&mut self, ctx: usize, bit: u8) -> Result<u8, CModelError> {
        BinEnc::bit(self, ctx, bit);
        Ok(bit)
    }
    #[inline(always)]
    fn bypass(&mut self, bit: u8) -> Result<u8, CModelError> {
        BinEnc::bypass(self, bit);
        Ok(bit)
    }
    #[inline(always)]
    fn bypass_bits(&mut self, value: u32, n: u32) -> Result<u32, CModelError> {
        let mut left = n;
        while left != 0 {
            let width = left.min(PROB_BITS);
            left -= width;
            // The rANS encoder consumes decisions in reverse order.
            let bits = (value >> left).reverse_bits() >> (32 - width);
            self.recs.push((((width + 1) << PROB_BITS) | bits) as u16);
        }
        Ok(value & ((1 << n) - 1))
    }
}

impl BitIo for BinDec<'_> {
    #[inline(always)]
    fn bit(&mut self, ctx: usize, _bit: u8) -> Result<u8, CModelError> {
        BinDec::bit(self, ctx)
    }
    #[inline(always)]
    fn bypass(&mut self, _bit: u8) -> Result<u8, CModelError> {
        self.decode_with(P_INIT as u32)
    }
    #[inline(always)]
    fn bypass_bits(&mut self, _value: u32, mut n: u32) -> Result<u32, CModelError> {
        let mut value = 0;
        while n != 0 {
            // Consume up to and including the bit that triggers a refill.
            // Even a malformed, initially unnormalized state consumes one.
            let available = 16u32.saturating_sub(self.x.leading_zeros()).max(1);
            let width = n.min(available);
            let bits = (self.x >> BYPASS_SHIFT).reverse_bits() >> (32 - width);
            value = (value << width) | bits;
            self.x = (self.x & BYPASS_MASK) | ((self.x >> width) & !BYPASS_MASK);
            self.renorm()?;
            n -= width;
        }
        Ok(value)
    }
}

/// How a subband's coefficients are predicted before residual coding.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Predictor {
    None,
    /// Previous coefficient (used for the approximation subband).
    Dpcm,
    /// `(sum a_k * x[i-k] + 64) >> 7` for k in 1..=order.
    Ar {
        coef: [i32; AR_MAX_ORDER],
        order: usize,
    },
}

impl Predictor {
    #[inline(always)]
    fn order(self) -> usize {
        match self {
            Predictor::Ar { order, .. } => order,
            _ => 0,
        }
    }

    #[inline(always)]
    fn predict(self, x: &[i32], i: usize) -> i32 {
        let prev = |k: usize| if i >= k { x[i - k] } else { 0 };
        match self {
            Predictor::None => 0,
            Predictor::Dpcm => prev(1),
            Predictor::Ar { coef, order } => {
                let acc: i32 = (0..order).map(|k| coef[k] * prev(k + 1)).sum();
                (acc + (1 << (AR_SHIFT - 1))) >> AR_SHIFT
            }
        }
    }
}

#[inline(always)]
fn has_ar(sb: usize, len: usize) -> bool {
    sb != 0 && len >= AR_MIN_LEN
}

#[inline(always)]
fn can_have_ltp(sb: usize, len: usize) -> bool {
    sb != 0 && len >= LTP_MIN_LEN
}

/// Long-term (beat-to-beat) predictor:
/// `(b0 * x[i-lag+1] + b1 * x[i-lag] + b2 * x[i-lag-1] + 64) >> 7`.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Ltp {
    lag: usize,
    taps: [i32; 3],
}

impl Ltp {
    #[inline(always)]
    fn predict(self, x: &[i32], i: usize) -> i32 {
        let at = |d: usize| if i >= d { x[i - d] } else { 0 };
        let acc = self.taps[0] * at(self.lag - 1)
            + self.taps[1] * at(self.lag)
            + self.taps[2] * at(self.lag + 1);
        (acc + (1 << (AR_SHIFT - 1))) >> AR_SHIFT
    }

    /// Residual of `x` after long-term prediction from `x` itself.
    fn residuals(self, x: &[i32]) -> Vec<i32> {
        (0..x.len()).map(|i| x[i] - self.predict(x, i)).collect()
    }
}

#[inline(always)]
fn context_set(sb: usize, len: usize) -> usize {
    if sb == 0 {
        0
    } else if len >= LONG_SUBBAND {
        1
    } else {
        2
    }
}

/// Storage-index order in which subbands are coded: approximation first,
/// then details from coarsest (last) to finest (index 1).
fn coding_order(nsub: usize) -> impl Iterator<Item = usize> {
    (0..nsub.min(1)).chain((1..nsub).rev())
}

/// Seed `k0`: bit length of the mean residual magnitude.
fn seed_k0(sum: u64, len: usize) -> u8 {
    bit_len(sum / len.max(1) as u64) as u8
}

/// Exp-Golomb (order 0) of `e`, bypass coded.
fn code_exp_golomb<I: BitIo>(io: &mut I, e: u32) -> Result<u32, CModelError> {
    let len = bit_len(e as u64 + 1); // encoder side only
    let mut prefix = 0u32;
    while io.bypass((prefix + 1 < len) as u8)? == 1 {
        prefix += 1;
        if prefix > MAX_EG_PREFIX {
            return Err(CModelError::Corrupt);
        }
    }
    let suffix = io.bypass_bits(e.wrapping_add(1), prefix)?;
    Ok(((1 << prefix) | suffix) - 1)
}

/// Codes one subband's values (coefficients, or long-term residuals). On the
/// encoder `x` holds them; on the decoder it is zero-filled and receives the
/// decoded values, each checked to lie in `-limit..=limit - 1`.
fn code_subband<I: BitIo>(
    io: &mut I,
    base: usize,
    x: &mut [i32],
    parent: Option<&[i32]>,
    predictor: Predictor,
    k0: u8,
    limit: i32,
) -> Result<(), CModelError> {
    let mut count = MEAN_INIT_COUNT;
    let mut sum: u64 = if k0 == 0 {
        0
    } else {
        ((1u64 << (k0 - 1)) * 3 / 2) * count as u64
    };
    let mut prev_mag = 0u64;
    let mut prev_sign = 0i32;
    for i in 0..x.len() {
        let pred = predictor.predict(x, i);
        let parent_v = parent.and_then(|p| p.get(i / 2)).copied().unwrap_or(0);

        // Local magnitude estimate (scaled by 16) and Golomb parameter.
        let mut num = W_MEAN * estimate_div(sum, count as u64);
        let mut den = W_MEAN;
        if i > 0 {
            num += W_PREV * prev_mag;
            den += W_PREV;
        }
        if parent.is_some() {
            num += W_PARENT * (parent_v.unsigned_abs() as u64 >> 1);
            den += W_PARENT;
        }
        let est16 = estimate_div(num << 4, den);
        let est_len = bit_len(est16);
        let k = est_len.saturating_sub(5);
        let kc = (k as usize).min(NK - 1);
        let half = if est_len >= 2 {
            ((est16 >> (est_len - 2)) & 1) as usize
        } else {
            0
        };

        let residual = x[i] - pred; // meaningful on the encoder only
        let mag = residual.unsigned_abs() as u64;
        let q_in = mag >> k;

        // Unary prefix of q = mag >> k.
        let unary = base + (kc * 2 + half) * NQ;
        let mut q = 0u32;
        while q < ESC {
            let ctx = unary + (q as usize).min(NQ - 1);
            if io.bit(ctx, (q_in > q as u64) as u8)? == 0 {
                break;
            }
            q += 1;
        }
        if q == ESC {
            let e = q_in.saturating_sub(ESC as u64).min(u32::MAX as u64) as u32;
            q = ESC
                .checked_add(code_exp_golomb(io, e)?)
                .ok_or(CModelError::Corrupt)?;
        }

        // Remainder: top bit context coded, the rest bypass.
        let rem = if k > 0 {
            let ctx = base + UNARY_CTX + SIGN_CTX + kc * 2 + (q > 0) as usize;
            let top = io.bit(ctx, ((mag >> (k - 1)) & 1) as u8)?;
            ((top as u64) << (k - 1)) | io.bypass_bits(mag as u32, k - 1)? as u64
        } else {
            0
        };
        let mag = ((q as u64) << k) | rem;
        if mag > MAX_RESIDUAL {
            return Err(CModelError::Corrupt);
        }

        let mut value = mag as i32;
        if mag != 0 {
            let ctx = base
                + UNARY_CTX
                + ((prev_sign.signum() + 1) * 3 + (parent_v.signum() + 1)) as usize;
            if io.bit(ctx, (residual < 0) as u8)? == 1 {
                value = -value;
            }
        }
        let rebuilt = pred + value;
        if rebuilt < -limit || rebuilt >= limit {
            return Err(CModelError::Corrupt);
        }
        x[i] = rebuilt;

        sum += mag;
        count += 1;
        if count >= MEAN_MAX_COUNT {
            sum >>= 1;
            count >>= 1;
        }
        prev_mag = mag;
        prev_sign = value;
    }
    Ok(())
}

/// Samples here are i16 coefficients or long-term residuals, so the
/// absolute product is at most 2^34. Up through 2^19 terms every partial
/// sum is an exact f64 integer. For longer sums keep the original order.
#[inline]
fn dot(x: &[i32], y: &[i32]) -> f64 {
    let pairs = x.iter().zip(y);
    if x.len().min(y.len()) <= 1 << 19 {
        pairs.map(|(&a, &b)| a as i64 * b as i64).sum::<i64>() as f64
    } else {
        pairs.fold(0.0, |sum, (&a, &b)| sum + a as f64 * b as f64)
    }
}

/// Levinson–Durbin fits of every order 1..=AR_MAX_ORDER, coefficients
/// quantised to Q7 and clamped to i8. Entry `p - 1` holds the order-`p` model.
fn fit_ar_all(x: &[i32]) -> [[i32; AR_MAX_ORDER]; AR_MAX_ORDER] {
    let mut out = [[0i32; AR_MAX_ORDER]; AR_MAX_ORDER];
    let n = x.len();
    if n <= AR_MAX_ORDER + 2 {
        return out;
    }
    let mut r = [0.0f64; AR_MAX_ORDER + 1];
    for (lag, slot) in r.iter_mut().enumerate() {
        *slot = dot(&x[lag..], x);
    }
    if r[0] <= 0.0 {
        return out;
    }
    let q = |v: f64| (v * (1 << AR_SHIFT) as f64).round().clamp(-128.0, 127.0) as i32;
    let mut a = [0.0f64; AR_MAX_ORDER + 1];
    let mut err = r[0];
    for i in 1..=AR_MAX_ORDER {
        let mut acc = r[i];
        for j in 1..i {
            acc -= a[j] * r[i - j];
        }
        let k = acc / err;
        let prev = a;
        a[i] = k;
        for j in 1..i {
            a[j] = prev[j] - k * prev[i - j];
        }
        err *= 1.0 - k * k;
        for j in 1..=i {
            out[i - 1][j - 1] = q(a[j]);
        }
        if err.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            break;
        }
    }
    out
}

/// Laplacian-style size estimate in bits: `n * log2(mean |v| + 0.5)`.
fn estimate_bits(len: usize, sum: u64) -> f64 {
    if len == 0 {
        return 0.0;
    }
    let n = len as f64;
    n * (sum as f64 / n + 0.5).log2()
}

fn magnitude_sum(x: &[i32]) -> u64 {
    x.iter().map(|v| v.unsigned_abs() as u64).sum()
}

fn dpcm_sum<T: Copy + Into<i32>>(x: &[T]) -> u64 {
    let first = x.first().map_or(0, |&v| v.into().unsigned_abs() as u64);
    first
        + x.windows(2)
            .map(|pair| (pair[1].into() - pair[0].into()).unsigned_abs() as u64)
            .sum::<u64>()
}

/// Accumulate directly, peeling the zero-padded prefix so every full
/// window contains exactly the previous P samples and the target.
fn ar_sum<const P: usize>(x: &[i32], coef: [i32; AR_MAX_ORDER]) -> u64 {
    let predictor = Predictor::Ar { coef, order: P };
    let prefix: u64 = (0..P.min(x.len()))
        .map(|i| (x[i] - predictor.predict(x, i)).unsigned_abs() as u64)
        .sum();
    prefix
        + x.windows(P + 1)
            .map(|w| {
                let acc: i32 = (0..P).map(|k| coef[k] * w[P - k - 1]).sum();
                let predicted = (acc + (1 << (AR_SHIFT - 1))) >> AR_SHIFT;
                (w[P] - predicted).unsigned_abs() as u64
            })
            .sum::<u64>()
}

/// Keep the winning magnitude sum for the Golomb seed as well as the
/// estimated cost used to compare long-term candidates.
fn choose_ar(x: &[i32]) -> (Predictor, f64, u64) {
    let sum = magnitude_sum(x);
    let mut best = (Predictor::None, estimate_bits(x.len(), sum), sum);
    if sum == 0 {
        return best;
    }
    let [a, b, c, d] = fit_ar_all(x);
    let mut score = |coef, order: usize, sum| {
        let cost = estimate_bits(x.len(), sum) + AR_ORDER_PENALTY * order as f64;
        if cost < best.1 {
            best = (Predictor::Ar { coef, order }, cost, sum);
        }
    };
    score(a, 1, ar_sum::<1>(x, a));
    score(b, 2, ar_sum::<2>(x, b));
    score(c, 3, ar_sum::<3>(x, c));
    score(d, 4, ar_sum::<4>(x, d));
    best
}

/// Estimated coded size in bits of subband `sb` (storage order) under this
/// coder's own short-term prediction: DPCM for the approximation, the AR
/// choice for detail subbands. Encoder-side only (inter-channel decisions).
pub(crate) fn estimate_subband_bits(sb: usize, x: &[i16]) -> f64 {
    if sb == 0 {
        estimate_bits(x.len(), dpcm_sum(x))
    } else {
        let x: Vec<i32> = x.iter().map(|&v| v as i32).collect();
        cost_after_ar(sb, &x)
    }
}

/// Estimated cost of a detail subband after the encoder's AR choice.
fn cost_after_ar(sb: usize, x: &[i32]) -> f64 {
    if has_ar(sb, x.len()) {
        choose_ar(x).1
    } else {
        estimate_bits(x.len(), magnitude_sum(x))
    }
}

/// Raw autocorrelation `sum x[i] * x[i - lag]` for lags `0..=max_lag`.
fn autocorrelation(x: &[i32], max_lag: usize) -> Vec<f64> {
    let n = x.len();
    if n * (max_lag + 1) <= 1 << 16 {
        return (0..=max_lag).map(|l| dot(&x[l.min(n)..], x)).collect();
    }
    crate::fft::autocorrelation(x, max_lag)
}

/// Fit the long-term candidate. The caller compares AR costs with and
/// without this predictor and keeps the winning model and samples.
fn fit_ltp(sb: usize, x: &[i32]) -> Option<Ltp> {
    let n = x.len();
    if !can_have_ltp(sb, n) {
        return None;
    }
    // The lag search looks at a bounded prefix: the beat period is the same
    // throughout, and this keeps the FFT small for long recordings.
    let seg = &x[..n.min(LTP_SEARCH_LEN)];
    let m = seg.len();
    let max_lag = (m / 3).min(LTP_MAX_LAG);
    let corr = autocorrelation(seg, max_lag);
    // prefix[i] = sum of seg[..i]^2, for the normalization energies.
    let mut prefix = vec![0.0f64; m + 1];
    for (i, &v) in seg.iter().enumerate() {
        prefix[i + 1] = prefix[i] + v as f64 * v as f64;
    }
    let mut best: Option<(usize, f64)> = None;
    for lag in LTP_MIN_LAG..=max_lag {
        let tail = prefix[m] - prefix[lag];
        let head = prefix[m - lag];
        let r = corr[lag] / (tail * head).sqrt().max(1e-9);
        if r > best.map_or(0.0, |b| b.1) {
            best = Some((lag, r));
        }
    }
    let (lag, r) = best?;
    // Cheap pre-check: a Gaussian estimate of the single-tap saving. Subbands
    // without beat structure stop here, before any residual is computed.
    if -0.5 * m as f64 * (1.0 - r * r).max(1e-12).log2() < LTP_PRECHECK_BITS {
        return None;
    }

    // 3-tap least squares at lags lag-1, lag, lag+1.
    let delays = [lag - 1, lag, lag + 1];
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for (p, &dp) in delays.iter().enumerate() {
        b[p] = dot(&x[dp..], x);
        // Skip the zero-padded prefix of the later delay. Both orders
        // of each pair have identical products and summation order.
        for (q, &dq) in delays.iter().enumerate().skip(p) {
            let value = dot(&x[dq - dp..], &x[..n - dq]);
            a[p][q] = value;
            a[q][p] = value;
        }
    }
    for (p, row) in a.iter_mut().enumerate() {
        row[p] += 1e-6 + 1e-9 * row[p];
    }
    for i in 0..3 {
        for j in i + 1..3 {
            let f = a[j][i] / a[i][i];
            for k in i..3 {
                a[j][k] -= f * a[i][k];
            }
            b[j] -= f * b[i];
        }
    }
    let mut w = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut acc = b[i];
        for k in i + 1..3 {
            acc -= a[i][k] * w[k];
        }
        w[i] = acc / a[i][i];
    }
    let q = |v: f64| {
        if v.is_finite() {
            (v * (1 << AR_SHIFT) as f64).round().clamp(-128.0, 127.0) as i32
        } else {
            0
        }
    };
    // Taps are stored for lags (lag-1, lag, lag+1).
    Some(Ltp {
        lag,
        taps: [q(w[0]), q(w[1]), q(w[2])],
    })
}

struct Prediction {
    values: Vec<i32>,
    ltp: Option<Ltp>,
    predictor: Predictor,
    sum: u64,
}

/// The AR search used to decide on LTP already computes everything
/// needed for coding, including the winning residual magnitude sum.
fn choose_prediction(sb: usize, x: Vec<i32>) -> Prediction {
    let (predictor, cost, sum) = if sb == 0 {
        (Predictor::Dpcm, 0.0, dpcm_sum(&x))
    } else if has_ar(sb, x.len()) {
        choose_ar(&x)
    } else {
        (Predictor::None, 0.0, magnitude_sum(&x))
    };
    // Zero magnitude already attains the minimum possible rate.
    if sum != 0
        && let Some(ltp) = fit_ltp(sb, &x)
    {
        // LTP_MIN_LEN >= AR_MIN_LEN, so both sides use AR model selection.
        let values = ltp.residuals(&x);
        let (predictor, with, sum) = choose_ar(&values);
        if with + LTP_SIDE_BITS + LTP_MARGIN_BITS < cost {
            return Prediction {
                values,
                ltp: Some(ltp),
                predictor,
                sum,
            };
        }
    }
    Prediction {
        values: x,
        ltp: None,
        predictor,
        sum,
    }
}

/// Encode subbands (each a slice of quantized i16 coefficients), given in
/// storage order `[approximation, detail_0 (finest), ..., detail_{L-1}]`.
pub(crate) fn encode_coeffs(subbands: &[&[i16]]) -> Vec<u8> {
    let nsub = subbands.len();
    assert!(
        nsub <= u8::MAX as usize,
        "cmodel supports at most 255 subbands"
    );

    let mut ltps = Vec::with_capacity(nsub);
    let mut stage = Vec::with_capacity(nsub);
    let mut predictors = Vec::with_capacity(nsub);
    let mut k0s = Vec::with_capacity(nsub);
    for (sb, coeffs) in subbands.iter().enumerate() {
        let x = coeffs.iter().map(|&v| v as i32).collect();
        let selected = choose_prediction(sb, x);
        k0s.push(seed_k0(selected.sum, coeffs.len()));
        predictors.push(selected.predictor);
        ltps.push(selected.ltp);
        stage.push(selected.values);
    }

    let mut out = Vec::new();
    out.push(VERSIONED_PAYLOAD_FLAG | CURRENT_PAYLOAD_VERSION);
    out.push(nsub as u8);
    for sb in 0..nsub {
        let predictor = predictors[sb];
        out.push(pack_mode(k0s[sb], predictor.order(), ltps[sb].is_some()));
        if let Predictor::Ar { coef, order } = predictor {
            out.extend(coef[..order].iter().map(|&a| a as i8 as u8));
        }
        if let Some(ltp) = ltps[sb] {
            out.extend_from_slice(&(ltp.lag as u16).to_le_bytes());
            out.extend(ltp.taps.iter().map(|&t| t as i8 as u8));
        }
    }

    let mut enc = BinEnc::new(SET_CTX * NUM_SETS);
    let mut prev_sb: Option<usize> = None;
    for sb in coding_order(nsub) {
        let mut values = std::mem::take(&mut stage[sb]);
        let parent = prev_sb.filter(|&p| p != 0).map(|p| stage[p].as_slice());
        let base = context_set(sb, values.len()) * SET_CTX;
        let limit = value_limit(ltps[sb].is_some());
        code_subband(
            &mut enc,
            base,
            &mut values,
            parent,
            predictors[sb],
            k0s[sb],
            limit,
        )
        .expect("encoding never fails");
        stage[sb] = values;
        prev_sb = Some(sb);
    }
    out.extend_from_slice(&enc.finish());
    out
}

/// Decode into per-subband Vecs given the known subband lengths.
pub(crate) fn decode_coeffs(
    payload: &[u8],
    lengths: &[usize],
) -> Result<Vec<Vec<i16>>, CModelError> {
    let Some(&first) = payload.first() else {
        return Err(CModelError::Truncated);
    };
    // The lengths come from an untrusted header: check before allocating.
    if lengths.iter().sum::<usize>() > payload.len().saturating_mul(MAX_COEFFS_PER_BYTE) {
        return Err(CModelError::Truncated);
    }
    if first & VERSIONED_PAYLOAD_FLAG == 0 {
        return decode_legacy(payload, lengths);
    }
    let version = first & !VERSIONED_PAYLOAD_FLAG;
    if version != CURRENT_PAYLOAD_VERSION {
        return Err(CModelError::UnsupportedVersion(version));
    }
    let nsub = *payload.get(1).ok_or(CModelError::Truncated)? as usize;
    if nsub != lengths.len() {
        return Err(CModelError::BadLength);
    }

    let mut pos = 2usize;
    let mut read = || -> Result<u8, CModelError> {
        let b = *payload.get(pos).ok_or(CModelError::Truncated)?;
        pos += 1;
        Ok(b)
    };
    let mut predictors = Vec::with_capacity(nsub);
    let mut k0s = Vec::with_capacity(nsub);
    let mut ltps: Vec<Option<Ltp>> = Vec::with_capacity(nsub);
    for (sb, &len) in lengths.iter().enumerate() {
        let (k0, order, has_ltp) = unpack_mode(read()?).ok_or(CModelError::Corrupt)?;
        if (order > 0 && !has_ar(sb, len)) || (has_ltp && !can_have_ltp(sb, len)) {
            return Err(CModelError::Corrupt);
        }
        k0s.push(k0);
        predictors.push(if sb == 0 {
            Predictor::Dpcm
        } else if order > 0 {
            let mut coef = [0i32; AR_MAX_ORDER];
            for c in coef[..order].iter_mut() {
                *c = read()? as i8 as i32;
            }
            Predictor::Ar { coef, order }
        } else {
            Predictor::None
        });
        ltps.push(if has_ltp {
            let lag = u16::from_le_bytes([read()?, read()?]) as usize;
            if !(LTP_MIN_LAG..=LTP_MAX_LAG).contains(&lag) {
                return Err(CModelError::Corrupt);
            }
            let mut taps = [0i32; 3];
            for t in taps.iter_mut() {
                *t = read()? as i8 as i32;
            }
            Some(Ltp { lag, taps })
        } else {
            None
        });
    }

    let mut dec = BinDec::new(SET_CTX * NUM_SETS, &payload[pos..])?;
    let mut stage: Vec<Vec<i32>> = lengths.iter().map(|&len| vec![0i32; len]).collect();
    let mut prev_sb: Option<usize> = None;
    for sb in coding_order(nsub) {
        let base = context_set(sb, lengths[sb]) * SET_CTX;
        let mut values = std::mem::take(&mut stage[sb]);
        let parent = prev_sb.filter(|&p| p != 0).map(|p| stage[p].as_slice());
        let limit = value_limit(ltps[sb].is_some());
        code_subband(
            &mut dec,
            base,
            &mut values,
            parent,
            predictors[sb],
            k0s[sb],
            limit,
        )?;
        stage[sb] = values;
        prev_sb = Some(sb);
    }

    // Undo the long-term stage and narrow to i16.
    // Each sample is range-checked as soon as it is rebuilt, so later
    // predictions only ever see in-range history.
    let mut out = Vec::with_capacity(nsub);
    for (mut x, ltp) in stage.into_iter().zip(ltps) {
        if let Some(ltp) = ltp {
            for i in 0..x.len() {
                let v = x[i] + ltp.predict(&x, i);
                x[i] = i16::try_from(v).map_err(|_| CModelError::Corrupt)? as i32;
            }
        }
        let col = x
            .into_iter()
            .map(|v| i16::try_from(v).map_err(|_| CModelError::Corrupt))
            .collect::<Result<Vec<i16>, _>>()?;
        out.push(col);
    }
    Ok(out)
}

/// Exclusive bound on a coded subband value: i16 coefficients, or long-term
/// residuals (which need two more bits).
fn value_limit(has_ltp: bool) -> i32 {
    if has_ltp { LTP_LIMIT } else { 1 << 15 }
}

// ---------------------------------------------------------------------------
// Legacy (untagged) model: decode only, kept for streams written by <= 0.3.
// ---------------------------------------------------------------------------

// Context layout per subband: [sig:2][sign:1][mag tree:1<<nbits].
struct LegacyLayout {
    off: Vec<usize>,
    total: usize,
}
fn legacy_layout(nbits: &[u32]) -> LegacyLayout {
    let mut off = Vec::with_capacity(nbits.len());
    let mut base = 0usize;
    for &b in nbits {
        off.push(base);
        base += 3 + (1usize << b);
    }
    LegacyLayout { off, total: base }
}

fn decode_legacy(payload: &[u8], lengths: &[usize]) -> Result<Vec<Vec<i16>>, CModelError> {
    let nsub = payload[0] as usize;
    if nsub != lengths.len() {
        return Err(CModelError::BadLength);
    }
    if payload.len() < 1 + nsub {
        return Err(CModelError::Truncated);
    }
    let nbits: Vec<u32> = payload[1..1 + nsub].iter().map(|&b| b as u32).collect();
    if nbits.iter().any(|&b| b > 16) {
        return Err(CModelError::BadLength);
    }
    let l = legacy_layout(&nbits);
    let mut dec = BinDec::new(l.total.max(1), &payload[1 + nsub..])?;
    let mut out: Vec<Vec<i16>> = Vec::with_capacity(nsub);
    for (sb, &b) in nbits.iter().enumerate() {
        let mut col = vec![0i16; lengths[sb]];
        let mut prev_sig = 0usize;
        for slot in col.iter_mut() {
            let sig = dec.bit(l.off[sb] + prev_sig)?;
            if sig == 1 {
                let neg = dec.bit(l.off[sb] + 2)?;
                let mut node = 1usize;
                let mut mag = 0u32;
                for _ in 0..b {
                    let bit = dec.bit(l.off[sb] + 3 + node)?;
                    mag = (mag << 1) | bit as u32;
                    node = (node << 1) | bit as usize;
                }
                let m = (mag + 1) as i32;
                *slot = (if neg == 1 { -m } else { m }) as i16;
            }
            prev_sig = sig as usize;
        }
        out.push(col);
    }
    Ok(out)
}

/// Legacy encoder, kept for compatibility tests and benchmarks.
#[cfg(test)]
pub(crate) fn encode_legacy(subbands: &[&[i16]]) -> Vec<u8> {
    let nbits: Vec<u32> = subbands
        .iter()
        .map(|sb| {
            let mx = sb.iter().map(|&v| (v as i32).abs()).max().unwrap_or(0);
            if mx <= 0 {
                1
            } else {
                (32 - (mx as u32).leading_zeros()).max(1)
            }
        })
        .collect();
    let l = legacy_layout(&nbits);
    let mut enc = BinEnc::new(l.total.max(1));
    for (sb, (coeffs, &b)) in subbands.iter().zip(&nbits).enumerate() {
        let mut prev_sig = 0usize;
        for &v in coeffs.iter() {
            let v = v as i32;
            let sig = (v != 0) as u8;
            enc.bit(l.off[sb] + prev_sig, sig);
            if sig == 1 {
                enc.bit(l.off[sb] + 2, (v < 0) as u8);
                let mag = v.unsigned_abs() - 1;
                let mut node = 1usize;
                for i in (0..b).rev() {
                    let bit = ((mag >> i) & 1) as u8;
                    enc.bit(l.off[sb] + 3 + node, bit);
                    node = (node << 1) | bit as usize;
                }
            }
            prev_sig = sig as usize;
        }
    }
    let rans = enc.finish();
    let mut out = Vec::with_capacity(1 + nbits.len() + rans.len());
    out.push(subbands.len() as u8);
    out.extend(nbits.iter().map(|&b| b as u8));
    out.extend_from_slice(&rans);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bypass_runs_match_individual_bits_across_refills() {
        let mut seed = 173;
        let mut bulk = BinEnc::new(1);
        let mut scalar = BinEnc::new(1);
        let mut expected = Vec::new();
        for n in (0..=MAX_EG_PREFIX).cycle().take(2000) {
            let value = lcg(&mut seed) & ((1 << n) - 1);
            expected.push((value, n));
            bulk.bypass_bits(value, n).unwrap();
            for bit in (0..n).rev() {
                scalar.bypass(((value >> bit) & 1) as u8);
            }
        }
        let bytes = scalar.finish();
        assert_eq!(bulk.finish(), bytes);
        let mut dec = BinDec::new(1, &bytes).unwrap();
        for (value, n) in expected {
            assert_eq!(dec.bypass_bits(0, n).unwrap(), value);
        }
    }

    #[test]
    fn length_cap_rejects_forged_lengths_but_not_the_densest_streams() {
        let zeros = vec![0i16; 1 << 21];
        let subbands: [&[i16]; 2] = [&zeros, &zeros];
        for encoded in [encode_coeffs(&subbands), encode_legacy(&subbands)] {
            assert!(decode_coeffs(&encoded, &[1 << 21; 2]).unwrap() == subbands);
            assert!(matches!(
                decode_coeffs(&encoded, &[1 << 30, 1 << 29]),
                Err(CModelError::Truncated)
            ));
        }
    }

    #[test]
    fn estimate_div_matches_integer_division() {
        for d in 1..MEAN_MAX_COUNT as u64 {
            let max = if d < MEAN_INIT_COUNT as u64 {
                16 * MAX_RESIDUAL
            } else {
                MAX_RESIDUAL
            };
            for q in [1, 2, 511, max - 1, max] {
                for n in [q * d - 1, q * d, q * d + 1] {
                    assert_eq!(estimate_div(n, d), n / d);
                }
            }
        }
    }

    fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed >> 8
    }

    fn round_trip(subbands: &[&[i16]]) -> Vec<u8> {
        let lengths: Vec<usize> = subbands.iter().map(|s| s.len()).collect();
        let encoded = encode_coeffs(subbands);
        assert_eq!(encoded[0], VERSIONED_PAYLOAD_FLAG | CURRENT_PAYLOAD_VERSION);
        let decoded = decode_coeffs(&encoded, &lengths).unwrap();
        assert_eq!(decoded, subbands);
        encoded
    }

    #[test]
    fn round_trips_extremes_and_all_predictors() {
        let approx = [i16::MAX, i16::MIN, 0, i16::MAX, -1, 1, i16::MIN];
        let alternating: Vec<i16> = (0..300)
            .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
            .collect();
        let ramp: Vec<i16> = (0..700)
            .map(|i| (i * 97 % 65_536 - 32_768) as i16)
            .collect();
        let short = [5, -3, 0, 0, 2];
        let empty: [i16; 0] = [];
        round_trip(&[&approx, &ramp, &alternating, &short, &empty]);
        round_trip(&[&empty]);
        round_trip(&[]);
    }

    #[test]
    fn round_trips_random_laplacian_like_subbands() {
        let mut seed = 7u32;
        for trial in 0..40 {
            let nsub = 1 + trial % 9;
            let data: Vec<Vec<i16>> = (0..nsub)
                .map(|sb| {
                    let len = (lcg(&mut seed) % 1200) as usize >> (sb % 4);
                    let scale = 1 + (lcg(&mut seed) % 3000) as i32;
                    (0..len)
                        .map(|_| {
                            let u = lcg(&mut seed) % 1000;
                            let mag = (scale as f64 * -((1000 - u) as f64 / 1000.0).ln()) as i32;
                            let v = if lcg(&mut seed) & 1 == 0 { mag } else { -mag };
                            v.clamp(i16::MIN as i32, i16::MAX as i32) as i16
                        })
                        .collect()
                })
                .collect();
            let refs: Vec<&[i16]> = data.iter().map(|v| v.as_slice()).collect();
            round_trip(&refs);
        }
    }

    #[test]
    fn legacy_payloads_remain_decodable() {
        let first = [0, 1, -1, 2, -7, i16::MIN, i16::MAX];
        let second = [0, 0, 3, 0, -4, 5];
        let subbands = [first.as_slice(), second.as_slice()];
        let encoded = encode_legacy(&subbands);
        assert_eq!(encoded[0] & VERSIONED_PAYLOAD_FLAG, 0);
        assert_eq!(decode_coeffs(&encoded, &[7, 6]).unwrap(), subbands);
    }

    #[test]
    fn header_carries_k0_and_ar_coefficients() {
        let approx = [10, 12, 14];
        let detail: Vec<i16> = (0..AR_MIN_LEN as i16)
            .map(|i| if i % 2 == 0 { 8 } else { -8 })
            .collect();
        let short = [1, -1];
        let encoded = round_trip(&[&approx, &detail, &short]);
        assert_eq!(encoded[1], 3);
        let mode = |b: u8| unpack_mode(b).unwrap();
        // approx: order 0, no LTP; long detail: order 1 with a1 ~ -1.0 in Q7.
        assert_eq!(mode(encoded[2]).1, 0);
        assert_eq!(
            mode(encoded[3]).1,
            1,
            "alternating signal should pick AR(1)"
        );
        assert!(!mode(encoded[3]).2, "too short for LTP");
        assert!(
            (encoded[4] as i8) < -100,
            "a1 should be close to -1.0 in Q7"
        );
        // short detail: order 0, k0 only.
        assert_eq!(mode(encoded[5]).1, 0);

        // A predictor on a subband too short to carry one is rejected.
        let mut forged = encoded.clone();
        let (k0, _, _) = mode(forged[5]);
        forged[5] = pack_mode(k0, 1, false);
        forged.insert(6, 0);
        assert!(matches!(
            decode_coeffs(&forged, &[3, AR_MIN_LEN, 2]),
            Err(CModelError::Corrupt)
        ));
    }

    #[test]
    fn mode_byte_packs_every_combination() {
        for k0 in 0..=MAX_K0 {
            for order in 0..=AR_MAX_ORDER {
                for ltp in [false, true] {
                    assert_eq!(
                        unpack_mode(pack_mode(k0, order, ltp)),
                        Some((k0, order, ltp))
                    );
                }
            }
        }
        assert_eq!(pack_mode(MAX_K0, AR_MAX_ORDER, true), 209);
        assert!((210..=255).all(|b| unpack_mode(b).is_none()));
    }

    #[test]
    fn picks_higher_order_for_resonant_subbands() {
        // x[i] = -0.7 x[i-1] - 0.5 x[i-2] + noise: AR(2) beats no prediction.
        let mut seed = 3u32;
        let mut x = vec![0i32; 2000];
        for i in 2..x.len() {
            let noise = (lcg(&mut seed) % 41) as i32 - 20;
            x[i] = (-0.7 * x[i - 1] as f64 - 0.5 * x[i - 2] as f64) as i32 + noise;
        }
        assert!(choose_ar(&x).0.order() >= 2);
        assert_eq!(choose_ar(&[3, -2, 7, 0, 1, -5, 2, 2, -1, 0]).0.order(), 0);
    }

    /// A noisy pulse train with period 37: the "beats" repeat, the noise does not.
    fn periodic(len: usize, seed: &mut u32, amp: i32) -> Vec<i16> {
        let beat: Vec<i32> = (0..37)
            .map(|k| ((k as f64 * 0.17).sin() * (37 - k) as f64 * amp as f64 / 37.0) as i32)
            .collect();
        (0..len)
            .map(|i| {
                let noise = (lcg(seed) % 9) as i32 - 4;
                (beat[i % 37] + noise).clamp(-32768, 32767) as i16
            })
            .collect()
    }

    #[test]
    fn long_term_predictor_finds_the_period_and_round_trips() {
        let mut seed = 11u32;
        let approx = [100, -50, 25];
        let beats = periodic(3000, &mut seed, 900);
        let noise: Vec<i16> = (0..500)
            .map(|_| (lcg(&mut seed) % 21) as i16 - 10)
            .collect();
        let x: Vec<i32> = beats.iter().map(|&v| v as i32).collect();
        let ltp = choose_prediction(1, x.clone())
            .ltp
            .expect("periodic subband should use LTP");
        assert_eq!(
            ltp.lag % 37,
            0,
            "lag {} should be a multiple of the period",
            ltp.lag
        );
        let noise_i32: Vec<i32> = noise.iter().map(|&v| v as i32).collect();
        assert_eq!(
            choose_prediction(2, noise_i32).ltp,
            None,
            "white noise has no period"
        );

        let encoded = round_trip(&[&approx, &beats, &noise]);
        let ltp_flags: Vec<bool> = mode_bytes(&encoded, &[3, 3000, 500])
            .iter()
            .map(|m| m.2)
            .collect();
        assert_eq!(
            ltp_flags,
            [false, true, false],
            "only subband 1 carries LTP"
        );
        // The long-term stage must shrink the subband's estimated size.
        let after = cost_after_ar(1, &ltp.residuals(&x)) + LTP_SIDE_BITS;
        assert!(after < 0.8 * cost_after_ar(1, &x), "{after}");
    }

    #[test]
    fn long_term_extremes_round_trip() {
        // Full-scale square wave with period 50 drives the LTP residual and
        // the AR stage to their widest ranges.
        let mut seed = 5u32;
        let wave: Vec<i16> = (0..4000)
            .map(|i| {
                let base = if (i / 25) % 2 == 0 {
                    i16::MAX
                } else {
                    i16::MIN
                };
                if lcg(&mut seed) % 50 == 0 {
                    -base.saturating_add(1)
                } else {
                    base
                }
            })
            .collect();
        let approx = [i16::MIN, i16::MAX];
        round_trip(&[&approx, &wave]);
        let x: Vec<i32> = wave.iter().map(|&v| v as i32).collect();
        assert!(choose_prediction(1, x).ltp.is_some());
    }

    #[test]
    fn rejects_forged_long_term_headers() {
        let mut seed = 17u32;
        let approx = [1, 2, 3];
        let beats = periodic(1000, &mut seed, 400);
        let short = [1, -1, 0];
        let lengths = [3, 1000, 3];
        let encoded = round_trip(&[&approx, &beats, &short]);
        let modes = mode_bytes(&encoded, &lengths);
        assert!(modes[1].2, "periodic subband should carry LTP");

        // LTP flag on the approximation or on a too-short subband.
        for sb in [0usize, 2] {
            let mut forged = encoded.clone();
            let pos = mode_offsets(&encoded, &lengths)[sb];
            let (k0, order, _) = modes[sb];
            forged[pos] = pack_mode(k0, order, true);
            forged.splice(pos + 1 + order..pos + 1 + order, [10, 0, 1, 1, 1]);
            assert!(
                matches!(decode_coeffs(&forged, &lengths), Err(CModelError::Corrupt)),
                "LTP accepted on subband {sb}"
            );
        }
        // Mode bytes no encoder writes.
        let mut forged = encoded.clone();
        forged[2] = 210;
        assert!(matches!(
            decode_coeffs(&forged, &lengths),
            Err(CModelError::Corrupt)
        ));
        // Lag outside the allowed range: subband 1's lag follows its mode
        // byte and AR coefficients.
        let lag_at = mode_offsets(&encoded, &lengths)[1] + 1 + modes[1].1;
        for bad in [0u16, 2, (LTP_MAX_LAG + 1) as u16] {
            let mut forged = encoded.clone();
            forged[lag_at..lag_at + 2].copy_from_slice(&bad.to_le_bytes());
            assert!(
                matches!(decode_coeffs(&forged, &lengths), Err(CModelError::Corrupt)),
                "lag {bad} accepted"
            );
        }
    }

    /// Byte offset of each subband's mode byte in a version-1 payload.
    fn mode_offsets(encoded: &[u8], lengths: &[usize]) -> Vec<usize> {
        let mut pos = 2;
        let mut out = vec![];
        for _ in lengths {
            out.push(pos);
            let (_, order, ltp) = unpack_mode(encoded[pos]).unwrap();
            pos += 1 + order + if ltp { 5 } else { 0 };
        }
        out
    }

    fn mode_bytes(encoded: &[u8], lengths: &[usize]) -> Vec<(u8, usize, bool)> {
        mode_offsets(encoded, lengths)
            .into_iter()
            .map(|p| unpack_mode(encoded[p]).unwrap())
            .collect()
    }

    #[test]
    fn fft_autocorrelation_matches_direct_sum() {
        let mut seed = 23u32;
        let x: Vec<i32> = (0..3000)
            .map(|_| (lcg(&mut seed) % 2001) as i32 - 1000)
            .collect();
        let fast = autocorrelation(&x, 500);
        for lag in [0usize, 1, 37, 499, 500] {
            let direct: f64 = (lag..x.len())
                .map(|i| x[i] as f64 * x[i - lag] as f64)
                .sum();
            assert!(
                (fast[lag] - direct).abs() <= 1e-6 * direct.abs().max(1.0),
                "lag {lag}"
            );
        }
    }

    #[test]
    fn rejects_bad_versions_lengths_and_truncation() {
        let unknown = VERSIONED_PAYLOAD_FLAG | (CURRENT_PAYLOAD_VERSION + 1);
        assert!(matches!(
            decode_coeffs(&[unknown, 0], &[]),
            Err(CModelError::UnsupportedVersion(_))
        ));
        assert!(matches!(
            decode_coeffs(&[VERSIONED_PAYLOAD_FLAG | CURRENT_PAYLOAD_VERSION], &[]),
            Err(CModelError::Truncated)
        ));
        let data: Vec<i16> = (0..500).map(|i| ((i * 37) % 200 - 100) as i16).collect();
        let encoded = encode_coeffs(&[&data[..10], &data]);
        assert!(matches!(
            decode_coeffs(&encoded, &[10]),
            Err(CModelError::BadLength)
        ));
        for cut in [3, 8, encoded.len() / 2] {
            assert!(decode_coeffs(&encoded[..cut], &[10, 500]).is_err());
        }
    }

    #[test]
    fn garbage_never_panics() {
        let mut seed = 99u32;
        for _ in 0..2000 {
            let len = (lcg(&mut seed) % 64) as usize;
            let mut bytes: Vec<u8> = (0..len).map(|_| lcg(&mut seed) as u8).collect();
            if let Some(b) = bytes.first_mut() {
                *b = VERSIONED_PAYLOAD_FLAG | CURRENT_PAYLOAD_VERSION;
            }
            if bytes.len() > 1 {
                bytes[1] = 3;
            }
            let _ = decode_coeffs(&bytes, &[8, 100, 50]);
        }
    }
}
