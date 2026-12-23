/*
 * // Copyright (c) Radzivon Bartoshyk 2/2026. All rights reserved.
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
use std::fmt;
use std::fmt::Display;

pub(crate) const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
pub(crate) const STATE_LO: u32 = 1 << 16;
pub(crate) const P_INIT: u16 = 2048;
const RATE: u32 = 4;

const MAX_COEFF: usize = 1 << 28; // 268M coeffs

fn pick_ctx_bits(len: usize) -> u32 {
    if len < 1 << 13 { 3 } else { 8 }
}

#[inline(always)]
pub(crate) fn update(p: &mut u16, bit: u8) {
    // Each step removes at most 1/16 of the distance to an endpoint.
    // Starting strictly between the endpoints therefore needs no clamp.
    *p = if bit == 0 {
        *p + ((PROB_SCALE as u16 - *p) >> RATE)
    } else {
        *p - (*p >> RATE)
    };
}

const SHIFT: u32 = u32::BITS + PROB_BITS;
static RECIP: [u64; PROB_SCALE as usize] = {
    let mut table = [0; PROB_SCALE as usize];
    let mut f = 1;
    while f < table.len() {
        table[f] = (1u64 << SHIFT).div_ceil(f as u64);
        f += 1;
    }
    table
};

#[inline(always)]
pub(crate) fn enc_put(x: &mut u32, record: u16, rev: &mut Vec<u8>) {
    let p0 = record as u32 & (PROB_SCALE - 1);
    let (freq, start) = if record >> PROB_BITS == 0 {
        (p0, 0)
    } else {
        (PROB_SCALE - p0, p0)
    };
    // One 16-bit emission brings any u32 below even the smallest threshold.
    let upper = ((STATE_LO >> PROB_BITS) << 16) * freq;
    if *x >= upper {
        rev.extend_from_slice(&(*x as u16).to_be_bytes());
        *x >>= 16;
    }
    // Rounding the reciprocal up adds < 2^-12 to x/freq, less than
    // 1/freq, so the integer quotient is exact. After renormalization
    // x/freq < 2^20, hence the unshifted product also fits in u64.
    let q = ((*x as u64 * RECIP[freq as usize]) >> SHIFT) as u32;
    *x += q * (PROB_SCALE - freq) + start;
}

fn encode_plane(data: &[u8], ctx_bits: u32) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let nctx = 1usize << ctx_bits;
    let shift = 8 - ctx_bits;
    let mut model = vec![[P_INIT; 256]; nctx];
    let mut recs = Vec::with_capacity(data.len());
    let mut prev = 0usize;
    for &byte in data {
        let tree = &mut model[prev >> shift];
        // A leading 1 followed by the bits already coded identifies the
        // current node. Each index can be read directly from the byte.
        let path = 0x100 | byte as usize;
        let mut records = [0u16; 8];
        for i in (0..8).rev() {
            let bit = (byte >> i) & 1;
            let idx = path >> (i + 1);
            records[i] = tree[idx] | ((bit as u16) << PROB_BITS);
            update(&mut tree[idx], bit);
        }
        recs.push(records);
        prev = byte as usize;
    }
    let mut x = STATE_LO;
    let mut rev = Vec::with_capacity(data.len());
    for records in recs.iter().rev() {
        // Bits are already stored least significant first, in coding order.
        for &record in records {
            enc_put(&mut x, record, &mut rev);
        }
    }
    rev.push((x >> 24) as u8);
    rev.push((x >> 16) as u8);
    rev.push((x >> 8) as u8);
    rev.push(x as u8);
    rev.reverse();
    rev
}

fn decode_plane(payload: &[u8], n: usize, ctx_bits: u32) -> Result<Vec<u8>, AransError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if payload.len() < 4 {
        return Err(AransError::Truncated);
    }
    let mut pp = 0usize;
    let mut x = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    pp += 4;
    let mask = PROB_SCALE - 1;
    let nctx = 1usize << ctx_bits;
    let shift = 8 - ctx_bits;
    let mut model = vec![[P_INIT; 256]; nctx];

    let mut out = Vec::new();
    out.try_reserve(n).map_err(|_| AransError::BadLength)?;

    let mut prev = 0usize;
    for _ in 0..n {
        let tree = &mut model[prev >> shift];
        let mut node = 1usize;
        for _ in 0..8 {
            let p0 = tree[node] as u32;
            let slot = x & mask;
            let (bit, f, s) = if slot < p0 {
                (0u8, p0, 0)
            } else {
                (1u8, PROB_SCALE - p0, p0)
            };
            x = f * (x >> PROB_BITS) + slot - s;
            while x < STATE_LO {
                // need two bytes for a 16-bit renorm chunk
                if pp + 2 > payload.len() {
                    return Err(AransError::Truncated);
                }
                let lo = payload[pp] as u32;
                let hi = payload[pp + 1] as u32;
                pp += 2;
                x = (x << 16) | (lo | (hi << 8));
            }
            update(&mut tree[node], bit);
            node = (node << 1) | bit as usize;
        }
        out.push(node as u8);
        prev = node & 0xFF;
    }
    Ok(out)
}

fn wv(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn rv(b: &[u8], p: &mut usize) -> Result<u64, AransError> {
    let mut v = 0u64;
    let mut s = 0u32;
    loop {
        if *p >= b.len() {
            return Err(AransError::Truncated);
        }
        let c = b[*p];
        *p += 1;
        v |= ((c & 0x7F) as u64) << s;
        if c & 0x80 == 0 {
            break;
        }
        s += 7;
        if s >= 64 {
            return Err(AransError::BadLength); // varint too long / would overflow
        }
    }
    Ok(v)
}

#[derive(Debug)]
pub(crate) enum AransError {
    /// Stream ended before a declared field/payload was fully read.
    Truncated,
    /// A declared length or context value is inconsistent or implausibly large.
    BadLength,
}

impl Display for AransError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AransError::Truncated => f.write_str("Stream truncated"),
            AransError::BadLength => f.write_str("Inconsistent or oversized length in stream"),
        }
    }
}
impl std::error::Error for AransError {}

/// Drop-in replacement for `lzrans::encode` on the i16 coefficient byte stream.
pub(crate) fn encode_stream(data: &[u8]) -> Vec<u8> {
    if data.len() <= 5 {
        return data.to_vec();
    }
    let ncoeff = data.len() / 2;
    let (lo, hi): (Vec<_>, Vec<_>) = data.as_chunks::<2>().0.iter().map(|c| (c[0], c[1])).unzip();
    let ctx = pick_ctx_bits(ncoeff);
    let elo = encode_plane(&lo, ctx);
    let ehi = encode_plane(&hi, ctx);
    let mut out = Vec::with_capacity(elo.len() + ehi.len() + 16);
    out.push((data.len() & 1) as u8); // parity flag: odd trailing byte present?
    out.push(ctx as u8);
    wv(ncoeff as u64, &mut out);
    wv(elo.len() as u64, &mut out);
    out.extend_from_slice(&elo);
    out.extend_from_slice(&ehi);
    if data.len() & 1 == 1 {
        out.push(data[data.len() - 1]); // odd tail byte verbatim
    }
    out
}

pub(crate) fn decode_stream(stream: &[u8]) -> Result<Vec<u8>, AransError> {
    // Mirror encode: empty -> empty, and the <=5 byte verbatim passthrough.
    if stream.is_empty() {
        return Ok(Vec::new());
    }
    if stream.len() <= 5 {
        return Ok(stream.to_vec());
    }

    let mut p = 0usize;
    let odd = stream[p] & 1;
    p += 1;
    let ctx = stream[p] as u32;
    p += 1;
    if ctx > 8 {
        return Err(AransError::BadLength); // ctx_bits must be 0..=8
    }

    let ncoeff = rv(stream, &mut p)? as usize;
    if ncoeff > MAX_COEFF {
        return Err(AransError::BadLength);
    }
    let elo_len = rv(stream, &mut p)? as usize;

    // Layout: [ p .. p+elo_len ) = lo plane, [ .. len-tail ) = hi plane, [last] = odd tail.
    let tail = (odd == 1) as usize;
    let elo_end = p.checked_add(elo_len).ok_or(AransError::BadLength)?;
    let hi_end = stream
        .len()
        .checked_sub(tail)
        .ok_or(AransError::Truncated)?;
    if elo_end > hi_end {
        return Err(AransError::Truncated);
    }

    let lo = decode_plane(&stream[p..elo_end], ncoeff, ctx)?;
    let hi = decode_plane(&stream[elo_end..hi_end], ncoeff, ctx)?;
    if lo.len() != ncoeff || hi.len() != ncoeff {
        return Err(AransError::BadLength);
    }

    let total = ncoeff
        .checked_mul(2)
        .and_then(|v| v.checked_add(tail))
        .ok_or(AransError::BadLength)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| AransError::BadLength)?;
    out.resize(total, 0);
    for ((dst, lo), hi) in out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(lo[..ncoeff].iter())
        .zip(hi[..ncoeff].iter())
    {
        dst[0] = *lo;
        dst[1] = *hi;
    }
    if odd == 1 {
        out[total - 1] = stream[stream.len() - 1];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_encoder_matches_division_at_flush_and_quotient_boundaries() {
        for p0 in 1..PROB_SCALE {
            for bit in 0..=1 {
                let record = (p0 | (bit << PROB_BITS)) as u16;
                let (freq, start) = if bit == 0 {
                    (p0, 0)
                } else {
                    (PROB_SCALE - p0, p0)
                };
                let upper = ((STATE_LO >> PROB_BITS) << 16) * freq;
                for state in [
                    STATE_LO,
                    upper - freq - 1,
                    upper - freq,
                    upper - 1,
                    upper,
                    upper + 1,
                    u32::MAX,
                ] {
                    let mut actual = state;
                    let mut bytes = Vec::new();
                    enc_put(&mut actual, record, &mut bytes);
                    let mut x = state;
                    if x >= upper {
                        assert_eq!(bytes, (x as u16).to_be_bytes());
                        x >>= 16;
                    } else {
                        assert!(bytes.is_empty());
                    }
                    assert_eq!(actual, (x / freq) * PROB_SCALE + x % freq + start);
                }
            }
        }
    }
}
