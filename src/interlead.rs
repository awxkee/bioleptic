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
//! Inter-lead prediction (container transform 1).
//!
//! Leads of one recording see the same heart from different angles, so a
//! lead's quantized wavelet subband is largely a linear combination of the
//! same subband of leads coded before it. For channel `c` and subband `s`
//! the encoder picks up to [`MAX_REFS`] earlier channels and Q10 weights; the
//! channel is then coded as the wrap-around residual
//!
//! ```text
//! r[i] = wrap16(x[i] - ((sum_k w_k * ref_k[i] + 512) >> 10))
//! ```
//!
//! which the decoder inverts exactly once the referenced channels are
//! decoded. Prediction acts on the quantized integers, so it is lossless: the
//! reconstruction is the same as with independent coding.
//!
//! Transform data covers channels `1..n` in order, and within each channel
//! its subbands in storage order: first every reference count (0..=3) as
//! 2-bit fields, four per byte from the low bits up, then for every
//! reference in the same order `[ref channel:u8][weight:i16 LE]`.

use crate::cmodel;

/// Most reference channels one subband may use.
pub(crate) const MAX_REFS: usize = 3;
const WEIGHT_SHIFT: u32 = 10;
/// Side information of one reference: channel byte + i16 weight.
const REF_SIDE_BITS: f64 = 24.0;
/// Subbands shorter than this are never predicted.
const MIN_LEN: usize = 8;
/// Candidates per greedy round whose coded size is estimated; the rest are
/// ranked out by least-squares residual energy.
const SHORTLIST: usize = 2;

/// One reference: earlier channel index and its Q10 weight.
pub(crate) type Ref = (u8, i16);
/// References of every subband of every channel: `table[channel][subband]`.
pub(crate) type RefTable = Vec<Vec<Vec<Ref>>>;

#[derive(Debug, PartialEq)]
pub(crate) struct BadTransformData;

fn predicted(refs: &[Ref], sources: &[&[i16]], i: usize) -> i64 {
    let acc: i64 = refs
        .iter()
        .zip(sources)
        .map(|(&(_, w), src)| w as i64 * src[i] as i64)
        .sum();
    (acc + (1 << (WEIGHT_SHIFT - 1))) >> WEIGHT_SHIFT
}

/// Residual of `x` against `refs`, whose subbands are `sources` (same order).
pub(crate) fn forward(x: &[i16], refs: &[Ref], sources: &[&[i16]]) -> Vec<i16> {
    if refs.is_empty() {
        return x.to_vec();
    }
    (0..x.len())
        .map(|i| (x[i] as i64 - predicted(refs, sources, i)) as i16)
        .collect()
}

/// Inverse of [`forward`], in place.
pub(crate) fn inverse(r: &mut [i16], refs: &[Ref], sources: &[&[i16]]) {
    if refs.is_empty() {
        return;
    }
    for (i, v) in r.iter_mut().enumerate() {
        *v = (*v as i64 + predicted(refs, sources, i)) as i16;
    }
}

/// Solves the `d x d` normal equations `a w = b` (small, regularized).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let d = b.len();
    for (p, row) in a.iter_mut().enumerate() {
        row[p] += 1e-6 + 1e-9 * row[p];
    }
    for i in 0..d {
        for j in i + 1..d {
            let f = a[j][i] / a[i][i];
            for k in i..d {
                a[j][k] -= f * a[i][k];
            }
            b[j] -= f * b[i];
        }
    }
    let mut w = vec![0.0; d];
    for i in (0..d).rev() {
        let mut acc = b[i];
        for k in i + 1..d {
            acc -= a[i][k] * w[k];
        }
        w[i] = acc / a[i][i];
    }
    w
}

/// Encoder: greedy forward selection of references for subband `sb` of a
/// channel whose candidate references are `cands` (earlier channels' same
/// subband, indexed by channel). Each step adds the reference whose
/// least-squares fit gives the smallest estimated coded size; it stops when
/// no candidate pays for its side information.
fn choose_subband(sb: usize, x: &[i16], cands: &[&[i16]]) -> Vec<Ref> {
    let n = x.len();
    let mut chosen: Vec<Ref> = Vec::new();
    if n < MIN_LEN || cands.is_empty() {
        return chosen;
    }
    // Gram matrix of candidates and their correlations with x, computed once.
    let m = cands.len();
    let mut gram = vec![vec![0.0f64; m]; m];
    let mut corr = vec![0.0f64; m];
    for p in 0..m {
        corr[p] = cands[p]
            .iter()
            .zip(x)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        for q in p..m {
            let g: f64 = cands[p]
                .iter()
                .zip(cands[q])
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            gram[p][q] = g;
            gram[q][p] = g;
        }
    }

    let energy: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let fit = |set: &[usize]| -> (Vec<f64>, f64) {
        let a: Vec<Vec<f64>> = set
            .iter()
            .map(|&p| set.iter().map(|&q| gram[p][q]).collect())
            .collect();
        let b: Vec<f64> = set.iter().map(|&p| corr[p]).collect();
        let w = solve(a, b.clone());
        // Least-squares residual energy: |x|^2 - b.w
        let explained: f64 = b.iter().zip(&w).map(|(b, w)| b * w).sum();
        (w, energy - explained)
    };

    let mut best_cost = cmodel::estimate_subband_bits(sb, x);
    for _ in 0..MAX_REFS.min(m) {
        let mut ranked: Vec<(f64, Vec<usize>, Vec<f64>)> = (0..m)
            .filter(|&r| !chosen.iter().any(|&(c, _)| c as usize == r))
            .map(|r| {
                let set: Vec<usize> = chosen.iter().map(|&(c, _)| c as usize).chain([r]).collect();
                let (w, e) = fit(&set);
                (if e.is_finite() { e } else { f64::INFINITY }, set, w)
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut round: Option<(f64, Vec<Ref>)> = None;
        for (_, set, w) in ranked.into_iter().take(SHORTLIST) {
            let refs: Vec<Ref> = set
                .iter()
                .zip(&w)
                .map(|(&c, &wf)| {
                    let q = if wf.is_finite() {
                        (wf * (1 << WEIGHT_SHIFT) as f64)
                            .round()
                            .clamp(i16::MIN as f64, i16::MAX as f64) as i16
                    } else {
                        0
                    };
                    (c as u8, q)
                })
                .collect();
            let sources: Vec<&[i16]> = refs.iter().map(|&(c, _)| cands[c as usize]).collect();
            let residual = forward(x, &refs, &sources);
            let cost =
                cmodel::estimate_subband_bits(sb, &residual) + REF_SIDE_BITS * refs.len() as f64;
            if round.as_ref().is_none_or(|(c, _)| cost < *c) {
                round = Some((cost, refs));
            }
        }
        match round {
            Some((cost, refs)) if cost < best_cost => {
                best_cost = cost;
                chosen = refs;
            }
            _ => break,
        }
    }
    chosen
}

/// Encoder: reference table for all channels (`channels[c][sb]`, equal
/// geometry). Channel 0 and channels beyond what a `u8` reference can name
/// still get entries; their candidates are limited to channels `0..256`.
pub(crate) fn choose(channels: &[Vec<Vec<i16>>]) -> RefTable {
    let nsub = channels.first().map_or(0, |c| c.len());
    channels
        .iter()
        .enumerate()
        .map(|(c, subbands)| {
            (0..nsub)
                .map(|sb| {
                    let cands: Vec<&[i16]> = channels[..c.min(256)]
                        .iter()
                        .map(|ch| ch[sb].as_slice())
                        .collect();
                    choose_subband(sb, &subbands[sb], &cands)
                })
                .collect()
        })
        .collect()
}

/// True when no subband of any channel uses a reference.
pub(crate) fn is_identity(table: &RefTable) -> bool {
    table.iter().flatten().all(|refs| refs.is_empty())
}

pub(crate) fn serialize(table: &RefTable) -> Vec<u8> {
    let all: Vec<&Vec<Ref>> = table.iter().skip(1).flatten().collect();
    let mut out = vec![0u8; all.len().div_ceil(4)];
    for (k, refs) in all.iter().enumerate() {
        out[k / 4] |= (refs.len() as u8) << (2 * (k % 4));
    }
    for &(c, w) in all.iter().copied().flatten() {
        out.push(c);
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Size in bytes of `refs` in the transform data, excluding its count field.
pub(crate) fn side_bytes(refs: &[Ref]) -> usize {
    3 * refs.len()
}

/// Decoder: parses transform data for `n` channels of `nsub` subbands each.
/// The data must be consumed exactly; references must name earlier channels.
pub(crate) fn parse(data: &[u8], n: usize, nsub: usize) -> Result<RefTable, BadTransformData> {
    let fields = n
        .saturating_sub(1)
        .checked_mul(nsub)
        .ok_or(BadTransformData)?;
    let count_bytes = fields.div_ceil(4);
    let counts = data.get(..count_bytes).ok_or(BadTransformData)?;
    // Unused high fields of the last count byte must be zero.
    if fields % 4 != 0 && counts[count_bytes - 1] >> (2 * (fields % 4)) != 0 {
        return Err(BadTransformData);
    }
    let (refs_data, rest) = data[count_bytes..].as_chunks::<3>();
    if !rest.is_empty() {
        return Err(BadTransformData);
    }
    let mut refs_data = refs_data.iter();
    let mut table = Vec::with_capacity(n.min(data.len() + 1));
    if n > 0 {
        table.push(vec![Vec::new(); nsub]);
    }
    let mut k = 0usize;
    for c in 1..n {
        let mut channel = Vec::with_capacity(nsub);
        for _ in 0..nsub {
            let count = ((counts[k / 4] >> (2 * (k % 4))) & 3) as usize;
            k += 1;
            let mut refs = Vec::with_capacity(count);
            for _ in 0..count {
                let r = refs_data.next().ok_or(BadTransformData)?;
                if r[0] as usize >= c {
                    return Err(BadTransformData);
                }
                refs.push((r[0], i16::from_le_bytes([r[1], r[2]])));
            }
            channel.push(refs);
        }
        table.push(channel);
    }
    if refs_data.next().is_some() {
        return Err(BadTransformData);
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed >> 8
    }

    #[test]
    fn forward_inverse_is_lossless_even_when_wrapping() {
        let mut seed = 1u32;
        let a: Vec<i16> = (0..500).map(|_| lcg(&mut seed) as i16).collect();
        let b: Vec<i16> = (0..500).map(|_| lcg(&mut seed) as i16).collect();
        let x: Vec<i16> = (0..500)
            .map(|i| [i16::MIN, i16::MAX, 0, lcg(&mut seed) as i16][i % 4])
            .collect();
        for refs in [
            vec![(0u8, i16::MAX), (1, i16::MIN)],
            vec![(1, 1024)],
            vec![(0, -7), (1, 3), (0, 12000)],
        ] {
            let sources: Vec<&[i16]> = refs
                .iter()
                .map(|&(r, _)| if r == 0 { a.as_slice() } else { b.as_slice() })
                .collect();
            let mut r = forward(&x, &refs, &sources);
            inverse(&mut r, &refs, &sources);
            assert_eq!(r, x);
        }
    }

    #[test]
    fn picks_references_for_linear_combinations_only() {
        let mut seed = 7u32;
        let a: Vec<i16> = (0..400)
            .map(|_| (lcg(&mut seed) % 2001) as i16 - 1000)
            .collect();
        let b: Vec<i16> = (0..400)
            .map(|_| (lcg(&mut seed) % 2001) as i16 - 1000)
            .collect();
        // x = b - a (like lead III = II - I) plus small noise.
        let x: Vec<i16> = (0..400)
            .map(|i| b[i] - a[i] + (lcg(&mut seed) % 5) as i16 - 2)
            .collect();
        let noise: Vec<i16> = (0..400)
            .map(|_| (lcg(&mut seed) % 2001) as i16 - 1000)
            .collect();
        let refs = choose_subband(1, &x, &[&a, &b]);
        let mut picked: Vec<u8> = refs.iter().map(|r| r.0).collect();
        picked.sort();
        assert_eq!(picked, [0, 1]);
        for &(r, w) in &refs {
            let expected = if r == 0 { -1024 } else { 1024 };
            assert!((w as i32 - expected).abs() < 16, "weight {w} for ref {r}");
        }
        assert!(choose_subband(1, &noise, &[&a, &b]).is_empty());
        // Too short to be worth predicting.
        assert!(choose_subband(1, &x[..MIN_LEN - 1], &[&a[..MIN_LEN - 1]]).is_empty());
    }

    #[test]
    fn transform_data_round_trips_and_rejects_malformed_input() {
        let table: RefTable = vec![
            vec![vec![]; 3],
            vec![vec![(0, 5)], vec![], vec![(0, -1024)]],
            vec![
                vec![(1, 7), (0, -3)],
                vec![(0, i16::MAX), (1, i16::MIN), (0, 1)],
                vec![],
            ],
        ];
        let data = serialize(&table);
        assert_eq!(data.len(), 2 + 3 * 7, "6 counts in 2 bytes, 7 refs");
        assert_eq!(parse(&data, 3, 3), Ok(table));
        assert_eq!(parse(&[], 1, 3), Ok(vec![vec![vec![]; 3]]));

        // Truncated, trailing byte, partial reference.
        assert!(parse(&data[..data.len() - 3], 3, 3).is_err());
        let mut longer = data.clone();
        longer.extend_from_slice(&[0, 0, 0]);
        assert!(parse(&longer, 3, 3).is_err());
        assert!(parse(&data[..data.len() - 1], 3, 3).is_err());
        // Reference to the channel itself or a later one.
        let mut forged = data.clone();
        forged[2] = 1; // channel 1's first reference -> channel 1
        assert!(parse(&forged, 3, 3).is_err());
        // Non-zero padding bits after the last count field.
        let mut forged = data.clone();
        forged[1] |= 0b0100_0000;
        assert!(parse(&forged, 3, 3).is_err());
        // Wrong geometry for the same bytes.
        assert!(parse(&data, 3, 4).is_err());
    }
}
