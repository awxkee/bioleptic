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
use crate::decompressor::dwt_worker;
use crate::header::EntropyCoder;
use crate::mla::fmla;
use crate::multichannel::{ChannelCore, ChannelMeta, compress_multi_with, decompress_multi_with};
use crate::{BiolepticError, BiolepticHeader, CompressionMethod, DataType, arans, cmodel};
use flate2::Compression;
use flate2::write::DeflateEncoder;
use osclet::MultiLevelDwtRef;
use std::io::Write;

/// Dead zone applied to quantized detail coefficients: values whose magnitude
/// is below a threshold (set by the scale, times the level's factor) become 0.
///
/// The dead zone trades accuracy for size at a fixed multiplier, but at equal
/// PRD it costs about 4-16% more bytes on ECG/PPG than a finer step without
/// it, so the default applies none. `Medium`/`High` act as a crude denoiser.
#[derive(Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash, Debug, Default)]
pub enum CutoffLevel {
    /// No dead zone: plain rounding (the default).
    #[default]
    Low,
    /// Threshold of 3x the scale's base value (S8-S9: 3, S10-S11: 6, S12: 9).
    Medium,
    /// Threshold of 7x the scale's base value (S8-S9: 7, S10-S11: 14, S12: 21).
    High,
}

#[derive(Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
#[derive(Default)]
pub enum QuantizationScale {
    S6 = 6,
    S7 = 7,
    S8 = 8,
    S9 = 9,
    /// Default: multiplier 1024, near-lossless (PRDN ~0.1-0.3% on ECG/PPG).
    #[default]
    S10 = 10,
    S11 = 11,
    S12 = 12,
}

impl QuantizationScale {
    /// Returns the scale as a raw `u8` shift amount.
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns the multiplier applied to DWT coefficients: `1 << scale`.
    pub fn multiplier(self) -> f32 {
        (1u32 << self.as_u8()) as f32
    }
}

impl TryFrom<u8> for QuantizationScale {
    type Error = BiolepticError;

    fn try_from(value: u8) -> Result<Self, BiolepticError> {
        match value {
            6 => Ok(Self::S6),
            7 => Ok(Self::S7),
            8 => Ok(Self::S8),
            9 => Ok(Self::S9),
            10 => Ok(Self::S10),
            11 => Ok(Self::S11),
            12 => Ok(Self::S12),
            _ => Err(BiolepticError::InvalidQuantizationScale(value)),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct CompressionOptions {
    pub method: CompressionMethod,
    pub scale: QuantizationScale,
    pub cutoff_level: CutoffLevel,
    pub entropy_coder: Option<EntropyCoder>,
    /// Explicit quantization multiplier applied to DWT coefficients. When
    /// `None`, the power-of-two `scale.multiplier()` is used. Setting this lets
    /// you hit a precise PRD target instead of being pinned to the
    /// power-of-two grid. Larger = finer = lower PRD, more bits.
    pub quant_multiplier: Option<f32>,
}

impl Default for CompressionOptions {
    fn default() -> Self {
        CompressionOptions {
            method: CompressionMethod::Cdf97,
            scale: QuantizationScale::S10,
            cutoff_level: CutoffLevel::default(),
            entropy_coder: None,
            quant_multiplier: None,
        }
    }
}

impl CompressionOptions {
    pub fn from_method(method: CompressionMethod) -> Self {
        CompressionOptions {
            method,
            ..Default::default()
        }
    }

    /// Sets the wavelet transform.
    #[must_use]
    pub fn with_method(mut self, method: CompressionMethod) -> Self {
        self.method = method;
        self
    }

    /// Sets the quantization scale (multiplier `1 << scale`, unless an explicit
    /// multiplier is set; also sets the base threshold of `Medium`/`High` cutoff).
    #[must_use]
    pub fn with_scale(mut self, scale: QuantizationScale) -> Self {
        self.scale = scale;
        self
    }

    /// Sets the detail-coefficient cutoff level.
    #[must_use]
    pub fn with_cutoff_level(mut self, cutoff_level: CutoffLevel) -> Self {
        self.cutoff_level = cutoff_level;
        self
    }

    /// Pins the payload entropy coder to a specific choice.
    #[must_use]
    pub fn with_entropy_coder(mut self, entropy_coder: EntropyCoder) -> Self {
        self.entropy_coder = Some(entropy_coder);
        self
    }

    /// Lets the compressor pick the entropy coder automatically (the default).
    #[must_use]
    pub fn with_auto_entropy_coder(mut self) -> Self {
        self.entropy_coder = None;
        self
    }

    /// Sets an explicit quantization multiplier, overriding `scale`'s power of
    /// two. With the default `CutoffLevel::Low` this is a pure uniform
    /// quantizer.
    #[must_use]
    pub fn with_multiplier(mut self, multiplier: f32) -> Self {
        self.quant_multiplier = Some(multiplier);
        self
    }
}

fn threshold(scale: QuantizationScale, cutoff_level: CutoffLevel) -> u16 {
    let factor = match cutoff_level {
        CutoffLevel::Low => return 0,
        CutoffLevel::Medium => 3,
        CutoffLevel::High => 7,
    };
    factor
        * match scale {
            QuantizationScale::S6 => 0,
            QuantizationScale::S7 => 0,
            QuantizationScale::S8 => 1,
            QuantizationScale::S9 => 1,
            QuantizationScale::S10 => 2,
            QuantizationScale::S11 => 2,
            QuantizationScale::S12 => 3,
        }
}

#[inline]
fn quantize(x: f32, multiplier: f32, cutoff: u16) -> i16 {
    let q = (x * multiplier)
        .round()
        .min(i16::MAX as f32)
        .max(i16::MIN as f32) as i16;
    if q.unsigned_abs() < cutoff { 0 } else { q }
}

fn compute_max_levels(signal_len: usize, filter_length: usize) -> usize {
    if signal_len < filter_length {
        return 1;
    }
    // floor(log2(signal_len / filter_length))
    let ratio = signal_len / filter_length;
    let max = usize::BITS as usize - ratio.leading_zeros() as usize - 1;
    max.clamp(1, 8)
}

/// Selects the number of DWT levels for a signal length + method. Shared by the
/// single-channel and multi-channel paths so they always agree (equal-length
/// channels therefore decompose to identical subband geometry).
pub(crate) fn pick_levels(signal_len: usize, method: CompressionMethod) -> usize {
    if signal_len < 20 {
        1
    } else if signal_len < 40 {
        2
    } else if signal_len < 60 {
        3
    } else if signal_len < 80 {
        4
    } else {
        let dwt_worker = dwt_worker(method);
        compute_max_levels(signal_len, dwt_worker.filter_length())
    }
}

/// One channel after transform + quantization, before entropy coding.
pub(crate) struct QuantizedChannel {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub quant_multiplier: f32,
    pub scale: u8,
    pub entropy_coder: EntropyCoder,
    /// Quantized subbands in storage order: [approximation, detail0..L-1].
    pub subbands: Vec<Vec<i16>>,
}

/// Entropy-codes quantized subbands (storage order) with `entropy_coder`.
pub(crate) fn entropy_encode(
    subbands: &[Vec<i16>],
    entropy_coder: EntropyCoder,
) -> Result<Vec<u8>, BiolepticError> {
    Ok(match entropy_coder {
        EntropyCoder::Cmodel => {
            let refs: Vec<&[i16]> = subbands.iter().map(|s| s.as_slice()).collect();
            cmodel::encode_coeffs(&refs)
        }
        EntropyCoder::Deflate | EntropyCoder::Arans => {
            // Legacy: concatenate to one i16 stream, then byte-code.
            let total: usize = subbands.iter().map(|s| s.len()).sum();
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(total * 2)
                .map_err(|_| BiolepticError::OutOfMemoryError(total * 2))?;
            for v in subbands.iter().flatten() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            match entropy_coder {
                EntropyCoder::Deflate => {
                    let mut e = DeflateEncoder::new(Vec::new(), Compression::default());
                    e.write_all(&bytes)
                        .map_err(|x| BiolepticError::UnderlyingCompressorError(x.to_string()))?;
                    e.finish()
                        .map_err(|x| BiolepticError::UnderlyingCompressorError(x.to_string()))?
                }
                EntropyCoder::Arans => arans::encode_stream(&bytes),
                EntropyCoder::Cmodel => unreachable!(),
            }
        }
    })
}

/// Normalize, transform and quantize one channel, given a precomputed `level`.
pub(crate) fn quantize_core(
    data: &[f32],
    options: CompressionOptions,
    level: usize,
) -> Result<QuantizedChannel, BiolepticError> {
    let t = transform_core(data, options, level)?;
    let multiplier = options
        .quant_multiplier
        .unwrap_or_else(|| options.scale.multiplier());
    Ok(quantize_transformed(&t, multiplier, options))
}

/// One channel after normalization and the forward DWT, before quantization.
pub(crate) struct TransformedChannel {
    min: f32,
    max: f32,
    mean: f32,
    /// DWT coefficients in storage order: [approximation, detail0..L-1].
    subbands: Vec<Vec<f32>>,
}

/// Replacement applied to non-finite samples: `NaN` and `-inf` become `0.0`,
/// `+inf` becomes `1.0`.
#[inline]
fn sanitize(src: f32) -> f32 {
    if src.is_finite() {
        src
    } else if src.is_nan() || src.is_sign_negative() {
        0.
    } else {
        1.
    }
}

fn quantize_transformed(
    t: &TransformedChannel,
    multiplier: f32,
    options: CompressionOptions,
) -> QuantizedChannel {
    let cutoff = threshold(options.scale, options.cutoff_level);
    let subbands = t
        .subbands
        .iter()
        .enumerate()
        .map(|(i, sb)| {
            let cut = if i == 0 { 0 } else { cutoff };
            sb.iter().map(|&x| quantize(x, multiplier, cut)).collect()
        })
        .collect();
    QuantizedChannel {
        min: t.min,
        max: t.max,
        mean: t.mean,
        quant_multiplier: multiplier,
        scale: options.scale.as_u8(),
        entropy_coder: options.entropy_coder.unwrap_or(EntropyCoder::Cmodel),
        subbands,
    }
}

/// Normalize (non-finite substitution, range, mean) and run the forward DWT.
pub(crate) fn transform_core(
    data: &[f32],
    options: CompressionOptions,
    level: usize,
) -> Result<TransformedChannel, BiolepticError> {
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut working_data = vec![0.; data.len()];
    for (dst, &src) in working_data.iter_mut().zip(data.iter()) {
        let val = sanitize(src);
        v_min = val.min(v_min);
        v_max = val.max(v_max);
        *dst = val;
    }
    let mut v_sum = 0.;
    let range = v_max - v_min;
    let mut v_mean = 0.;
    if range > 1e-5 {
        let range_scale = 1. / range;
        let diff = v_min;
        for dst in working_data.iter_mut() {
            let q = (*dst - diff) * range_scale;
            v_sum += q;
            *dst = q;
        }
        v_mean = v_sum / data.len() as f32;
        for dst in working_data.iter_mut() {
            *dst -= v_mean;
        }
    } else {
        working_data.fill(0.);
    }

    let dwt_worker = dwt_worker(options.method);

    if working_data.len() < dwt_worker.filter_length() {
        let target_len = dwt_worker.filter_length();
        let current_len = working_data.len();
        let needed = target_len - current_len;
        // Wrap-extend: mirror the existing samples cyclically to avoid
        // zero-padding artifacts at the filter boundary.
        let extension = (0..needed)
            .map(|i| working_data[i % current_len])
            .collect::<Vec<f32>>();
        working_data.extend_from_slice(&extension);
    }

    let dwt = dwt_worker
        .multi_dwt(&working_data, level)
        .map_err(|x| BiolepticError::UnderlyingDwtError(x.to_string()))?;

    let mut levels = dwt.levels;
    let mut subbands = Vec::with_capacity(1 + levels.len());
    let last = levels.last_mut().ok_or_else(|| {
        BiolepticError::UnderlyingDwtError(
            "Internal DWT returned zero levels, what shouldn't happen".to_string(),
        )
    })?;
    subbands.push(std::mem::take(&mut last.approximations));
    subbands.extend(levels.into_iter().map(|l| l.details));

    Ok(TransformedChannel {
        min: v_min,
        max: v_max,
        mean: v_mean,
        subbands,
    })
}

/// PRD with the mean removed (PRDN), in percent; non-finite samples of
/// `orig` are compared as the encoder substitutes them.
#[cfg(test)]
fn prdn(orig: &[f32], rec: &[f32]) -> f64 {
    let n = orig.len() as f64;
    let mean = orig.iter().map(|&x| sanitize(x) as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in orig.iter().zip(rec) {
        let x = sanitize(x) as f64;
        num += (x - y as f64).powi(2);
        den += (x - mean).powi(2);
    }
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt() * 100.0
    }
}

/// The coarsest quantization multiplier whose reconstruction PRDN is
/// `<= target_prd`. Quantization is the only lossy step, so each candidate
/// is checked by quantizing and inverse-transforming, without entropy
/// coding: a doubling scan brackets the answer, then bisection on the log
/// multiplier narrows it to about 0.02%.
pub(crate) fn find_multiplier(
    data: &[f32],
    t: &TransformedChannel,
    target_prd: f64,
    options: CompressionOptions,
    level: usize,
) -> Result<f32, BiolepticError> {
    // Only the numerator varies with the trial multiplier.
    let clean: Vec<f64> = data.iter().map(|&x| sanitize(x) as f64).collect();
    let mean = clean.iter().sum::<f64>() / clean.len() as f64;
    let den = clean.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    let worker = dwt_worker(options.method);
    let cutoff = threshold(options.scale, options.cutoff_level);
    let mut bands: Vec<Vec<f32>> = t.subbands.iter().map(|b| vec![0.; b.len()]).collect();
    let mut meets = |m: f32| -> Result<bool, BiolepticError> {
        // Fuse quantization, cutoff and dequantization in reusable storage.
        let inv = 1.0 / m;
        for (i, (band, src)) in bands.iter_mut().zip(&t.subbands).enumerate() {
            let cut = if i == 0 { 0 } else { cutoff };
            for (y, &x) in band.iter_mut().zip(src) {
                *y = quantize(x, m, cut) as f32 * inv;
            }
        }
        let rec = worker
            .multi_idwt(&MultiLevelDwtRef {
                approximations: &bands[0],
                details: bands[1..=level].iter().map(Vec::as_slice).collect(),
            })
            .map_err(|e| BiolepticError::UnderlyingDwtError(e.to_string()))?;
        if den == 0.0 {
            return Ok(0.0 <= target_prd);
        }
        let range = t.max - t.min;
        let mut num = 0.0;
        for (&x, &v) in clean.iter().zip(&rec) {
            let y = fmla(v + t.mean, range, t.min);
            num += (x - y as f64).powi(2);
        }
        // The decoder pads any missing tail with zero after denormalizing.
        for &x in clean.iter().skip(rec.len()) {
            num += x * x;
        }
        Ok((num / den).sqrt() * 100.0 <= target_prd)
    };
    // Multipliers 2^0 .. 2^20; past that every coefficient saturates i16.
    let mut passing = None;
    for k in 0..=20 {
        let m = (1u32 << k) as f32;
        if meets(m)? {
            passing = Some(k);
            break;
        }
    }
    let k = passing.ok_or_else(|| {
        BiolepticError::UnsupportedCompressorConfiguration(format!(
            "could not meet PRD target {target_prd}% at any quantization multiplier"
        ))
    })?;
    if k == 0 {
        return Ok(1.0);
    }
    let (mut fail, mut pass) = ((k - 1) as f32, k as f32); // log2 bounds
    for _ in 0..12 {
        let mid = 0.5 * (fail + pass);
        if meets(mid.exp2())? {
            pass = mid;
        } else {
            fail = mid;
        }
    }
    Ok(pass.exp2())
}

fn check_input_length(len: usize) -> Result<(), BiolepticError> {
    if len == 0 {
        return Err(BiolepticError::UnsupportedCompressorConfiguration(
            "Can't compress empty data".to_string(),
        ));
    }
    if len > i32::MAX as usize {
        return Err(BiolepticError::UnsupportedCompressorConfiguration(format!(
            "Can't compress data bigger than {}, but data was {}",
            i32::MAX,
            len
        )));
    }
    Ok(())
}

/// Compresses a slice of `f32` samples into a single-channel Bioleptic stream.
///
/// Non-finite values (`NaN`, `±inf`) are substituted before processing:
/// `NaN` and `-inf` become `0.0`, `+inf` becomes `1.0`. The signal is then
/// mean-centered and range-normalized, transformed with a multi-level DWT,
/// quantized to `i16`, thresholded, and entropy-coded.
pub fn compress(data: &[f32], options: CompressionOptions) -> Result<Vec<u8>, BiolepticError> {
    check_input_length(data.len())?;

    let level = pick_levels(data.len(), options.method);
    let q = quantize_core(data, options, level)?;
    encode_single(q, data.len(), options, level)
}

fn encode_single(
    q: QuantizedChannel,
    len: usize,
    options: CompressionOptions,
    level: usize,
) -> Result<Vec<u8>, BiolepticError> {
    let payload = entropy_encode(&q.subbands, q.entropy_coder)?;
    let header = BiolepticHeader::new(
        DataType::Float32,
        options.method,
        level as u8,
        options.scale,
        len as u32,
        q.min,
        q.max,
        q.mean,
        payload.len() as u32,
        q.entropy_coder,
        q.quant_multiplier,
    )
    .to_bytes();
    let mut bytes = Vec::with_capacity(header.len() + payload.len());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

/// Compresses at the coarsest multiplier whose reconstruction PRD is `<= target_prd`.
///
/// PRD here is mean-removed (PRDN), in percent. The multiplier is searched
/// on the quantized reconstruction directly (no trial entropy coding), so the
/// result is at most ~0.02% finer than necessary and only one encode runs.
/// `options.quant_multiplier` is ignored.
///
/// A `Medium`/`High` cutoff level also zeroes small detail coefficients,
/// which at equal PRD costs about 4-16% more bytes on ECG/PPG.
pub fn compress_to_prd(
    data: &[f32],
    target_prd: f64,
    options: CompressionOptions,
) -> Result<Vec<u8>, BiolepticError> {
    check_input_length(data.len())?;
    let level = pick_levels(data.len(), options.method);
    let t = transform_core(data, options, level)?;
    let multiplier = find_multiplier(data, &t, target_prd, options, level)?;
    let q = quantize_transformed(&t, multiplier, options);
    encode_single(q, data.len(), options, level)
}

/// Per-channel codec for the multichannel container.
struct BiolepticCore {
    options: CompressionOptions,
    /// Per-channel quantization multipliers; `None` uses `options` for all.
    multipliers: Option<Vec<f32>>,
}

impl ChannelCore for BiolepticCore {
    type Err = BiolepticError;

    fn quantize(
        &self,
        channel: usize,
        data: &[f32],
        _method: [u8; 4],
        levels: u8,
    ) -> Result<(ChannelMeta, Vec<Vec<i16>>), BiolepticError> {
        let options = match &self.multipliers {
            Some(m) => self.options.with_multiplier(m[channel]),
            None => self.options,
        };
        let q = quantize_core(data, options, levels as usize)?;
        let meta = ChannelMeta {
            min: q.min,
            max: q.max,
            mean: q.mean,
            quant_multiplier: q.quant_multiplier,
            scale: q.scale,
            entropy_coder: q.entropy_coder.into(),
            compressed_size: 0, // container fills this from the payload length
        };
        Ok((meta, q.subbands))
    }

    fn encode_subbands(
        &self,
        meta: &ChannelMeta,
        subbands: &[Vec<i16>],
    ) -> Result<Vec<u8>, BiolepticError> {
        entropy_encode(subbands, EntropyCoder::try_from(meta.entropy_coder)?)
    }

    fn decode_subbands(
        &self,
        meta: &ChannelMeta,
        payload: &[u8],
        method: [u8; 4],
        levels: u8,
        signal_length: u32,
    ) -> Result<Vec<Vec<i16>>, BiolepticError> {
        let method = CompressionMethod::try_from(u32::from_le_bytes(method))?;
        crate::decompressor::check_scale(meta.scale)?;
        let lengths =
            crate::decompressor::subband_lengths(method, levels as usize, signal_length as usize)?;
        crate::decompressor::entropy_decode(
            payload,
            EntropyCoder::try_from(meta.entropy_coder)?,
            &lengths,
        )
    }

    fn reconstruct(
        &self,
        meta: &ChannelMeta,
        subbands: &[Vec<i16>],
        method: [u8; 4],
        levels: u8,
        signal_length: u32,
    ) -> Result<Vec<f32>, BiolepticError> {
        let method = CompressionMethod::try_from(u32::from_le_bytes(method))?;
        crate::decompressor::reconstruct(
            subbands,
            method,
            levels as usize,
            signal_length as usize,
            meta.min,
            meta.max,
            meta.mean,
            meta.quant_multiplier,
        )
    }
}

/// Compresses several equal-length channels into one `BILX` container.
///
/// All channels must share the same length and use one quantization
/// multiplier; see [`compress_multi_to_prd`] for per-channel multipliers.
pub fn compress_multi(
    channels: &[&[f32]],
    options: CompressionOptions,
) -> Result<Vec<u8>, BiolepticError> {
    compress_multi_inner(channels, options, None)
}

/// Compresses equal-length channels into one `BILX` container so that every
/// channel's PRD (mean-removed, percent) is `<= target_prd`. Each channel
/// gets the coarsest quantization multiplier that meets the target, as
/// [`compress_to_prd`] finds for one channel, unless sharing the finest of
/// those multipliers across all channels gives a smaller container.
/// `options.quant_multiplier` is ignored.
pub fn compress_multi_to_prd(
    channels: &[&[f32]],
    target_prd: f64,
    options: CompressionOptions,
) -> Result<Vec<u8>, BiolepticError> {
    check_multi_input(channels)?;
    let level = pick_levels(channels[0].len(), options.method);
    let multipliers = channels
        .iter()
        .map(|c| {
            let t = transform_core(c, options, level)?;
            find_multiplier(c, &t, target_prd, options, level)
        })
        .collect::<Result<Vec<f32>, BiolepticError>>()?;
    let per_lead = compress_multi_inner(channels, options, Some(multipliers.clone()))?;
    // Inter-lead prediction carries a reference lead's quantization noise
    // into the leads it predicts, so mismatched steps can cost more than
    // they save. The finest per-lead multiplier, shared by all leads, meets
    // every target too; keep whichever container is smaller.
    let finest = multipliers.iter().copied().fold(0.0f32, f32::max);
    if multipliers.iter().all(|&m| m == finest) {
        return Ok(per_lead);
    }
    let shared = compress_multi_inner(channels, options.with_multiplier(finest), None)?;
    Ok(if shared.len() < per_lead.len() {
        shared
    } else {
        per_lead
    })
}

fn check_multi_input(channels: &[&[f32]]) -> Result<(), BiolepticError> {
    if channels.is_empty() {
        return Err(BiolepticError::UnsupportedCompressorConfiguration(
            "Need at least one channel".to_string(),
        ));
    }
    let len = channels[0].len();
    if len == 0 {
        return Err(BiolepticError::UnsupportedCompressorConfiguration(
            "Can't compress empty channels".to_string(),
        ));
    }
    check_input_length(len)?;
    if channels.len() > u16::MAX as usize {
        return Err(BiolepticError::UnsupportedCompressorConfiguration(format!(
            "At most {} channels are supported, got {}",
            u16::MAX,
            channels.len()
        )));
    }
    if let Some((i, c)) = channels.iter().enumerate().find(|(_, c)| c.len() != len) {
        return Err(BiolepticError::UnsupportedCompressorConfiguration(format!(
            "channel {i} length {} != shared length {len}",
            c.len()
        )));
    }
    Ok(())
}

fn compress_multi_inner(
    channels: &[&[f32]],
    options: CompressionOptions,
    multipliers: Option<Vec<f32>>,
) -> Result<Vec<u8>, BiolepticError> {
    check_multi_input(channels)?;
    let levels = pick_levels(channels[0].len(), options.method) as u8;
    let method_tag: u32 = options.method.into();
    let core = BiolepticCore {
        options,
        multipliers,
    };

    // data_type byte: 0 == f32 (the only supported type today).
    compress_multi_with(&core, channels, method_tag.to_le_bytes(), levels, 0)
        .map_err(|e| BiolepticError::UnsupportedCompressorConfiguration(e.to_string()))
}

/// Decompresses a `BILX` multi-channel container into one `Vec<f32>` per channel.
///
/// A single-channel `BILP` stream is read as a container of one channel, so
/// one reader handles both formats.
pub fn decompress_multi(bytes: &[u8]) -> Result<Vec<Vec<f32>>, BiolepticError> {
    if bytes.starts_with(&crate::BIOLEPTIC_MAGIC) {
        return Ok(vec![crate::decompress(bytes)?]);
    }
    let core = BiolepticCore {
        options: CompressionOptions::default(),
        multipliers: None,
    };
    decompress_multi_with(&core, bytes)
        .map_err(|e| BiolepticError::DecompressionError(e.to_string()))
}

/// Decompresses one channel of a `BILX` multi-channel container.
///
/// Other channels are not reconstructed. Channel 0 is decoded on its own;
/// a later channel coded with inter-lead prediction also needs the earlier
/// channels it is predicted from entropy-decoded, so it may cost up to a
/// full entropy decode of the channels before it. The result is the same as
/// that channel's entry in [`decompress_multi`].
///
/// A single-channel `BILP` stream is read as a container of one channel:
/// index 0 decodes it, any other index is an error.
pub fn decompress_channel(bytes: &[u8], index: usize) -> Result<Vec<f32>, BiolepticError> {
    if bytes.starts_with(&crate::BIOLEPTIC_MAGIC) {
        if index != 0 {
            return Err(BiolepticError::DecompressionError(format!(
                "channel {index} requested, single-channel stream has 1"
            )));
        }
        return crate::decompress(bytes);
    }
    let core = BiolepticCore {
        options: CompressionOptions::default(),
        multipliers: None,
    };
    crate::multichannel::decompress_channel_with(&core, bytes, index)
        .map_err(|e| BiolepticError::DecompressionError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompressor::decompress;

    /// Generates a synthetic PPG-like signal.
    /// Models the systolic peak, dicrotic notch, and diastolic peak.
    pub(crate) fn generate_ppg(samples: usize, sample_rate: f32, heart_rate_bpm: f32) -> Vec<f32> {
        let rr_interval = 60.0 / heart_rate_bpm;
        let mut signal = vec![0.0f32; samples];

        for i in 0..samples {
            let t = i as f32 / sample_rate;
            let phase = (t / rr_interval).fract();

            // systolic rise — fast gaussian peak at ~25% of cycle
            let systolic = 1.0 * gaussian(phase, 0.25, 0.06);

            // dicrotic notch — small dip at ~45% of cycle
            let notch = -0.08 * gaussian(phase, 0.45, 0.02);

            // diastolic peak — smaller secondary bump at ~55% of cycle
            let diastolic = 0.15 * gaussian(phase, 0.55, 0.04);

            // slow baseline variation simulating respiration (~0.3 Hz)
            let baseline = 0.03 * (2.0 * std::f32::consts::PI * 0.3 * t).sin();

            // noise
            let noise = 0.005 * pseudo_noise(i);

            signal[i] = (systolic + notch + diastolic + baseline + noise) * 3500.0;
        }

        signal
    }

    #[inline]
    fn gaussian(x: f32, mean: f32, std: f32) -> f32 {
        (-(x - mean).powi(2) / (2.0 * std.powi(2))).exp()
    }

    /// Deterministic pseudo-noise via LCG, avoids rand dependency
    #[inline]
    fn pseudo_noise(i: usize) -> f32 {
        let x = (i as u32).wrapping_mul(1664525).wrapping_add(1013904223);
        // map to [-1, 1]
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    pub(crate) fn prd(original: &[f32], reconstructed: &[f32]) -> f64 {
        assert_eq!(original.len(), reconstructed.len());
        let n = original.len() as f64;

        // mean of original
        let mean = original.iter().map(|&x| x as f64).sum::<f64>() / n;

        // numerator: squared error
        let num = original
            .iter()
            .zip(reconstructed.iter())
            .map(|(&x, &y)| {
                let diff = x as f64 - y as f64;
                diff * diff
            })
            .sum::<f64>();

        // denominator: signal energy around mean
        let den = original
            .iter()
            .map(|&x| {
                let centered = x as f64 - mean;
                centered * centered
            })
            .sum::<f64>();

        if den == 0.0 {
            return 0.0;
        }

        (num / den).sqrt() * 100.0
    }

    #[test]
    fn test_coding() {
        let r_means = generate_ppg(500000, 120., 90.);
        let raw_bytes = r_means.len() * size_of::<f32>();
        for coder in [
            EntropyCoder::Deflate,
            EntropyCoder::Arans,
            EntropyCoder::Cmodel,
        ] {
            let encoded = compress(
                &r_means,
                CompressionOptions::from_method(CompressionMethod::Cdf97)
                    .with_entropy_coder(coder)
                    .with_multiplier(1500.),
            )
            .unwrap();
            let compressed_bytes = encoded.len();
            let decompressed = decompress(&encoded).unwrap();
            let cr = raw_bytes as f32 / compressed_bytes as f32;
            let prd_val = prd(&r_means, &decompressed);
            assert!(prd_val < 0.5, "got PRD {prd_val}");
            println!(
                "n={:5}  raw={:8}  compressed={:8}  cr={:6.2}:1  PRD={:.4}%",
                r_means.len(),
                raw_bytes,
                compressed_bytes,
                cr,
                prd_val
            );
        }
    }

    #[test]
    fn test_coding_small() {
        for coder in [
            EntropyCoder::Deflate,
            EntropyCoder::Arans,
            EntropyCoder::Cmodel,
        ] {
            let r_means = [1., 2., 3., 4., 5., 6.];
            let raw_bytes = r_means.len() * size_of::<f32>();
            let encoded = compress(
                &r_means,
                CompressionOptions::from_method(CompressionMethod::Cdf53).with_entropy_coder(coder),
            )
            .unwrap();
            let compressed_bytes = encoded.len();
            let decompressed = decompress(&encoded).unwrap();
            assert_eq!(decompressed.len(), r_means.len());
            let cr = raw_bytes as f32 / compressed_bytes as f32;
            let prd_val = prd(&r_means, &decompressed);
            assert!(prd_val < 0.5, "got PRD {prd_val}");
            println!(
                "n={:5}  raw={:8}  compressed={:8}  cr={:6.2}:1  PRD={:.4}%",
                r_means.len(),
                raw_bytes,
                compressed_bytes,
                cr,
                prd_val
            );
        }
    }

    #[test]
    fn test_compress_to_prd() {
        let sig = generate_ppg(20000, 120., 90.);
        let encoded = compress_to_prd(
            &sig,
            0.31,
            CompressionOptions::from_method(CompressionMethod::Cdf97)
                .with_scale(QuantizationScale::S7)
                .with_entropy_coder(EntropyCoder::Cmodel),
        )
        .unwrap();
        let decoded = decompress(&encoded).unwrap();
        let p = prd(&sig, &decoded);
        println!("compress_to_prd(0.31) -> PRD={p:.4}%");
        assert!(p <= 0.31 + 1e-6, "target missed: PRD {p}");
    }

    #[test]
    fn test_multichannel_roundtrip() {
        // Two correlated leads + one independent; equal length.
        let a = generate_ppg(7999, 120., 90.);
        let b: Vec<f32> = a.iter().map(|&x| x * 0.8 + 100.0).collect();
        let c = generate_ppg(7999, 120., 75.);
        let channels: Vec<&[f32]> = vec![&a, &b, &c];

        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
            .with_scale(QuantizationScale::S7)
            .with_multiplier(472.0)
            .with_entropy_coder(EntropyCoder::Cmodel);

        let encoded = compress_multi(&channels, opts).unwrap();
        let decoded = decompress_multi(&encoded).unwrap();
        assert_eq!(decoded.len(), 3);
        for (orig, rec) in channels.iter().zip(decoded.iter()) {
            assert_eq!(orig.len(), rec.len());
            let p = prd(orig, rec);
            assert!(p < 1.0, "channel PRD {p}");
        }

        // Each channel must match its own single-channel encode/decode bit-for-bit
        // in reconstruction (proves the core split didn't change the math).
        for ch in &channels {
            let single = decompress(&compress(ch, opts).unwrap()).unwrap();
            let multi_idx = channels.iter().position(|c| c == ch).unwrap();
            assert_eq!(single, decoded[multi_idx]);
        }
    }

    /// Synthetic 12-lead-like recording: leads derived from two "heart
    /// vectors" the way limb and augmented leads are, plus per-lead noise.
    fn derived_leads(len: usize) -> Vec<Vec<f32>> {
        let a = generate_ppg(len, 500., 72.);
        let b: Vec<f32> = generate_ppg(len + 37, 500., 72.)[37..].to_vec();
        let mut seed = 99u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) % 1000) as f32 * 2e-6 - 1e-3
        };
        let mixes: [(f32, f32); 6] = [
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-0.5, -0.5),
            (1.0, -0.5),
            (-0.5, 1.0),
        ];
        mixes
            .iter()
            .map(|&(p, q)| (0..len).map(|i| p * a[i] + q * b[i] + noise()).collect())
            .collect()
    }

    #[test]
    fn test_multichannel_interlead_is_lossless_and_smaller() {
        let leads = derived_leads(6000);
        let channels: Vec<&[f32]> = leads.iter().map(|c| c.as_slice()).collect();
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
            .with_multiplier(512.0)
            .with_entropy_coder(EntropyCoder::Cmodel);
        let encoded = compress_multi(&channels, opts).unwrap();
        assert_eq!(
            encoded[17], 1,
            "derived leads should use inter-lead prediction"
        );

        // Same reconstruction as coding each channel on its own.
        let decoded = decompress_multi(&encoded).unwrap();
        let mut independent = 28 + 24 * channels.len();
        for (ch, rec) in channels.iter().zip(&decoded) {
            let single = compress(ch, opts).unwrap();
            independent += single.len() - crate::BIOLEPTIC_HEADER_SIZE;
            assert_eq!(&decompress(&single).unwrap(), rec);
        }
        assert!(
            (encoded.len() as f64) < 0.85 * independent as f64,
            "{} vs {independent}",
            encoded.len()
        );

        // The other coders share the transform and stay lossless too.
        for coder in [EntropyCoder::Arans, EntropyCoder::Deflate] {
            let opts = opts.with_entropy_coder(coder);
            let decoded = decompress_multi(&compress_multi(&channels, opts).unwrap()).unwrap();
            for (ch, rec) in channels.iter().zip(&decoded) {
                assert_eq!(&decompress(&compress(ch, opts).unwrap()).unwrap(), rec);
            }
        }
    }

    #[test]
    fn test_decompress_channel_matches_multi() {
        let leads = derived_leads(3000);
        let channels: Vec<&[f32]> = leads.iter().map(|c| c.as_slice()).collect();
        for coder in [EntropyCoder::Cmodel, EntropyCoder::Arans] {
            let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
                .with_multiplier(512.0)
                .with_entropy_coder(coder);
            let encoded = compress_multi(&channels, opts).unwrap();
            if coder == EntropyCoder::Cmodel {
                assert_eq!(encoded[17], 1, "exercise inter-lead references");
            }
            let all = decompress_multi(&encoded).unwrap();
            for (i, expected) in all.iter().enumerate() {
                assert_eq!(&decompress_channel(&encoded, i).unwrap(), expected);
            }
            assert!(decompress_channel(&encoded, channels.len()).is_err());
        }

        // A one-channel container, and a BILX stream given to `decompress`.
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97).with_multiplier(512.0);
        let one = compress_multi(&channels[..1], opts).unwrap();
        assert_eq!(
            decompress_channel(&one, 0).unwrap(),
            decompress(&compress(channels[0], opts).unwrap()).unwrap()
        );
        let err = decompress(&one).unwrap_err().to_string();
        assert!(err.contains("decompress_multi"), "{err}");
    }

    #[test]
    fn test_multi_readers_accept_single_channel_streams() {
        let signal = generate_ppg(4000, 120., 80.);
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97).with_multiplier(512.0);
        let single = compress(&signal, opts).unwrap();
        let expected = decompress(&single).unwrap();
        assert_eq!(decompress_multi(&single).unwrap(), vec![expected.clone()]);
        assert_eq!(decompress_channel(&single, 0).unwrap(), expected);
        assert!(decompress_channel(&single, 1).is_err());
        // A broken BILP stream still fails rather than panicking.
        assert!(decompress_multi(&single[..crate::BIOLEPTIC_HEADER_SIZE - 1]).is_err());
    }

    #[test]
    fn test_multichannel_corruption_never_panics() {
        let leads = derived_leads(1200);
        let channels: Vec<&[f32]> = leads.iter().map(|c| c.as_slice()).collect();
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
            .with_multiplier(512.0)
            .with_entropy_coder(EntropyCoder::Cmodel);
        let encoded = compress_multi(&channels, opts).unwrap();
        assert_eq!(encoded[17], 1);
        let table_len = u16::from_le_bytes([encoded[20], encoded[21]]) as usize;
        assert!(table_len > 0);

        // Every byte of the header and transform data, flipped one bit at a time.
        for pos in 0..28 + table_len {
            for bit in 0..8 {
                let mut forged = encoded.clone();
                forged[pos] ^= 1 << bit;
                let _ = decompress_multi(&forged);
            }
        }
        // Unknown transform ids are rejected.
        let mut forged = encoded.clone();
        forged[17] = 2;
        assert!(decompress_multi(&forged).is_err());
        // Dropping the transform makes the payloads residuals: still decodes
        // (it is a valid layout) or errors, but never panics.
        let mut forged = encoded.clone();
        forged[17] = 0;
        let _ = decompress_multi(&forged);
        // Truncations.
        for cut in [0, 10, 28, 28 + table_len / 2, encoded.len() - 1] {
            assert!(decompress_multi(&encoded[..cut]).is_err());
        }
    }

    #[test]
    fn test_multichannel_independent_leads_skip_the_transform() {
        let a = generate_ppg(4000, 120., 90.);
        let mut seed = 5u32;
        let b: Vec<f32> = (0..4000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        let encoded = compress_multi(
            &[&a, &b],
            CompressionOptions::from_method(CompressionMethod::Cdf97)
                .with_entropy_coder(EntropyCoder::Cmodel),
        )
        .unwrap();
        assert_eq!(encoded[17], 0);
        assert_eq!(u16::from_le_bytes([encoded[20], encoded[21]]), 0);
        assert_eq!(decompress_multi(&encoded).unwrap().len(), 2);
    }

    #[test]
    fn test_signals_shorter_than_the_filter_round_trip() {
        for method in [
            CompressionMethod::Cdf53,
            CompressionMethod::Cdf97,
            CompressionMethod::Db4,
            CompressionMethod::Sym4,
        ] {
            for coder in [
                EntropyCoder::Cmodel,
                EntropyCoder::Arans,
                EntropyCoder::Deflate,
            ] {
                for len in 1..24 {
                    let sig: Vec<f32> = (0..len)
                        .map(|i| (i as f32 * 0.7).sin() + 0.1 * i as f32)
                        .collect();
                    let opts = CompressionOptions::from_method(method)
                        .with_entropy_coder(coder)
                        .with_multiplier(4096.0);
                    let rec = decompress(&compress(&sig, opts).unwrap()).unwrap();
                    let err = sig
                        .iter()
                        .zip(&rec)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        err < 0.01,
                        "{method:?} {coder:?} len {len}: max error {err}"
                    );
                    // Constant short channels, alone and as a container.
                    let flat = vec![-24673.0f32; len];
                    let multi = compress_multi(&[&flat, &sig], opts).unwrap();
                    let dec = decompress_multi(&multi).unwrap();
                    assert_eq!(dec[0], decompress(&compress(&flat, opts).unwrap()).unwrap());
                }
            }
        }
    }

    fn prdn(orig: &[f32], rec: &[f32]) -> f64 {
        super::prdn(orig, rec)
    }

    fn multiplier_of(encoded: &[u8]) -> f32 {
        BiolepticHeader::from_bytes(encoded)
            .unwrap()
            .quant_multiplier()
    }

    #[test]
    fn prd_trials_match_the_framed_codec_at_the_target_boundary() {
        let mut data = generate_ppg(1001, 125., 70.);
        data[3] = f32::NAN;
        for method in [
            CompressionMethod::Cdf97,
            CompressionMethod::Cdf53,
            CompressionMethod::Db4,
            CompressionMethod::Sym4,
        ] {
            for cutoff in [CutoffLevel::Low, CutoffLevel::Medium, CutoffLevel::High] {
                let opts = CompressionOptions::from_method(method).with_cutoff_level(cutoff);
                let level = pick_levels(data.len(), method);
                let t = transform_core(&data, opts, level).unwrap();
                let pass = compress(&data, opts.with_multiplier(256.)).unwrap();
                let target = prdn(&data, &decompress(&pass).unwrap());
                let m = find_multiplier(&data, &t, target, opts, level).unwrap();
                assert!(m <= 256.);
                let actual = compress_to_prd(&data, target, opts).unwrap();
                assert_eq!(actual, compress(&data, opts.with_multiplier(m)).unwrap());
                assert!(prdn(&data, &decompress(&actual).unwrap()) <= target);
            }
        }
    }

    #[test]
    fn test_compress_to_prd_is_tight() {
        let sig = generate_ppg(6000, 125., 70.);
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
            .with_scale(QuantizationScale::S7)
            .with_entropy_coder(EntropyCoder::Cmodel);
        for target in [0.05, 0.5, 2.0] {
            let encoded = compress_to_prd(&sig, target, opts).unwrap();
            let p = prdn(&sig, &decompress(&encoded).unwrap());
            assert!(p <= target, "target {target}: PRD {p}");
            // A 1% coarser multiplier misses the target: the search is tight.
            let m = multiplier_of(&encoded);
            let coarser = compress(&sig, opts.with_multiplier(m * 0.99)).unwrap();
            assert!(prdn(&sig, &decompress(&coarser).unwrap()) > target * 0.98);
        }
        // Non-finite samples are compared as substituted, not as NaN.
        let mut odd = sig.clone();
        odd[10] = f32::NAN;
        odd[20] = f32::INFINITY;
        assert!(compress_to_prd(&odd, 1.0, opts).is_ok());
        assert!(
            compress_to_prd(&sig, 0.0, opts).is_err()
                || prdn(
                    &sig,
                    &decompress(&compress_to_prd(&sig, 0.0, opts).unwrap()).unwrap()
                ) == 0.0
        );
    }

    #[test]
    fn test_multichannel_to_prd_beats_or_matches_a_shared_multiplier() {
        // Two leads whose ranges differ in shape: the second is dominated by
        // tall narrow spikes (like R waves), so after range normalization its
        // waves are small and it needs a much finer step than the first.
        let clean = generate_ppg(5000, 500., 72.);
        let mut seed = 3u32;
        let noisy: Vec<f32> = clean
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let spike = if i % 400 < 3 { 8.0 } else { 0.0 };
                0.5 * v + spike + ((seed >> 8) % 1000) as f32 * 1e-5
            })
            .collect();
        let channels: Vec<&[f32]> = vec![&clean, &noisy];
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
            .with_scale(QuantizationScale::S7)
            .with_entropy_coder(EntropyCoder::Cmodel);
        let target = 1.0;
        let encoded = compress_multi_to_prd(&channels, target, opts).unwrap();
        let decoded = decompress_multi(&encoded).unwrap();
        for (ch, rec) in channels.iter().zip(&decoded) {
            let p = prdn(ch, rec);
            assert!(p <= target, "lead PRD {p}");
        }
        // Smallest shared multiplier meeting the target on both leads.
        let shared = (0..400)
            .map(|k| 4.0 * 1.02f32.powi(k))
            .map(|m| compress_multi(&channels, opts.with_multiplier(m)).unwrap())
            .find(|e| {
                let d = decompress_multi(e).unwrap();
                channels.iter().zip(&d).all(|(c, r)| prdn(c, r) <= target)
            })
            .unwrap();
        // Never worse than the best shared multiplier (up to the 2% grid
        // of this reference search).
        assert!(
            encoded.len() as f64 <= 1.02 * shared.len() as f64,
            "{} vs {}",
            encoded.len(),
            shared.len()
        );
        assert!(compress_multi_to_prd(&[], 1.0, opts).is_err());
        assert!(compress_multi_to_prd(&[&clean, &clean[1..]], 1.0, opts).is_err());
    }

    #[test]
    fn test_multichannel_to_prd_leads_with_different_needs() {
        // A spiky lead (tiny waves after range normalization) and a smooth
        // one, with independent noise: per-lead multipliers differ widely,
        // and each lead decodes exactly as its own compress_to_prd.
        let smooth = generate_ppg(4000, 250., 72.);
        let mut seed = 21u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) % 1000) as f32 * 1e-4
        };
        let spiky: Vec<f32> = (0..4000)
            .map(|i| if i % 300 < 2 { 10.0 } else { 0.0 } + noise())
            .collect();
        let smooth: Vec<f32> = smooth.iter().map(|&v| v + noise()).collect();
        let channels: Vec<&[f32]> = vec![&smooth, &spiky];
        let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
            .with_scale(QuantizationScale::S7)
            .with_entropy_coder(EntropyCoder::Cmodel);
        let encoded = compress_multi_to_prd(&channels, 2.0, opts).unwrap();
        let decoded = decompress_multi(&encoded).unwrap();
        let singles: Vec<Vec<u8>> = channels
            .iter()
            .map(|c| compress_to_prd(c, 2.0, opts).unwrap())
            .collect();
        let (m0, m1) = (multiplier_of(&singles[0]), multiplier_of(&singles[1]));
        assert!(m1 > 4.0 * m0 || m0 > 4.0 * m1, "{m0} vs {m1}");
        for ((ch, rec), single) in channels.iter().zip(&decoded).zip(&singles) {
            assert!(prdn(ch, rec) <= 2.0);
            if encoded[17] == 0 {
                continue; // independent leads: no prediction needed
            }
            assert_eq!(&decompress(single).unwrap(), rec);
        }
    }

    #[test]
    fn test_default_cutoff_has_no_dead_zone() {
        let sig = generate_ppg(8000, 125., 70.);
        let default = CompressionOptions::default();
        let plain = default
            .with_scale(QuantizationScale::S7)
            .with_multiplier(QuantizationScale::default().multiplier());
        // Same multiplier, no thresholding: identical reconstruction.
        assert_eq!(
            decompress(&compress(&sig, default).unwrap()).unwrap(),
            decompress(&compress(&sig, plain).unwrap()).unwrap()
        );
        // Medium/High still zero small details: coarser reconstruction.
        let p_low = prdn(
            &sig,
            &decompress(&compress(&sig, default).unwrap()).unwrap(),
        );
        for level in [CutoffLevel::Medium, CutoffLevel::High] {
            let rec =
                decompress(&compress(&sig, default.with_cutoff_level(level)).unwrap()).unwrap();
            assert!(prdn(&sig, &rec) > p_low, "{level:?}");
        }
    }

    #[test]
    fn test_multichannel_length_mismatch_errors() {
        let a = vec![1.0f32; 100];
        let b = vec![2.0f32; 99];
        let channels: Vec<&[f32]> = vec![&a, &b];
        let res = compress_multi(&channels, CompressionOptions::default());
        assert!(res.is_err(), "mismatched lengths must error, not pad");
    }
}
