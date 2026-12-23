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
use crate::header::EntropyCoder;
use crate::mla::fmla;
use crate::{
    BIOLEPTIC_HEADER_SIZE, BiolepticError, BiolepticHeader, CompressionMethod, arans, cmodel,
};
use flate2::read::DeflateDecoder;
use osclet::{
    BorderMode, DaubechiesFamily, DwtExecutor, DwtSize, MultiLevelDwtRef, Osclet, SymletFamily,
};
use std::io::Read;
use std::sync::Arc;

/// Core decode: entropy-decode + dequantize + inverse DWT + denormalize, given
/// the shared transform parameters and the per-channel normalization/fidelity
/// numbers explicitly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decompress_core(
    payload: &[u8],
    compression_method: CompressionMethod,
    dwt_levels: usize,
    signal_length: usize,
    min: f32,
    max: f32,
    mean: f32,
    quant_multiplier: f32,
    scale: u8,
    entropy_coder: EntropyCoder,
) -> Result<Vec<f32>, BiolepticError> {
    check_scale(scale)?;
    let lengths = subband_lengths(compression_method, dwt_levels, signal_length)?;
    let subbands = entropy_decode(payload, entropy_coder, &lengths)?;
    reconstruct(
        &subbands,
        compression_method,
        dwt_levels,
        signal_length,
        min,
        max,
        mean,
        quant_multiplier,
    )
}

pub(crate) fn check_scale(scale: u8) -> Result<(), BiolepticError> {
    if !(6..=12).contains(&scale) {
        return Err(BiolepticError::DecompressionError(format!(
            "Supported scales only [6, 12] but it was {scale}"
        )));
    }
    Ok(())
}

pub(crate) fn dwt_worker(
    compression_method: CompressionMethod,
) -> Arc<dyn DwtExecutor<f32> + Send + Sync> {
    match compression_method {
        CompressionMethod::Cdf53 => Osclet::make_cdf53_f32(),
        CompressionMethod::Cdf97 => Osclet::make_cdf97_f32(),
        CompressionMethod::Db4 => {
            Osclet::make_daubechies_f32(DaubechiesFamily::Db4, BorderMode::Wrap)
        }
        CompressionMethod::Sym4 => Osclet::make_symlet_f32(SymletFamily::Sym4, BorderMode::Wrap),
    }
}

/// Validated subband lengths in storage order: [approximation, detail0..L-1].
pub(crate) fn subband_lengths(
    compression_method: CompressionMethod,
    dwt_levels: usize,
    signal_length: usize,
) -> Result<Vec<usize>, BiolepticError> {
    if signal_length > i32::MAX as usize {
        return Err(BiolepticError::DecompressionError(format!(
            "Can't decompress data bigger than {}, but data was {}",
            i32::MAX,
            signal_length,
        )));
    }
    if dwt_levels > 10 {
        return Err(BiolepticError::DecompressionError(format!(
            "Max supported level is 10 but it was {}",
            dwt_levels,
        )));
    }
    if dwt_levels == 0 {
        return Err(BiolepticError::DecompressionError(format!(
            "Min supported level is 1 but it was {}",
            dwt_levels,
        )));
    }
    let dwt_worker = dwt_worker(compression_method);
    // The encoder wrap-extends signals shorter than the filter to the filter
    // length before the transform; the subband geometry follows that length.
    let coded_length = signal_length.max(dwt_worker.filter_length());
    let mut levels_length: Vec<DwtSize> = vec![DwtSize::new(0); dwt_levels];
    levels_length[0] = dwt_worker.dwt_size(coded_length);
    for i in 1..dwt_levels {
        levels_length[i] = dwt_worker.dwt_size(levels_length[i - 1].approx_length);
    }
    let mut lengths = Vec::with_capacity(dwt_levels + 1);
    lengths.push(levels_length[dwt_levels - 1].approx_length);
    lengths.extend(levels_length.iter().map(|l| l.details_length));
    Ok(lengths)
}

/// Entropy-decodes a payload into quantized subbands of the given lengths.
pub(crate) fn entropy_decode(
    payload: &[u8],
    entropy_coder: EntropyCoder,
    lengths: &[usize],
) -> Result<Vec<Vec<i16>>, BiolepticError> {
    match entropy_coder {
        EntropyCoder::Cmodel => cmodel::decode_coeffs(payload, lengths)
            .map_err(|x| BiolepticError::DecompressionError(x.to_string())),
        EntropyCoder::Deflate | EntropyCoder::Arans => {
            let decoded_data = match entropy_coder {
                EntropyCoder::Deflate => {
                    let mut decoder = DeflateDecoder::new(payload);
                    let mut decoded_data = Vec::new();
                    decoder
                        .read_to_end(&mut decoded_data)
                        .map_err(|x| BiolepticError::DecompressionError(x.to_string()))?;
                    decoded_data
                }
                EntropyCoder::Arans => arans::decode_stream(payload)
                    .map_err(|x| BiolepticError::DecompressionError(x.to_string()))?,
                EntropyCoder::Cmodel => unreachable!(),
            };
            let total: usize = lengths.iter().sum();
            if decoded_data.len() / 2 < total {
                return Err(BiolepticError::DecompressionError(format!(
                    "Decoded {} coefficients, but {} were expected",
                    decoded_data.len() / 2,
                    total
                )));
            }
            let mut values = decoded_data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| i16::from_le_bytes([x[0], x[1]]));
            Ok(lengths
                .iter()
                .map(|&len| values.by_ref().take(len).collect())
                .collect())
        }
    }
}

/// Dequantize + inverse DWT + denormalize quantized subbands (storage order).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct(
    subbands: &[Vec<i16>],
    compression_method: CompressionMethod,
    dwt_levels: usize,
    signal_length: usize,
    min: f32,
    max: f32,
    mean: f32,
    quant_multiplier: f32,
) -> Result<Vec<f32>, BiolepticError> {
    let rcp_scale = 1. / quant_multiplier;
    let dequantize =
        |sb: &Vec<i16>| -> Vec<f32> { sb.iter().map(|&x| x as f32 * rcp_scale).collect() };
    let approximations = dequantize(&subbands[0]);
    let details: Vec<Vec<f32>> = subbands[1..=dwt_levels].iter().map(dequantize).collect();

    let mut iwdt = dwt_worker(compression_method)
        .multi_idwt(&MultiLevelDwtRef {
            approximations: &approximations,
            details: details.iter().map(|x| x.as_slice()).collect(),
        })
        .map_err(|x| BiolepticError::UnderlyingDwtError(x.to_string()))?;

    let range = max - min;
    for v in iwdt.iter_mut() {
        *v = fmla(*v + mean, range, min);
    }
    // DWT might produce a different size for odd-sized data, so truncate/pad.
    if iwdt.len() != signal_length {
        iwdt.resize(signal_length, 0.);
    }

    Ok(iwdt)
}

/// Decompresses a single-channel Bioleptic-encoded byte slice back into `f32`.
///
/// Multi-channel `BILX` containers are rejected with an error that names
/// [`decompress_multi`](crate::decompress_multi) and
/// [`decompress_channel`](crate::decompress_channel).
///
/// Reads and validates the header, then delegates to [`decompress_core`].
pub fn decompress(bytes: &[u8]) -> Result<Vec<f32>, BiolepticError> {
    if bytes.starts_with(&crate::BILX_MAGIC) {
        return Err(BiolepticError::DecompressionError(
            "this is a multi-channel BILX container; use decompress_multi or decompress_channel"
                .to_string(),
        ));
    }
    let header = BiolepticHeader::from_bytes(bytes)?;

    let compressed_size = header.compressed_size as usize;

    // `from_bytes` guarantees bytes.len() >= BIOLEPTIC_HEADER_SIZE.
    let data_remainder_size = bytes.len() - BIOLEPTIC_HEADER_SIZE;
    if data_remainder_size < compressed_size {
        return Err(BiolepticError::DecompressionError(format!(
            "Minimum data size is {}, but it was {}",
            BIOLEPTIC_HEADER_SIZE + compressed_size,
            bytes.len(),
        )));
    }

    let compressed_data = &bytes[BIOLEPTIC_HEADER_SIZE..BIOLEPTIC_HEADER_SIZE + compressed_size];

    decompress_core(
        compressed_data,
        header.compression_method()?,
        header.levels as usize,
        header.signal_length as usize,
        header.min_f32(),
        header.max_f32(),
        header.mean_f32(),
        header.quant_multiplier(),
        header.scale,
        EntropyCoder::try_from(header.entropy_coder)?,
    )
}
