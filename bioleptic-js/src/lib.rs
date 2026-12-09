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

use bioleptic::{
    CompressionMethod, CompressionOptions, CutoffLevel, EntropyCoder, QuantizationScale, compress,
    compress_multi, decompress, decompress_channel, decompress_multi,
};
use js_sys::Float32Array;
use wasm_bindgen::prelude::*;

/// Compression options. Construct with `new CompressionOptions(...)`.
#[wasm_bindgen(js_name = CompressionOptions)]
pub struct BiolpCompressionOptions {
    inner: CompressionOptions,
}

/// Entropy coder for the payload. `Cmodel` (significance-map + per-subband
/// magnitude) is the most efficient; omit the argument for `auto`.
#[wasm_bindgen(js_name = EntropyCoder)]
#[derive(Copy, Clone)]
pub enum BiolpEntropyCoder {
    Deflate,
    Arans,
    Cmodel,
}

/// Wavelet transform used for decorrelation.
#[wasm_bindgen(js_name = CompressionMethod)]
#[derive(Copy, Clone)]
pub enum BiolpCompressionMethod {
    Cdf97,
    Cdf53,
    Sym4,
    Db4,
}

/// Aggressiveness of the detail-coefficient threshold (dead-zone).
#[wasm_bindgen(js_name = CutoffLevel)]
#[derive(Copy, Clone)]
pub enum BiolpCutoffLevel {
    Low,
    Medium,
    High,
}

/// Quantization shift: DWT coefficients are scaled by `1 << scale` when no
/// explicit `quantMultiplier` is given. Also selects the threshold table.
#[wasm_bindgen(js_name = QuantizationScale)]
#[derive(Copy, Clone)]
pub enum BiolpQuantizationScale {
    S6 = 6,
    S7 = 7,
    S8 = 8,
    S9 = 9,
    S10 = 10,
    S11 = 11,
    S12 = 12,
}

impl From<BiolpQuantizationScale> for QuantizationScale {
    fn from(s: BiolpQuantizationScale) -> Self {
        match s {
            BiolpQuantizationScale::S6 => QuantizationScale::S6,
            BiolpQuantizationScale::S7 => QuantizationScale::S7,
            BiolpQuantizationScale::S8 => QuantizationScale::S8,
            BiolpQuantizationScale::S9 => QuantizationScale::S9,
            BiolpQuantizationScale::S10 => QuantizationScale::S10,
            BiolpQuantizationScale::S11 => QuantizationScale::S11,
            BiolpQuantizationScale::S12 => QuantizationScale::S12,
        }
    }
}

#[wasm_bindgen(js_class = CompressionOptions)]
impl BiolpCompressionOptions {
    /// Build compression options.
    ///
    /// * `method` — wavelet transform.
    /// * `scale` — quantization shift (used when `quantMultiplier` is absent).
    /// * `cutoff` — detail dead zone (`low` = none, the default).
    /// * `entropyCoder` — payload coder; omit / pass `undefined` for `auto`.
    /// * `quantMultiplier` — explicit coefficient multiplier; overrides `scale`
    ///   so you can hit a precise PRD target instead of the power-of-two grid.
    #[wasm_bindgen(constructor)]
    pub fn new(
        method: BiolpCompressionMethod,
        scale: BiolpQuantizationScale,
        cutoff: BiolpCutoffLevel,
        #[wasm_bindgen(js_name = entropyCoder)] entropy_coder: Option<BiolpEntropyCoder>,
        #[wasm_bindgen(js_name = quantMultiplier)] quant_multiplier: Option<f32>,
    ) -> Result<BiolpCompressionOptions, JsError> {
        let method = match method {
            BiolpCompressionMethod::Cdf97 => CompressionMethod::Cdf97,
            BiolpCompressionMethod::Cdf53 => CompressionMethod::Cdf53,
            BiolpCompressionMethod::Sym4 => CompressionMethod::Sym4,
            BiolpCompressionMethod::Db4 => CompressionMethod::Db4,
        };
        let cutoff = match cutoff {
            BiolpCutoffLevel::Low => CutoffLevel::Low,
            BiolpCutoffLevel::Medium => CutoffLevel::Medium,
            BiolpCutoffLevel::High => CutoffLevel::High,
        };
        let scale = QuantizationScale::from(scale);
        // `None` => auto (the crate currently picks Cmodel).
        let entropy_coder: Option<EntropyCoder> = match entropy_coder {
            None => None,
            Some(BiolpEntropyCoder::Deflate) => Some(EntropyCoder::Deflate),
            Some(BiolpEntropyCoder::Arans) => Some(EntropyCoder::Arans),
            Some(BiolpEntropyCoder::Cmodel) => Some(EntropyCoder::Cmodel),
        };
        Ok(Self {
            inner: CompressionOptions {
                method,
                entropy_coder,
                scale,
                cutoff_level: cutoff,
                quant_multiplier,
            },
        })
    }
}

/// Compress a `Float32Array` of samples into a Bioleptic `Uint8Array`.
#[wasm_bindgen(js_name = compressSignal)]
pub fn compress_signal(
    data: &[f32],
    options: Option<BiolpCompressionOptions>,
) -> Result<Vec<u8>, JsError> {
    let opts = options.map(|o| o.inner).unwrap_or_default();
    compress(data, opts).map_err(|e| JsError::new(&e.to_string()))
}

/// Decompress a Bioleptic `Uint8Array` back into a `Float32Array`.
#[wasm_bindgen(js_name = decompressSignal)]
pub fn decompress_signal(data: &[u8]) -> Result<Vec<f32>, JsError> {
    decompress(data).map_err(|e| JsError::new(&e.to_string()))
}

/// Compress equal-length channels (an array of `Float32Array`) into one
/// multi-channel `Uint8Array`. Correlated channels (such as ECG leads) are
/// predicted from each other, so they compress smaller together than one by one.
#[wasm_bindgen(js_name = compressMultiSignal)]
pub fn compress_multi_signal(
    channels: Vec<Float32Array>,
    options: Option<BiolpCompressionOptions>,
) -> Result<Vec<u8>, JsError> {
    let opts = options.map(|o| o.inner).unwrap_or_default();
    let channels: Vec<Vec<f32>> = channels.iter().map(|c| c.to_vec()).collect();
    let refs: Vec<&[f32]> = channels.iter().map(|c| c.as_slice()).collect();
    compress_multi(&refs, opts).map_err(|e| JsError::new(&e.to_string()))
}

/// Decompress a multi-channel `Uint8Array` into one `Float32Array` per
/// channel. A single-channel stream gives an array of one.
#[wasm_bindgen(js_name = decompressMultiSignal)]
pub fn decompress_multi_signal(data: &[u8]) -> Result<Vec<Float32Array>, JsError> {
    let channels = decompress_multi(data).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(channels
        .iter()
        .map(|c| Float32Array::from(c.as_slice()))
        .collect())
}

/// Decompress only channel `index` of a multi-channel `Uint8Array` into a
/// `Float32Array`, without reconstructing the other channels. A
/// single-channel stream has only channel 0.
#[wasm_bindgen(js_name = decompressChannelSignal)]
pub fn decompress_channel_signal(data: &[u8], index: usize) -> Result<Vec<f32>, JsError> {
    decompress_channel(data, index).map_err(|e| JsError::new(&e.to_string()))
}
