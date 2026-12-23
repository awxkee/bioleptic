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
use crate::FORMAT_MAJOR;
use crate::interlead;

pub const BILX_MAGIC: [u8; 4] = *b"BILX";
pub const BILX_MAJOR: u8 = 1;
pub const BILX_MINOR: u8 = 1;
pub const BILX_VERSION: u16 = u16::from_ne_bytes([BILX_MAJOR, BILX_MINOR]);
pub(crate) const CHANNEL_META_SIZE: usize = 24;
/// Channels coded independently.
const TRANSFORM_NONE: u8 = 0;
/// Inter-lead prediction of quantized subbands (see `interlead`).
const TRANSFORM_INTERLEAD: u8 = 1;

#[derive(Debug)]
pub(crate) enum MultiError {
    NoChannels,
    LengthMismatch {
        channel: usize,
        expected: usize,
        got: usize,
    },
    Truncated,
    BadMagic([u8; 4]),
    BadVersion(u16),
    UnsupportedTransform(u8),
    UnsupportedFlag(u8),
    BadTransformData,
    ChannelOutOfRange {
        index: usize,
        count: usize,
    },
    Core(String),
}
impl std::fmt::Display for MultiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MultiError::NoChannels => f.write_str("at least one channel is required"),
            MultiError::LengthMismatch {
                channel,
                expected,
                got,
            } => write!(
                f,
                "channel {channel} length {got} != shared length {expected}"
            ),
            MultiError::Truncated => f.write_str("container truncated"),
            MultiError::BadMagic(m) => write!(f, "bad magic {m:?}"),
            MultiError::BadVersion(v) => write!(f, "unsupported container version {v}"),
            MultiError::UnsupportedTransform(t) => {
                write!(f, "unsupported inter-channel transform {t}")
            }
            MultiError::UnsupportedFlag(x) => write!(f, "unsupported flags {x:#x}"),
            MultiError::BadTransformData => f.write_str("malformed inter-channel transform data"),
            MultiError::ChannelOutOfRange { index, count } => {
                write!(f, "channel {index} requested, container has {count}")
            }
            MultiError::Core(s) => write!(f, "channel codec error: {s}"),
        }
    }
}
impl std::error::Error for MultiError {}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ChannelMeta {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub quant_multiplier: f32,
    pub scale: u8,
    pub entropy_coder: u8,
    pub compressed_size: u32,
}
impl ChannelMeta {
    fn to_bytes(self) -> [u8; CHANNEL_META_SIZE] {
        let mut b = [0u8; CHANNEL_META_SIZE];
        b[0..4].copy_from_slice(&self.min.to_bits().to_le_bytes());
        b[4..8].copy_from_slice(&self.max.to_bits().to_le_bytes());
        b[8..12].copy_from_slice(&self.mean.to_bits().to_le_bytes());
        b[12..16].copy_from_slice(&self.quant_multiplier.to_bits().to_le_bytes());
        b[16] = self.scale;
        b[17] = self.entropy_coder;
        // b[18..20] reserved (per-channel flags, future)
        b[20..24].copy_from_slice(&self.compressed_size.to_le_bytes());
        b
    }
    fn from_bytes(b: &[u8]) -> Self {
        let rd = |s: &[u8]| f32::from_bits(u32::from_le_bytes(s.try_into().unwrap()));
        ChannelMeta {
            min: rd(&b[0..4]),
            max: rd(&b[4..8]),
            mean: rd(&b[8..12]),
            quant_multiplier: rd(&b[12..16]),
            scale: b[16],
            entropy_coder: b[17],
            compressed_size: u32::from_le_bytes(b[20..24].try_into().unwrap()),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ContainerHeader {
    pub n_channels: u16,
    pub signal_length: u32,
    pub compression_method: [u8; 4],
    pub levels: u8,
    pub inter_channel_transform: u8,
    pub flags: u8,
    pub data_type: u8,
    pub transform_data_len: u16,
    pub reserved: [u8; 8],
}

pub(crate) const CONTAINER_HEADER_SIZE: usize = size_of::<ContainerHeader>();

impl ContainerHeader {
    fn to_bytes(self) -> [u8; CONTAINER_HEADER_SIZE] {
        let mut b = [0u8; CONTAINER_HEADER_SIZE];
        b[0..4].copy_from_slice(&BILX_MAGIC);
        b[4..6].copy_from_slice(&BILX_VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&self.n_channels.to_le_bytes());
        b[8..12].copy_from_slice(&self.signal_length.to_le_bytes());
        b[12..16].copy_from_slice(&self.compression_method);
        b[16] = self.levels;
        b[17] = self.inter_channel_transform;
        b[18] = self.flags;
        b[19] = self.data_type;
        b[20..22].copy_from_slice(&self.transform_data_len.to_le_bytes());
        // b[22..28] reserved
        b
    }
    fn from_bytes(b: &[u8]) -> Result<Self, MultiError> {
        if b.len() < CONTAINER_HEADER_SIZE {
            return Err(MultiError::Truncated);
        }
        let magic: [u8; 4] = b[0..4].try_into().unwrap();
        if magic != BILX_MAGIC {
            return Err(MultiError::BadMagic(magic));
        }
        let (major, minor) = (b[4], b[5]);
        if major != FORMAT_MAJOR {
            return Err(MultiError::BadVersion(u16::from_le_bytes([major, minor])));
        }
        Ok(ContainerHeader {
            n_channels: u16::from_le_bytes(b[6..8].try_into().unwrap()),
            signal_length: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            compression_method: b[12..16].try_into().unwrap(),
            levels: b[16],
            inter_channel_transform: b[17],
            flags: b[18],
            data_type: b[19],
            transform_data_len: u16::from_le_bytes(b[20..22].try_into().unwrap()),
            reserved: [0; 8],
        })
    }
}

/// The per-channel codec, decoupled from the container so the framing can be
/// validated without the wavelet backend. The real crate implements this over
/// the compressor / decompressor stages. Channels meet in the quantized
/// subband domain, between `quantize` and `encode_subbands`.
pub(crate) trait ChannelCore {
    type Err: std::fmt::Display;
    /// Transform + quantize: the channel's meta (without `compressed_size`)
    /// and its quantized subbands in storage order.
    fn quantize(
        &self,
        channel: usize,
        data: &[f32],
        method: [u8; 4],
        levels: u8,
    ) -> Result<(ChannelMeta, Vec<Vec<i16>>), Self::Err>;
    fn encode_subbands(
        &self,
        meta: &ChannelMeta,
        subbands: &[Vec<i16>],
    ) -> Result<Vec<u8>, Self::Err>;
    fn decode_subbands(
        &self,
        meta: &ChannelMeta,
        payload: &[u8],
        method: [u8; 4],
        levels: u8,
        signal_length: u32,
    ) -> Result<Vec<Vec<i16>>, Self::Err>;
    fn reconstruct(
        &self,
        meta: &ChannelMeta,
        subbands: &[Vec<i16>],
        method: [u8; 4],
        levels: u8,
        signal_length: u32,
    ) -> Result<Vec<f32>, Self::Err>;
}

fn assemble(
    header: &ContainerHeader,
    transform_data: &[u8],
    metas: &[ChannelMeta],
    payloads: &[Vec<u8>],
) -> Vec<u8> {
    let body: usize = payloads.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(
        CONTAINER_HEADER_SIZE + transform_data.len() + metas.len() * CHANNEL_META_SIZE + body,
    );
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(transform_data);
    for m in metas {
        out.extend_from_slice(&m.to_bytes());
    }
    for p in payloads {
        out.extend_from_slice(p);
    }
    out
}

/// Parse into header + transform data + metas + borrowed payload slices.
#[allow(clippy::type_complexity)]
fn parse(
    bytes: &[u8],
) -> Result<(ContainerHeader, &[u8], Vec<ChannelMeta>, Vec<&[u8]>), MultiError> {
    let header = ContainerHeader::from_bytes(bytes)?;
    if !matches!(
        header.inter_channel_transform,
        TRANSFORM_NONE | TRANSFORM_INTERLEAD
    ) {
        return Err(MultiError::UnsupportedTransform(
            header.inter_channel_transform,
        ));
    }
    if header.flags != 0 {
        return Err(MultiError::UnsupportedFlag(header.flags));
    }
    let n = header.n_channels as usize;
    if n == 0 {
        return Err(MultiError::NoChannels);
    }
    let mut pos = CONTAINER_HEADER_SIZE
        .checked_add(header.transform_data_len as usize)
        .ok_or(MultiError::Truncated)?;
    let transform_data = bytes
        .get(CONTAINER_HEADER_SIZE..pos)
        .ok_or(MultiError::Truncated)?;
    let metas_end = pos
        .checked_add(
            n.checked_mul(CHANNEL_META_SIZE)
                .ok_or(MultiError::Truncated)?,
        )
        .ok_or(MultiError::Truncated)?;
    if bytes.len() < metas_end {
        return Err(MultiError::Truncated);
    }
    let mut metas = Vec::with_capacity(n);
    for _ in 0..n {
        metas.push(ChannelMeta::from_bytes(
            &bytes[pos..pos + CHANNEL_META_SIZE],
        ));
        pos += CHANNEL_META_SIZE;
    }
    let mut payloads = Vec::with_capacity(n);
    for m in &metas {
        let cs = m.compressed_size as usize;
        let end = pos.checked_add(cs).ok_or(MultiError::Truncated)?;
        if end > bytes.len() {
            return Err(MultiError::Truncated);
        }
        payloads.push(&bytes[pos..end]);
        pos = end;
    }
    Ok((header, transform_data, metas, payloads))
}

fn sources<'a>(
    refs: &[interlead::Ref],
    channels: &'a [Vec<Vec<i16>>],
    sb: usize,
) -> [&'a [i16]; interlead::MAX_REFS] {
    let mut out: [&[i16]; interlead::MAX_REFS] = [&[]; interlead::MAX_REFS];
    for (dst, &(r, _)) in out.iter_mut().zip(refs) {
        *dst = &channels[r as usize][sb];
    }
    out
}

/// Compress equal-length channels. Errors (does not pad) on length mismatch.
pub(crate) fn compress_multi_with<C: ChannelCore>(
    core: &C,
    channels: &[&[f32]],
    method: [u8; 4],
    levels: u8,
    data_type: u8,
) -> Result<Vec<u8>, MultiError> {
    if channels.is_empty() {
        return Err(MultiError::NoChannels);
    }
    let len = channels[0].len();
    for (i, c) in channels.iter().enumerate() {
        if c.len() != len {
            return Err(MultiError::LengthMismatch {
                channel: i,
                expected: len,
                got: c.len(),
            });
        }
    }
    let mut metas = Vec::with_capacity(channels.len());
    let mut quantized = Vec::with_capacity(channels.len());
    for (i, c) in channels.iter().enumerate() {
        let (meta, subbands) = core
            .quantize(i, c, method, levels)
            .map_err(|e| MultiError::Core(e.to_string()))?;
        metas.push(meta);
        quantized.push(subbands);
    }

    // Inter-lead prediction. A channel keeps its references only if they
    // shrink its actual coded size (references and all); the transform is
    // used only if some channel keeps any and its table fits the header's
    // u16 length field.
    let same_geometry = quantized.iter().all(|q| {
        q.len() == quantized[0].len()
            && q.iter().zip(&quantized[0]).all(|(a, b)| a.len() == b.len())
    });
    let mut payloads = Vec::with_capacity(channels.len());
    for (meta, subbands) in metas.iter().zip(&quantized) {
        payloads.push(
            core.encode_subbands(meta, subbands)
                .map_err(|e| MultiError::Core(e.to_string()))?,
        );
    }
    let mut transform = TRANSFORM_NONE;
    let mut transform_data = Vec::new();
    if quantized.len() > 1 && same_geometry {
        let mut table = interlead::choose(&quantized);
        // References only point backwards. Transform in reverse channel
        // order so every source is still original when it is read.
        for c in (1..quantized.len()).rev() {
            let (previous, current) = quantized.split_at_mut(c);
            for (sb, (x, refs)) in current[0].iter_mut().zip(&table[c]).enumerate() {
                if !refs.is_empty() {
                    interlead::forward(x, refs, &sources(refs, previous, sb));
                }
            }
        }
        let mut predicted_payloads = Vec::new();
        let mut saved = 0;
        for c in 1..quantized.len() {
            if table[c].iter().all(|refs| refs.is_empty()) {
                continue;
            }
            let payload = core
                .encode_subbands(&metas[c], &quantized[c])
                .map_err(|e| MultiError::Core(e.to_string()))?;
            let side: usize = table[c].iter().map(|r| interlead::side_bytes(r)).sum();
            if payload.len() + side < payloads[c].len() {
                saved += payloads[c].len() - payload.len();
                predicted_payloads.push((c, payload));
            } else {
                table[c].iter_mut().for_each(|refs| refs.clear());
            }
        }
        let data = interlead::serialize(&table);
        if !interlead::is_identity(&table) && data.len() <= u16::MAX as usize && data.len() < saved
        {
            transform = TRANSFORM_INTERLEAD;
            transform_data = data;
            for (c, payload) in predicted_payloads {
                payloads[c] = payload;
            }
        }
    }
    for (meta, payload) in metas.iter_mut().zip(&payloads) {
        meta.compressed_size = payload.len() as u32; // container owns the boundary
    }
    let header = ContainerHeader {
        n_channels: channels.len() as u16,
        signal_length: len as u32,
        compression_method: method,
        levels,
        inter_channel_transform: transform,
        flags: 0,
        data_type,
        transform_data_len: transform_data.len() as u16,
        reserved: [0; 8],
    };
    Ok(assemble(&header, &transform_data, &metas, &payloads))
}

/// Decompress all channels back to `Vec<Vec<f32>>` in stored order.
pub(crate) fn decompress_multi_with<C: ChannelCore>(
    core: &C,
    bytes: &[u8],
) -> Result<Vec<Vec<f32>>, MultiError> {
    let parsed = parse(bytes)?;
    let wanted = vec![true; parsed.2.len()];
    decode_selected(core, parsed, &wanted)
}

/// Decompress only channel `index`. Channels it is predicted from, directly
/// or through other channels, are entropy-decoded but not reconstructed;
/// every other channel is skipped.
pub(crate) fn decompress_channel_with<C: ChannelCore>(
    core: &C,
    bytes: &[u8],
    index: usize,
) -> Result<Vec<f32>, MultiError> {
    let parsed = parse(bytes)?;
    let count = parsed.2.len();
    if index >= count {
        return Err(MultiError::ChannelOutOfRange { index, count });
    }
    let mut wanted = vec![false; count];
    wanted[index] = true;
    let mut out = decode_selected(core, parsed, &wanted)?;
    Ok(out.pop().expect("one channel was requested"))
}

/// Reconstruct the channels marked in `wanted`, returned in stored order.
#[allow(clippy::type_complexity)]
fn decode_selected<C: ChannelCore>(
    core: &C,
    (header, transform_data, metas, payloads): (
        ContainerHeader,
        &[u8],
        Vec<ChannelMeta>,
        Vec<&[u8]>,
    ),
    wanted: &[bool],
) -> Result<Vec<Vec<f32>>, MultiError> {
    let (method, levels, length) = (
        header.compression_method,
        header.levels,
        header.signal_length,
    );
    let core_err = |e: C::Err| MultiError::Core(e.to_string());
    let table = match header.inter_channel_transform {
        TRANSFORM_INTERLEAD => Some(
            interlead::parse(transform_data, metas.len(), levels as usize + 1)
                .map_err(|_| MultiError::BadTransformData)?,
        ),
        _ => None,
    };
    // A wanted channel needs its references decoded first. References only
    // name earlier channels, so one backward pass closes the set.
    let mut needed = wanted.to_vec();
    if let Some(table) = &table {
        for c in (0..needed.len()).rev() {
            if needed[c] {
                for &(r, _) in table[c].iter().flatten() {
                    needed[r as usize] = true;
                }
            }
        }
    }
    let last = needed.iter().rposition(|&n| n).unwrap_or(0);
    // Quantized subbands of decoded channels, kept for later references;
    // empty for channels that were skipped.
    let mut decoded: Vec<Vec<Vec<i16>>> = Vec::with_capacity(last + 1);
    let mut out = Vec::with_capacity(wanted.iter().filter(|&&w| w).count());
    for (c, (meta, payload)) in metas.iter().zip(payloads.iter()).enumerate().take(last + 1) {
        if !needed[c] {
            decoded.push(Vec::new());
            continue;
        }
        let mut subbands = core
            .decode_subbands(meta, payload, method, levels, length)
            .map_err(core_err)?;
        if let Some(table) = &table {
            if subbands.len() != table[c].len() {
                return Err(MultiError::BadTransformData);
            }
            for (sb, values) in subbands.iter_mut().enumerate() {
                let refs = &table[c][sb];
                if !refs.is_empty() {
                    interlead::inverse(values, refs, &sources(refs, &decoded, sb));
                }
            }
        }
        if wanted[c] {
            out.push(
                core.reconstruct(meta, &subbands, method, levels, length)
                    .map_err(core_err)?,
            );
        }
        if table.is_some() {
            decoded.push(subbands);
        }
    }
    Ok(out)
}
