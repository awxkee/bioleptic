#![no_main]

use bioleptic::{
    CompressionMethod, CompressionOptions, EntropyCoder, compress, compress_multi, decompress,
    decompress_multi,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Arbitrary bytes as a container: must never panic.
    _ = decompress_multi(data);

    if data.len() < 16 {
        return;
    }
    let n = 2 + data[0] as usize % 4;
    let coder = [EntropyCoder::Cmodel, EntropyCoder::Arans, EntropyCoder::Deflate]
        [data[1] as usize % 3];
    let multiplier = 8.0 * (1 + data[2] as u32 % 256) as f32;
    let flip_at = u16::from_le_bytes([data[3], data[4]]) as usize;
    let body = &data[5..];
    let len = body.len() / (2 * n);
    if len == 0 {
        return;
    }
    let raw: Vec<Vec<f32>> = (0..n)
        .map(|c| {
            body[c * 2 * len..(c + 1) * 2 * len]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32)
                .collect()
        })
        .collect();
    // Correlated leads: each channel mixes in channel 0 so prediction engages.
    let channels: Vec<Vec<f32>> = (0..n)
        .map(|c| {
            (0..len)
                .map(|i| {
                    if c == 0 {
                        raw[0][i]
                    } else {
                        raw[0][i] * (c as f32 - 1.5) + raw[c][i] / 16.0
                    }
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = channels.iter().map(|c| c.as_slice()).collect();
    let opts = CompressionOptions::from_method(CompressionMethod::Cdf97)
        .with_entropy_coder(coder)
        .with_multiplier(multiplier);
    let encoded = compress_multi(&refs, opts).expect("multichannel encode");
    let decoded = decompress_multi(&encoded).expect("multichannel decode");
    for (ch, rec) in refs.iter().zip(&decoded) {
        let single = decompress(&compress(ch, opts).expect("encode")).expect("decode");
        assert_eq!(&single, rec, "inter-lead coding must match independent coding");
    }

    let mut forged = encoded.clone();
    let pos = flip_at % forged.len();
    forged[pos] ^= 1 << (data[0] % 8);
    _ = decompress_multi(&forged);
});
