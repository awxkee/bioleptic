# Bioleptic

**Fast, lossy wavelet compression for physiological signals — ECG, PPG, and accelerometry — with Rust, Python, and JavaScript/WebAssembly bindings.**

[![Crates.io](https://img.shields.io/crates/v/bioleptic.svg)](https://crates.io/crates/bioleptic)
[![PyPI](https://img.shields.io/pypi/v/bioleptic.svg)](https://pypi.org/project/bioleptic/)
[![npm](https://img.shields.io/npm/v/bioleptic-js.svg)](https://www.npmjs.com/package/bioleptic-js)

Bioleptic is a biosignal compression library that shrinks physiological time-series data — electrocardiogram (ECG), photoplethysmogram (PPG), and accelerometer streams — at high compression ratios with low reconstruction error (PRD). It combines a multi-level discrete wavelet transform (DWT) with scalar quantization and adaptive entropy coding, and runs natively in Rust or from Python (NumPy) and the browser (WebAssembly). That makes it a good fit for wearables, remote patient monitoring, medical-device storage, and large physiological datasets where bandwidth and disk are tight.

## Features

- **Wavelet-based** — CDF 9/7, CDF 5/3, Daubechies-4, and Symlet-4 transforms
- **Tunable rate–distortion** — pick a quantization scale (or an explicit multiplier) to trade size against fidelity for a target PRD
- **Multiple entropy coders** — Deflate, an adaptive binary rANS, and a significance-map coefficient model
- **Multi-channel recordings** — equal-length channels share one stream, and correlated channels (such as ECG leads) are predicted from each other; any one channel can be decoded on its own
- **Float32 and Float64 input** — f64 is downcast to f32 internally
- **Cross-platform** — one core, with Rust, Python/NumPy, and JavaScript/WASM frontends
- **Lightweight & dependency-light** — small footprint, suitable for embedded and edge use

## Algorithm

1. Non-finite substitution (`NaN` → 0, `±inf` → 0/1)
2. Mean-centering + range normalization
3. Multi-level DWT (CDF 9/7, CDF 5/3, Daubechies-4, or Symlet-4; depth scales with signal length)
4. Quantization to `i16` with a configurable scale
5. Optional detail-coefficient dead zone (`CutoffLevel::Medium`/`High`; off by default)
6. Entropy coding (Deflate, adaptive rANS, or a significance-map coefficient model)

## Installation & Usage

### Rust

```bash
cargo add bioleptic
```

```rust
let compressed = compress(&signal, CompressionOptions::default())?;
let recovered  = decompress(&compressed)?;
```

### Python

```bash
pip install bioleptic-py
```

```python
from bioleptic import compress_signal, decompress_signal, CompressionOptions

compressed = compress_signal(signal, CompressionOptions("cdf97", 11, "low"))
recovered  = decompress_signal(compressed)
```

### JavaScript

```bash
npm install bioleptic-js
```

```js
import {
    CompressionMethod,
    CompressionOptions,
    CutoffLevel,
    QuantizationScale,
    compressSignal,
    decompressSignal
} from "bioleptic-js";

const signal = new Float32Array([1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

const options = new CompressionOptions(
    CompressionMethod.Cdf97,
    QuantizationScale.S10,
    CutoffLevel.Low,
);

const compressed = compressSignal(signal, options);  // Uint8Array
const recovered = decompressSignal(compressed);       // Float32Array
console.info("Recovered signal", recovered);
```

## Multi-channel recordings

Equal-length channels (such as the leads of one ECG) can be stored in one stream. Where a channel can be predicted from channels stored before it, only the difference is coded, so correlated leads take less space together than compressed one by one. The prediction is lossless: each channel decodes exactly as it would if it had been compressed on its own.

You can decode every channel, or a single channel by index. Decoding a single channel skips the others, except that the channels it is predicted from are partly decoded too. Channel 0 is never predicted, so it is always the cheapest to read. The multi-channel decoders also accept a single-channel stream, which reads as one channel.

### Rust

```rust
let leads: Vec<&[f32]> = vec![&lead_i, &lead_ii, &lead_iii];

let compressed = compress_multi(&leads, CompressionOptions::default())?;
let all = decompress_multi(&compressed)?;            // Vec<Vec<f32>>, one per channel
let lead_ii = decompress_channel(&compressed, 1)?;   // Vec<f32>, only channel 1
```

`compress_multi_to_prd(&leads, target_prd, options)` picks a quantization multiplier for each channel so every channel meets the PRD target.

### Python

```python
from bioleptic import (
    compress_multi_signal, decompress_multi_signal, decompress_channel_signal, CompressionOptions,
)

# A 2-D array shaped (n_channels, n_samples), or a list of equal-length 1-D arrays
compressed = compress_multi_signal(leads, CompressionOptions("cdf97", 11, "low"))
recovered  = decompress_multi_signal(compressed)          # float32 array, (n_channels, n_samples)
lead_ii    = decompress_channel_signal(compressed, 1)     # float32 array, (n_samples,)
```

### JavaScript

```js
import { compressMultiSignal, decompressMultiSignal, decompressChannelSignal } from "bioleptic-js";

const compressed = compressMultiSignal([leadI, leadII, leadIII], options);  // Uint8Array
const recovered = decompressMultiSignal(compressed);                       // Float32Array[]
const leadIIOnly = decompressChannelSignal(compressed, 1);                 // Float32Array
```

## License

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.