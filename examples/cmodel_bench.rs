use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use bioleptic::{
    CompressionMethod, CompressionOptions, CutoffLevel, EntropyCoder, QuantizationScale, compress,
    decompress,
};

fn load_text_signal(path: &Path) -> Vec<f32> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect()
}

fn gaussian(x: f32, mean: f32, std: f32) -> f32 {
    (-(x - mean).powi(2) / (2.0 * std.powi(2))).exp()
}

fn synthetic_ppg(samples: usize, sample_rate: f32, heart_rate_bpm: f32) -> Vec<f32> {
    let rr_interval = 60.0 / heart_rate_bpm;
    (0..samples)
        .map(|i| {
            let t = i as f32 / sample_rate;
            let phase = (t / rr_interval).fract();
            let systolic = gaussian(phase, 0.25, 0.06);
            let notch = -0.08 * gaussian(phase, 0.45, 0.02);
            let diastolic = 0.15 * gaussian(phase, 0.55, 0.04);
            let baseline = 0.03 * (2.0 * std::f32::consts::PI * 0.3 * t).sin();
            let noise_word = (i as u32)
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            let noise = 0.005 * ((noise_word as f32 / u32::MAX as f32) * 2.0 - 1.0);
            (systolic + notch + diastolic + baseline + noise) * 3500.0
        })
        .collect()
}

fn prd(original: &[f32], reconstructed: &[f32]) -> f64 {
    let mean = original.iter().map(|&x| x as f64).sum::<f64>() / original.len() as f64;
    let error = original
        .iter()
        .zip(reconstructed)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>();
    let energy = original
        .iter()
        .map(|&x| (x as f64 - mean).powi(2))
        .sum::<f64>();
    if energy == 0.0 {
        0.0
    } else {
        (error / energy).sqrt() * 100.0
    }
}

fn input_signals(assets: &Path) -> Vec<(String, Vec<f32>)> {
    let mut paths: Vec<PathBuf> = fs::read_dir(assets)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", assets.display()))
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "txt"))
        .collect();
    paths.sort();

    let mut signals = vec![("synthetic".to_owned(), synthetic_ppg(100_000, 120.0, 90.0))];
    signals.extend(paths.into_iter().map(|path| {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let signal = load_text_signal(&path);
        (name, signal)
    }));
    signals
}

fn main() {
    let assets = env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .expect("usage: cargo run --release --example cmodel_bench -- ASSETS_DIR");
    let signals = input_signals(&assets);
    let multipliers = [128.0, 256.0, 512.0, 1024.0, 2048.0];
    let coders = [
        EntropyCoder::Cmodel,
        EntropyCoder::Arans,
        EntropyCoder::Deflate,
    ];
    let mut totals = [0usize; 3];
    let mut synthetic_totals = [0usize; 3];
    let mut real_totals = [0usize; 3];

    println!(
        "{:<28} {:>5} {:>9} {:>9} {:>9} {:>8}",
        "signal", "mult", "cmodel", "arans", "deflate", "PRD%"
    );
    for (name, signal) in signals {
        for multiplier in multipliers {
            let mut sizes = [0usize; 3];
            let mut distortion = 0.0;
            for (index, coder) in coders.into_iter().enumerate() {
                let options = CompressionOptions::from_method(CompressionMethod::Cdf97)
                    .with_scale(QuantizationScale::S7)
                    .with_cutoff_level(CutoffLevel::Low)
                    .with_entropy_coder(coder)
                    .with_multiplier(multiplier);
                let encoded = compress(&signal, options).unwrap();
                if index == 0 {
                    distortion = prd(&signal, &decompress(&encoded).unwrap());
                }
                sizes[index] = encoded.len();
                totals[index] += encoded.len();
                if name == "synthetic" {
                    synthetic_totals[index] += encoded.len();
                } else {
                    real_totals[index] += encoded.len();
                }
            }
            println!(
                "{name:<28} {multiplier:>5.0} {:>9} {:>9} {:>9} {distortion:>8.4}",
                sizes[0], sizes[1], sizes[2]
            );
        }
    }

    println!("TOTAL{:>38} {:>9} {:>9}", totals[0], totals[1], totals[2]);
    println!(
        "cmodel vs arans: {:+.3}%; cmodel vs deflate: {:+.3}%",
        (totals[0] as f64 / totals[1] as f64 - 1.0) * 100.0,
        (totals[0] as f64 / totals[2] as f64 - 1.0) * 100.0,
    );
    println!(
        "synthetic cmodel={} arans={} deflate={}; real cmodel={} arans={} deflate={}",
        synthetic_totals[0],
        synthetic_totals[1],
        synthetic_totals[2],
        real_totals[0],
        real_totals[1],
        real_totals[2],
    );
}
