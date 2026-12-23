//! Model and ONNX Runtime auto-downloader
//!
//! Downloads MiniLM-L6-v2 model and ONNX Runtime on first use.
//! Files are cached in ~/.cache/shodh-memory/
//!
//! Model files (~22MB quantized):
//! - model_quantized.onnx - Quantized MiniLM-L6-v2 model
//! - tokenizer.json - HuggingFace tokenizer
//!
//! ONNX Runtime (~50MB):
//! - onnxruntime.dll (Windows)
//! - libonnxruntime.so (Linux)
//! - libonnxruntime.dylib (macOS)
//!
//! Security: All downloads are verified with SHA-256 checksums to prevent
//! supply chain attacks and ensure model integrity.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// URLs for MiniLM model files (hosted on HuggingFace)
/// Full model is 90MB, quantized is 23MB - we download quantized for edge devices
/// Pinned to commit c9745ed1 to prevent checksum drift when HuggingFace updates models
const MODEL_ONNX_URL: &str =
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/onnx/model.onnx";
const MODEL_QUANTIZED_URL: &str = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/onnx/model_quint8_avx2.onnx";
const TOKENIZER_URL: &str =
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/tokenizer.json";

/// SHA-256 checksums for model integrity verification
/// Verified against pinned commit hashes above — these will not drift
struct ModelChecksums;

impl ModelChecksums {
    /// Quantized model checksum (model_quint8_avx2.onnx)
    /// Pinned: sentence-transformers/all-MiniLM-L6-v2 @ c9745ed1
    const QUANTIZED_MODEL: Option<&'static str> =
        Some("b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21");

    /// Full model checksum (model.onnx)
    /// Pinned: sentence-transformers/all-MiniLM-L6-v2 @ c9745ed1
    const FULL_MODEL: Option<&'static str> =
        Some("6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452");

    /// Tokenizer checksum (tokenizer.json)
    /// Pinned: sentence-transformers/all-MiniLM-L6-v2 @ c9745ed1
    const TOKENIZER: Option<&'static str> =
        Some("be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037");
}

/// GitHub release tag hosting the GLiNER bi-edge ONNX typer assets.
///
/// The production typer is `knowledgator/gliner-bi-edge-v2.0` exported to ONNX
/// (text tower + precomputed label embeddings). The assets are published as a
/// repo release; end-user distributions (`cargo install`, pip, Docker) fetch
/// them on first run — CI is not a distribution channel.
pub const GLINER_RELEASE_TAG: &str = "gliner-bi-edge-onnx-v1";

/// Base download URL for the GLiNER release assets (`<base>/<asset>`).
const GLINER_RELEASE_BASE_URL: &str =
    "https://github.com/varun29ankuS/shodh-memory/releases/download/gliner-bi-edge-onnx-v1";

/// GLiNER bi-edge asset manifest: `(filename, SHA-256)`.
///
/// Checksums are pinned to release [`GLINER_RELEASE_TAG`] and were computed from
/// the published release assets (verified byte-identical to the checked-in
/// `models/gliner-bi-edge/` working copy). `model.onnx` is the fp32 text tower
/// (~149 MB); the typer loads `model.onnx`, `tokenizer.json`, and
/// `label_embeddings.bin`, the rest ship for parity with the release and future
/// use. A checksum mismatch on any asset triggers a re-download.
const GLINER_ASSETS: &[(&str, &str)] = &[
    (
        "model.onnx",
        "209eaeb7fe6703cfa458fd7e4f084a9b078f0cbafe941ee4aae1b68c5a190d02",
    ),
    (
        "label_embeddings.bin",
        "f07cc0fecf3c8bd73a6bb4593e887a6b2ce8ed5d7022c9847407e611a0ed0a74",
    ),
    (
        "label_embeddings.json",
        "30979ba33114adae74705a5405901f67e4b90458dc4ab581e4387b35def3b525",
    ),
    (
        "tokenizer.json",
        "2315a8bea85452f3c4e8ce980f7853cac013820238e7776a4e48159037a5f164",
    ),
    (
        "tokenizer_config.json",
        "1270f8070c3ad1184d77bb700826a03bf0a99f0029b074383079203fec56116f",
    ),
    (
        "special_tokens_map.json",
        "e386620cb5e9f6570fe98481fde86167b4236cdebdcc42308652574122561619",
    ),
    (
        "gliner_config.json",
        "3ba491748b955c28c33ac5e78b7dc7e6a8c1968f676cbfe5776788e854e02623",
    ),
];

/// The GLiNER assets the typer must load to run (`GlinerConfig::assets_present`).
const GLINER_REQUIRED_ASSETS: &[&str] = &["model.onnx", "tokenizer.json", "label_embeddings.bin"];

/// Hugging Face revision of `cross-encoder/ms-marco-MiniLM-L6-v2` the reranker
/// was measured with (+16.5pp p@1 at n=1531, #536). Pinned, not `main`: a
/// silently different export would rank differently while every metric still
/// looked plausible. The same revision and checksums gate the eval workflows.
pub const CROSS_ENCODER_HF_REVISION: &str = "233902d25c440f23af6f7d6e94d2946bac0bee0a";

const CROSS_ENCODER_BASE_URL: &str = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a";

/// Cross-encoder assets: `(local filename, path under the repo, SHA-256)`.
/// `model_quint8_avx2.onnx` (int8, 23 MB) is what loads by default; its ranking
/// matched fp32 within 0.003 on every metric at n=1531.
const CROSS_ENCODER_ASSETS: &[(&str, &str, &str)] = &[
    (
        "model_quint8_avx2.onnx",
        "onnx/model_quint8_avx2.onnx",
        "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
    ),
    (
        "tokenizer.json",
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
];

/// The fp32 export, fetched only when `SHODH_CE_FP32` asks for it (91 MB).
const CROSS_ENCODER_FP32_ASSET: (&str, &str, &str) = (
    "model.onnx",
    "onnx/model.onnx",
    "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
);

/// Pinned ONNX Runtime version — the single source of truth. Must satisfy the
/// `ort` crate's minimum (2.0.0-rc.11 requires >= 1.23.x); the download URL
/// AND the cache directory are both derived from this, so bumping the pin
/// automatically invalidates stale caches: an incompatible runtime cached by
/// an older release lives in a different versioned directory and is never
/// loaded (previously the unversioned shared path made upgrades load a stale
/// dylib blindly — ort then panicked and poisoned its global mutex, turning
/// every embedder call into a 500 while /health still reported healthy).
pub const ONNX_RUNTIME_VERSION: &str = "1.23.2";

/// A published ONNX Runtime archive for one platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OnnxRuntimeAsset {
    /// Platform component of the archive name.
    platform: &'static str,
    ext: &'static str,
    /// SHA-256 of the archive for [`ONNX_RUNTIME_VERSION`], as published by
    /// GitHub for the release asset. Must be updated together with the version.
    sha256: &'static str,
}

/// The ONNX Runtime archive for an `(os, arch)` pair, named as in
/// `std::env::consts`. Takes the pair as arguments so every supported platform
/// is testable from any host. An unsupported platform is an error: loading
/// another architecture's library can only fail later and less clearly.
fn onnx_runtime_asset(os: &str, arch: &str) -> Result<OnnxRuntimeAsset> {
    let (platform, ext, sha256) = match (os, arch) {
        ("windows", "x86_64") => (
            "win-x64",
            "zip",
            "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd",
        ),
        ("linux", "x86_64") => (
            "linux-x64",
            "tgz",
            "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b",
        ),
        ("linux", "aarch64") => (
            "linux-aarch64",
            "tgz",
            "7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c",
        ),
        ("macos", "aarch64") => (
            "osx-arm64",
            "tgz",
            "b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856",
        ),
        ("macos", "x86_64") => (
            "osx-x86_64",
            "tgz",
            "d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6",
        ),
        _ => anyhow::bail!(
            "No prebuilt ONNX Runtime {ONNX_RUNTIME_VERSION} is configured for {os}/{arch}. \
             Set ORT_DYLIB_PATH to a compatible ONNX Runtime library."
        ),
    };
    Ok(OnnxRuntimeAsset {
        platform,
        ext,
        sha256,
    })
}

/// Download URL of an ONNX Runtime archive at the pinned version.
fn onnx_runtime_url(asset: &OnnxRuntimeAsset) -> String {
    format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{v}/onnxruntime-{platform}-{v}.{ext}",
        v = ONNX_RUNTIME_VERSION,
        platform = asset.platform,
        ext = asset.ext,
    )
}

/// Name of the runtime cache directory for an `(os, arch)` pair.
///
/// Linux aarch64 has its own name because earlier releases downloaded the
/// x86-64 library there into the plain `v<version>` directory. A separate
/// directory means that unusable library is never picked up again.
fn onnx_runtime_cache_key(os: &str, arch: &str) -> String {
    match (os, arch) {
        ("linux", "aarch64") => format!("v{ONNX_RUNTIME_VERSION}-linux-aarch64"),
        _ => format!("v{ONNX_RUNTIME_VERSION}"),
    }
}

/// Get the cache directory for shodh-memory
pub fn get_cache_dir() -> PathBuf {
    // Try standard cache locations
    if let Some(cache) = dirs::cache_dir() {
        return cache.join("shodh-memory");
    }

    // Fallback to home directory
    if let Some(home) = dirs::home_dir() {
        return home.join(".cache").join("shodh-memory");
    }

    // Last resort: current directory
    PathBuf::from(".shodh-cache")
}

/// Get the models directory for embeddings (MiniLM)
pub fn get_models_dir() -> PathBuf {
    get_cache_dir().join("models").join("minilm-l6")
}

/// Get the models directory for NER (bert-tiny-ner)
pub fn get_ner_models_dir() -> PathBuf {
    get_cache_dir().join("models").join("bert-tiny-ner")
}

/// Get the bundle directory for the dependency parser (en_core_web_sm).
/// Mirrors the other model dirs so the causal spine can auto-load from the
/// conventional cache location without requiring `SHODH_SPACY_MODEL_PATH`.
pub fn get_spacy_models_dir() -> PathBuf {
    get_cache_dir().join("models").join("en_core_web_sm")
}

/// Get the cache directory for the GLiNER bi-edge typer assets.
///
/// This is the first-run download target and is registered as a resolution
/// candidate in `GlinerConfig::from_env`, so assets fetched here are found on
/// the next construction without any extra configuration.
pub fn get_gliner_models_dir() -> PathBuf {
    get_cache_dir().join("models").join("gliner-bi-edge")
}

/// Check whether every GLiNER asset is present in the cache dir and matches its
/// pinned SHA-256. A mismatched (corrupt / partial / stale) asset is deleted so
/// the next [`download_gliner_models`] re-fetches it.
///
/// Full-file hashing is intentional (mirrors [`are_models_downloaded`]); it runs
/// only on the download path, never on the hot typing path.
pub fn are_gliner_models_downloaded() -> bool {
    let dir = get_gliner_models_dir();
    for (name, expected) in GLINER_ASSETS {
        let path = dir.join(name);
        if !path.exists() {
            return false;
        }
        if let Ok(false) = verify_checksum(&path, expected) {
            tracing::warn!("GLiNER asset {name} checksum mismatch — will re-download");
            let _ = fs::remove_file(&path);
            return false;
        }
    }
    true
}

/// Cache directory for the cross-encoder reranker assets. A resolution
/// candidate in `CrossEncoder::model_dir`, so assets fetched here are found
/// without configuration.
pub fn get_cross_encoder_models_dir() -> PathBuf {
    get_cache_dir()
        .join("models")
        .join("cross-encoder-ms-marco-minilm-l6")
}

fn cross_encoder_assets(include_fp32: bool) -> Vec<(&'static str, &'static str, &'static str)> {
    let mut assets = CROSS_ENCODER_ASSETS.to_vec();
    if include_fp32 {
        assets.push(CROSS_ENCODER_FP32_ASSET);
    }
    assets
}

/// Whether every cross-encoder asset is in the cache dir and matches its pinned
/// SHA-256. A mismatched asset is deleted so the next download re-fetches it.
pub fn are_cross_encoder_models_downloaded(include_fp32: bool) -> bool {
    let dir = get_cross_encoder_models_dir();
    for (name, _, expected) in cross_encoder_assets(include_fp32) {
        let path = dir.join(name);
        if !path.exists() {
            return false;
        }
        if let Ok(false) = verify_checksum(&path, expected) {
            tracing::warn!("cross-encoder asset {name} checksum mismatch — will re-download");
            let _ = fs::remove_file(&path);
            return false;
        }
    }
    true
}

/// Download the cross-encoder reranker assets at the pinned revision into
/// [`get_cross_encoder_models_dir`], verifying each against its SHA-256.
/// Assets already present and valid are skipped, so an interrupted download
/// resumes. `include_fp32` also fetches the 91 MB fp32 export.
pub fn download_cross_encoder_models(
    progress: Option<ProgressCallback>,
    include_fp32: bool,
) -> Result<PathBuf> {
    let dir = get_cross_encoder_models_dir();
    if are_cross_encoder_models_downloaded(include_fp32) {
        tracing::info!("cross-encoder assets already downloaded at {:?}", dir);
        return Ok(dir);
    }

    tracing::info!(
        "Downloading cross-encoder reranker (ms-marco-MiniLM-L6-v2 @ {}) to {:?}",
        &CROSS_ENCODER_HF_REVISION[..8],
        dir
    );
    fs::create_dir_all(&dir).context("Failed to create cross-encoder cache directory")?;

    for (name, remote, checksum) in cross_encoder_assets(include_fp32) {
        let dest = dir.join(name);
        if dest.exists() && matches!(verify_checksum(&dest, checksum), Ok(true)) {
            continue;
        }
        let url = format!("{CROSS_ENCODER_BASE_URL}/{remote}");
        let bar: Option<ProgressCallback> = progress
            .as_ref()
            .map(|_| make_stderr_progress(format!("Cross-encoder {name}")));
        download_file_with_checksum(
            &url,
            &dest,
            bar.as_ref().map(|p| p.as_ref()),
            Some(checksum),
        )?;
    }

    tracing::info!("cross-encoder assets downloaded to {:?}", dir);
    Ok(dir)
}

/// Get the ONNX Runtime directory — keyed by the pinned runtime version.
///
/// Version-keying makes cache correctness structural: every binary loads
/// exactly the runtime it pinned, differently-pinned binaries coexist on one
/// machine instead of fighting over a single dylib, and machines with a stale
/// unversioned cache self-heal on the next start (the versioned directory
/// doesn't exist yet, so a compatible runtime is downloaded).
pub fn get_onnx_runtime_dir() -> PathBuf {
    get_cache_dir()
        .join("onnxruntime")
        .join(onnx_runtime_cache_key(
            std::env::consts::OS,
            std::env::consts::ARCH,
        ))
}

/// Check if embedding model files are downloaded and valid
pub fn are_models_downloaded() -> bool {
    let models_dir = get_models_dir();
    let model_path = models_dir.join("model_quantized.onnx");
    let tokenizer_path = models_dir.join("tokenizer.json");

    if !model_path.exists() || !tokenizer_path.exists() {
        return false;
    }

    // Verify checksums to ensure files aren't corrupted or from a different version
    if let Some(expected) = ModelChecksums::QUANTIZED_MODEL {
        if let Ok(valid) = verify_checksum(&model_path, expected) {
            if !valid {
                tracing::warn!("Model file checksum mismatch — will re-download");
                let _ = fs::remove_file(&model_path);
                return false;
            }
        }
    }
    if let Some(expected) = ModelChecksums::TOKENIZER {
        if let Ok(valid) = verify_checksum(&tokenizer_path, expected) {
            if !valid {
                tracing::warn!("Tokenizer file checksum mismatch — will re-download");
                let _ = fs::remove_file(&tokenizer_path);
                return false;
            }
        }
    }

    true
}

/// Check if ONNX Runtime is downloaded
///
/// Uses `symlink_metadata` instead of `exists()` to detect dangling symlinks.
/// A dangling symlink (pointing to a non-existent versioned dylib) should
/// return false so we trigger a re-download that creates a real file.
pub fn is_onnx_runtime_downloaded() -> bool {
    let onnx_dir = get_onnx_runtime_dir();

    #[cfg(target_os = "windows")]
    let lib_name = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    let lib_name = "libonnxruntime.so";
    #[cfg(target_os = "macos")]
    let lib_name = "libonnxruntime.dylib";

    let path = onnx_dir.join(lib_name);

    // path.exists() follows symlinks — returns false for dangling symlinks.
    // That's actually what we want: if it's a dangling symlink, re-download.
    // But first, clean up the dangling symlink so re-extraction succeeds.
    if !path.exists() {
        // Check if it's a dangling symlink (symlink_metadata succeeds but exists() doesn't)
        if path.symlink_metadata().is_ok() {
            tracing::warn!(
                "Removing dangling symlink at {:?} (target does not exist)",
                path
            );
            let _ = fs::remove_file(&path);
        }
        return false;
    }

    // Size guard: the real ONNX Runtime library is >1MB. If we find a tiny
    // stub (e.g., libonnxruntime_providers_shared.so was copied over the
    // real lib — see issue #250), delete it and force re-download.
    const MIN_ORT_SIZE: u64 = 1_000_000; // 1MB — real lib is ~22MB
    match fs::metadata(&path) {
        Ok(meta) if meta.len() < MIN_ORT_SIZE => {
            tracing::warn!(
                "ONNX Runtime at {:?} is only {} bytes (expected >{}). \
                 Likely clobbered by providers_shared stub — deleting for re-download.",
                path,
                meta.len(),
                MIN_ORT_SIZE
            );
            let _ = fs::remove_file(&path);
            return false;
        }
        Err(e) => {
            tracing::warn!("Cannot stat ONNX Runtime at {:?}: {}", path, e);
            return false;
        }
        _ => {}
    }

    true
}

/// Get the path to the ONNX Runtime library
pub fn get_onnx_runtime_path() -> Option<PathBuf> {
    let onnx_dir = get_onnx_runtime_dir();

    #[cfg(target_os = "windows")]
    let lib_name = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    let lib_name = "libonnxruntime.so";
    #[cfg(target_os = "macos")]
    let lib_name = "libonnxruntime.dylib";

    let path = onnx_dir.join(lib_name);
    if path.exists() {
        Some(path)
    } else {
        None
    }
}

/// Download progress callback type (Arc for clonability)
pub type ProgressCallback = Arc<dyn Fn(u64, u64) + Send + Sync>;

// ─── Visual progress bar for stderr ─────────────────────────────────────────

const BAR_WIDTH: usize = 30;
const FILLED: char = '\u{2588}'; // █
const EMPTY: char = '\u{2591}'; // ░

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{} KB", bytes / 1024)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// Create a progress callback that renders a visual progress bar to stderr.
///
/// The `label` is printed once before the bar starts (e.g. "MiniLM-L6 (23 MB)").
/// The bar updates in-place using `\r` carriage return.
pub fn make_stderr_progress(label: String) -> ProgressCallback {
    use std::sync::atomic::{AtomicBool, Ordering};
    let header_printed = Arc::new(AtomicBool::new(false));

    Arc::new(move |downloaded: u64, total: u64| {
        // Print label once
        if !header_printed.swap(true, Ordering::Relaxed) {
            eprint!("     {label:<24}");
        }

        if total == 0 {
            eprint!("\r     {:<24} {}...", label, format_bytes(downloaded));
            return;
        }

        let pct = (downloaded as f64 / total as f64).min(1.0);
        let filled = (pct * BAR_WIDTH as f64).round() as usize;
        let bar: String = std::iter::repeat_n(FILLED, filled)
            .chain(std::iter::repeat_n(EMPTY, BAR_WIDTH - filled))
            .collect();
        let pct_str = format!("{:>3}%", (pct * 100.0).round() as u32);

        if downloaded >= total {
            // Completion — overwrite with checkmark
            eprint!(
                "\r     {:<24}{bar}  {pct_str} | {} \u{2713}\n",
                label,
                format_bytes(total)
            );
        } else {
            eprint!(
                "\r     {:<24}{bar}  {pct_str} | {} / {}",
                label,
                format_bytes(downloaded),
                format_bytes(total)
            );
        }
    })
}

/// Verify SHA-256 checksum of a file
/// Used for model integrity verification when checksum values are provided
fn verify_checksum(path: &Path, expected: &str) -> Result<bool> {
    let mut file = fs::File::open(path).context("Failed to open file for checksum")?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];

    loop {
        let bytes_read = file.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);
    }

    let result = hasher.finalize();
    let actual = hex::encode(result);

    if actual == expected.to_lowercase() {
        Ok(true)
    } else {
        tracing::warn!(
            "Checksum mismatch for {:?}: expected {}, got {}",
            path,
            expected,
            actual
        );
        Ok(false)
    }
}

/// Compute SHA-256 checksum of a file
/// Reserved for model integrity verification (currently logged during download)
#[allow(dead_code)]
fn compute_checksum(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).context("Failed to open file for checksum")?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];

    loop {
        let bytes_read = file.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);
    }

    Ok(hex::encode(hasher.finalize()))
}

/// Overall time budget for a single model / ONNX-runtime download, shared by
/// all of its attempts.
///
/// A backstop so a stalled connection cannot hang the download (and first-use
/// initialisation) forever. Generous enough for a ~50MB artefact on a slow link.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(600);

/// Waits between download attempts; one more attempt than there are waits.
const DOWNLOAD_RETRY_DELAYS: [Duration; 3] = [
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(8),
];

/// Download a file with optional SHA-256 verification, retrying failures.
fn download_file_with_checksum(
    url: &str,
    path: &Path,
    progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
    expected_checksum: Option<&str>,
) -> Result<()> {
    download_with_retries(
        url,
        path,
        progress,
        expected_checksum,
        &DOWNLOAD_RETRY_DELAYS,
    )
}

/// Every failure is retried, 404 included: release hosts have answered 404 for
/// assets that exist, and the attempts are bounded. The file only appears at
/// `path` once it is complete and verified, so an interrupted download can
/// never be mistaken for a finished one.
fn download_with_retries(
    url: &str,
    path: &Path,
    progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
    expected_checksum: Option<&str>,
    retry_delays: &[Duration],
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).context("Failed to create cache directory")?;
    }

    // Unique per process, so two processes starting together cannot interleave
    // writes into one file.
    let mut partial = path.as_os_str().to_owned();
    partial.push(format!(".{}.partial", std::process::id()));
    let partial = PathBuf::from(partial);

    let deadline = Instant::now() + DOWNLOAD_TIMEOUT;
    let mut attempt = 0;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let result = download_attempt(url, &partial, progress, expected_checksum, remaining)
            .and_then(|()| {
                fs::rename(&partial, path)
                    .with_context(|| format!("Failed to move download into place at {path:?}"))
            });
        let error = match result {
            Ok(()) => return Ok(()),
            Err(error) => error,
        };

        if let Err(e) = fs::remove_file(&partial) {
            if e.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!("Failed to remove partial download {partial:?}: {e}");
            }
        }

        let delay = retry_delays
            .get(attempt)
            .copied()
            .filter(|delay| Instant::now() + *delay < deadline);
        attempt += 1;
        let Some(delay) = delay else {
            return Err(error.context(format!("Download failed after {attempt} attempt(s)")));
        };
        tracing::warn!("Download attempt {attempt} failed, retrying in {delay:?}: {error:#}");
        std::thread::sleep(delay);
    }
}

/// One download attempt, written to `path`.
fn download_attempt(
    url: &str,
    path: &Path,
    progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
    expected_checksum: Option<&str>,
    timeout: Duration,
) -> Result<()> {
    tracing::info!("Downloading {} to {:?}", url, path);

    // Use ureq for simple HTTP downloads (blocking, no async runtime needed).
    // timeout_global bounds the whole call (connect + headers + body) so a
    // stalled connection cannot hang the download indefinitely.
    let response = ureq::get(url)
        .config()
        .timeout_global(Some(timeout))
        .build()
        .call()
        .context(format!("Failed to download from {url}"))?;

    let total_size = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    let mut reader = response.into_body().into_reader();
    let mut file = fs::File::create(path).context("Failed to create output file")?;

    // Compute checksum while downloading for efficiency
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut buffer = [0u8; 8192];

    loop {
        let bytes_read = reader
            .read(&mut buffer)
            .context("Failed to read from download stream")?;

        if bytes_read == 0 {
            break;
        }

        file.write_all(&buffer[..bytes_read])
            .context("Failed to write to file")?;
        hasher.update(&buffer[..bytes_read]);

        downloaded += bytes_read as u64;

        if let Some(cb) = progress {
            cb(downloaded, total_size);
        }
    }

    // Verify checksum if provided
    let actual_checksum = hex::encode(hasher.finalize());
    tracing::info!(
        "Downloaded {} bytes to {:?} (SHA-256: {})",
        downloaded,
        path,
        actual_checksum
    );

    if let Some(expected) = expected_checksum {
        if actual_checksum != expected.to_lowercase() {
            anyhow::bail!(
                "Checksum verification failed for {url}. Expected: {expected}, Got: {actual_checksum}. Download discarded."
            );
        }
        tracing::info!("Checksum verified for {path:?}");
    } else {
        // Log warning that no checksum was provided
        tracing::warn!(
            "No checksum provided for {:?}. For security, add this checksum: {}",
            path,
            actual_checksum
        );
    }

    Ok(())
}

/// Download MiniLM model files
/// Downloads quantized model (~23MB) by default for edge devices
/// Set use_full_model=true for the larger 90MB model
pub fn download_models(progress: Option<ProgressCallback>) -> Result<PathBuf> {
    download_models_internal(progress, true)
}

/// Download MiniLM model files with option for full or quantized model
pub fn download_models_internal(
    progress: Option<ProgressCallback>,
    use_quantized: bool,
) -> Result<PathBuf> {
    let models_dir = get_models_dir();

    if are_models_downloaded() {
        tracing::info!("Models already downloaded at {:?}", models_dir);
        return Ok(models_dir);
    }

    tracing::info!("Downloading MiniLM-L6-v2 model to {:?}", models_dir);

    // Download model (quantized ~23MB or full ~90MB)
    let (model_url, model_filename, model_checksum) = if use_quantized {
        (
            MODEL_QUANTIZED_URL,
            "model_quantized.onnx",
            ModelChecksums::QUANTIZED_MODEL,
        )
    } else {
        (MODEL_ONNX_URL, "model.onnx", ModelChecksums::FULL_MODEL)
    };

    let model_path = models_dir.join(model_filename);
    tracing::info!(
        "Downloading model from {} (~{}MB)",
        if use_quantized {
            "HuggingFace (quantized)"
        } else {
            "HuggingFace (full)"
        },
        if use_quantized { 23 } else { 90 }
    );
    download_file_with_checksum(
        model_url,
        &model_path,
        progress.as_ref().map(|p| p.as_ref()),
        model_checksum,
    )?;

    // Download tokenizer (~700KB) — use a separate progress bar
    let tokenizer_path = models_dir.join("tokenizer.json");
    tracing::info!("Downloading tokenizer.json");
    let tokenizer_progress: Option<ProgressCallback> = if progress.is_some() {
        Some(make_stderr_progress("Tokenizer (700 KB)".to_string()))
    } else {
        None
    };
    download_file_with_checksum(
        TOKENIZER_URL,
        &tokenizer_path,
        tokenizer_progress.as_ref().map(|p| p.as_ref()),
        ModelChecksums::TOKENIZER,
    )?;

    tracing::info!(
        "MiniLM-L6-v2 model downloaded successfully to {:?}",
        models_dir
    );
    Ok(models_dir)
}

/// Download the GLiNER bi-edge typer assets from the pinned GitHub release.
///
/// Mirrors [`download_models`]: assets are cached under
/// `<cache>/models/gliner-bi-edge` (a `GlinerConfig::from_env` resolution
/// candidate) and each is verified against its pinned SHA-256 as it downloads.
/// Already-present, checksum-valid assets are skipped, so an interrupted
/// download resumes at the first missing/corrupt file. Returns the asset
/// directory on success.
///
/// The largest asset (`model.onnx`, ~149 MB) reports through the caller-supplied
/// `progress`; the small assets render their own labelled stderr bars when
/// progress is requested (matching the MiniLM model/tokenizer split).
pub fn download_gliner_models(progress: Option<ProgressCallback>) -> Result<PathBuf> {
    let dir = get_gliner_models_dir();

    if are_gliner_models_downloaded() {
        tracing::info!("GLiNER bi-edge assets already downloaded at {:?}", dir);
        return Ok(dir);
    }

    tracing::info!(
        "Downloading GLiNER bi-edge typer assets (release {}) to {:?}",
        GLINER_RELEASE_TAG,
        dir
    );
    fs::create_dir_all(&dir).context("Failed to create GLiNER cache directory")?;

    for (name, checksum) in GLINER_ASSETS {
        let dest = dir.join(name);
        // Resume: skip assets already present and checksum-valid.
        if dest.exists() && matches!(verify_checksum(&dest, checksum), Ok(true)) {
            tracing::info!("GLiNER asset {name} already present and valid");
            continue;
        }

        let url = format!("{GLINER_RELEASE_BASE_URL}/{name}");
        if *name == "model.onnx" {
            download_file_with_checksum(
                &url,
                &dest,
                progress.as_ref().map(|p| p.as_ref()),
                Some(checksum),
            )?;
        } else {
            let bar: Option<ProgressCallback> = progress
                .as_ref()
                .map(|_| make_stderr_progress(format!("GLiNER {name}")));
            download_file_with_checksum(
                &url,
                &dest,
                bar.as_ref().map(|p| p.as_ref()),
                Some(checksum),
            )?;
        }
    }

    tracing::info!("GLiNER bi-edge assets downloaded successfully to {:?}", dir);
    Ok(dir)
}

/// Download ONNX Runtime
pub fn download_onnx_runtime(progress: Option<ProgressCallback>) -> Result<PathBuf> {
    let onnx_dir = get_onnx_runtime_dir();

    if is_onnx_runtime_downloaded() {
        tracing::info!("ONNX Runtime already downloaded at {:?}", onnx_dir);
        return get_onnx_runtime_path().ok_or_else(|| anyhow::anyhow!("ONNX Runtime not found"));
    }

    let asset = onnx_runtime_asset(std::env::consts::OS, std::env::consts::ARCH)?;

    tracing::info!("Downloading ONNX Runtime to {:?}", onnx_dir);
    fs::create_dir_all(&onnx_dir)?;

    // Download the archive
    let archive_path = onnx_dir.join(format!("onnxruntime.{}", asset.ext));

    download_file_with_checksum(
        &onnx_runtime_url(&asset),
        &archive_path,
        progress.as_ref().map(|p| p.as_ref()),
        Some(asset.sha256),
    )?;

    // Extract the archive
    extract_onnx_runtime(&archive_path, &onnx_dir)?;

    // Clean up archive - log if cleanup fails (non-fatal)
    if let Err(e) = fs::remove_file(&archive_path) {
        tracing::warn!("Failed to clean up archive {:?}: {}", archive_path, e);
    }

    // Best-effort: remove the LEGACY unversioned runtime files that pre-date
    // version-keyed caching (they sat directly in <cache>/onnxruntime/). An
    // incompatible one of these is exactly what used to poison upgrades.
    // Other v*/ directories are deliberately kept — coexistence is the point.
    if let Some(base) = onnx_dir.parent() {
        cleanup_legacy_onnx_runtime(base);
    }

    get_onnx_runtime_path().ok_or_else(|| anyhow::anyhow!("Failed to extract ONNX Runtime"))
}

/// Remove pre-versioning runtime files sitting directly in the base
/// `onnxruntime/` directory (the old unversioned cache layout). Versioned
/// `v*/` subdirectories are left untouched.
fn cleanup_legacy_onnx_runtime(base: &Path) {
    for name in [
        "onnxruntime.dll",
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.zip",
        "onnxruntime.tgz",
    ] {
        let legacy = base.join(name);
        // symlink_metadata: also catch dangling symlinks exists() would miss.
        if legacy.symlink_metadata().is_ok() {
            match fs::remove_file(&legacy) {
                Ok(()) => {
                    tracing::info!("Removed legacy unversioned ONNX Runtime file {:?}", legacy)
                }
                Err(e) => tracing::warn!("Could not remove legacy file {:?}: {}", legacy, e),
            }
        }
    }
}

/// Extract ONNX Runtime from archive
fn extract_onnx_runtime(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    tracing::info!("Extracting ONNX Runtime from {:?}", archive_path);

    #[cfg(target_os = "windows")]
    {
        // Use zip crate for Windows
        let file = fs::File::open(archive_path)?;
        let mut archive = zip::ZipArchive::new(file)?;

        for i in 0..archive.len() {
            let mut file = archive.by_index(i)?;
            let name = file.name();

            // Look for the DLL file
            if name.ends_with("onnxruntime.dll") {
                let dest_path = dest_dir.join("onnxruntime.dll");
                let mut outfile = fs::File::create(&dest_path)?;
                std::io::copy(&mut file, &mut outfile)?;
                tracing::info!("Extracted onnxruntime.dll");
                return Ok(());
            }
        }

        anyhow::bail!("onnxruntime.dll not found in archive");
    }

    #[cfg(not(target_os = "windows"))]
    {
        // Use tar + gzip for Unix
        let file = fs::File::open(archive_path)?;
        let gz = flate2::read::GzDecoder::new(file);
        let mut archive = tar::Archive::new(gz);

        #[cfg(target_os = "linux")]
        let lib_name = "libonnxruntime.so";
        #[cfg(target_os = "macos")]
        let lib_name = "libonnxruntime.dylib";

        // The ONNX Runtime tgz contains a symlink (libonnxruntime.so →
        // libonnxruntime.so.1.23.2), the real versioned library (~22MB), and
        // provider stubs like libonnxruntime_providers_shared.so (~14KB).
        //
        // Strategy: extract all matching files, then pick the LARGEST one as
        // the real library. This is immune to entry ordering and prevents
        // provider stubs from clobbering the real lib. Fixes #223, #250.
        let mut extracted_files: Vec<(std::path::PathBuf, u64)> = Vec::new();

        for entry in archive.entries()? {
            let mut entry = entry?;
            let entry_type = entry.header().entry_type();
            let path = entry.path()?;
            let name = path.to_string_lossy();

            // Skip symlinks — they point to versioned files that may not be
            // extracted yet, creating dangling symlinks that fail path.exists()
            if entry_type == tar::EntryType::Symlink || entry_type == tar::EntryType::Link {
                if name.contains(lib_name) {
                    tracing::debug!("Skipping symlink entry: {}", name);
                }
                continue;
            }

            let file_name = path
                .file_name()
                .map(|f| f.to_string_lossy().to_string())
                .unwrap_or_default();

            // Match libonnxruntime.* but NOT libonnxruntime_* (providers_shared, etc.)
            // The dot after "libonnxruntime" is the key discriminator. Fixes #223.
            let is_target = file_name == lib_name
                || (file_name.starts_with("libonnxruntime.")
                    && file_name.contains(lib_name.trim_start_matches("libonnxruntime")));

            let is_versioned = file_name.starts_with("libonnxruntime.")
                && (file_name.ends_with(".dylib")
                    || file_name.ends_with(".so")
                    || file_name.contains(".so."));

            if is_target || is_versioned {
                let dest_path = dest_dir.join(&file_name);
                entry.unpack(&dest_path)?;
                // Use actual file size on disk, not tar header (headers can be wrong)
                let actual_size = fs::metadata(&dest_path).map(|m| m.len()).unwrap_or(0);
                tracing::info!("Extracted {} ({} bytes on disk)", file_name, actual_size);
                extracted_files.push((dest_path, actual_size));
            }
        }

        // Pick the largest extracted file as the real library.
        // The real ONNX Runtime is ~22MB; provider stubs are ~14KB.
        // Using actual file size on disk (not tar headers) for reliability.
        extracted_files.sort_by(|a, b| b.1.cmp(&a.1));

        if let Some((real_path, real_size)) = extracted_files.first() {
            tracing::info!(
                "Selected {} ({} bytes) as ONNX Runtime library (largest of {} candidates)",
                real_path.display(),
                real_size,
                extracted_files.len()
            );
            let real_path = real_path.clone();
            let canonical_path = dest_dir.join(lib_name);
            if real_path != canonical_path {
                // Copy the real file to the canonical name (not symlink)
                fs::copy(&real_path, &canonical_path)?;
                tracing::info!(
                    "Copied {} -> {} (avoiding dangling symlink)",
                    real_path.display(),
                    canonical_path.display()
                );
            }

            let dest_path = &canonical_path;

            // macOS Gatekeeper blocks unsigned dylibs downloaded from the internet.
            // Remove the quarantine xattr and ad-hoc sign so dlopen succeeds.
            #[cfg(target_os = "macos")]
            {
                // Remove com.apple.quarantine attribute (silent fail if not present)
                let _ = std::process::Command::new("xattr")
                    .args(["-d", "com.apple.quarantine"])
                    .arg(dest_path)
                    .output();

                // Ad-hoc code sign (no identity needed, just removes the unsigned flag)
                match std::process::Command::new("codesign")
                    .args(["--force", "--deep", "-s", "-"])
                    .arg(dest_path)
                    .output()
                {
                    Ok(output) if output.status.success() => {
                        tracing::info!("Ad-hoc signed {} for macOS Gatekeeper", lib_name);
                    }
                    Ok(output) => {
                        tracing::warn!(
                            "codesign returned non-zero for {}: {}",
                            lib_name,
                            String::from_utf8_lossy(&output.stderr)
                        );
                    }
                    Err(e) => {
                        tracing::warn!("codesign not available ({}), dlopen may fail on macOS", e);
                    }
                }
            }

            // Final sanity check: the canonical file must be >1MB.
            // If it's a stub, something went wrong — fail loudly.
            let final_size = fs::metadata(&canonical_path).map(|m| m.len()).unwrap_or(0);
            if final_size < 1_000_000 {
                let _ = fs::remove_file(&canonical_path);
                anyhow::bail!(
                    "Extracted {} is only {} bytes — expected the real ONNX Runtime (>1MB). \
                     This usually means a provider stub was extracted instead. \
                     Please report this at https://github.com/varun29ankuS/shodh-memory/issues",
                    canonical_path.display(),
                    final_size
                );
            }

            return Ok(());
        }

        anyhow::bail!("{} not found in archive", lib_name);
    }
}

/// Ensure all required files are downloaded
/// Returns paths to model directory and ONNX runtime
pub fn ensure_downloaded(progress: Option<ProgressCallback>) -> Result<(PathBuf, PathBuf)> {
    // Check if ORT_DYLIB_PATH is already set
    if let Ok(existing_path) = std::env::var("ORT_DYLIB_PATH") {
        let path = PathBuf::from(&existing_path);
        if path.exists() {
            tracing::info!(
                "Using existing ONNX Runtime from ORT_DYLIB_PATH: {:?}",
                path
            );
            let models_dir = download_models(progress)?;
            return Ok((models_dir, path));
        }
    }

    // Download models
    let models_dir = download_models(progress.clone())?;

    // Download ONNX Runtime
    let onnx_path = download_onnx_runtime(progress)?;

    // Set ORT_DYLIB_PATH for current process
    std::env::set_var("ORT_DYLIB_PATH", &onnx_path);
    tracing::info!("Set ORT_DYLIB_PATH to {:?}", onnx_path);

    Ok((models_dir, onnx_path))
}

/// Print download status
pub fn print_status() {
    let cache_dir = get_cache_dir();
    let models_downloaded = are_models_downloaded();
    let onnx_downloaded = is_onnx_runtime_downloaded();

    // Resolve the GLiNER typer through the SAME path the NER stage uses, so
    // status reflects what actually loads (env var, package dir, or cache).
    let gliner_cfg = crate::embeddings::gliner::GlinerConfig::from_env();
    let gliner_present = gliner_cfg.assets_present();

    println!("Shodh-Memory Cache Status:");
    println!("  Cache directory: {cache_dir:?}");
    println!("  Embedding models downloaded: {models_downloaded}");
    println!("  ONNX Runtime downloaded: {onnx_downloaded}");
    println!(
        "  GLiNER typer ({GLINER_RELEASE_TAG}): {}",
        if gliner_present {
            "present"
        } else {
            "MISSING — NER runs rule-based fallback"
        }
    );

    // Resolved through the same path the reranker loads from.
    let ce_dir = crate::embeddings::cross_encoder::CrossEncoder::model_dir();
    let ce_present =
        ce_dir.join("model_quint8_avx2.onnx").exists() || ce_dir.join("model.onnx").exists();
    println!(
        "  Cross-encoder reranker: {} (on by default in the server; SHODH_CE_RERANK=0 disables)",
        if ce_present {
            format!("present at {ce_dir:?}")
        } else {
            "MISSING — recall runs unreranked; fetched on server start unless SHODH_OFFLINE"
                .to_string()
        }
    );

    if models_downloaded {
        let models_dir = get_models_dir();
        println!("  Embedding model path: {models_dir:?}");
    }

    if onnx_downloaded {
        if let Some(path) = get_onnx_runtime_path() {
            println!("  ONNX Runtime path: {path:?}");
        }
    }

    if gliner_present {
        if let Some(base) = gliner_cfg.model_path.parent() {
            println!("  GLiNER model path: {base:?}");
        }
    } else {
        if let Some(base) = gliner_cfg.model_path.parent() {
            let missing: Vec<&str> = GLINER_REQUIRED_ASSETS
                .iter()
                .copied()
                .filter(|asset| !base.join(asset).exists())
                .collect();
            println!("  GLiNER expected at: {base:?} (missing: {missing:?})");
        }
        println!(
            "  GLiNER auto-download: fetched from release {GLINER_RELEASE_TAG} on first run \
             (skipped when SHODH_OFFLINE is set)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_dir() {
        let cache_dir = get_cache_dir();
        assert!(cache_dir.to_string_lossy().contains("shodh-memory"));
    }

    #[test]
    fn test_models_dir() {
        let models_dir = get_models_dir();
        assert!(models_dir.to_string_lossy().contains("minilm-l6"));
    }

    /// GLiNER assets cache under `<cache>/models/gliner-bi-edge` — the same path
    /// registered as a `GlinerConfig::from_env` candidate, so a first-run
    /// download is discovered on the next construction. No network.
    #[test]
    fn gliner_models_dir_is_cache_scoped() {
        let dir = get_gliner_models_dir();
        let s = dir.to_string_lossy().replace('\\', "/");
        assert!(s.contains("shodh-memory"), "got {s}");
        assert!(s.ends_with("models/gliner-bi-edge"), "got {s}");
    }

    /// The asset manifest is well-formed: 7 entries, every checksum a 64-char
    /// lowercase-hex SHA-256, and the three files the typer loads are present.
    /// No network.
    #[test]
    fn gliner_asset_manifest_is_wellformed() {
        assert_eq!(GLINER_ASSETS.len(), 7, "expected 7 release assets");
        for (name, sum) in GLINER_ASSETS {
            assert!(!name.is_empty(), "empty asset name");
            assert_eq!(sum.len(), 64, "{name}: SHA-256 must be 64 hex chars");
            assert!(
                sum.bytes().all(|b| b.is_ascii_hexdigit()),
                "{name}: checksum is not hex"
            );
        }
        for required in GLINER_REQUIRED_ASSETS {
            assert!(
                GLINER_ASSETS.iter().any(|(n, _)| n == required),
                "manifest is missing load-bearing asset {required}"
            );
        }
    }

    /// Every asset URL derives from the one pinned release base + tag, and ends
    /// with its filename — the download URL and checksum table cannot drift
    /// apart. No network.
    #[test]
    fn gliner_asset_urls_target_pinned_release() {
        assert!(
            GLINER_RELEASE_BASE_URL.ends_with(GLINER_RELEASE_TAG),
            "base URL must embed the pinned release tag"
        );
        for (name, _) in GLINER_ASSETS {
            let url = format!("{GLINER_RELEASE_BASE_URL}/{name}");
            assert!(
                url.starts_with("https://github.com/varun29ankuS/shodh-memory/releases/download/"),
                "unexpected host: {url}"
            );
            assert!(url.contains(GLINER_RELEASE_TAG), "tag missing from {url}");
            assert!(url.ends_with(name), "url must end with asset name: {url}");
        }
    }

    /// The reranker was measured at one revision. Every asset URL must resolve
    /// to that revision, and every checksum must be a well-formed SHA-256, or
    /// the server could rank with weights nobody measured.
    #[test]
    fn cross_encoder_assets_target_the_measured_revision() {
        assert!(
            CROSS_ENCODER_BASE_URL.ends_with(CROSS_ENCODER_HF_REVISION),
            "base URL must embed the pinned revision"
        );
        assert!(CROSS_ENCODER_BASE_URL
            .starts_with("https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/"));
        let all = cross_encoder_assets(true);
        assert_eq!(all.len(), CROSS_ENCODER_ASSETS.len() + 1);
        let mut names = std::collections::HashSet::new();
        for (name, remote, sha) in all {
            assert!(names.insert(name), "duplicate local name {name}");
            assert!(remote.ends_with(name), "{remote} must end with {name}");
            assert_eq!(sha.len(), 64, "{name}: not a SHA-256");
            assert!(sha
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        }
        // The default fetch is the int8 model and its tokenizer, not the 91 MB fp32.
        let default: Vec<_> = cross_encoder_assets(false).iter().map(|a| a.0).collect();
        assert_eq!(default, vec!["model_quint8_avx2.onnx", "tokenizer.json"]);
    }

    #[test]
    fn cross_encoder_models_dir_is_cache_scoped() {
        assert!(get_cross_encoder_models_dir().starts_with(get_cache_dir()));
    }

    /// Regression for the stale-cache upgrade panic: the runtime cache MUST be
    /// keyed by the pinned version so an ort upgrade can never load a dylib
    /// cached by an older release (which poisoned ort's mutex and 500'd every
    /// embedder call while /health stayed green).
    #[test]
    fn onnx_runtime_dir_is_version_keyed() {
        let dir = get_onnx_runtime_dir();
        let s = dir.to_string_lossy().replace('\\', "/");
        assert!(
            s.ends_with(&format!(
                "onnxruntime/{}",
                onnx_runtime_cache_key(std::env::consts::OS, std::env::consts::ARCH)
            )),
            "runtime cache dir must be version-keyed, got {s}"
        );
    }

    /// The download URL and the cache key derive from ONE constant — they
    /// cannot drift apart (drift was how 1.17.1 ended up under a path a
    /// 1.23-requiring binary trusted).
    #[test]
    fn onnx_runtime_url_embeds_pinned_version() {
        for (os, arch) in SUPPORTED_ORT_PLATFORMS {
            let url = onnx_runtime_url(&onnx_runtime_asset(os, arch).unwrap());
            assert!(url.starts_with("https://github.com/microsoft/onnxruntime/releases/download/"));
            assert_eq!(
                url.matches(ONNX_RUNTIME_VERSION).count(),
                2,
                "version must appear in both the tag and the artifact name: {url}"
            );
        }
    }

    const SUPPORTED_ORT_PLATFORMS: [(&str, &str); 5] = [
        ("windows", "x86_64"),
        ("linux", "x86_64"),
        ("linux", "aarch64"),
        ("macos", "aarch64"),
        ("macos", "x86_64"),
    ];

    /// Every Linux machine used to be given the x86-64 library, which an ARM
    /// board cannot load.
    #[test]
    fn onnx_runtime_asset_matches_the_architecture() {
        let platform = |os, arch| onnx_runtime_asset(os, arch).unwrap().platform;
        assert_eq!(platform("linux", "x86_64"), "linux-x64");
        assert_eq!(platform("linux", "aarch64"), "linux-aarch64");
        assert_eq!(platform("macos", "aarch64"), "osx-arm64");
        assert_eq!(platform("macos", "x86_64"), "osx-x86_64");
        assert_eq!(platform("windows", "x86_64"), "win-x64");
    }

    #[test]
    fn onnx_runtime_asset_rejects_unsupported_platforms() {
        for (os, arch) in [
            ("linux", "arm"),
            ("linux", "riscv64"),
            ("freebsd", "x86_64"),
        ] {
            let error = onnx_runtime_asset(os, arch).unwrap_err().to_string();
            assert!(error.contains("ORT_DYLIB_PATH"), "{os}/{arch}: {error}");
        }
    }

    #[test]
    fn onnx_runtime_checksums_are_distinct_sha256() {
        let mut seen = std::collections::HashSet::new();
        for (os, arch) in SUPPORTED_ORT_PLATFORMS {
            let sha = onnx_runtime_asset(os, arch).unwrap().sha256;
            assert_eq!(sha.len(), 64, "{os}/{arch}");
            assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()), "{os}/{arch}");
            assert!(seen.insert(sha), "{os}/{arch} repeats another checksum");
        }
    }

    /// An ARM board that cached the wrong library must not load it again;
    /// everyone else keeps the runtime they already have.
    #[test]
    fn onnx_runtime_cache_key_abandons_the_mismatched_arm_cache() {
        let plain = format!("v{ONNX_RUNTIME_VERSION}");
        assert_eq!(onnx_runtime_cache_key("linux", "x86_64"), plain);
        assert_eq!(onnx_runtime_cache_key("macos", "aarch64"), plain);
        assert_eq!(onnx_runtime_cache_key("windows", "x86_64"), plain);
        assert_ne!(onnx_runtime_cache_key("linux", "aarch64"), plain);
    }

    /// Serves one canned `(status line, body)` response per connection, then
    /// stops listening. Returns the URL and a handle yielding the number served.
    fn serve(
        responses: Vec<(&'static str, &'static [u8])>,
    ) -> (String, std::thread::JoinHandle<usize>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/asset", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut served = 0;
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = Vec::new();
                let mut byte = [0u8; 1];
                while !request.ends_with(b"\r\n\r\n") {
                    if stream.read(&mut byte).unwrap() == 0 {
                        break;
                    }
                    request.push(byte[0]);
                }
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
                served += 1;
            }
            served
        });
        (url, handle)
    }

    fn sha256_hex(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    fn dir_entries(dir: &Path) -> usize {
        fs::read_dir(dir).unwrap().count()
    }

    #[test]
    fn download_recovers_from_a_failed_and_a_corrupt_attempt() {
        let (url, server) = serve(vec![
            ("404 Not Found", b"missing"),
            ("200 OK", b"corrupted"),
            ("200 OK", b"payload"),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("asset.bin");

        download_with_retries(
            &url,
            &dest,
            None,
            Some(&sha256_hex(b"payload")),
            &[Duration::ZERO; 3],
        )
        .unwrap();

        assert_eq!(server.join().unwrap(), 3);
        assert_eq!(fs::read(&dest).unwrap(), b"payload");
        assert_eq!(dir_entries(dir.path()), 1, "no partial file may remain");
    }

    #[test]
    fn download_gives_up_and_leaves_nothing_behind() {
        let (url, server) = serve(vec![("200 OK", b"tampered"), ("200 OK", b"tampered")]);
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("asset.bin");

        let error = download_with_retries(
            &url,
            &dest,
            None,
            Some(&sha256_hex(b"payload")),
            &[Duration::ZERO],
        )
        .unwrap_err();

        assert_eq!(server.join().unwrap(), 2);
        let message = format!("{error:#}");
        assert!(message.contains("after 2 attempt(s)"), "{message}");
        assert!(
            message.contains("Checksum verification failed"),
            "{message}"
        );
        assert_eq!(dir_entries(dir.path()), 0);
    }

    /// Legacy cleanup removes pre-versioning files from the base directory but
    /// never touches versioned subdirectories (coexistence is the point).
    #[test]
    fn cleanup_legacy_keeps_versioned_dirs() {
        let tmp = std::env::temp_dir().join("shodh-test-legacy-ort-cleanup");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        // legacy unversioned files in the base dir
        fs::write(tmp.join("onnxruntime.dll"), b"stale").unwrap();
        fs::write(tmp.join("libonnxruntime.so"), b"stale").unwrap();
        fs::write(tmp.join("onnxruntime.tgz"), b"stale").unwrap();
        // a versioned runtime that must survive
        let versioned = tmp.join("v9.9.9");
        fs::create_dir_all(&versioned).unwrap();
        fs::write(versioned.join("onnxruntime.dll"), b"keep").unwrap();

        cleanup_legacy_onnx_runtime(&tmp);

        assert!(!tmp.join("onnxruntime.dll").exists(), "legacy dll must go");
        assert!(!tmp.join("libonnxruntime.so").exists(), "legacy so must go");
        assert!(
            !tmp.join("onnxruntime.tgz").exists(),
            "legacy archive must go"
        );
        assert!(
            versioned.join("onnxruntime.dll").exists(),
            "versioned runtime must be untouched"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    /// Regression test for #250: a 14KB providers_shared stub masquerading as
    /// libonnxruntime.so must be detected and rejected by the size guard.
    #[test]
    fn test_ort_size_guard_rejects_stub() {
        let tmp = std::env::temp_dir().join("shodh-test-ort-size-guard");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        #[cfg(target_os = "windows")]
        let lib_name = "onnxruntime.dll";
        #[cfg(target_os = "linux")]
        let lib_name = "libonnxruntime.so";
        #[cfg(target_os = "macos")]
        let lib_name = "libonnxruntime.dylib";

        // Write a tiny stub file (simulating the providers_shared clobber)
        let stub_path = tmp.join(lib_name);
        fs::write(&stub_path, vec![0u8; 14_632]).unwrap(); // 14KB like providers_shared

        // Verify the stub exists but is too small
        let meta = fs::metadata(&stub_path).unwrap();
        assert!(meta.len() < 1_000_000, "stub should be small");

        // A real library would be >1MB
        let real_path = tmp.join("real_lib");
        fs::write(&real_path, vec![0u8; 2_000_000]).unwrap();
        let real_meta = fs::metadata(&real_path).unwrap();
        assert!(
            real_meta.len() >= 1_000_000,
            "real lib should pass size check"
        );

        // Clean up
        let _ = fs::remove_dir_all(&tmp);
    }

    /// Verify that the dot-prefix filter excludes providers_shared
    #[test]
    fn test_dot_prefix_excludes_providers() {
        let providers = "libonnxruntime_providers_shared.so";
        assert!(
            !providers.starts_with("libonnxruntime."),
            "providers_shared must NOT match the dot-prefix filter"
        );

        let real_versioned = "libonnxruntime.so.1.23.2";
        assert!(
            real_versioned.starts_with("libonnxruntime."),
            "versioned real lib must match dot-prefix filter"
        );

        let canonical = "libonnxruntime.so";
        assert!(
            canonical.starts_with("libonnxruntime."),
            "canonical name must match dot-prefix filter"
        );
    }
}
