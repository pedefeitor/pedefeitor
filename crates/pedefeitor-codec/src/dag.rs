//! Deduplicated parallel asset decompression DAG (Stage 2).
//!
//! Collects unique `(ObjId, FilterChain, ExpectedLen)` descriptors across a page or batch,
//! deduplicates shared resources (logo XObjects, embedded fonts, ICC profiles) by `ObjId`,
//! and executes parallel decompression on `rayon` (sequential fallback on `wasm32`) while
//! enforcing cumulative `RenderLimits::max_page_decompressed_bytes`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(not(target_arch = "wasm32"))]
use pedefeitor_core::EnginePools;
use pedefeitor_core::{CachePadded, ObjId, PdfBuffer, PdfError, RenderLimits, Result};

use crate::filters::{FilterSpec, decode_filter_chain};

/// Descriptor for one PDF stream to decompress as part of a Stage 2 batch.
#[derive(Debug, Clone)]
pub struct StreamJob<'a> {
    pub obj_id: ObjId,
    pub raw: &'a [u8],
    pub filters: Vec<FilterSpec>,
    pub expected_len: Option<usize>,
}

/// Owned stream descriptor for speculative lookahead decompression on the background Icestorm
/// E-core `QOS_CLASS_UTILITY` thread pool (`prefetch_batch_on_ecores`).
#[derive(Debug, Clone)]
pub struct OwnedStreamJob {
    pub obj_id: ObjId,
    pub raw: Vec<u8>,
    pub filters: Vec<FilterSpec>,
    pub expected_len: Option<usize>,
}

/// Handle to a speculative lookahead decompression batch executing on the background E-core
/// `QOS_CLASS_UTILITY` pool.
#[cfg(not(target_arch = "wasm32"))]
pub struct LookaheadPrefetchHandle {
    rx: std::sync::mpsc::Receiver<Result<DecodedAssetMap>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl LookaheadPrefetchHandle {
    /// Non-blocking poll: returns `Some(result)` if E-core lookahead decompression has completed.
    #[inline]
    pub fn try_take(&self) -> Option<Result<DecodedAssetMap>> {
        self.rx.try_recv().ok()
    }

    /// Wait for E-core lookahead decompression to finish and claim the `DecodedAssetMap`.
    pub fn wait(self) -> Result<DecodedAssetMap> {
        self.rx.recv().unwrap_or_else(|_| {
            Err(PdfError::Codec {
                filter: "LookaheadPrefetch",
                msg: "prefetch worker channel closed".to_string(),
            })
        })
    }
}

/// Decompressed asset table keyed by deduplicated `ObjId`.
#[derive(Debug, Default)]
pub struct DecodedAssetMap {
    /// Sorted by `ObjId` for cache-friendly binary search without runtime hashing.
    entries: Vec<(ObjId, Vec<u8>)>,
    pub total_bytes: usize,
    pub deduplicated_count: usize,
}

impl DecodedAssetMap {
    #[inline]
    pub fn get(&self, id: ObjId) -> Option<&[u8]> {
        self.entries
            .binary_search_by_key(&id, |e| e.0)
            .ok()
            .map(|idx| self.entries[idx].1.as_slice())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Deduplicate `jobs` by `ObjId` and decompress all unique streams in parallel on the primary
/// P-core (`QOS_CLASS_USER_INTERACTIVE`) pool on native targets (sequential on `wasm32`).
pub fn decompress_batch(jobs: &[StreamJob<'_>], limits: &RenderLimits) -> Result<DecodedAssetMap> {
    decompress_batch_with_prefetch(None, &[], jobs, limits)
}

/// Issue APFS / OS VM prefetch (`madvise(MADV_WILLNEED)`) for `vm_spans` aligned to `16 KiB`
/// before launching deduplicated parallel decompression workers on the Firestorm P-core pool.
pub fn decompress_batch_with_prefetch(
    buf: Option<&PdfBuffer<'_>>,
    vm_spans: &[(u64, u64)],
    jobs: &[StreamJob<'_>],
    limits: &RenderLimits,
) -> Result<DecodedAssetMap> {
    if let Some(pdf_buf) = buf
        && !vm_spans.is_empty()
    {
        let _ = pdf_buf.prefetch_spans(vm_spans);
    }

    // 1. Deduplicate by ObjId preserving first occurrence.
    let mut unique_indices: Vec<usize> = Vec::with_capacity(jobs.len());
    let mut seen: HashMap<ObjId, ()> = HashMap::with_capacity(jobs.len());
    for (i, job) in jobs.iter().enumerate() {
        if seen.insert(job.obj_id, ()).is_none() {
            unique_indices.push(i);
        }
    }
    let deduplicated_count = jobs.len().saturating_sub(unique_indices.len());
    // 128-byte padded cross-thread atomic preventing Apple Silicon L2/SLC false sharing.
    let total_budget = CachePadded::new(AtomicUsize::new(0));

    let decode_one = |idx: usize| -> Result<(ObjId, Vec<u8>)> {
        let job = &jobs[idx];
        let remaining = limits
            .max_page_decompressed_bytes
            .saturating_sub(total_budget.load(Ordering::Relaxed));
        let cap = limits.max_stream_bytes.min(remaining);
        let decoded = decode_filter_chain(job.raw, &job.filters, job.expected_len, cap)?;
        let prev = total_budget.fetch_add(decoded.len(), Ordering::Relaxed);
        if prev.saturating_add(decoded.len()) > limits.max_page_decompressed_bytes {
            return Err(PdfError::LimitExceeded("max_page_decompressed_bytes"));
        }
        Ok((job.obj_id, decoded))
    };

    #[cfg(not(target_arch = "wasm32"))]
    let mut entries: Vec<(ObjId, Vec<u8>)> = {
        use rayon::prelude::*;
        if unique_indices.len() >= 2 {
            EnginePools::global().install_primary(|| {
                unique_indices
                    .into_par_iter()
                    .map(decode_one)
                    .collect::<Result<Vec<_>>>()
            })?
        } else {
            unique_indices
                .into_iter()
                .map(decode_one)
                .collect::<Result<Vec<_>>>()?
        }
    };

    #[cfg(target_arch = "wasm32")]
    let mut entries: Vec<(ObjId, Vec<u8>)> = unique_indices
        .into_iter()
        .map(decode_one)
        .collect::<Result<Vec<_>>>()?;

    entries.sort_unstable_by_key(|e| e.0);
    let total_bytes = total_budget.load(Ordering::Relaxed);
    Ok(DecodedAssetMap {
        entries,
        total_bytes,
        deduplicated_count,
    })
}

/// Dispatch speculative lookahead `FlateDecode` / `DCTDecode` decompression onto the secondary
/// Icestorm E-core background pool (`QOS_CLASS_UTILITY`) so lookahead pages never contend with
/// latency-critical Firestorm P-core rendering!
#[cfg(not(target_arch = "wasm32"))]
pub fn prefetch_batch_on_ecores(
    jobs: Vec<OwnedStreamJob>,
    limits: RenderLimits,
) -> LookaheadPrefetchHandle {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    EnginePools::global().prefetch().spawn(move || {
        use rayon::prelude::*;
        let mut unique_indices: Vec<usize> = Vec::with_capacity(jobs.len());
        let mut seen: HashMap<ObjId, ()> = HashMap::with_capacity(jobs.len());
        for (i, job) in jobs.iter().enumerate() {
            if seen.insert(job.obj_id, ()).is_none() {
                unique_indices.push(i);
            }
        }
        let deduplicated_count = jobs.len().saturating_sub(unique_indices.len());
        let total_budget = CachePadded::new(AtomicUsize::new(0));
        let decode_one = |idx: usize| -> Result<(ObjId, Vec<u8>)> {
            let job = &jobs[idx];
            let remaining = limits
                .max_page_decompressed_bytes
                .saturating_sub(total_budget.load(Ordering::Relaxed));
            let cap = limits.max_stream_bytes.min(remaining);
            let decoded = decode_filter_chain(&job.raw, &job.filters, job.expected_len, cap)?;
            let prev = total_budget.fetch_add(decoded.len(), Ordering::Relaxed);
            if prev.saturating_add(decoded.len()) > limits.max_page_decompressed_bytes {
                return Err(PdfError::LimitExceeded("max_page_decompressed_bytes"));
            }
            Ok((job.obj_id, decoded))
        };
        let res = if unique_indices.len() >= 2 {
            unique_indices
                .into_par_iter()
                .map(decode_one)
                .collect::<Result<Vec<_>>>()
        } else {
            unique_indices
                .into_iter()
                .map(decode_one)
                .collect::<Result<Vec<_>>>()
        }
        .map(|mut entries| {
            entries.sort_unstable_by_key(|e| e.0);
            DecodedAssetMap {
                entries,
                total_bytes: total_budget.load(Ordering::Relaxed),
                deduplicated_count,
            }
        });
        let _ = tx.send(res);
    });
    LookaheadPrefetchHandle { rx }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filters::FilterKind;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    #[test]
    fn batch_deduplicates_shared_resources() {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"shared corporate logo stream").unwrap();
        let z1 = enc.finish().unwrap();

        let mut enc2 = ZlibEncoder::new(Vec::new(), Compression::default());
        enc2.write_all(b"page content stream").unwrap();
        let z2 = enc2.finish().unwrap();

        let jobs = vec![
            StreamJob {
                obj_id: ObjId(10),
                raw: &z1,
                filters: vec![FilterSpec::simple(FilterKind::Flate)],
                expected_len: None,
            },
            StreamJob {
                obj_id: ObjId(10), // duplicate across pages
                raw: &z1,
                filters: vec![FilterSpec::simple(FilterKind::Flate)],
                expected_len: None,
            },
            StreamJob {
                obj_id: ObjId(20),
                raw: &z2,
                filters: vec![FilterSpec::simple(FilterKind::Flate)],
                expected_len: None,
            },
        ];

        let map = decompress_batch(&jobs, &RenderLimits::default()).unwrap();
        assert_eq!(map.len(), 2);
        assert_eq!(map.deduplicated_count, 1);
        assert_eq!(
            map.get(ObjId(10)),
            Some(b"shared corporate logo stream".as_slice())
        );
        assert_eq!(map.get(ObjId(20)), Some(b"page content stream".as_slice()));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn ecore_lookahead_prefetch_decodes_asynchronously() {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"lookahead page 2 stream").unwrap();
        let z1 = enc.finish().unwrap();

        let handle = prefetch_batch_on_ecores(
            vec![OwnedStreamJob {
                obj_id: ObjId(77),
                raw: z1,
                filters: vec![FilterSpec::simple(FilterKind::Flate)],
                expected_len: None,
            }],
            RenderLimits::default(),
        );
        let map = handle.wait().unwrap();
        assert_eq!(
            map.get(ObjId(77)),
            Some(b"lookahead page 2 stream".as_slice())
        );
    }
}
