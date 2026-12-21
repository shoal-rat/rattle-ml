// SPDX-License-Identifier: Apache-2.0
//! Next-byte prediction with quantized logits and f32 master weights.
//! One pass over an arbitrarily chunked stream yields sufficient statistics.
use crate::{Format, sgd};

const VOCAB: usize = 256;
const CELLS: usize = VOCAB * VOCAB;

pub struct Bigram {
    counts: Vec<u64>,
    totals: Vec<u64>,
    previous: Option<u8>,
    seen: u64,
    weights: Vec<f32>,
}

impl Bigram {
    pub fn new() -> Self {
        Self {
            counts: vec![0; CELLS],
            totals: vec![0; VOCAB],
            previous: None,
            seen: 0,
            weights: vec![0.0; CELLS],
        }
    }

    /// Keep a transition across input blocks, but never across documents.
    pub fn observe(&mut self, data: &[u8]) {
        assert!(data.len() as u64 <= u64::MAX - self.seen);
        for &next in data {
            if let Some(prev) = self.previous {
                let row = prev as usize;
                self.counts[row * VOCAB + next as usize] += 1;
                self.totals[row] += 1;
                self.seen += 1;
            }
            self.previous = Some(next);
        }
    }

    pub fn end_document(&mut self) {
        self.previous = None;
    }

    pub fn transitions(&self) -> u64 {
        self.seen
    }

    /// Quantize once per active row. Compute stable cross entropy and its
    /// straight-through gradient using one reusable row of scratch space.
    /// Each row uses its conditional empirical distribution as a target.
    pub fn epoch(&mut self, fmt: Format, rate: f32) -> f64 {
        assert!(self.seen > 0 && rate.is_finite() && rate >= 0.0 && rate <= 16.0);
        let mut logits = [0.0f64; VOCAB];
        let mut grad = [0.0f32; VOCAB];
        let mut loss = 0.0;
        for row in 0..VOCAB {
            let count = self.totals[row];
            if count == 0 {
                continue;
            }
            let start = row * VOCAB;
            let block = &mut self.weights[start..start + VOCAB];
            let mut peak = f64::NEG_INFINITY;
            for k in 0..VOCAB {
                let x = fmt.decode(fmt.encode(block[k])) as f64;
                assert!(x.is_finite());
                logits[k] = x;
                peak = peak.max(x);
            }
            let mut denom = 0.0;
            for k in 0..VOCAB {
                let delta = logits[k] - peak;
                loss -= delta * self.counts[start + k] as f64;
                logits[k] = delta.exp();
                denom += logits[k];
            }
            loss += count as f64 * denom.ln();
            if rate > 0.0 {
                for k in 0..VOCAB {
                    let target = self.counts[start + k] as f64 / count as f64;
                    grad[k] = (logits[k] / denom - target) as f32;
                }
                sgd(block, &grad, rate);
            }
        }
        loss / self.seen as f64
    }

    /// Raw row-major logits. Each row is indexed by the preceding byte.
    pub fn checkpoint(&self, fmt: Format) -> Vec<u8> {
        let width = fmt.width();
        let mut bytes = Vec::with_capacity(CELLS * width);
        for &x in &self.weights {
            bytes.extend_from_slice(&fmt.encode(x).to_le_bytes()[..width]);
        }
        bytes
    }
}
