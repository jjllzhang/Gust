//! Shared, reproducible setup for the matched BaseFold comparison.

use std::sync::Arc;

use basefold_code::foldable::{FoldableCodeParams, FoldableError, build_foldable_params};
use basefold_field::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
    traits::BfPrimeField,
};
use basefold_pcs::{challenge::ExtensionChallengeField, transcript::TranscriptFieldElement};
use p3_field::{Field, batch_multiplicative_inverse};
use rayon::prelude::*;

use crate::{
    codes::Code,
    fields::{Goldilocks, Mersenne127, Sample, sample_nonzero},
    transcript::Transcript,
};

#[cfg(test)]
mod tests;

pub const EXPANSION: usize = 2;
pub const MATCHED_K0: usize = 128;
pub const SAMPLING_MODEL: &str = "blake3-xof-ideal-model";

pub trait BaseFoldField: Sample {
    type Native: BfPrimeField + TranscriptFieldElement + From<Self> + Into<Self>;
    type NativeExtension: ExtensionChallengeField<Self::Native>;

    const PROFILE_FIELD: &'static str;
}

impl BaseFoldField for Goldilocks {
    type Native = GoldilocksField;
    type NativeExtension = GoldilocksCubicExtension;
    const PROFILE_FIELD: &'static str = "goldilocks";
}

impl BaseFoldField for Mersenne127 {
    type Native = Mersenne127Field;
    type NativeExtension = Mersenne127QuadraticExtension;
    const PROFILE_FIELD: &'static str = "M127";
}

/// Public bottom code and a descriptor for the shared random diagonal chain.
/// Each process materializes only the diagonal levels needed by its protocol.
pub struct SharedSetup<F> {
    mu: usize,
    seed: [u8; 32],
    id: [u8; 32],
    k0: usize,
    g0: Vec<Vec<F>>,
    parity_transposed: Arc<[F]>,
}

impl<F: BaseFoldField> SharedSetup<F> {
    /// The seed must be externally fixed before either protocol runs. The
    /// deterministic expansion models independent XOF tapes, not unconditional
    /// independence of the resulting coordinates.
    pub fn new(mu: usize, k0: usize, seed: &[u8; 32]) -> Self {
        assert!((4..=28).contains(&mu));
        assert!(k0.is_power_of_two() && k0 <= (1 << (mu - 4)));
        let mut id = Transcript::domain("Gust and BaseFold shared code chain v2.1");
        id.bytes(b"field", F::DOMAIN);
        id.number(b"c", EXPANSION);
        id.number(b"mu", mu);
        id.number(b"k0", k0);
        id.bytes(b"external-seed", seed);
        let parity_transposed = systematic_rs_parity::<F>(k0);
        let g0 = (0..k0)
            .map(|a| {
                (0..k0)
                    .map(|i| if i == a { F::ONE } else { F::ZERO })
                    .chain(parity_transposed.chunks_exact(k0).map(|col| col[a]))
                    .collect()
            })
            .collect();
        Self {
            mu,
            seed: *seed,
            id: id.digest(),
            k0,
            g0,
            parity_transposed: parity_transposed.into(),
        }
    }

    pub fn chain_id(&self) -> [u8; 32] {
        self.id
    }

    pub fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    pub fn mu(&self) -> usize {
        self.mu
    }

    pub fn k0(&self) -> usize {
        self.k0
    }

    pub fn folds(&self) -> usize {
        self.mu - self.k0.ilog2() as usize
    }

    pub fn gust_code(&self, top_bits: usize) -> Code<F> {
        self.gust_prefix(self.folds() - top_bits)
    }

    fn gust_prefix(&self, depth: usize) -> Code<F> {
        Code::basefold(
            self.k0,
            Arc::clone(&self.parity_transposed),
            self.diagonals(depth),
        )
    }

    pub fn native_params(&self) -> Result<FoldableCodeParams<F::Native>, FoldableError> {
        self.native_prefix(self.folds())
    }

    fn native_prefix(&self, depth: usize) -> Result<FoldableCodeParams<F::Native>, FoldableError> {
        build_foldable_params(
            EXPANSION,
            self.k0,
            depth,
            F::Native::foldable_zeta(),
            self.g0
                .iter()
                .map(|row| row.iter().copied().map(F::Native::from).collect())
                .collect(),
            self.diagonals(depth),
        )
    }

    fn diagonals<T: From<F> + Send>(&self, depth: usize) -> Vec<Vec<T>> {
        assert!(depth <= self.folds());
        (0..depth)
            .map(|level| {
                let mut level_hash = blake3::Hasher::new_keyed(&self.seed);
                level_hash.update(b"gust/basefold/diagonal/v2");
                level_hash.update(&self.id); // Binds the field, rate, size, bottom dimension and seed.
                level_hash.update(&(level as u64).to_le_bytes());
                // Stream a level directly into its final element representation.
                // Each coordinate has its own rejection tape; rejections at one
                // address never shift the samples consumed at another address.
                (0..((EXPANSION * self.k0) << level))
                    .into_par_iter()
                    .map(|address| {
                        let mut h = level_hash.clone();
                        h.update(&(address as u64).to_le_bytes());
                        let mut tape = h.finalize_xof();
                        T::from(sample_nonzero::<F>(&mut tape))
                    })
                    .collect()
            })
            .collect()
    }
}

// Integer-node barycentric construction from HyperFold 0459f5e, base_code.rs.
// Both fields use these nodes; the Goldilocks subgroup FFT is a different code.
fn systematic_rs_parity<F: Field>(k0: usize) -> Vec<F> {
    let denominators: Vec<_> = (0..k0)
        .map(|a| {
            (0..k0)
                .filter(|&i| i != a)
                .map(|i| F::from_usize(a) - F::from_usize(i))
                .product::<F>()
        })
        .collect();
    let weights = batch_multiplicative_inverse(&denominators);
    let mut parity = Vec::with_capacity(k0 * k0);
    for y in k0..EXPANSION * k0 {
        let gaps: Vec<_> = (0..k0).map(|a| F::from_usize(y - a)).collect();
        let prod: F = gaps.iter().copied().product();
        let inv = batch_multiplicative_inverse(&gaps);
        parity.extend((0..k0).map(|a| prod * weights[a] * inv[a]));
    }
    parity
}
