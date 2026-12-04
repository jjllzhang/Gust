//! Benchmark integration for the pinned Plonky3 WHIR PCS (no parameter fallback).

use std::{
    num::NonZeroUsize,
    time::{Duration, Instant},
};

use p3_blake3::Blake3;
use p3_challenger::{CanSample, HashChallenger, SerializingChallenger64};
use p3_commit::{Mmcs, MultilinearPcs};
use p3_dft::Radix2DitParallel;
use p3_field::{BasedVectorSpace, extension::CubicTrinomialExtensionField};
use p3_matrix::dense::RowMajorMatrix;
use p3_multilinear_util::point::Point;
use p3_sumcheck::{
    OpeningBatch, OpeningProtocol, PrescribedPointPcs, TableShape, TableSpec,
    layout::{Layout, PrefixProver, Table, observe_commitment},
};
use p3_whir::{
    FoldingFactor, ProtocolParameters, SecurityAssumption, WhirConfig, WhirConfigError, WhirProver,
};
use rayon::prelude::*;

use crate::{
    fields::{Goldilocks as B, Sample},
    merkle::{BlakeMmcs, HashCounts, mmcs},
};

type E = CubicTrinomialExtensionField<B>;
type Challenger = SerializingChallenger64<B, HashChallenger<u8, Blake3, 32>>;
type LayoutProver = PrefixProver<B, E>;
type Whir = WhirProver<E, B, Radix2DitParallel<B>, BlakeMmcs<B>, Challenger, LayoutProver>;
pub type Config = WhirConfig<E, B, Challenger>;
pub const SECURITY_BITS: usize = 100;

pub fn config(mu: usize, pow_budget: usize) -> Result<Config, WhirConfigError> {
    assert!(matches!(pow_budget, 0 | 20));
    WhirConfig::new_with_initial_claims(
        mu,
        ProtocolParameters {
            starting_log_inv_rate: 1,
            round_log_inv_rates: vec![],
            folding_factor: FoldingFactor::Constant(4),
            soundness_type: SecurityAssumption::JohnsonBound,
            security_level: SECURITY_BITS,
            pow_bits: pow_budget,
        },
        1,
    )
}

pub struct NativeInfo {
    pub effective_pow: usize,
    pub pow_schedule: Vec<usize>,
    pub queries: usize,
    pub round_queries: Vec<usize>,
}

pub fn info(cfg: &Config) -> NativeInfo {
    let mut schedule = vec![cfg.starting_folding_pow_bits()];
    for round in cfg.round_parameters() {
        schedule.extend([round.pow_bits, round.folding_pow_bits]);
    }
    schedule.extend([cfg.terminal().pow_bits, cfg.final_folding_pow_bits()]);
    let round_queries: Vec<_> = cfg
        .round_parameters()
        .iter()
        .map(|r| r.num_queries)
        .chain(std::iter::once(cfg.terminal().num_queries))
        .collect();
    NativeInfo {
        effective_pow: cfg.max_pow_bits(),
        pow_schedule: schedule,
        queries: round_queries.iter().sum(),
        round_queries,
    }
}

pub struct WhirBench {
    mu: usize,
    prover: Whir,
    verifier: Whir,
    counts: HashCounts,
    protocol: OpeningProtocol,
}

pub struct Trial {
    pub commit: Duration,
    pub open: Duration,
    pub verify: Duration,
    pub proof_bytes: usize,
    pub commitment_bytes: usize,
    pub verify_hashes: usize,
}

impl WhirBench {
    pub fn new(cfg: Config) -> Self {
        let mu = cfg.num_variables();
        let counts = HashCounts::enabled();
        let verifier = Whir::new(
            cfg.clone(),
            Radix2DitParallel::default(),
            mmcs(counts.clone()),
        );
        let prover = Whir::new(
            cfg,
            Radix2DitParallel::default(),
            mmcs(HashCounts::default()),
        );
        let protocol = OpeningProtocol::new(vec![TableSpec::new(
            TableShape::new(mu, 1),
            vec![OpeningBatch::new(vec![0], vec![])],
        )]);
        Self {
            mu,
            prover,
            verifier,
            counts,
            protocol,
        }
    }

    pub fn trial(
        &self,
        message: Vec<B>,
        tape: &mut blake3::OutputReader,
        reps: NonZeroUsize,
    ) -> Trial {
        assert_eq!(message.len(), 1 << self.mu);
        let point: Vec<E> = (0..self.mu)
            .map(|_| E::from_basis_coefficients_fn(|_| B::sample(tape)))
            .collect();
        let expected = evaluate(&message, &point);
        let points = [Point::new(point)];
        let mut challenger = Challenger::new(HashChallenger::new(
            b"gust/p3-whir/benchmark/v1".to_vec(),
            Blake3,
        ));
        let initial = challenger.clone();
        let start = Instant::now();
        let witness = LayoutProver::new_witness(
            vec![Table::new(RowMajorMatrix::new(message, 1 << self.mu))],
            4,
        );
        let (root, data) = self.prover.commit(witness, &mut challenger).unwrap();
        let commit = start.elapsed();
        let start = Instant::now();
        let proof = self
            .prover
            .open_at(data, &self.protocol, &points, &mut challenger)
            .unwrap();
        let open = start.elapsed();
        let commitment_wire = postcard::to_allocvec(&root).unwrap();
        let proof_wire = postcard::to_allocvec(&proof).unwrap();
        let root: <BlakeMmcs<B> as Mmcs<B>>::Commitment =
            postcard::from_bytes(&commitment_wire).unwrap();
        let proof: p3_whir::PcsProof<B, E, BlakeMmcs<B>> =
            postcard::from_bytes(&proof_wire).unwrap();
        assert_eq!(commitment_wire, postcard::to_allocvec(&root).unwrap());
        assert_eq!(proof_wire, postcard::to_allocvec(&proof).unwrap());
        let expected_transcript = CanSample::<B>::sample(&mut challenger);
        let mut times = vec![Duration::ZERO; reps.get()];
        let mut hashes = None;
        for time in &mut times {
            self.counts.reset();
            let start = Instant::now();
            let mut verifier = initial.clone();
            observe_commitment::<B, _, _>(&mut verifier, root.clone());
            let eval = self
                .verifier
                .verify_at(&root, &proof, &self.protocol, &points, &mut verifier)
                .unwrap();
            assert_eq!(eval[0].current(), &[expected]);
            *time = start.elapsed();
            assert_eq!(CanSample::<B>::sample(&mut verifier), expected_transcript);
            if let Some(h) = hashes {
                assert_eq!(self.counts.total(), h);
            }
            hashes = Some(self.counts.total());
        }
        Trial {
            commit,
            open,
            verify: median_verify(&mut times),
            proof_bytes: commitment_wire.len() + proof_wire.len(),
            commitment_bytes: commitment_wire.len(),
            verify_hashes: hashes.unwrap(),
        }
    }
}

pub fn median_verify(times: &mut [Duration]) -> Duration {
    assert!(!times.is_empty());
    times.sort_unstable();
    let upper = times[times.len() / 2];
    let lower = times[(times.len() - 1) / 2];
    lower + (upper - lower) / 2
}

// WHIR's native prefix convention binds the most significant address bit first.
fn evaluate(message: &[B], point: &[E]) -> E {
    let (lo, hi) = message.split_at(message.len() / 2);
    let mut folded: Vec<_> = lo
        .par_iter()
        .zip(hi)
        .map(|(&a, &b)| E::from(a) + point[0] * (b - a))
        .collect();
    for &x in &point[1..] {
        let half = folded.len() / 2;
        let (lo, hi) = folded.split_at_mut(half);
        lo.par_iter_mut()
            .zip(hi)
            .for_each(|(a, &mut b)| *a += x * (b - *a));
        folded.truncate(half);
    }
    folded[0]
}
