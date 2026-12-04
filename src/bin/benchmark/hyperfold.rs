//! Benchmark adapter for the pinned native HyperFold PCS.

use super::{Args, Field, Metrics, Mode, RateArg, Strategy, emit, hex, trial_fixture};
use gust::{
    fields::{Goldilocks, Mersenne127 as GustM127, Sample},
    profiles::{Code, NativeHfc},
    whir::median_verify,
};
use hyperfold_pcs::{
    codec,
    encoder::gust_index,
    field_m127::{M127Quad, Mersenne127},
    params::{BaseCodeKind, BaseFieldKind, CERTIFICATE_VERSION, HyperFoldConfig},
    pcs::HyperFoldPcs,
    sampling::SampleBase,
    sumcheck,
};
use p3_field::{ExtensionField, PrimeField, extension::CubicTrinomialExtensionField};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    fs::File,
    time::{Duration, Instant},
};

type GoldCubic = CubicTrinomialExtensionField<Goldilocks>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn code(field: Field) -> &'static str {
    match field {
        Field::Goldilocks => "rs",
        Field::M127 => "qa",
        Field::P64 | Field::Binary64 | Field::Binary128 => {
            unreachable!("HyperFold config already validated")
        }
    }
}

pub(super) fn config(args: &Args) -> Result<(HyperFoldConfig, Option<NativeHfc>)> {
    if !matches!(args.mu, 24 | 26 | 28)
        || args.pow != 0
        || args.rate != RateArg::Inflated
        || args.variant != Strategy::Gust
        || args.verify_mode != Mode::Dedup
    {
        return Err("HyperFold selects native P8 r=8, c=2, mu=24/26/28, with zero PoW".into());
    }
    let (field, code) = match args.field {
        Field::Goldilocks => (BaseFieldKind::Goldilocks, BaseCodeKind::Rs),
        Field::M127 => (BaseFieldKind::M127, BaseCodeKind::Qa),
        Field::P64 | Field::Binary64 | Field::Binary128 => {
            return Err("no matched HyperFold profile for this field".into());
        }
    };
    if args.legacy {
        let config = HyperFoldConfig::experiment(field, code, args.mu, 8, 2)?;
        config.validate()?;
        return Ok((config, None));
    }
    let receipt = NativeHfc::load(
        if field == BaseFieldKind::Goldilocks {
            Code::GoldHfcRs
        } else {
            Code::M127HfcQa
        },
        args.mu,
    );
    Ok((receipt.config, Some(receipt)))
}

pub(super) fn preflight(
    cfg: HyperFoldConfig,
    receipt: Option<&NativeHfc>,
    seed: &[u8; 32],
) -> Value {
    if let Some(receipt) = receipt {
        let digest = receipt.digest();
        let id = match cfg.base_field {
            BaseFieldKind::Goldilocks => {
                HyperFoldPcs::<Goldilocks, GoldCubic>::setup_id(cfg, seed, Some(digest))
            }
            BaseFieldKind::M127 => {
                HyperFoldPcs::<Mersenne127, M127Quad>::setup_id(cfg, seed, Some(digest))
            }
        };
        return json!({
            "status":"ready", "mu":cfg.mu, "pow_requested":0, "pow_effective":0,
            "variant":"raw-interleaved-column", "security_scope":"100-bit ideal interactive two-opening incl. setup",
            "two_open_bits":receipt.two_open_bits, "query_unit":"native-through-paths",
            "queries":cfg.num_queries, "tree_query_visits":vec![cfg.num_queries;cfg.depth()],
            "ledger":"params/profiles/native", "totals_row":receipt.total, "stage_rows":receipt.stages,
            "receipt_blake3": hex(&digest), "setup_id": hex(&id), "native_chain_id": hex(&cfg.chain_id(seed, true)),
        });
    }
    json!({
        "status": "ready", "mu": cfg.mu, "security_bits": 100, "pow_requested": 0,
        "pow_effective": 0, "pow_schedule": [0], "queries": cfg.num_queries,
        "certificate": CERTIFICATE_VERSION, "native_profile": cfg, "depth": cfg.depth(),
        "config_id": hex(&cfg.id()),
    })
}

fn m127_from_gust(tape: &mut blake3::OutputReader) -> Mersenne127 {
    Mersenne127::new(GustM127::sample(tape).canonical())
}

pub(super) fn run(args: &Args, config: HyperFoldConfig, receipt: Option<&NativeHfc>) -> Result<()> {
    match config.base_field {
        BaseFieldKind::Goldilocks => {
            run_pcs::<Goldilocks, GoldCubic>(args, config, receipt, <Goldilocks as Sample>::sample)
        }
        BaseFieldKind::M127 => {
            run_pcs::<Mersenne127, M127Quad>(args, config, receipt, m127_from_gust)
        }
    }
}

fn run_pcs<F: SampleBase + PrimeField, E: ExtensionField<F>>(
    args: &Args,
    config: HyperFoldConfig,
    receipt: Option<&NativeHfc>,
    sample_base: impl Fn(&mut blake3::OutputReader) -> F,
) -> Result<()> {
    let seed = &args.seed_bytes().unwrap();
    let mut receipts = args
        .fixture_receipts
        .as_ref()
        .map(File::create_new)
        .transpose()?;
    let start = Instant::now();
    let pcs = match receipt {
        Some(r) => HyperFoldPcs::<F, E>::setup_raw_columns(config, *seed, r.digest())?,
        None => HyperFoldPcs::<F, E>::setup(config, *seed)?,
    };
    let setup = start.elapsed();
    for trial in 0..args.warmup + args.trials {
        let (message, point) = trial_fixture(
            seed,
            config.mu,
            trial as u64,
            &sample_base,
            |tape| E::from_basis_coefficients_fn(|_| sample_base(tape)),
            receipts.as_mut(),
        )?;
        let (message, point) = if receipt.is_some() {
            let native_message = (0..message.len())
                .into_par_iter()
                .map(|i| message[gust_index(config, i)])
                .collect();
            // Do not retain the canonical table alongside the native witness.
            drop(message);
            let native_point = (0..point.len())
                .map(|j| point[gust_index(config, 1 << j).ilog2() as usize])
                .collect();
            (native_message, native_point)
        } else {
            (message, point)
        };
        let claim = sumcheck::evaluate(&message, &point);
        let start = Instant::now();
        let (commitment, data) = pcs.commit(message)?;
        let commit = start.elapsed();
        let start = Instant::now();
        let (proof, _) = pcs.open(&commitment, &data, &point, claim)?;
        let open = start.elapsed();
        // Full native wire: parameters_id and y0 are part of the commitment.
        let cm_wire = codec::encode(&commitment)?;
        let proof_wire = codec::encode(&proof)?;
        let commitment = codec::decode(&cm_wire, cm_wire.len())?;
        let proof: hyperfold_pcs::pcs::Proof<F, E> = codec::decode(&proof_wire, proof_wire.len())?;
        let mut times = vec![Duration::ZERO; args.reps.get()];
        for time in &mut times {
            let start = Instant::now();
            let checked = pcs.verify(&commitment, &point, claim, &proof);
            *time = start.elapsed();
            checked?;
        }
        std::hint::black_box(&data);
        emit(
            args,
            trial as u64,
            Metrics {
                process_setup: (trial == 0).then_some(setup),
                table_bytes: None,
                commit,
                open,
                verify: median_verify(&mut times),
                proof_bytes: cm_wire.len() + proof_wire.len(),
                commitment_bytes: cm_wire.len(),
                query_unit: "native-through-paths",
                tree_visits: vec![config.num_queries; config.depth()],
                distinct_tree_rows: std::iter::once(proof.top.rows.len())
                    .chain(proof.inner.iter().map(|x| x.rows.len()))
                    .collect(),
                hashes: None,
                queries: config.num_queries,
                pow_effective: 0,
                pow_schedule: "0".into(),
                parts: None,
                setup_id: hex(&commitment.parameters_id),
                native_chain_id: hex(&config.chain_id(seed, receipt.is_some())),
                top_commitment: hex(&commitment.root),
                public_commitment: hex(&cm_wire),
                proof_digest: blake3::Hasher::new()
                    .update(&cm_wire)
                    .update(&proof_wire)
                    .finalize()
                    .to_hex()
                    .to_string(),
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperfold_aligned_e2e() -> Result<()> {
        fn check<F: SampleBase + PrimeField, E: ExtensionField<F>>(
            code: BaseCodeKind,
            sample: impl Fn(&mut blake3::OutputReader) -> F,
        ) -> Result<()> {
            let cfg = HyperFoldConfig::testing(F::KIND, code, 10, 4, 8, 2, E::DIMENSION)?;
            let seed = [91; 32];
            let pcs = HyperFoldPcs::<F, E>::setup(cfg, seed)?;
            let mut tape = super::super::fixture(&seed, b"message", 1).finalize_xof();
            let (message, point) = trial_fixture(
                &seed,
                cfg.mu,
                1,
                &sample,
                |tape| E::from_basis_coefficients_fn(|_| sample(tape)),
                None,
            )?;
            // Verify equality of the canonical messages against the native samplers.
            assert!(
                message
                    .iter()
                    .copied()
                    .eq((0..cfg.k()).map(|_| F::sample(&mut tape)))
            );
            let claim = sumcheck::evaluate(&message, &point);
            let (cm, data) = pcs.commit(message)?;
            let (proof, mut prover) = pcs.open(&cm, &data, &point, claim)?;
            let cm_wire = codec::encode(&cm)?;
            let proof_wire = codec::encode(&proof)?;
            assert_eq!(
                cm_wire.len(),
                64 + E::DIMENSION * if code == BaseCodeKind::Rs { 8 } else { 16 }
            );
            let cm = codec::decode(&cm_wire, cm_wire.len())?;
            let proof = codec::decode(&proof_wire, proof_wire.len())?;
            let mut verifier = pcs.verify(&cm, &point, claim, &proof)?;
            assert_eq!(
                core::array::from_fn::<_, 8, _>(|_| prover.index(32)),
                core::array::from_fn(|_| verifier.index(32))
            );
            // Reusing full setup and borrowing the witness must not change native proof bytes.
            let pcs = pcs.into_opening_only()?;
            let (oracle, witness) = data.into_parts();
            let (one_shot, _) = pcs.open_once(&cm, &oracle, witness, &point, claim)?;
            assert_eq!(codec::encode(&one_shot)?, proof_wire);
            eprintln!(
                "HyperFold {code:?}: root={} wire_bytes={} wire_blake3={}",
                hex(&cm.root),
                cm_wire.len() + proof_wire.len(),
                blake3::Hasher::new()
                    .update(&cm_wire)
                    .update(&proof_wire)
                    .finalize()
                    .to_hex()
            );
            Ok(())
        }
        check::<Goldilocks, GoldCubic>(BaseCodeKind::Rs, <Goldilocks as Sample>::sample)?;
        check::<Mersenne127, M127Quad>(BaseCodeKind::Qa, m127_from_gust)
    }
}
