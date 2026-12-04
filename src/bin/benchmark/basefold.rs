//! Matched BaseFold driver; both schemes share the same fixture and chain descriptor.

use std::{
    error::Error,
    fs::File,
    sync::Arc,
    time::{Duration, Instant},
};

use basefold_pcs::{
    build_commit_artifacts_from_top_oracle_with_evaluations,
    challenge::ExtensionChallengeField,
    commit_top_oracle,
    iopp::{FoldRoundLevelPrecomputation, build_fold_round_precomputation},
    multilinear::{eval_multilinear_monomial_coeffs, monomial_coeffs_from_boolean_eval_table},
    proof_size::{FixedProofEncodingOptions, encode_basefold_pcs_eval_proof_fixed},
    prove_eval_from_committed_top_oracle, verify_eval,
};
use gust::{
    basefold::{BaseFoldField, EXPANSION, MATCHED_K0, SAMPLING_MODEL, SharedSetup},
    fields::Sample,
    gust::Pcs,
    params::{Ledger, Profile},
};
use p3_field::{ExtensionField, PrimeField};
use serde_json::{Value, json};

use super::{
    Args, Backend, Metrics, emit, hex, johnson, median_verify, run_prepared_gust, trial_fixture,
};

const NATIVE: &str = include_str!("../../../params/basefold/native.tsv");

struct NativeRow {
    row: &'static str,
    n: usize,
    k0: usize,
    folds: usize,
    distance: usize,
    degree: usize,
    queries: usize,
    bits: usize,
}

impl NativeRow {
    fn load<F: BaseFoldField>(mu: usize) -> Self {
        let row = frozen_row(NATIVE, F::PROFILE_FIELD, mu);
        let [
            n,
            k0,
            folds,
            distance,
            eps_denom,
            gamma_denom,
            _delta,
            _delta_denom,
            degree,
            queries,
            bits,
            previous_bits,
        ] = numbers(row);
        assert_eq!(n, EXPANSION << mu);
        assert_eq!(k0, MATCHED_K0);
        assert_eq!(k0 << folds, 1 << mu);
        assert_eq!((eps_denom, gamma_denom), (1 << 20, 1 << 20));
        assert_ne!(queries, 0);
        assert_eq!(
            degree,
            <F::NativeExtension as ExtensionChallengeField<F::Native>>::EXTENSION_DEGREE
        );
        assert_eq!((bits, previous_bits), (100, 99));
        Self {
            row,
            n,
            k0,
            folds,
            distance,
            degree,
            queries,
            bits,
        }
    }

    fn setup_id<F: BaseFoldField>(&self, shared: &SharedSetup<F>) -> String {
        let mut hasher = blake3::Hasher::new_derive_key("Gust benchmark native BaseFold v2.1");
        hasher.update(&shared.chain_id());
        hasher.update(self.row.as_bytes());
        hasher.finalize().to_hex().to_string()
    }
}

fn frozen_row(tsv: &'static str, field: &str, mu: usize) -> &'static str {
    let mut rows = tsv
        .lines()
        .skip(1)
        .filter(|row| matches_pair(row, field, mu));
    let row = rows.next().expect("frozen BaseFold row");
    assert!(rows.next().is_none());
    row
}

fn matches_pair(row: &str, field: &str, mu: usize) -> bool {
    let mut cols = row.split('\t');
    cols.next() == Some(field) && cols.next().unwrap().parse::<usize>().unwrap() == mu
}

fn numbers<const N: usize>(row: &str) -> [usize; N] {
    let mut nums = row.split('\t').skip(2).map(|n| n.parse().unwrap());
    let values = std::array::from_fn(|_| nums.next().unwrap());
    assert!(nums.next().is_none());
    values
}

pub(super) fn preflight<F, E>(args: &Args) -> Value
where
    F: BaseFoldField,
    E: Sample + ExtensionField<F>,
{
    let native = NativeRow::load::<F>(args.mu);
    let shared = SharedSetup::<F>::new(args.mu, native.k0, &args.seed_bytes().unwrap_or([0; 32]));
    let is_native = matches!(args.backend, Backend::Basefold);
    let mut result = json!({
        "status": "ready", "mu": args.mu, "security_bits": 100,
        "pow_requested": 0, "pow_effective": 0,
        "scheme": if is_native { "basefold" } else { "gust-basefold" },
        "field": F::PROFILE_FIELD,
        "queries": native.queries,
        "query_unit": match (is_native, args.legacy) {
            (true, false) => "native-through-paths",
            (true, true) => "paths",
            (false, _) => "stage-columns",
        },
        "leaf_payload_encoding": match (is_native, F::PROFILE_FIELD) {
            (true, "goldilocks") => "adapted-native-basefold-canonical-u64-le",
            (true, _) => "native-basefold-m127-le",
            (false, _) => "gust-canonical-le",
        },
        "security_scope": "native BaseFold interactive PCS (per opening)",
        "tree_query_visits": if is_native { vec![native.queries; native.folds + 1] } else { Vec::new() },
        "challenge_degree": if is_native { native.degree } else { E::DIMENSION },
        "native_profile_row": native.row,
        "c": EXPANSION,
        "k0": native.k0,
        "native_folds": native.folds,
        "native_query_bound": "khatam-mca-1.5-johnson",
        "native_length": native.n,
        "native_distance": native.distance,
        "native_pcs_bits": native.bits,
        "native_chain_id": hex(&shared.chain_id()),
        "setup_id": native.setup_id(&shared),
        "sampling_model": SAMPLING_MODEL,
        "fixture_seed": args.seed.is_none(),
    });
    if let Some(code) = args.profile_code() {
        let profile = code.profile(args.mu, args.rate());
        let receipt = super::profile_preflight::gust_receipt(code, &profile);
        result["queries"] = receipt["gust_receipt"]["totals"]["queries"].clone();
        result["gust_receipt"] = receipt["gust_receipt"].clone();
        result["exact"] = receipt["exact"].clone();
        result["tree_query_visits"] = receipt["tree_query_visits"].clone();
        result["query_unit"] = receipt["query_unit"].clone();
        result["security_scope"] = json!(code.security());
        result["setup_id"] = json!(hex(
            &Pcs::<F, E>::derive_basefold_ids(&shared, &profile).setup
        ));
    } else if !is_native {
        let profile = Profile::basefold(F::PROFILE_FIELD, args.mu);
        assert!(
            profile
                .stages
                .iter()
                .all(|s| s.k >= native.k0 && s.degree == E::DIMENSION)
        );
        let receipt = johnson::receipt(&profile, Ledger::basefold());
        let totals = &receipt["totals"];
        assert!(totals["two_open_plus_setup_bits"].as_u64().unwrap() >= 100);
        result["queries"] = totals["queries"].clone();
        result["gust_terminal_k"] = totals["final_message"].clone();
        result["gust_rbr_bits"] = totals["rbr_bits"].clone();
        result["gust_online_sum_bits"] = totals["online_sum_bits"].clone();
        result["paired_setup_units_2m140"] = totals["setup_units_2m140"].clone();
        result["paired_setup_bits"] = totals["setup_bits"].clone();
        result["challenge_ledger_rows"] =
            json!(receipt["challenge_rows"].as_array().unwrap().len());
        result["gust_stages"] = receipt["stages"].clone();
        result["gust_receipt"] = receipt;
        result["setup_id"] = json!(hex(&Pcs::<F, E>::basefold_setup_ids(&shared).setup));
    }
    result
}

pub(super) fn run<F, E>(args: &Args) -> Result<(), Box<dyn Error>>
where
    F: BaseFoldField + PrimeField,
    E: Sample + ExtensionField<F>,
{
    let seed = &args.seed_bytes().unwrap();
    let row = NativeRow::load::<F>(args.mu);
    let mut receipts = args
        .fixture_receipts
        .as_ref()
        .map(File::create_new)
        .transpose()?;
    let start = Instant::now();
    let shared = SharedSetup::<F>::new(args.mu, row.k0, seed);
    if matches!(args.backend, Backend::GustBasefold) {
        let pcs = if let Some(code) = args.profile_code() {
            Pcs::<F, E>::setup_basefold_profile(&shared, code.profile(args.mu, args.rate()))
        } else {
            Pcs::<F, E>::setup_basefold(&shared)
        };
        // Only the Gust parity table (via Arc) and row-chain tables survive setup.
        drop(shared);
        run_prepared_gust(args, pcs, start.elapsed(), receipts, F::sample)?;
        return Ok(());
    }

    let setup_id = row.setup_id(&shared);
    let chain_id = hex(&shared.chain_id());
    let params = shared.native_params()?;
    drop(shared);
    let cache = Arc::new(build_fold_round_precomputation(&params)?);
    let setup = start.elapsed();
    let bytes = params.base_table_bytes()
        + params
            .diag_t()
            .iter()
            .map(|v| size_of_val(v.as_slice()))
            .sum::<usize>()
        + cache
            .levels
            .iter()
            .map(|level| match level {
                FoldRoundLevelPrecomputation::Uniform { inv_denom } => size_of_val(inv_denom),
                FoldRoundLevelPrecomputation::PerIndex { inv_denoms } => {
                    size_of_val(inv_denoms.as_slice())
                }
            })
            .sum::<usize>();
    for trial in 0..args.warmup + args.trials {
        // Sample the same underlying field elements as Gust directly into
        // native wrappers. Both representations are ready before Commit.
        let (evaluations, point) = trial_fixture(
            seed,
            args.mu,
            trial as u64,
            |tape| F::Native::from(F::sample(tape)),
            F::sample,
            receipts.as_mut(),
        )?;
        let coefficients = monomial_coeffs_from_boolean_eval_table(&evaluations)?;
        let point: Vec<_> = point.into_iter().map(F::Native::from).collect();
        let claim = eval_multilinear_monomial_coeffs(&coefficients, &point)?;

        let start = Instant::now();
        let (codeword, tree) = commit_top_oracle(&coefficients, &params)?;
        let root = tree.root();
        let commit = start.elapsed();
        let start = Instant::now();
        let artifacts = build_commit_artifacts_from_top_oracle_with_evaluations::<
            _,
            F::NativeExtension,
        >(&params, codeword, tree, evaluations, Arc::clone(&cache))?;
        let mut proof = prove_eval_from_committed_top_oracle(
            &coefficients,
            &point,
            claim,
            row.queries,
            &params,
            &artifacts,
        )?;
        let open = start.elapsed();
        let proof_wire = encode_basefold_pcs_eval_proof_fixed(
            &proof,
            FixedProofEncodingOptions {
                include_version_byte: false,
            },
        )?;
        // The fixed format omits these prover-side caches. Verify only the
        // transmitted payload; the native verifier reconstructs them from FS.
        proof.extension.r_by_level.clear();
        proof
            .extension
            .base_top_query_multiproof
            .queried_indices
            .clear();
        for opening in &mut proof.extension.query_multiproofs {
            opening.queried_indices.clear();
        }
        let mut times = vec![Duration::ZERO; args.reps.get()];
        for t in &mut times {
            let start = Instant::now();
            let accepted = verify_eval(root, &point, claim, row.queries, &proof, &params)?;
            *t = start.elapsed();
            if !accepted {
                return Err("native BaseFold verification failed".into());
            }
        }
        std::hint::black_box(&artifacts);
        emit(
            args,
            trial as u64,
            Metrics {
                process_setup: (trial == 0).then_some(setup),
                table_bytes: Some(bytes),
                commit,
                open,
                verify: median_verify(&mut times),
                proof_bytes: proof_wire.len() + root.as_bytes().len(),
                commitment_bytes: root.as_bytes().len(),
                query_unit: "native-through-paths",
                tree_visits: vec![row.queries; 1 + proof.extension.query_multiproofs.len()],
                distinct_tree_rows: std::iter::once(
                    proof.extension.base_top_query_multiproof.values.len(),
                )
                .chain(
                    proof
                        .extension
                        .query_multiproofs
                        .iter()
                        .rev()
                        .map(|p| p.values.len()),
                )
                .collect(),
                hashes: None,
                queries: row.queries,
                pow_effective: 0,
                pow_schedule: "0".into(),
                parts: None,
                setup_id: setup_id.clone(),
                native_chain_id: chain_id.clone(),
                top_commitment: root.to_hex(),
                public_commitment: root.to_hex(),
                proof_digest: blake3::Hasher::new()
                    .update(&root.as_bytes())
                    .update(&proof_wire)
                    .finalize()
                    .to_hex()
                    .to_string(),
            },
        );
    }
    Ok(())
}
