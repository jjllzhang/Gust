use std::sync::Arc;

use basefold_code::foldable::encode_foldable;
use basefold_pcs::{
    build_commit_artifacts_from_top_oracle_with_evaluations, commit_top_oracle,
    iopp::build_fold_round_precomputation,
    multilinear::{eval_multilinear_monomial_coeffs, monomial_coeffs_from_boolean_eval_table},
    proof_size::{FixedProofEncodingOptions, encode_basefold_pcs_eval_proof_fixed},
    prove_eval_from_committed_top_oracle, verify_eval,
};
use p3_field::ExtensionField;

use super::*;
use crate::{
    beep::eq_table,
    fields::GoldExt2,
    gust::{Pcs, Proof, Variant, VerifyMode},
    params::{Profile, Rate},
};

const SEED: [u8; 32] = [128; 32];
const MU: usize = 12;
const K0: usize = 8;

fn tape(label: &[u8]) -> blake3::OutputReader {
    let mut hash = blake3::Hasher::new();
    hash.update(label);
    hash.finalize_xof()
}

fn check_g0<F: BaseFoldField>() {
    let setup = SharedSetup::<F>::new(MU, K0, &SEED);
    let params = setup.native_prefix(0).unwrap();
    let mut tape = tape(b"BaseFold T1");
    let msg: Vec<_> = (0..K0).map(|_| F::sample(&mut tape)).collect();
    let native: Vec<_> = msg.iter().copied().map(F::Native::from).collect();
    let code = setup.gust_prefix(0);
    let mut want = Vec::new();
    for y in 0..2 * K0 {
        let basis: Vec<F> = (0..K0)
            .map(|a| {
                (0..K0)
                    .filter(|&i| i != a)
                    .map(|i| {
                        (F::from_usize(y) - F::from_usize(i))
                            / (F::from_usize(a) - F::from_usize(i))
                    })
                    .product()
            })
            .collect();
        for (a, &value) in basis.iter().enumerate() {
            assert_eq!(setup.g0[a][y], value);
        }
        want.push(msg.iter().zip(basis).map(|(&m, p)| m * p).sum());
    }
    assert_eq!(&want[..K0], &msg);
    assert_eq!(
        encode_foldable(&native, &params)
            .unwrap()
            .into_iter()
            .map(Into::into)
            .collect::<Vec<F>>(),
        want
    );
    let reversed = (0..K0).map(|i| msg[bitrev(i, K0.ilog2())]).collect();
    assert_eq!(code.encode(reversed), want);
    assert_eq!(
        params.base_table_bytes(),
        3 * K0 * K0 * size_of::<F::Native>()
    );
    assert_eq!(code.table_bytes(), K0 * K0 * size_of::<F>());

    // Moving a parity column into the systematic prefix must use the generic path.
    let mut nonsystematic = params.g0().to_vec();
    for row in &mut nonsystematic {
        row.swap(0, K0);
    }
    let generic = build_foldable_params(2, K0, 0, params.zeta(), nonsystematic, vec![]).unwrap();
    want.swap(0, K0);
    assert_eq!(
        generic.base_table_bytes(),
        2 * K0 * K0 * size_of::<F::Native>()
    );
    assert_eq!(
        encode_foldable(&native, &generic)
            .unwrap()
            .into_iter()
            .map(Into::into)
            .collect::<Vec<F>>(),
        want
    );
}

#[test]
fn g0_lagrange_matches_naive() {
    check_g0::<Goldilocks>();
    check_g0::<Mersenne127>();
}

fn bitrev(i: usize, bits: u32) -> usize {
    i.reverse_bits() >> (usize::BITS - bits)
}

fn check_native_code<F: BaseFoldField>() {
    let setup = SharedSetup::<F>::new(MU, K0, &SEED);
    let top = setup.gust_code(4);
    let expect_table_entries = K0 * K0 + 2 * ((2 * K0) * ((1 << (setup.folds() - 4)) - 1));
    assert_eq!(top.table_bytes(), expect_table_entries * size_of::<F>());
    let mut tape = tape(b"BaseFold T2");
    // One- and three-layer terminals from the same (mu=12,k0=8) chain.
    for code in [top.child(4), setup.gust_prefix(3), top] {
        let k = code.dimension();
        let bits = k.ilog2();
        let msg: Vec<_> = (0..k).map(|_| F::sample(&mut tape)).collect();
        let native_message: Vec<_> = (0..k)
            .map(|i| F::Native::from(msg[bitrev(i, bits)]))
            .collect();
        let params = setup.native_prefix((bits - K0.ilog2()) as usize).unwrap();
        let want: Vec<F> = encode_foldable(&native_message, &params)
            .unwrap()
            .into_iter()
            .map(Into::into)
            .collect();
        assert_eq!(code.encode(msg.clone()), want);
        assert_eq!(code.encode_terminal(&msg), want);
        // A native basis encoding supplies each row of the map in Gust order.
        let rows: Vec<_> = (0..k)
            .map(|i| {
                let mut unit = vec![F::Native::from(F::ZERO); k];
                unit[bitrev(i, bits)] = F::Native::from(F::ONE);
                encode_foldable(&unit, &params).unwrap()
            })
            .collect();
        for address in 0..want.len() {
            assert!(
                code.column(address)
                    .into_iter()
                    .eq(rows.iter().map(|row| row[address].into()))
            );
        }
        let y: Vec<_> = (0..want.len()).map(|_| F::sample(&mut tape)).collect();
        let expected_transpose: Vec<F> = rows
            .iter()
            .map(|row| row.iter().zip(&y).map(|(&a, &b)| b * a.into()).sum())
            .collect();
        assert_eq!(expected_transpose, code.transpose_encode(y));
    }
}

#[test]
fn basefold_family_matches_native_code() {
    check_native_code::<Goldilocks>();
    check_native_code::<Mersenne127>();
}

fn check_decompose<F, E>(bits: usize)
where
    F: BaseFoldField,
    E: Sample + ExtensionField<F>,
{
    let setup = SharedSetup::<F>::new(MU, K0, &SEED);
    let code = setup.gust_code(4);
    let rows = 1 << bits;
    let child = code.child(bits);
    let mut tape = tape(b"BaseFold T3");
    let msg: Vec<_> = (0..code.dimension())
        .map(|_| E::sample(&mut tape))
        .collect();
    let expected: Vec<_> = (0..rows)
        .map(|u| child.encode(msg.iter().skip(u).step_by(rows).copied().collect()))
        .collect();
    let decomposed = code.decompose(&code.encode(msg.clone()), bits);
    for (h, row) in decomposed.values.chunks_exact(rows).enumerate() {
        for (u, &actual) in row.iter().enumerate() {
            assert_eq!(actual, expected[u][h]);
        }
    }
    assert_eq!(decomposed, child.encode_rows(msg, rows));

    let alpha: Vec<_> = (0..bits).map(|_| E::sample(&mut tape)).collect();
    let eq = eq_table::<_, false>(&alpha);
    // Exercise both signs at each microstep and every G0 coordinate.
    for address in 0..code.length() {
        let (h, factor) = code.contract_column(address, &alpha, &eq);
        assert_eq!(h, address % child.length());
        let column = code.column(address);
        for (v, c) in child.column(h).into_iter().enumerate() {
            let fold: E = eq
                .iter()
                .zip(&column[rows * v..][..rows])
                .map(|(&w, &c)| w * c)
                .sum();
            assert_eq!(fold, factor * c);
        }
    }
}

#[test]
fn basefold_family_decompose_matches_naive() {
    for bits in [2, 4] {
        check_decompose::<Goldilocks, GoldExt2>(bits);
        check_decompose::<Mersenne127, Mersenne127>(bits);
    }
}

// Tiny correctness-only profile with real inflation, one OOD point and a
// terminal child; these are not security parameter rows.
const SMOKE: &str = "field\tmu\tj\tk\tn_base\tsigma\tw\tM\td_base\td_hat\tT\tagreement\tL\tq\tbeep_points\tshift_points\tchallenge_field_degree\tpow_bits\trows\tcommit_points
\
goldilocks\t14\t0\t1024\t2048\t1\t0\t2048\t800\t800\t420\t1628\t9\t5\t4,4,4,4\t1\t2\t0\t16\t1
\
goldilocks\t14\t1\t256\t512\t2\t25\t1024\t129\t300\t100\t924\t1\t5\t4,4\t0\t2\t0\t4\t0
\
M127\t14\t0\t1024\t2048\t1\t0\t2048\t800\t800\t420\t1628\t9\t5\t4,4,4,4\t1\t1\t0\t16\t1
\
M127\t14\t1\t256\t512\t2\t25\t1024\t129\t300\t100\t924\t1\t5\t4,4\t0\t1\t0\t4\t0";

fn check_roundtrip<F, E>()
where
    F: BaseFoldField,
    E: Sample + ExtensionField<F>,
{
    let (mu, k0) = (14, 128usize);
    let shared = SharedSetup::<F>::new(mu, k0, &SEED);
    let mut tape = tape(b"BaseFold T4");
    let message: Vec<F> = (0..1 << mu).map(|_| F::sample(&mut tape)).collect();
    // Make the residual's public coordinates explicitly non-Boolean.
    let kappa = k0.ilog2() as usize;
    let point: Vec<F> = (0..mu)
        .map(|i| {
            if i < kappa {
                F::from_usize(i + 2)
            } else {
                F::sample(&mut tape)
            }
        })
        .collect();

    let evaluations: Vec<_> = message.iter().copied().map(F::Native::from).collect();
    let coefficients = monomial_coeffs_from_boolean_eval_table(&evaluations).unwrap();
    let native_point: Vec<_> = point.iter().copied().map(F::Native::from).collect();
    let native_claim = eval_multilinear_monomial_coeffs(&coefficients, &native_point).unwrap();

    let profile = Profile::parse(F::PROFILE_FIELD, mu, Rate::Inflated, 2, SMOKE);
    let gust = Pcs::<F, E>::setup_basefold_profile(&shared, profile);
    let gust_point: Vec<_> = point.iter().copied().map(E::from).collect();
    let gust_claim = gust.evaluate(&message, &gust_point);
    assert_eq!(gust_claim, E::from(native_claim.into()));
    let (commitment, data) = gust.commit(message);
    let cm = crate::gust::Commitment::from_bytes(&commitment.to_bytes(), 1).unwrap();
    assert_eq!(commitment, cm);
    let (proof, digest) = gust.open(&data, &gust_point, gust_claim, Variant::Gust);
    assert_eq!(proof.terminal_message().len(), 256);
    let wire = proof.to_bytes();
    let proof = Proof::from_bytes(&wire).unwrap();
    let (reencode, reencode_digest) = gust.open(&data, &gust_point, gust_claim, Variant::Reencode);
    assert_eq!(wire, reencode.to_bytes());
    assert_eq!(digest, reencode_digest);
    let accepted = gust
        .verify(&cm, &gust_point, gust_claim, &proof, VerifyMode::Dedup)
        .unwrap();
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let naive = serial
        .install(|| gust.verify(&cm, &gust_point, gust_claim, &proof, VerifyMode::Naive))
        .unwrap();
    assert_eq!(accepted.transcript, digest);
    assert_eq!(naive.transcript, digest);
    assert_eq!(accepted.terminal_weights, naive.terminal_weights);

    let params = shared.native_params().unwrap();
    assert_eq!(gust.native_chain_id(), shared.chain_id());
    let cache = Arc::new(build_fold_round_precomputation(&params).unwrap());
    let (word, tree) = commit_top_oracle(&coefficients, &params).unwrap();
    let root = tree.root();
    let artifacts =
        build_commit_artifacts_from_top_oracle_with_evaluations::<_, F::NativeExtension>(
            &params,
            word,
            tree,
            evaluations,
            cache,
        )
        .unwrap();
    let mut proof = prove_eval_from_committed_top_oracle(
        &coefficients,
        &native_point,
        native_claim,
        5,
        &params,
        &artifacts,
    )
    .unwrap();
    let native_wire = encode_basefold_pcs_eval_proof_fixed(
        &proof,
        FixedProofEncodingOptions {
            include_version_byte: false,
        },
    )
    .unwrap();
    assert!(!native_wire.is_empty() && proof.extension.has_extension_payload);
    eprintln!(
        "BaseFold {} mu=14: commitment={} B, opening={} B",
        F::PROFILE_FIELD,
        root.as_bytes().len(),
        native_wire.len()
    );
    assert_eq!(proof.extension.h_by_level.len(), mu - kappa);
    assert_eq!(proof.extension.msg0_coeffs.len(), k0);
    assert_eq!(proof.extension.pi0_codeword.len(), 2 * k0);
    assert_eq!(
        &proof.extension.pi0_codeword[..k0],
        &proof.extension.msg0_coeffs
    );
    proof.extension.r_by_level.clear();
    proof
        .extension
        .base_top_query_multiproof
        .queried_indices
        .clear();
    for opening in &mut proof.extension.query_multiproofs {
        opening.queried_indices.clear();
    }
    assert_eq!(
        native_wire,
        encode_basefold_pcs_eval_proof_fixed(
            &proof,
            FixedProofEncodingOptions {
                include_version_byte: false
            }
        )
        .unwrap()
    );
    assert!(verify_eval(root, &native_point, native_claim, 5, &proof, &params).unwrap());
}

#[test]
fn basefold_matched_roundtrip() {
    check_roundtrip::<Goldilocks, GoldExt2>();
    check_roundtrip::<Mersenne127, Mersenne127>();
}
