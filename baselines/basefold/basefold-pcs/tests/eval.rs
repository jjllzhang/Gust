use std::sync::Arc;

use basefold_code::deterministic::{
    make_deterministic_coefficients, make_deterministic_point, DeterministicField,
    DeterministicSeed,
};
use basefold_code::foldable::build_foldable_params_k0_eq1;
#[cfg(feature = "non-prime")]
use basefold_code::foldable::{
    build_deterministic_nontrivial_diag_t, build_foldable_params, FoldableCodeParams,
};
use basefold_field::traits::BfElement;
#[cfg(feature = "non-prime")]
use basefold_field::traits::BfRingElement;
#[cfg(feature = "non-prime")]
use basefold_field::{
    Binary128QuadraticContext, Binary64QuarticContext, BinaryTower128QuadraticExtension,
    BinaryTower64QuarticExtension, BinaryTowerField128, BinaryTowerField64, GaloisRing2kBinary162,
    GaloisRingBinary128QuadraticContext, GaloisRingBinary128QuadraticExtension,
    GaloisRingBinary162BaseContext, GaloisRingBinary64CubicContext,
    GaloisRingBinary64CubicExtension,
};
use basefold_field::{
    GoldilocksCubicContext, GoldilocksCubicExtension, GoldilocksField, Mersenne127Field,
    Mersenne127QuadraticContext, Mersenne127QuadraticExtension,
};
use basefold_pcs::challenge::ExtensionChallengeField;
use basefold_pcs::iopp::build_fold_round_precomputation;
#[cfg(feature = "non-prime")]
use basefold_pcs::merkle::MerkleRoot;
use basefold_pcs::multilinear::{
    eval_multilinear_monomial_coeffs, monomial_coeffs_from_boolean_eval_table,
};
#[cfg(feature = "non-prime")]
use basefold_pcs::proof::{BaseFoldPcsEvalOptions, BaseFoldPcsEvalProof, EvalChallengeMode};
use basefold_pcs::proof_size::{
    count_basefold_pcs_eval_proof_fixed_bytes, FixedProofEncodingOptions,
};
use basefold_pcs::transcript::TranscriptFieldElement;
use basefold_pcs::{
    build_commit_artifacts, build_commit_artifacts_from_top_oracle_with_evaluations,
    commit_top_oracle, prove_eval_from_committed_top_oracle, verify_eval,
    BaseFoldPcsCommitArtifacts,
};
#[cfg(feature = "non-prime")]
use basefold_pcs::{prove_eval_from_committed_top_oracle_with_options, verify_eval_with_options};

trait TestContext {
    type Base: BfElement + DeterministicField + TranscriptFieldElement;
    type Extension: ExtensionChallengeField<Self::Base>;

    fn zeta() -> Self::Base;
}

impl TestContext for GoldilocksCubicContext {
    type Base = GoldilocksField;
    type Extension = GoldilocksCubicExtension;

    fn zeta() -> Self::Base {
        GoldilocksField::foldable_zeta()
    }
}

impl TestContext for Mersenne127QuadraticContext {
    type Base = Mersenne127Field;
    type Extension = Mersenne127QuadraticExtension;

    fn zeta() -> Self::Base {
        Mersenne127Field::foldable_zeta()
    }
}

#[cfg(feature = "non-prime")]
impl TestContext for Binary64QuarticContext {
    type Base = BinaryTowerField64;
    type Extension = BinaryTower64QuarticExtension;

    fn zeta() -> Self::Base {
        BinaryTowerField64::generator()
    }
}

#[cfg(feature = "non-prime")]
impl TestContext for Binary128QuadraticContext {
    type Base = BinaryTowerField128;
    type Extension = BinaryTower128QuadraticExtension;

    fn zeta() -> Self::Base {
        BinaryTowerField128::generator()
    }
}

#[cfg(feature = "non-prime")]
impl TestContext for GaloisRingBinary64CubicContext<16> {
    type Base = basefold_field::GaloisRing2kBinary64<16>;
    type Extension = GaloisRingBinary64CubicExtension<16>;

    fn zeta() -> Self::Base {
        Self::Base::generator()
    }
}

#[cfg(feature = "non-prime")]
impl TestContext for GaloisRingBinary128QuadraticContext<32> {
    type Base = basefold_field::GaloisRing2kBinary128<32>;
    type Extension = GaloisRingBinary128QuadraticExtension<32>;

    fn zeta() -> Self::Base {
        Self::Base::generator()
    }
}

#[cfg(feature = "non-prime")]
impl TestContext for GaloisRingBinary162BaseContext<16> {
    type Base = GaloisRing2kBinary162<16>;
    type Extension = GaloisRing2kBinary162<16>;

    fn zeta() -> Self::Base {
        Self::Base::generator()
    }
}

fn assert_honest_roundtrip<C>()
where
    C: TestContext,
    C::Base: core::fmt::Debug,
    C::Extension: core::fmt::Debug + PartialEq,
{
    let d = 4;
    let queries = 3;
    let seed = DeterministicSeed::new(17);
    let evaluations = make_deterministic_coefficients::<C::Base>(1 << d, seed);
    let coefficients = monomial_coeffs_from_boolean_eval_table(&evaluations).unwrap();
    let point = make_deterministic_point::<C::Base>(d, seed.point_domain());
    let claimed_y =
        eval_multilinear_monomial_coeffs(&coefficients, &point).expect("evaluation should work");
    let params = build_foldable_params_k0_eq1(4, d, C::zeta()).expect("params should build");
    let cache = Arc::new(build_fold_round_precomputation(&params).unwrap());
    let (codeword, tree) = commit_top_oracle(&coefficients, &params).expect("commit");
    let artifacts: BaseFoldPcsCommitArtifacts<C::Base, C::Extension> =
        build_commit_artifacts_from_top_oracle_with_evaluations(
            &params,
            codeword,
            tree,
            evaluations,
            cache,
        )
        .expect("opening artifacts");
    assert_eq!(
        artifacts,
        build_commit_artifacts(&coefficients, &params).unwrap()
    );
    let proof = prove_eval_from_committed_top_oracle::<C::Base, C::Extension>(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
        &artifacts,
    )
    .expect("prove should succeed");

    let verify_ok = verify_eval(
        artifacts.root_d,
        &point,
        claimed_y,
        queries,
        &proof,
        &params,
    )
    .expect("verify should return a boolean");
    assert!(verify_ok);
    assert!(proof.extension.has_extension_payload);
    assert!(
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("proof size should count")
            > 0
    );
}

#[test]
fn prime_goldilocks_roundtrip_should_verify() {
    assert_honest_roundtrip::<GoldilocksCubicContext>();
}

#[test]
fn prime_mersenne127_roundtrip_should_verify() {
    assert_honest_roundtrip::<Mersenne127QuadraticContext>();
}

#[cfg(feature = "non-prime")]
#[test]
fn binary64_roundtrip_should_verify() {
    assert_honest_roundtrip::<Binary64QuarticContext>();
}

#[cfg(feature = "non-prime")]
#[test]
fn binary128_roundtrip_should_verify() {
    assert_honest_roundtrip::<Binary128QuadraticContext>();
}

#[cfg(feature = "non-prime")]
#[test]
fn galois_ring64_roundtrip_should_verify() {
    assert_honest_roundtrip::<GaloisRingBinary64CubicContext<16>>();
}

#[cfg(feature = "non-prime")]
#[test]
fn galois_ring128_roundtrip_should_verify() {
    assert_honest_roundtrip::<GaloisRingBinary128QuadraticContext<32>>();
}

#[cfg(feature = "non-prime")]
#[test]
fn wrong_claimed_value_should_fail_verification() {
    type F = BinaryTowerField64;
    type E = BinaryTower64QuarticExtension;

    let d = 4;
    let queries = 3;
    let seed = DeterministicSeed::new(23);
    let coefficients = make_deterministic_coefficients::<F>(1 << d, seed);
    let point = make_deterministic_point::<F>(d, seed.point_domain());
    let claimed_y =
        eval_multilinear_monomial_coeffs(&coefficients, &point).expect("evaluation should work");
    let params = build_foldable_params_k0_eq1(4, d, F::generator()).expect("params should build");
    let artifacts = build_commit_artifacts::<F, E>(&coefficients, &params).expect("commit");
    let proof = prove_eval_from_committed_top_oracle::<F, E>(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
        &artifacts,
    )
    .expect("prove should succeed");

    let verify_ok = verify_eval(
        artifacts.root_d,
        &point,
        claimed_y + F::one(),
        queries,
        &proof,
        &params,
    )
    .expect("verify should return a boolean");
    assert!(!verify_ok);
}

#[cfg(feature = "non-prime")]
#[test]
fn base_challenge_mode_should_verify_for_binary_field() {
    type F = BinaryTowerField64;
    type E = BinaryTower64QuarticExtension;

    let d = 3;
    let queries = 2;
    let seed = DeterministicSeed::new(29);
    let coefficients = make_deterministic_coefficients::<F>(1 << d, seed);
    let point = make_deterministic_point::<F>(d, seed.point_domain());
    let claimed_y =
        eval_multilinear_monomial_coeffs(&coefficients, &point).expect("evaluation should work");
    let params = build_foldable_params_k0_eq1(4, d, F::generator()).expect("params should build");
    let artifacts = build_commit_artifacts::<F, E>(&coefficients, &params).expect("commit");
    let options = BaseFoldPcsEvalOptions {
        challenge_mode: EvalChallengeMode::Base,
    };
    let proof = prove_eval_from_committed_top_oracle_with_options::<F, E>(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
        &artifacts,
        options,
    )
    .expect("prove should succeed");

    let verify_ok = verify_eval_with_options(
        artifacts.root_d,
        &point,
        claimed_y,
        queries,
        &proof,
        &params,
        options,
    )
    .expect("verify should return a boolean");
    assert!(verify_ok);
    assert!(!proof.extension.has_extension_payload);
}

#[cfg(feature = "non-prime")]
type Gr162 = GaloisRing2kBinary162<16>;

#[cfg(feature = "non-prime")]
fn gr162_base_mode_fixture() -> (
    MerkleRoot,
    Vec<Gr162>,
    Gr162,
    usize,
    BaseFoldPcsEvalProof<Gr162, Gr162>,
    FoldableCodeParams<Gr162>,
) {
    let d = 3;
    let queries = 2;
    let seed = DeterministicSeed::new(31);
    let coefficients = make_deterministic_coefficients::<Gr162>(1 << d, seed);
    let point = make_deterministic_point::<Gr162>(d, seed.point_domain());
    let claimed_y =
        eval_multilinear_monomial_coeffs(&coefficients, &point).expect("evaluation should work");
    let params =
        build_foldable_params_k0_eq1(4, d, Gr162::generator()).expect("params should build");
    let artifacts = build_commit_artifacts::<Gr162, Gr162>(&coefficients, &params)
        .expect("commit should succeed");
    let options = BaseFoldPcsEvalOptions {
        challenge_mode: EvalChallengeMode::Base,
    };
    let proof = prove_eval_from_committed_top_oracle_with_options::<Gr162, Gr162>(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
        &artifacts,
        options,
    )
    .expect("prove should succeed");

    (artifacts.root_d, point, claimed_y, queries, proof, params)
}

#[cfg(feature = "non-prime")]
#[test]
fn gr2p16_162_base_challenge_mode_should_verify() {
    let (root, point, claimed_y, queries, proof, params) = gr162_base_mode_fixture();
    let options = BaseFoldPcsEvalOptions {
        challenge_mode: EvalChallengeMode::Base,
    };

    let verify_ok =
        verify_eval_with_options(root, &point, claimed_y, queries, &proof, &params, options)
            .expect("verify should return a boolean");

    assert!(verify_ok);
    assert!(!proof.extension.has_extension_payload);
    assert!(
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("proof size should count")
            > 0
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn gr2p16_162_base_challenge_mode_should_verify_with_sampled_twists() {
    let d = 3;
    let queries = 4;
    let seed = DeterministicSeed::new(31);
    let coefficients = make_deterministic_coefficients::<Gr162>(1 << d, seed);
    let point = make_deterministic_point::<Gr162>(d, seed.point_domain());
    let claimed_y =
        eval_multilinear_monomial_coeffs(&coefficients, &point).expect("evaluation should work");
    let zeta = Gr162::generator();
    let mut g0 = vec![vec![Gr162::one(); 4]];
    g0[0][1] = zeta;
    let diag_t = build_deterministic_nontrivial_diag_t(4, 1, d, zeta, seed)
        .expect("sampled twists should build");
    let params = build_foldable_params(4, 1, d, zeta, g0, diag_t).expect("params should build");
    let artifacts = build_commit_artifacts::<Gr162, Gr162>(&coefficients, &params)
        .expect("commit should succeed");
    let options = BaseFoldPcsEvalOptions {
        challenge_mode: EvalChallengeMode::Base,
    };
    let proof = prove_eval_from_committed_top_oracle_with_options::<Gr162, Gr162>(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
        &artifacts,
        options,
    )
    .expect("prove should succeed");

    let verify_ok = verify_eval_with_options(
        artifacts.root_d,
        &point,
        claimed_y,
        queries,
        &proof,
        &params,
        options,
    )
    .expect("verify should return a boolean");

    assert!(verify_ok);
}

#[cfg(feature = "non-prime")]
#[test]
fn gr2p16_162_base_challenge_mode_should_reject_flipped_extension_payload_flag() {
    let (root, point, claimed_y, queries, mut proof, params) = gr162_base_mode_fixture();
    proof.extension.has_extension_payload = true;

    let verify_ok = verify_eval_with_options(
        root,
        &point,
        claimed_y,
        queries,
        &proof,
        &params,
        BaseFoldPcsEvalOptions {
            challenge_mode: EvalChallengeMode::Base,
        },
    )
    .expect("verify should return a boolean");

    assert!(!verify_ok);
}

#[cfg(feature = "non-prime")]
#[test]
fn gr2p16_162_base_challenge_mode_should_reject_injected_extension_payload() {
    let (root, point, claimed_y, queries, mut proof, params) = gr162_base_mode_fixture();
    proof.extension.roots_by_level.push(MerkleRoot::ZERO);

    let verify_ok = verify_eval_with_options(
        root,
        &point,
        claimed_y,
        queries,
        &proof,
        &params,
        BaseFoldPcsEvalOptions {
            challenge_mode: EvalChallengeMode::Base,
        },
    )
    .expect("verify should return a boolean");

    assert!(!verify_ok);
}
