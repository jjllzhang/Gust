use basefold_code::deterministic::{
    make_deterministic_coefficients, make_deterministic_point, DeterministicField,
    DeterministicSeed,
};
use basefold_code::foldable::{build_deterministic_nontrivial_diag_t, build_foldable_params};
use basefold_field::traits::BfPrimeField;
use basefold_field::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
};
use basefold_pcs::challenge::{
    absorb_extension_challenge_config, absorb_extension_quadratic_poly, sample_extension_challenge,
    ExtensionChallengeField,
};
use basefold_pcs::multilinear::eval_multilinear_monomial_coeffs;
use basefold_pcs::proof_size::{
    count_basefold_pcs_eval_proof_fixed_bytes, FixedProofEncodingOptions,
};
use basefold_pcs::transcript::{HashTranscript, HashTranscriptConfig, TranscriptFieldElement};
use basefold_pcs::{build_commit_artifacts, prove_eval_from_committed_top_oracle, verify_eval};

fn fixture<F, E>() -> (String, String, u64)
where
    F: BfPrimeField + DeterministicField + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    // Nontrivial twists exercise both the encoder and the fold precomputation.
    // These seeds and query count are only for regression testing, not soundness parameters.
    let d = 12;
    let queries = 5;
    let seed = DeterministicSeed::new(128);
    let coefficients = make_deterministic_coefficients::<F>(1 << d, seed);
    let point = make_deterministic_point::<F>(d, seed.point_domain());
    let claimed_y = eval_multilinear_monomial_coeffs(&coefficients, &point).unwrap();
    let zeta = F::foldable_zeta();
    let twists = build_deterministic_nontrivial_diag_t::<F>(4, 1, d, zeta, seed).unwrap();
    let params = build_foldable_params(
        4,
        1,
        d,
        zeta,
        vec![vec![F::one(), zeta, F::one(), F::one()]],
        twists,
    )
    .unwrap();

    let artifacts = build_commit_artifacts::<F, E>(&coefficients, &params).unwrap();
    let root = artifacts.root_d;
    let proof = prove_eval_from_committed_top_oracle(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
        &artifacts,
    )
    .unwrap();
    assert!(verify_eval(root, &point, claimed_y, queries, &proof, &params).unwrap());
    assert!(proof.extension.has_extension_payload);

    // Replay the native transcript up to IOPP query sampling, checking the
    // sampled extension elements as well as the final state.
    let mut transcript = HashTranscript::new(HashTranscriptConfig::new("BaseFoldPCS/v1"));
    transcript.absorb_digest(root.as_bytes());
    for &coordinate in &point {
        transcript.absorb_field_element(coordinate);
    }
    transcript.absorb_field_element(claimed_y);
    absorb_extension_challenge_config::<F, E>(&mut transcript);
    for level in (0..d).rev() {
        absorb_extension_quadratic_poly::<F, E>(
            &mut transcript,
            &proof.extension.h_by_level[level],
        );
        assert_eq!(
            sample_extension_challenge::<F, E>(&transcript, &format!("r/{level}")).unwrap(),
            proof.extension.r_by_level[level],
        );
        transcript.absorb_digest(proof.extension.roots_by_level[level].as_bytes());
    }

    let bytes = count_basefold_pcs_eval_proof_fixed_bytes(
        &proof,
        FixedProofEncodingOptions {
            include_version_byte: false,
        },
    )
    .unwrap();
    let digest = blake3::Hash::from_bytes(transcript.state())
        .to_hex()
        .to_string();
    (root.to_hex(), digest, bytes)
}

#[test]
fn m127_backend_matches_upstream_ark_fixture() {
    // Captured using the original Ark arithmetic and Merkle code at 2cb50f2.
    let (root, digest, bytes) = fixture::<Mersenne127Field, Mersenne127QuadraticExtension>();
    assert_eq!(
        root,
        "70aa955983a27915250095e00bb87b2dd1ef5c5a2ec0bd0638da7bb96b896ff4"
    );
    assert_eq!(
        digest,
        "60d6d5086d556d4a6649bf90b0edec38f1c021f9b7d4c41a42d1dc791eaaec4f"
    );
    assert_eq!(bytes, 22905);
}

#[test]
fn goldilocks_canonical_leaf_backend_fingerprint() {
    // This fixture uses the adapted leaf encoding, not upstream BaseFold's Ark encoding.
    let (root, digest, bytes) = fixture::<GoldilocksField, GoldilocksCubicExtension>();
    assert_eq!(
        root,
        "e759463434b14bdb57ad67c7a2b130c98b753474ab50e9793c955eba44511c84"
    );
    assert_eq!(
        digest,
        "de25628d8d2f95d190749784580eb1395b48439ee25f2e842eb15a8468f4ee39"
    );
    assert_eq!(bytes, 21769);
}
