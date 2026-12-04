#[cfg(feature = "non-prime")]
use basefold_code::deterministic::{
    make_deterministic_coefficients, make_deterministic_point, DeterministicSeed,
};
#[cfg(feature = "non-prime")]
use basefold_code::foldable::build_foldable_params_k0_eq1;
use basefold_field::encoding::ArkCanonicalBytes;
#[cfg(feature = "non-prime")]
use basefold_field::traits::BfEncodedElement;
use basefold_field::traits::BfRingElement;
#[cfg(feature = "non-prime")]
use basefold_field::{BinaryTower64QuarticExtension, BinaryTowerField64, GaloisRing2kBinary162};
use basefold_field::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
};
use basefold_pcs::merkle::MerkleRoot;
#[cfg(feature = "non-prime")]
use basefold_pcs::multilinear::eval_multilinear_monomial_coeffs;
use basefold_pcs::proof::{
    BaseFoldPcsEvalProof, BaseFoldPcsExtensionProof, ExtensionMerkleMultiproof,
    ExtensionQuadraticPoly, IoppMerkleCommitments, MerkleMultiproof, QuadraticPoly,
};
use basefold_pcs::proof_size::{
    count_basefold_pcs_eval_proof_fixed_bytes, FixedProofEncodingOptions,
};
#[cfg(feature = "non-prime")]
use basefold_pcs::{proof_size::ProofSizeError, prove_eval};

#[cfg(feature = "non-prime")]
#[test]
fn fixed_counter_should_match_base_path_layout() {
    let proof = BaseFoldPcsEvalProof::<BinaryTowerField64, BinaryTower64QuarticExtension> {
        commitments: IoppMerkleCommitments {
            roots_by_level: vec![MerkleRoot::ZERO, MerkleRoot::ZERO],
        },
        h_by_level: vec![QuadraticPoly {
            a0: BinaryTowerField64::one(),
            a1: BinaryTowerField64::generator(),
            a2: BinaryTowerField64::zero(),
        }],
        pi0_codeword: vec![BinaryTowerField64::one(), BinaryTowerField64::generator()],
        query_multiproofs: vec![MerkleMultiproof {
            queried_indices: vec![3, 9],
            values: vec![BinaryTowerField64::one(), BinaryTowerField64::generator()],
            sibling_hashes: vec![[0; 32]],
        }],
        extension: BaseFoldPcsExtensionProof::default(),
    };

    let bytes =
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("counting should succeed");

    let base_width = BinaryTowerField64::FIXED_MERKLE_WIDTH as u64;
    let expected = 1
        + (8 + 2 * 32)
        + (8 + 3 * base_width)
        + (8 + 2 * base_width)
        + (8 + (8 + 2 * base_width + 8 + 32))
        + 1;
    assert_eq!(bytes, expected);
}

#[cfg(feature = "non-prime")]
#[test]
fn fixed_counter_should_match_extension_payload_layout() {
    let proof = BaseFoldPcsEvalProof::<BinaryTowerField64, BinaryTower64QuarticExtension> {
        commitments: IoppMerkleCommitments {
            roots_by_level: vec![MerkleRoot::ZERO],
        },
        h_by_level: Vec::new(),
        pi0_codeword: Vec::new(),
        query_multiproofs: Vec::new(),
        extension: BaseFoldPcsExtensionProof {
            has_extension_payload: true,
            roots_by_level: vec![MerkleRoot::ZERO],
            h_by_level: vec![ExtensionQuadraticPoly {
                a0: BinaryTower64QuarticExtension::one(),
                a1: BinaryTower64QuarticExtension::generator(),
                a2: BinaryTower64QuarticExtension::zero(),
            }],
            r_by_level: vec![BinaryTower64QuarticExtension::one()],
            msg0_coeffs: vec![BinaryTower64QuarticExtension::one()],
            pi0_codeword: vec![
                BinaryTower64QuarticExtension::one(),
                BinaryTower64QuarticExtension::generator(),
            ],
            base_top_query_multiproof: MerkleMultiproof {
                queried_indices: vec![7],
                values: vec![BinaryTowerField64::one()],
                sibling_hashes: Vec::new(),
            },
            query_multiproofs: vec![ExtensionMerkleMultiproof {
                queried_indices: vec![5],
                values: vec![BinaryTower64QuarticExtension::one()],
                sibling_hashes: vec![[0; 32], [1; 32]],
            }],
        },
    };

    let bytes =
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("counting should succeed");

    let base_width = BinaryTowerField64::FIXED_MERKLE_WIDTH as u64;
    let extension_width = BinaryTower64QuarticExtension::FIXED_MERKLE_WIDTH as u64;
    let expected = 1
        + (8 + 32)
        + 8
        + 8
        + 8
        + 1
        + (8 + 32)
        + (8 + 3 * extension_width)
        + (8 + extension_width)
        + (8 + 2 * extension_width)
        + (8 + base_width + 8)
        + (8 + (8 + extension_width + 8 + 2 * 32));
    assert_eq!(bytes, expected);
}

#[test]
fn fixed_counter_should_use_prime_canonical_widths() {
    let proof = BaseFoldPcsEvalProof::<GoldilocksField, GoldilocksCubicExtension> {
        commitments: IoppMerkleCommitments {
            roots_by_level: vec![MerkleRoot::ZERO],
        },
        h_by_level: vec![QuadraticPoly {
            a0: GoldilocksField::one(),
            a1: GoldilocksField::from(7_u64),
            a2: GoldilocksField::zero(),
        }],
        pi0_codeword: vec![GoldilocksField::one(), GoldilocksField::from(7_u64)],
        query_multiproofs: vec![MerkleMultiproof {
            queried_indices: vec![3],
            values: vec![GoldilocksField::from(11_u64)],
            sibling_hashes: vec![[0; 32], [1; 32]],
        }],
        extension: BaseFoldPcsExtensionProof {
            has_extension_payload: true,
            roots_by_level: vec![MerkleRoot::ZERO],
            h_by_level: vec![ExtensionQuadraticPoly {
                a0: GoldilocksCubicExtension::one(),
                a1: GoldilocksCubicExtension::generator(),
                a2: GoldilocksCubicExtension::zero(),
            }],
            r_by_level: Vec::new(),
            msg0_coeffs: vec![GoldilocksCubicExtension::generator()],
            pi0_codeword: vec![GoldilocksCubicExtension::one()],
            base_top_query_multiproof: MerkleMultiproof {
                queried_indices: vec![5],
                values: vec![GoldilocksField::from(13_u64)],
                sibling_hashes: vec![[2; 32]],
            },
            query_multiproofs: vec![ExtensionMerkleMultiproof {
                queried_indices: vec![7],
                values: vec![GoldilocksCubicExtension::generator()],
                sibling_hashes: vec![[3; 32]],
            }],
        },
    };

    let bytes =
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("counting should succeed");

    let base_width = GoldilocksField::zero().ark_canonical_bytes().len() as u64;
    let extension_width = GoldilocksCubicExtension::zero().ark_canonical_bytes().len() as u64;
    let expected = 1
        + (8 + 32)
        + (8 + 3 * base_width)
        + (8 + 2 * base_width)
        + (8 + (8 + base_width + 8 + 2 * 32))
        + 1
        + (8 + 32)
        + (8 + 3 * extension_width)
        + (8 + extension_width)
        + (8 + extension_width)
        + (8 + base_width + 8 + 32)
        + (8 + (8 + extension_width + 8 + 32));
    assert_eq!(bytes, expected);
}

#[test]
fn prime128_canonical_widths_should_feed_proof_size_counter() {
    let proof = BaseFoldPcsEvalProof::<Mersenne127Field, Mersenne127QuadraticExtension> {
        h_by_level: vec![QuadraticPoly {
            a0: Mersenne127Field::one(),
            a1: Mersenne127Field::from(7_u64),
            a2: Mersenne127Field::zero(),
        }],
        extension: BaseFoldPcsExtensionProof {
            has_extension_payload: true,
            h_by_level: vec![ExtensionQuadraticPoly {
                a0: Mersenne127QuadraticExtension::one(),
                a1: Mersenne127QuadraticExtension::generator(),
                a2: Mersenne127QuadraticExtension::zero(),
            }],
            ..Default::default()
        },
        ..Default::default()
    };

    let bytes =
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("counting should succeed");

    let base_width = Mersenne127Field::zero().ark_canonical_bytes().len() as u64;
    let extension_width = Mersenne127QuadraticExtension::zero()
        .ark_canonical_bytes()
        .len() as u64;
    let expected =
        1 + 8 + (8 + 3 * base_width) + 8 + 8 + 1 + 8 + (8 + 3 * extension_width) + 8 + 8 + 16 + 8;
    assert_eq!(bytes, expected);
}

#[cfg(feature = "non-prime")]
#[test]
fn fixed_counter_should_count_gr162_base_payload_without_extension_oracles() {
    type F = GaloisRing2kBinary162<16>;

    let proof = BaseFoldPcsEvalProof::<F, F> {
        commitments: IoppMerkleCommitments {
            roots_by_level: vec![MerkleRoot::ZERO],
        },
        h_by_level: vec![QuadraticPoly {
            a0: F::one(),
            a1: F::generator(),
            a2: F::zero(),
        }],
        pi0_codeword: vec![F::one(), F::generator()],
        query_multiproofs: vec![MerkleMultiproof {
            queried_indices: vec![3],
            values: vec![F::one()],
            sibling_hashes: vec![[0; 32]],
        }],
        extension: BaseFoldPcsExtensionProof::default(),
    };

    let bytes =
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect("counting should succeed");

    let base_width = F::FIXED_MERKLE_WIDTH as u64;
    let expected = 1
        + (8 + 32)
        + (8 + 3 * base_width)
        + (8 + 2 * base_width)
        + (8 + (8 + base_width + 8 + 32))
        + 1;
    assert_eq!(base_width, 324);
    assert_eq!(bytes, expected);
}

#[cfg(feature = "non-prime")]
#[test]
fn fixed_counter_should_reject_multiproof_length_mismatches() {
    let proof = BaseFoldPcsEvalProof::<BinaryTowerField64, BinaryTower64QuarticExtension> {
        commitments: IoppMerkleCommitments::default(),
        h_by_level: Vec::new(),
        pi0_codeword: Vec::new(),
        query_multiproofs: vec![MerkleMultiproof {
            queried_indices: vec![0, 1],
            values: vec![BinaryTowerField64::one()],
            sibling_hashes: Vec::new(),
        }],
        extension: BaseFoldPcsExtensionProof::default(),
    };

    let error =
        count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
            .expect_err("mismatched multiproof lengths should fail");
    assert_eq!(
        error,
        ProofSizeError::InvalidBaseMultiproofValueCount {
            queried_indices: 2,
            values: 1,
        }
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn release_f2p64_proof_size_bytes_should_match_medium_d_snapshots() {
    let snapshots = [
        ReleaseProofSizeSnapshot {
            d: 8,
            queries: 455,
            proof_size_bytes: 49_370,
        },
        ReleaseProofSizeSnapshot {
            d: 10,
            queries: 470,
            proof_size_bytes: 163_706,
        },
        ReleaseProofSizeSnapshot {
            d: 12,
            queries: 485,
            proof_size_bytes: 396_458,
        },
    ];

    for snapshot in snapshots {
        assert_eq!(
            release_f2p64_proof_size_bytes(snapshot.d, snapshot.queries),
            snapshot.proof_size_bytes,
            "proof_size_bytes drifted for field-f2p64-ext d={}",
            snapshot.d,
        );
    }
}

#[derive(Debug, Clone, Copy)]
#[cfg(feature = "non-prime")]
struct ReleaseProofSizeSnapshot {
    d: usize,
    queries: usize,
    proof_size_bytes: u64,
}

#[cfg(feature = "non-prime")]
fn release_f2p64_proof_size_bytes(d: usize, queries: usize) -> u64 {
    let seed = DeterministicSeed::new(0);
    let params = build_foldable_params_k0_eq1(4, d, BinaryTowerField64::generator())
        .expect("release params should build");
    let coefficients = make_deterministic_coefficients::<BinaryTowerField64>(1_usize << d, seed);
    let point = make_deterministic_point::<BinaryTowerField64>(d, seed.point_domain());
    let claimed_y = eval_multilinear_monomial_coeffs(&coefficients, &point)
        .expect("claimed evaluation should compute");
    let (_root, proof) = prove_eval::<BinaryTowerField64, BinaryTower64QuarticExtension>(
        &coefficients,
        &point,
        claimed_y,
        queries,
        &params,
    )
    .expect("honest release proof should build");

    count_basefold_pcs_eval_proof_fixed_bytes(&proof, FixedProofEncodingOptions::default())
        .expect("proof-size counting should succeed")
}
