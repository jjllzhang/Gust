#![cfg(feature = "non-prime")]

use basefold_code::deterministic::{make_deterministic_coefficients, DeterministicSeed};
use basefold_code::foldable::{
    build_all_ones_diag_t, build_deterministic_nontrivial_diag_t, build_foldable_params,
    build_foldable_params_k0_eq1, codeword_length, encode_foldable, message_length, FoldableError,
};
use basefold_field::galois_ring::{Binary128AesPolynomialLift, Binary64PolynomialLift};
use basefold_field::traits::{BfEncodedElement, BfRingElement};
use basefold_field::{
    BinaryTowerField128, BinaryTowerField64, GaloisRing2kBinary128, GaloisRing2kBinary64,
};

mod params {
    use super::*;
    use basefold_code::foldable::build_runtime_random_nontrivial_diag_t;

    #[test]
    fn should_build_the_current_c4_k0_eq1_shape() {
        let params = build_foldable_params_k0_eq1(4, 4, BinaryTowerField64::generator())
            .expect("params should build");

        assert_eq!(params.c(), 4);
        assert_eq!(params.k0(), 1);
        assert_eq!(params.d(), 4);
        assert_eq!(
            params.g0(),
            vec![vec![
                BinaryTowerField64::one(),
                BinaryTowerField64::generator(),
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
            ]]
        );
        assert_eq!(params.diag_t().len(), 4);
        for (level, diag) in params.diag_t().iter().enumerate() {
            assert_eq!(diag.len(), 4 << level);
            assert!(diag
                .iter()
                .copied()
                .all(|entry| entry == BinaryTowerField64::one()));
        }
        assert_eq!(message_length(&params), Ok(16));
        assert_eq!(codeword_length(&params), Ok(64));
    }

    #[test]
    fn all_ones_diag_t_builder_should_match_default_shape() {
        let diag_t =
            build_all_ones_diag_t::<BinaryTowerField64>(4, 1, 4).expect("diag_T should build");

        assert_eq!(diag_t.len(), 4);
        assert_eq!(diag_t[0].len(), 4);
        assert_eq!(diag_t[1].len(), 8);
        assert_eq!(diag_t[2].len(), 16);
        assert_eq!(diag_t[3].len(), 32);
        assert!(diag_t
            .iter()
            .flatten()
            .all(|entry| *entry == BinaryTowerField64::one()));
    }

    #[test]
    fn deterministic_nontrivial_diag_t_builder_should_be_reproducible() {
        let zeta = BinaryTowerField64::generator();
        let first =
            build_deterministic_nontrivial_diag_t(4, 1, 4, zeta, DeterministicSeed::new(17))
                .expect("diag_T should build");
        let second =
            build_deterministic_nontrivial_diag_t(4, 1, 4, zeta, DeterministicSeed::new(17))
                .expect("diag_T should build");
        let different =
            build_deterministic_nontrivial_diag_t(4, 1, 4, zeta, DeterministicSeed::new(18))
                .expect("diag_T should build");

        assert_eq!(first, second);
        assert_ne!(first, different);
        assert!(first.iter().flatten().all(|entry| entry.is_unit()));
        assert!(first
            .iter()
            .flatten()
            .any(|entry| *entry != BinaryTowerField64::one()));
    }

    #[test]
    fn runtime_random_diag_t_builder_should_return_a_replayable_seed() {
        let zeta = BinaryTowerField64::generator();
        let (diag_t, seed) = build_runtime_random_nontrivial_diag_t(4, 1, 4, zeta)
            .expect("runtime diag_T should build");
        let replay = build_deterministic_nontrivial_diag_t(4, 1, 4, zeta, seed)
            .expect("runtime seed should replay");

        assert_eq!(diag_t, replay);
        assert!(diag_t.iter().flatten().all(|entry| entry.is_unit()));
        assert!(diag_t
            .iter()
            .flatten()
            .any(|entry| *entry != BinaryTowerField64::one()));
    }

    #[test]
    fn should_build_general_k0_shape() {
        let zeta = BinaryTowerField64::generator();
        let one = BinaryTowerField64::one();
        let params = build_foldable_params(
            2,
            2,
            2,
            zeta,
            vec![
                vec![one, BinaryTowerField64::zero(), one, one],
                vec![BinaryTowerField64::zero(), one, one, zeta],
            ],
            vec![vec![one; 4], vec![one; 8]],
        )
        .expect("params should build");

        assert_eq!(params.c(), 2);
        assert_eq!(params.k0(), 2);
        assert_eq!(params.d(), 2);
        assert_eq!(message_length(&params), Ok(8));
        assert_eq!(codeword_length(&params), Ok(16));
    }

    #[test]
    fn should_reject_wrong_general_g0_shape() {
        let error = build_foldable_params(
            2,
            2,
            1,
            BinaryTowerField64::generator(),
            vec![vec![BinaryTowerField64::one(); 4]],
            vec![vec![BinaryTowerField64::one(); 4]],
        )
        .expect_err("wrong row count should fail");

        assert_eq!(
            error,
            FoldableError::InvalidG0Shape {
                expected_rows: 2,
                expected_cols: 4,
                actual_rows: 1,
                actual_cols: 4,
            }
        );
    }

    #[test]
    fn should_reject_non_power_of_two_k0() {
        let error = build_foldable_params(
            2,
            3,
            0,
            BinaryTowerField64::generator(),
            vec![vec![BinaryTowerField64::one(); 6]; 3],
            Vec::new(),
        )
        .expect_err("non-power-of-two k0 should fail");

        assert_eq!(error, FoldableError::InvalidK0);
    }

    #[test]
    fn should_reject_zero_or_one_zeta() {
        let zero_error = build_foldable_params(
            2,
            2,
            0,
            BinaryTowerField64::zero(),
            vec![
                vec![BinaryTowerField64::one(); 4],
                vec![BinaryTowerField64::one(); 4],
            ],
            Vec::new(),
        )
        .expect_err("zero zeta should fail");

        assert_eq!(zero_error, FoldableError::InvalidZeta);

        let one_error = build_foldable_params(
            2,
            2,
            0,
            BinaryTowerField64::one(),
            vec![
                vec![BinaryTowerField64::one(); 4],
                vec![BinaryTowerField64::one(); 4],
            ],
            Vec::new(),
        )
        .expect_err("zeta=1 should fail");

        assert_eq!(one_error, FoldableError::InvalidOneMinusZeta);
    }

    #[test]
    fn should_reject_nonunit_zeta_over_galois_rings() {
        type Gr = GaloisRing2kBinary64<16>;
        let zeta = Gr::from_coefficients([2; 64]);
        let error =
            build_foldable_params(2, 1, 0, zeta, vec![vec![Gr::one(), Gr::one()]], Vec::new())
                .expect_err("nonunit zeta should fail");

        assert_eq!(error, FoldableError::InvalidZeta);
    }

    #[test]
    fn should_reject_nonunit_one_minus_zeta_over_galois_rings() {
        type Gr = GaloisRing2kBinary64<16>;
        let mut coefficients = [0; 64];
        coefficients[0] = 3;
        let zeta = Gr::from_coefficients(coefficients);
        let error =
            build_foldable_params(2, 1, 0, zeta, vec![vec![Gr::one(), Gr::one()]], Vec::new())
                .expect_err("nonunit 1-zeta should fail");

        assert_eq!(error, FoldableError::InvalidOneMinusZeta);
    }

    #[test]
    fn should_reject_wrong_diag_t_depth_or_shape_at_construction() {
        let zeta = BinaryTowerField64::generator();
        let one = BinaryTowerField64::one();
        let build = |diag_t| build_foldable_params(2, 1, 2, zeta, vec![vec![one, zeta]], diag_t);
        assert_eq!(
            build(vec![vec![one; 2]]),
            Err(FoldableError::InvalidDiagTDepth {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            build(vec![vec![one; 2], vec![one; 3]]),
            Err(FoldableError::InvalidDiagTShape {
                level: 1,
                expected: 4,
                actual: 3
            })
        );
    }

    #[test]
    fn should_reject_nonunit_diag_t_entry_over_galois_rings() {
        type Gr = GaloisRing2kBinary64<16>;
        let zeta = Gr::generator();
        let two = Gr::from_coefficients([2; 64]);
        let error = build_foldable_params(
            2,
            1,
            1,
            zeta,
            vec![vec![Gr::one(), zeta]],
            vec![vec![Gr::one(), two]],
        )
        .expect_err("nonunit diag entry should fail");

        assert_eq!(
            error,
            FoldableError::InvalidDiagTEntry { level: 0, index: 1 }
        );
    }

    #[test]
    fn deterministic_nontrivial_diag_t_builder_should_sample_units_over_galois_rings() {
        type Gr = GaloisRing2kBinary64<16>;
        let zeta = Gr::generator();
        let diag_t =
            build_deterministic_nontrivial_diag_t(2, 1, 2, zeta, DeterministicSeed::new(0))
                .expect("diag_T should build");

        assert!(diag_t.iter().flatten().all(|entry| entry.is_unit()));
    }
}

mod general_encoding {
    use super::*;

    fn systematic_g0(zeta: BinaryTowerField64) -> Vec<Vec<BinaryTowerField64>> {
        vec![
            vec![
                BinaryTowerField64::one(),
                BinaryTowerField64::zero(),
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
            ],
            vec![
                BinaryTowerField64::zero(),
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
                zeta,
            ],
        ]
    }

    #[test]
    fn should_encode_general_k0_initial_code() {
        let zeta = BinaryTowerField64::generator();
        let params = build_foldable_params(2, 2, 0, zeta, systematic_g0(zeta), Vec::new())
            .expect("params should build");
        let a = BinaryTowerField64::from_raw(3);
        let b = BinaryTowerField64::from_raw(5);

        let actual = encode_foldable(&[a, b], &params).expect("encoding should succeed");

        assert_eq!(actual, vec![a, b, a + b, a + zeta * b]);
    }

    #[test]
    fn should_encode_general_k0_with_nontrivial_diag_t() {
        let zeta = BinaryTowerField64::generator();
        check_general_encoding_with_twist(vec![
            BinaryTowerField64::one(),
            zeta,
            zeta + BinaryTowerField64::one(),
            BinaryTowerField64::from_raw(7),
        ]);
        // Uniform is not the same as all ones: multiplication must still occur.
        check_general_encoding_with_twist(vec![zeta; 4]);
    }

    fn check_general_encoding_with_twist(twist: Vec<BinaryTowerField64>) {
        let zeta = BinaryTowerField64::generator();
        let params = build_foldable_params(2, 2, 1, zeta, systematic_g0(zeta), vec![twist.clone()])
            .expect("params should build");
        let a = BinaryTowerField64::from_raw(3);
        let b = BinaryTowerField64::from_raw(5);
        let c = BinaryTowerField64::from_raw(9);
        let d = BinaryTowerField64::from_raw(11);
        let left = [a, b, a + b, a + zeta * b];
        let right = [c, d, c + d, c + zeta * d];
        let mut expected = Vec::new();
        for ((left_value, right_value), twist_value) in left
            .iter()
            .copied()
            .zip(right.iter().copied())
            .zip(twist.iter().copied())
        {
            let twisted_right = twist_value * right_value;
            expected.push(left_value + twisted_right);
        }
        for ((left_value, right_value), twist_value) in left
            .iter()
            .copied()
            .zip(right.iter().copied())
            .zip(twist.iter().copied())
        {
            let twisted_right = twist_value * right_value;
            expected.push(left_value + zeta * twisted_right);
        }

        let actual = encode_foldable(&[a, b, c, d], &params).expect("encoding should succeed");

        assert_eq!(actual, expected);
    }
}

#[test]
fn binary_tower_encoding_should_emit_fixed_merkle_width_rows() {
    let coeffs =
        make_deterministic_coefficients::<BinaryTowerField64>(16, DeterministicSeed::new(3));
    let params = build_foldable_params_k0_eq1(4, 4, BinaryTowerField64::generator())
        .expect("params should build");

    let encoded = encode_foldable(&coeffs, &params).expect("encoding should succeed");

    assert_eq!(encoded.len(), 64);
    assert!(encoded
        .iter()
        .all(|value| value.fixed_merkle_bytes().len() == BinaryTowerField64::FIXED_MERKLE_WIDTH));
}

#[test]
fn binary_tower128_encoding_should_emit_fixed_merkle_width_rows() {
    let coeffs =
        make_deterministic_coefficients::<BinaryTowerField128>(16, DeterministicSeed::new(5));
    let params = build_foldable_params_k0_eq1(4, 4, BinaryTowerField128::generator())
        .expect("params should build");

    let encoded = encode_foldable(&coeffs, &params).expect("encoding should succeed");

    assert_eq!(encoded.len(), 64);
    assert!(encoded.iter().all(|value| {
        value.fixed_merkle_bytes().len() == BinaryTowerField128::FIXED_MERKLE_WIDTH
    }));
}

#[test]
fn galois_ring_encoding_should_support_release_contexts() {
    let coeffs =
        make_deterministic_coefficients::<GaloisRing2kBinary64<16>>(16, DeterministicSeed::new(7));
    let params = build_foldable_params_k0_eq1(4, 4, GaloisRing2kBinary64::<16>::generator())
        .expect("params should build");

    let encoded = encode_foldable(&coeffs, &params).expect("encoding should succeed");

    assert_eq!(encoded.len(), 64);
    assert!(encoded
        .iter()
        .all(|value| value.is_unit() || value.is_zero()));
}

#[test]
fn galois_ring128_encoding_should_support_release_contexts() {
    let coeffs =
        make_deterministic_coefficients::<GaloisRing2kBinary128<32>>(16, DeterministicSeed::new(9));
    let params = build_foldable_params_k0_eq1(4, 4, GaloisRing2kBinary128::<32>::generator())
        .expect("params should build");

    let encoded = encode_foldable(&coeffs, &params).expect("encoding should succeed");

    assert_eq!(encoded.len(), 64);
    let _: basefold_field::GaloisRing2k<Binary128AesPolynomialLift, 32, 128> = encoded[0];
    let _: basefold_field::GaloisRing2k<Binary64PolynomialLift, 16, 64> =
        GaloisRing2kBinary64::<16>::generator();
}
