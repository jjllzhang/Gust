#[cfg(feature = "non-prime")]
use basefold_field::{
    BinaryTower128QuadraticExtension, BinaryTower64QuarticExtension, BinaryTowerField128,
    BinaryTowerField64, GaloisRing2kBinary128, GaloisRing2kBinary64,
    GaloisRingBinary128QuadraticExtension, GaloisRingBinary64CubicExtension,
};
use basefold_field::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
};

#[cfg(feature = "non-prime")]
mod ext3_f2p64 {
    use basefold_field::encoding::{encode_transcript, fixed_merkle_bytes, transcript_bytes};
    use basefold_field::traits::BfRingElement;

    use super::{BinaryTower64QuarticExtension, BinaryTowerField64};

    #[test]
    fn generator_should_satisfy_hekate_tower_modulus() {
        let u = BinaryTower64QuarticExtension::generator();
        let coefficients = BinaryTower64QuarticExtension::tower_modulus_coefficients();
        let value = BinaryTower64QuarticExtension::new(
            coefficients[0],
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
        ) + u * BinaryTower64QuarticExtension::new(
            coefficients[1],
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
        ) + (u * u)
            * BinaryTower64QuarticExtension::new(
                coefficients[2],
                BinaryTowerField64::zero(),
                BinaryTowerField64::zero(),
                BinaryTowerField64::zero(),
            )
            + (u * u * u)
                * BinaryTower64QuarticExtension::new(
                    coefficients[3],
                    BinaryTowerField64::zero(),
                    BinaryTowerField64::zero(),
                    BinaryTowerField64::zero(),
                )
            + (u * u * u * u)
                * BinaryTower64QuarticExtension::new(
                    coefficients[4],
                    BinaryTowerField64::zero(),
                    BinaryTowerField64::zero(),
                    BinaryTowerField64::zero(),
                );
        assert_eq!(value, BinaryTower64QuarticExtension::zero());
    }

    #[test]
    fn inverse_should_recover_the_multiplicative_identity() {
        let value = BinaryTower64QuarticExtension::new(
            BinaryTowerField64::from_raw(5),
            BinaryTowerField64::from_raw(7),
            BinaryTowerField64::from_raw(11),
            BinaryTowerField64::from_raw(13),
        );
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, BinaryTower64QuarticExtension::one());
    }

    #[test]
    fn should_emit_32_canonical_bytes() {
        let value = BinaryTower64QuarticExtension::new(
            BinaryTowerField64::from_raw(5),
            BinaryTowerField64::from_raw(7),
            BinaryTowerField64::from_raw(11),
            BinaryTowerField64::from_raw(13),
        );

        assert_eq!(fixed_merkle_bytes(value).len(), 32);
        assert_eq!(
            transcript_bytes(value),
            encode_transcript(&[fixed_merkle_bytes(value)])
        );
    }
}

#[cfg(feature = "non-prime")]
mod ext2_f2p128 {
    use basefold_field::encoding::{encode_transcript, fixed_merkle_bytes, transcript_bytes};
    use basefold_field::traits::BfRingElement;

    use super::{BinaryTower128QuadraticExtension, BinaryTowerField128};

    #[test]
    fn generator_should_satisfy_hekate_tower_modulus() {
        let u = BinaryTower128QuadraticExtension::generator();
        let coefficients = BinaryTower128QuadraticExtension::tower_modulus_coefficients();
        let value =
            BinaryTower128QuadraticExtension::new(coefficients[0], BinaryTowerField128::zero())
                + u * BinaryTower128QuadraticExtension::new(
                    coefficients[1],
                    BinaryTowerField128::zero(),
                )
                + (u * u)
                    * BinaryTower128QuadraticExtension::new(
                        coefficients[2],
                        BinaryTowerField128::zero(),
                    );
        assert_eq!(value, BinaryTower128QuadraticExtension::zero());
    }

    #[test]
    fn inverse_should_recover_the_multiplicative_identity() {
        let value = BinaryTower128QuadraticExtension::new(
            BinaryTowerField128::from_raw(5),
            BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
        );
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, BinaryTower128QuadraticExtension::one());
    }

    #[test]
    fn should_emit_32_canonical_bytes() {
        let value = BinaryTower128QuadraticExtension::new(
            BinaryTowerField128::from_raw(5),
            BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
        );

        assert_eq!(fixed_merkle_bytes(value).len(), 32);
        assert_eq!(
            transcript_bytes(value),
            encode_transcript(&[fixed_merkle_bytes(value)])
        );
    }
}

mod ext3_fp64 {
    use basefold_field::encoding::{
        encode_transcript, fixed_merkle_bytes, transcript_bytes, ArkCanonicalBytes,
    };
    use basefold_field::traits::BfRingElement;

    use super::{GoldilocksCubicExtension, GoldilocksField};

    #[test]
    fn generator_should_satisfy_u_cubed_minus_two() {
        let u = GoldilocksCubicExtension::generator();
        let nonresidue = GoldilocksCubicExtension::new(
            GoldilocksField::from(2_u64),
            GoldilocksField::zero(),
            GoldilocksField::zero(),
        );
        let value = (u * u * u) - nonresidue;
        assert_eq!(value, GoldilocksCubicExtension::zero());
    }

    #[test]
    fn inverse_should_recover_the_multiplicative_identity() {
        let value = GoldilocksCubicExtension::new(
            GoldilocksField::from(5_u64),
            GoldilocksField::from(7_u64),
            GoldilocksField::from(11_u64),
        );
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, GoldilocksCubicExtension::one());
    }

    #[test]
    fn should_emit_24_fixed_merkle_bytes() {
        let encoded = fixed_merkle_bytes(GoldilocksCubicExtension::generator());
        assert_eq!(encoded.len(), 24);
    }

    #[test]
    fn fixed_merkle_bytes_should_use_canonical_limbs_in_basis_order() {
        let limbs = [5_u64, 7, 11];
        let [a, b, c] = limbs.map(GoldilocksField::from);
        let value = GoldilocksCubicExtension::new(a, b, c);
        assert_eq!(
            fixed_merkle_bytes(value),
            limbs.map(u64::to_le_bytes).concat()
        );
    }

    #[test]
    fn transcript_bytes_should_wrap_ark_canonical_bytes_as_one_coefficient() {
        let value = GoldilocksCubicExtension::new(
            GoldilocksField::from(5_u64),
            GoldilocksField::from(7_u64),
            GoldilocksField::from(11_u64),
        );
        let canonical = value.ark_canonical_bytes();
        assert_eq!(transcript_bytes(value), encode_transcript(&[canonical]));
    }
}

mod ext2_fp128 {
    use basefold_field::encoding::{
        encode_transcript, fixed_merkle_bytes, transcript_bytes, ArkCanonicalBytes,
    };
    use basefold_field::traits::BfRingElement;

    use super::{Mersenne127Field, Mersenne127QuadraticExtension};

    #[test]
    fn generator_should_satisfy_u_squared_plus_one() {
        let u = Mersenne127QuadraticExtension::generator();
        let value = (u * u) + Mersenne127QuadraticExtension::one();
        assert_eq!(value, Mersenne127QuadraticExtension::zero());
    }

    #[test]
    fn inverse_should_recover_the_multiplicative_identity() {
        let value = Mersenne127QuadraticExtension::new(
            Mersenne127Field::from(5_u64),
            Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
        );
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, Mersenne127QuadraticExtension::one());
    }

    #[test]
    fn should_emit_32_fixed_merkle_bytes() {
        let encoded = fixed_merkle_bytes(Mersenne127QuadraticExtension::generator());
        assert_eq!(encoded.len(), 32);
    }

    #[test]
    fn fixed_merkle_bytes_should_match_ark_canonical_bytes() {
        let value = Mersenne127QuadraticExtension::new(
            Mersenne127Field::from(5_u64),
            Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
        );
        assert_eq!(fixed_merkle_bytes(value), value.ark_canonical_bytes());
    }

    #[test]
    fn transcript_bytes_should_wrap_ark_canonical_bytes_as_one_coefficient() {
        let value = Mersenne127QuadraticExtension::new(
            Mersenne127Field::from(5_u64),
            Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
        );
        let canonical = value.ark_canonical_bytes();
        assert_eq!(transcript_bytes(value), encode_transcript(&[canonical]));
    }
}

#[cfg(feature = "non-prime")]
mod ext3_fast_gr2k_f2p64 {
    use basefold_field::encoding::fixed_merkle_bytes;
    use basefold_field::traits::BfRingElement;

    use super::{GaloisRing2kBinary64, GaloisRingBinary64CubicExtension};

    #[test]
    fn k16_generator_should_satisfy_u_cubed_plus_u_plus_one() {
        assert_generator_relation::<16>();
    }

    #[test]
    fn k32_generator_should_satisfy_u_cubed_plus_u_plus_one() {
        assert_generator_relation::<32>();
    }

    #[test]
    fn k16_inverse_should_use_unit_pivots_and_recover_identity() {
        assert_inverse_for_generator::<16>();
        assert_inverse_for_sample_unit::<16>();
    }

    #[test]
    fn k32_inverse_should_use_unit_pivots_and_recover_identity() {
        assert_inverse_for_generator::<32>();
        assert_inverse_for_sample_unit::<32>();
    }

    #[test]
    fn k16_inverse_should_reject_nonunits() {
        assert_nonunit_inverse_rejected::<16>();
    }

    #[test]
    fn k32_inverse_should_reject_nonunits() {
        assert_nonunit_inverse_rejected::<32>();
    }

    #[test]
    fn k16_should_emit_384_fixed_merkle_bytes() {
        assert_eq!(
            fixed_merkle_bytes(GaloisRingBinary64CubicExtension::<16>::generator()).len(),
            384
        );
    }

    #[test]
    fn k32_should_emit_768_fixed_merkle_bytes() {
        assert_eq!(
            fixed_merkle_bytes(GaloisRingBinary64CubicExtension::<32>::generator()).len(),
            768
        );
    }

    fn assert_generator_relation<const K: u32>() {
        let u = GaloisRingBinary64CubicExtension::<K>::generator();
        let value = (u * u * u) + u + GaloisRingBinary64CubicExtension::<K>::one();
        assert_eq!(value, GaloisRingBinary64CubicExtension::<K>::zero());
    }

    fn assert_inverse_for_generator<const K: u32>() {
        let value = GaloisRingBinary64CubicExtension::<K>::generator();
        let inverse = value
            .inverse_unit()
            .expect("extension generator should be a unit");
        assert_eq!(
            value * inverse,
            GaloisRingBinary64CubicExtension::<K>::one()
        );
    }

    fn assert_inverse_for_sample_unit<const K: u32>() {
        let value = GaloisRingBinary64CubicExtension::<K>::new(
            base_unit::<K>(5),
            base_unit::<K>(7),
            base_unit::<K>(11),
        );
        let inverse = value.inverse_unit().expect("sample value should be a unit");
        assert_eq!(
            value * inverse,
            GaloisRingBinary64CubicExtension::<K>::one()
        );
    }

    fn assert_nonunit_inverse_rejected<const K: u32>() {
        let nonunit = GaloisRingBinary64CubicExtension::<K>::new(
            base_nonunit::<K>(2),
            base_nonunit::<K>(4),
            base_nonunit::<K>(6),
        );
        assert!(!nonunit.is_zero());
        assert!(!nonunit.is_unit());
        assert_eq!(nonunit.inverse_unit(), None);
    }

    fn base_unit<const K: u32>(constant: u64) -> GaloisRing2kBinary64<K> {
        let mut coefficients = [0; 64];
        coefficients[0] = constant | 1;
        coefficients[1] = constant << 1;
        GaloisRing2kBinary64::<K>::from_coefficients(coefficients)
    }

    fn base_nonunit<const K: u32>(constant: u64) -> GaloisRing2kBinary64<K> {
        let mut coefficients = [0; 64];
        coefficients[0] = constant & !1;
        coefficients[1] = (constant << 1) & !1;
        GaloisRing2kBinary64::<K>::from_coefficients(coefficients)
    }
}

#[cfg(feature = "non-prime")]
mod ext2_fast_gr2k_f2p128 {
    use basefold_field::encoding::fixed_merkle_bytes;
    use basefold_field::galois_ring::LEGACY_BINARY128_BETA_TRACE_1;
    use basefold_field::traits::BfRingElement;

    use super::{GaloisRing2kBinary128, GaloisRingBinary128QuadraticExtension};

    #[test]
    fn k16_generator_should_satisfy_u_squared_plus_u_plus_beta() {
        assert_generator_relation::<16>();
    }

    #[test]
    fn k32_generator_should_satisfy_u_squared_plus_u_plus_beta() {
        assert_generator_relation::<32>();
    }

    #[test]
    fn k16_inverse_should_recover_identity_for_units() {
        assert_inverse_for_generator::<16>();
        assert_inverse_for_sample_unit::<16>();
    }

    #[test]
    fn k32_inverse_should_recover_identity_for_units() {
        assert_inverse_for_generator::<32>();
        assert_inverse_for_sample_unit::<32>();
    }

    #[test]
    fn k16_norm_inverse_should_reject_nonunits() {
        assert_nonunit_inverse_rejected::<16>();
    }

    #[test]
    fn k32_norm_inverse_should_reject_nonunits() {
        assert_nonunit_inverse_rejected::<32>();
    }

    #[test]
    fn k16_should_emit_512_fixed_merkle_bytes() {
        assert_eq!(
            fixed_merkle_bytes(GaloisRingBinary128QuadraticExtension::<16>::generator()).len(),
            512
        );
    }

    #[test]
    fn k32_should_emit_1024_fixed_merkle_bytes() {
        assert_eq!(
            fixed_merkle_bytes(GaloisRingBinary128QuadraticExtension::<32>::generator()).len(),
            1024
        );
    }

    fn assert_generator_relation<const K: u32>() {
        let u = GaloisRingBinary128QuadraticExtension::<K>::generator();
        let beta = GaloisRingBinary128QuadraticExtension::<K>::new(
            base_beta::<K>(),
            GaloisRing2kBinary128::<K>::zero(),
        );
        let value = (u * u) + u + beta;
        assert_eq!(value, GaloisRingBinary128QuadraticExtension::<K>::zero());
    }

    fn assert_inverse_for_generator<const K: u32>() {
        let value = GaloisRingBinary128QuadraticExtension::<K>::generator();
        let inverse = value
            .inverse_unit()
            .expect("extension generator should be a unit");
        assert_eq!(
            value * inverse,
            GaloisRingBinary128QuadraticExtension::<K>::one()
        );
    }

    fn assert_inverse_for_sample_unit<const K: u32>() {
        let value =
            GaloisRingBinary128QuadraticExtension::<K>::new(base_unit::<K>(5), base_unit::<K>(7));
        let inverse = value.inverse_unit().expect("sample value should be a unit");
        assert_eq!(
            value * inverse,
            GaloisRingBinary128QuadraticExtension::<K>::one()
        );
    }

    fn assert_nonunit_inverse_rejected<const K: u32>() {
        let nonunit = GaloisRingBinary128QuadraticExtension::<K>::new(
            base_nonunit::<K>(2),
            base_nonunit::<K>(4),
        );
        assert!(!nonunit.is_zero());
        assert!(!nonunit.is_unit());
        assert_eq!(nonunit.inverse_unit(), None);
    }

    fn base_unit<const K: u32>(constant: u64) -> GaloisRing2kBinary128<K> {
        let mut coefficients = [0; 128];
        coefficients[0] = constant | 1;
        coefficients[7] = constant << 1;
        GaloisRing2kBinary128::<K>::from_coefficients(coefficients)
    }

    fn base_nonunit<const K: u32>(constant: u64) -> GaloisRing2kBinary128<K> {
        let mut coefficients = [0; 128];
        coefficients[0] = constant & !1;
        coefficients[7] = (constant << 1) & !1;
        GaloisRing2kBinary128::<K>::from_coefficients(coefficients)
    }

    fn base_beta<const K: u32>() -> GaloisRing2kBinary128<K> {
        let raw = LEGACY_BINARY128_BETA_TRACE_1;
        let mut coefficients = [0; 128];
        for (index, coefficient) in coefficients.iter_mut().enumerate() {
            *coefficient = ((raw >> index) & 1) as u64;
        }
        GaloisRing2kBinary128::<K>::from_coefficients(coefficients)
    }
}
