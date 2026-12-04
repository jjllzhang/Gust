use basefold_field::encoding::{
    encode_transcript, fixed_merkle_bytes, transcript_bytes, ArkCanonicalBytes,
};
use basefold_field::traits::BfRingElement;
use basefold_field::GoldilocksField;

mod add {
    use super::{BfRingElement, GoldilocksField};

    #[test]
    fn should_cancel_with_the_additive_inverse() {
        let value = GoldilocksField::from(0x1234_5678_9abc_def0_u64);
        assert_eq!(value + (-value), GoldilocksField::zero());
    }

    #[test]
    fn should_wrap_when_sum_crosses_the_modulus() {
        let lhs = GoldilocksField::from(GoldilocksField::MODULUS - 1);
        assert_eq!(
            lhs + GoldilocksField::from(2_u64),
            GoldilocksField::from(1_u64)
        );
    }
}

mod subtract {
    use super::GoldilocksField;

    #[test]
    fn should_wrap_when_subtracting_a_larger_value() {
        assert_eq!(
            GoldilocksField::from(1_u64) - GoldilocksField::from(2_u64),
            GoldilocksField::from(GoldilocksField::MODULUS - 1)
        );
    }
}

mod multiply {
    use super::{BfRingElement, GoldilocksField};

    #[test]
    fn should_keep_the_same_value_when_multiplied_by_one() {
        let value = GoldilocksField::from(0x0fed_cba9_8765_4321_u64);
        assert_eq!(value * GoldilocksField::one(), value);
    }

    #[test]
    fn should_match_square_for_self_multiplication() {
        let value = GoldilocksField::from(0x1234_5678_9abc_def0_u64);
        assert_eq!(value.square(), value * value);
    }

    #[test]
    fn should_reduce_products_near_the_modulus() {
        let value = GoldilocksField::from(GoldilocksField::MODULUS - 2);
        assert_eq!(value * value, GoldilocksField::from(4_u64));
    }
}

mod inverse {
    use super::{BfRingElement, GoldilocksField};

    #[test]
    fn should_return_a_multiplicative_inverse_for_non_zero_values() {
        let value = GoldilocksField::from(0x1234_5678_9abc_def0_u64);
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, GoldilocksField::one());
    }

    #[test]
    fn should_return_none_for_zero() {
        assert_eq!(GoldilocksField::zero().inverse_unit(), None);
    }
}

mod constants {
    use super::{BfRingElement, GoldilocksField};

    #[test]
    fn should_reduce_the_release_script_zeta_to_negative_one() {
        assert_eq!(
            GoldilocksField::foldable_zeta() + GoldilocksField::one(),
            GoldilocksField::zero()
        );
    }

    #[test]
    fn should_reduce_integers_modulo_the_prime() {
        assert_eq!(GoldilocksField::from(u64::MAX).raw(), 4_294_967_294);
    }
}

mod encoding {
    use super::{
        encode_transcript, fixed_merkle_bytes, transcript_bytes, ArkCanonicalBytes, BfRingElement,
        GoldilocksField,
    };

    #[test]
    fn should_emit_8_fixed_merkle_bytes() {
        let encoded = fixed_merkle_bytes(GoldilocksField::from(0x0102_0304_0506_0708_u64));
        assert_eq!(encoded, 0x0102_0304_0506_0708_u64.to_le_bytes());
    }

    #[test]
    fn should_emit_degree_one_transcript_bytes_for_non_zero_coefficients() {
        let encoded = transcript_bytes(GoldilocksField::from(0x0102_0304_0506_0708_u64));
        assert_eq!(
            encoded,
            vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 8, 244, 245, 247, 249, 7, 7, 6, 5,]
        );
    }

    #[test]
    fn should_emit_canonical_zero_coefficient() {
        let encoded = transcript_bytes(GoldilocksField::zero());
        assert_eq!(
            encoded,
            vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0,]
        );
    }

    #[test]
    fn fixed_merkle_bytes_should_reduce_noncanonical_inputs() {
        let p = GoldilocksField::MODULUS;
        assert_eq!(
            fixed_merkle_bytes(GoldilocksField::from(p + 1)),
            1_u64.to_le_bytes()
        );
    }

    #[test]
    fn transcript_bytes_should_wrap_ark_canonical_bytes_as_one_coefficient() {
        let value = GoldilocksField::from(0x0102_0304_0506_0708_u64);
        let canonical = value.ark_canonical_bytes();
        assert_eq!(transcript_bytes(value), encode_transcript(&[canonical]));
    }
}
