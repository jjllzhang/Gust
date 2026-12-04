use basefold_field::encoding::{
    encode_transcript, fixed_merkle_bytes, transcript_bytes, ArkCanonicalBytes,
};
use basefold_field::traits::BfRingElement;
use basefold_field::Mersenne127Field;

mod add {
    use super::{BfRingElement, Mersenne127Field};

    #[test]
    fn should_cancel_with_the_additive_inverse() {
        let value = Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        assert_eq!(value + (-value), Mersenne127Field::zero());
    }

    #[test]
    fn should_wrap_when_sum_crosses_the_modulus() {
        let lhs = Mersenne127Field::from(Mersenne127Field::MODULUS - 1);
        assert_eq!(
            lhs + Mersenne127Field::from(2_u64),
            Mersenne127Field::from(1_u64)
        );
    }
}

mod subtract {
    use super::Mersenne127Field;

    #[test]
    fn should_wrap_when_subtracting_a_larger_value() {
        assert_eq!(
            Mersenne127Field::from(1_u64) - Mersenne127Field::from(2_u64),
            Mersenne127Field::from(Mersenne127Field::MODULUS - 1)
        );
    }
}

mod multiply {
    use super::{BfRingElement, Mersenne127Field};

    #[test]
    fn should_keep_the_same_value_when_multiplied_by_one() {
        let value = Mersenne127Field::from(0x0fed_cba9_8765_4321_1234_5678_9abc_def0_u128);
        assert_eq!(value * Mersenne127Field::one(), value);
    }

    #[test]
    fn should_match_square_for_self_multiplication() {
        let value = Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        assert_eq!(value.square(), value * value);
    }

    #[test]
    fn should_reduce_products_near_the_modulus() {
        let value = Mersenne127Field::from(Mersenne127Field::MODULUS - 2);
        assert_eq!(value * value, Mersenne127Field::from(4_u64));
    }
}

mod inverse {
    use super::{BfRingElement, Mersenne127Field};

    #[test]
    fn should_return_a_multiplicative_inverse_for_non_zero_values() {
        let value = Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, Mersenne127Field::one());
    }

    #[test]
    fn should_return_none_for_zero() {
        assert_eq!(Mersenne127Field::zero().inverse_unit(), None);
    }
}

mod constants {
    use super::{BfRingElement, Mersenne127Field};

    #[test]
    fn should_reduce_the_release_script_zeta_to_negative_one() {
        assert_eq!(
            Mersenne127Field::foldable_zeta() + Mersenne127Field::one(),
            Mersenne127Field::zero()
        );
    }

    #[test]
    fn should_reduce_integers_modulo_the_prime() {
        assert_eq!(Mersenne127Field::from(u128::MAX).raw(), 1);
    }
}

mod encoding {
    use super::{
        encode_transcript, fixed_merkle_bytes, transcript_bytes, ArkCanonicalBytes, BfRingElement,
        Mersenne127Field,
    };

    #[test]
    fn should_emit_16_fixed_merkle_bytes() {
        let encoded = fixed_merkle_bytes(Mersenne127Field::from(
            0x0102_0304_0506_0708_1112_1314_1516_1718_u128,
        ));
        assert_eq!(
            encoded,
            vec![24, 23, 22, 21, 20, 19, 18, 17, 8, 7, 6, 5, 4, 3, 2, 1,]
        );
    }

    #[test]
    fn should_emit_degree_one_transcript_bytes_for_non_zero_coefficients() {
        let encoded = transcript_bytes(Mersenne127Field::from(
            0x0102_0304_0506_0708_1112_1314_1516_1718_u128,
        ));
        assert_eq!(
            encoded,
            vec![
                0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 16, 24, 23, 22, 21, 20, 19, 18, 17, 8,
                7, 6, 5, 4, 3, 2, 1,
            ]
        );
    }

    #[test]
    fn should_emit_canonical_zero_coefficient() {
        let encoded = transcript_bytes(Mersenne127Field::zero());
        assert_eq!(
            encoded,
            vec![
                0, 0, 0, 0, 0, 0, 0, 1, //
                0, 0, 0, 0, 0, 0, 0, 16, //
                0, 0, 0, 0, 0, 0, 0, 0, //
                0, 0, 0, 0, 0, 0, 0, 0,
            ]
        );
    }

    #[test]
    fn fixed_merkle_bytes_should_match_ark_canonical_bytes() {
        let value = Mersenne127Field::from(0x0102_0304_0506_0708_1112_1314_1516_1718_u128);
        assert_eq!(fixed_merkle_bytes(value), value.ark_canonical_bytes());
    }

    #[test]
    fn transcript_bytes_should_wrap_ark_canonical_bytes_as_one_coefficient() {
        let value = Mersenne127Field::from(0x0102_0304_0506_0708_1112_1314_1516_1718_u128);
        let canonical = value.ark_canonical_bytes();
        assert_eq!(transcript_bytes(value), encode_transcript(&[canonical]));
    }
}
