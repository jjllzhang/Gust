#![cfg(feature = "non-prime")]

use basefold_field::encoding::{fixed_merkle_bytes, transcript_bytes};
use basefold_field::traits::{BfEncodedElement, BfRingElement};
use basefold_field::BinaryTowerField128;

mod add {
    use super::{BfRingElement, BinaryTowerField128};

    #[test]
    fn should_cancel_the_same_operand_in_characteristic_two() {
        let value = BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        assert_eq!(value + value, BinaryTowerField128::zero());
    }

    #[test]
    fn should_add_by_xor_on_raw_tower_bits() {
        let lhs = BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        let rhs = BinaryTowerField128::from_raw(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef_u128);
        assert_eq!((lhs + rhs).raw(), lhs.raw() ^ rhs.raw());
    }
}

mod multiply {
    use super::{BfRingElement, BinaryTowerField128};

    #[test]
    fn should_keep_the_same_value_when_multiplied_by_one() {
        let value = BinaryTowerField128::from_raw(0x0fed_cba9_8765_4321_1234_5678_9abc_def0_u128);
        assert_eq!(value * BinaryTowerField128::one(), value);
    }

    #[test]
    fn should_match_square_for_self_multiplication() {
        let value = BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        assert_eq!(value.square(), value * value);
    }
}

mod inverse {
    use super::{BfRingElement, BinaryTowerField128};

    #[test]
    fn should_return_a_multiplicative_inverse_for_non_zero_values() {
        let value = BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128);
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, BinaryTowerField128::one());
    }

    #[test]
    fn should_return_none_for_zero() {
        assert_eq!(BinaryTowerField128::zero().inverse_unit(), None);
    }
}

mod constants {
    use super::{BfRingElement, BinaryTowerField128};

    #[test]
    fn should_expose_a_non_zero_legacy_beta_for_fast_gr2k_configs() {
        assert_ne!(
            BinaryTowerField128::beta_trace_1_default(),
            BinaryTowerField128::zero()
        );
    }
}

mod encoding {
    use super::{fixed_merkle_bytes, transcript_bytes, BfEncodedElement, BinaryTowerField128};

    #[test]
    fn should_round_trip_raw_tower_bits() {
        let raw = 0x0102_0304_0506_0708_1112_1314_1516_1718_u128;
        assert_eq!(BinaryTowerField128::from_raw(raw).raw(), raw);
    }

    #[test]
    fn should_emit_16_fixed_merkle_bytes() {
        let encoded = fixed_merkle_bytes(BinaryTowerField128::generator());
        assert_eq!(encoded.len(), 16);
    }

    #[test]
    fn fixed_merkle_bytes_should_use_hekate_little_endian_bytes() {
        let raw = 0x0102_0304_0506_0708_1112_1314_1516_1718_u128;
        let encoded = fixed_merkle_bytes(BinaryTowerField128::from_raw(raw));
        assert_eq!(encoded, raw.to_le_bytes());
    }

    #[test]
    fn transcript_coefficients_should_use_one_hekate_little_endian_coefficient() {
        let raw = 0x0102_0304_0506_0708_1112_1314_1516_1718_u128;
        let coefficients = BinaryTowerField128::from_raw(raw).transcript_coefficients();
        assert_eq!(coefficients, vec![raw.to_le_bytes().to_vec()]);
    }

    #[test]
    fn transcript_bytes_should_encode_one_fixed_width_coefficient() {
        let raw = 0x0102_0304_0506_0708_1112_1314_1516_1718_u128;
        let encoded = transcript_bytes(BinaryTowerField128::from_raw(raw));
        let mut expected = Vec::new();
        expected.extend_from_slice(&1_u64.to_be_bytes());
        expected.extend_from_slice(&16_u64.to_be_bytes());
        expected.extend_from_slice(&raw.to_le_bytes());
        assert_eq!(encoded, expected);
    }
}
