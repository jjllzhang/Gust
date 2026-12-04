#![cfg(feature = "non-prime")]

use basefold_field::encoding::{fixed_merkle_bytes, transcript_bytes};
use basefold_field::traits::{BfEncodedElement, BfRingElement};
use basefold_field::BinaryTowerField64;

mod add {
    use super::{BfRingElement, BinaryTowerField64};

    #[test]
    fn should_cancel_the_same_operand_in_characteristic_two() {
        let value = BinaryTowerField64::from_raw(0x1234_5678_9abc_def0);
        assert_eq!(value + value, BinaryTowerField64::zero());
    }

    #[test]
    fn should_add_by_xor_on_raw_tower_bits() {
        let lhs = BinaryTowerField64::from_raw(0x1234_5678_9abc_def0);
        let rhs = BinaryTowerField64::from_raw(0xfedc_ba98_7654_3210);
        assert_eq!((lhs + rhs).raw(), lhs.raw() ^ rhs.raw());
    }
}

mod multiply {
    use super::{BfRingElement, BinaryTowerField64};

    #[test]
    fn should_keep_the_same_value_when_multiplied_by_one() {
        let value = BinaryTowerField64::from_raw(0x0fed_cba9_8765_4321);
        assert_eq!(value * BinaryTowerField64::one(), value);
    }

    #[test]
    fn should_match_square_for_self_multiplication() {
        let value = BinaryTowerField64::from_raw(0x1234_5678_9abc_def0);
        assert_eq!(value.square(), value * value);
    }
}

mod inverse {
    use super::{BfRingElement, BinaryTowerField64};

    #[test]
    fn should_return_a_multiplicative_inverse_for_non_zero_values() {
        let value = BinaryTowerField64::from_raw(0x1234_5678_9abc_def0);
        let inverse = value
            .inverse_unit()
            .expect("sample value should be invertible");
        assert_eq!(value * inverse, BinaryTowerField64::one());
    }

    #[test]
    fn should_return_none_for_zero() {
        assert_eq!(BinaryTowerField64::zero().inverse_unit(), None);
    }
}

mod encoding {
    use super::{fixed_merkle_bytes, transcript_bytes, BfEncodedElement, BinaryTowerField64};

    #[test]
    fn should_round_trip_raw_tower_bits() {
        let raw = 0x0102_0304_0506_0708;
        assert_eq!(BinaryTowerField64::from_raw(raw).raw(), raw);
    }

    #[test]
    fn should_emit_8_fixed_merkle_bytes() {
        let encoded = fixed_merkle_bytes(BinaryTowerField64::generator());
        assert_eq!(encoded.len(), 8);
    }

    #[test]
    fn fixed_merkle_bytes_should_use_hekate_little_endian_bytes() {
        let raw = 0x0102_0304_0506_0708_u64;
        let encoded = fixed_merkle_bytes(BinaryTowerField64::from_raw(raw));
        assert_eq!(encoded, raw.to_le_bytes());
    }

    #[test]
    fn transcript_coefficients_should_use_one_hekate_little_endian_coefficient() {
        let raw = 0x0102_0304_0506_0708_u64;
        let coefficients = BinaryTowerField64::from_raw(raw).transcript_coefficients();
        assert_eq!(coefficients, vec![raw.to_le_bytes().to_vec()]);
    }

    #[test]
    fn transcript_bytes_should_encode_one_fixed_width_coefficient() {
        let raw = 0x0102_0304_0506_0708_u64;
        let encoded = transcript_bytes(BinaryTowerField64::from_raw(raw));
        let mut expected = Vec::new();
        expected.extend_from_slice(&1_u64.to_be_bytes());
        expected.extend_from_slice(&8_u64.to_be_bytes());
        expected.extend_from_slice(&raw.to_le_bytes());
        assert_eq!(encoded, expected);
    }
}
