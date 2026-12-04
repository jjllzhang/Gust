use basefold_code::deterministic::{
    make_deterministic_coefficients, make_deterministic_coefficients_bits,
    make_deterministic_point, make_deterministic_point_bits, placeholder_seed, DeterministicSeed,
};
#[cfg(feature = "non-prime")]
use basefold_field::galois_ring::{Binary128AesPolynomialLift, Binary64PolynomialLift};
#[cfg(feature = "non-prime")]
use basefold_field::{
    BinaryTowerField128, BinaryTowerField64, GaloisRing2kBinary128, GaloisRing2kBinary64,
};
use basefold_field::{GoldilocksField, Mersenne127Field};

#[test]
fn deterministic_bit_rows_should_be_reproducible() {
    let seed = DeterministicSeed::new(7);

    assert_eq!(
        make_deterministic_coefficients_bits(8, 64, seed),
        make_deterministic_coefficients_bits(8, 64, seed)
    );
    assert_eq!(
        make_deterministic_point_bits(4, 128, seed.point_domain()),
        make_deterministic_point_bits(4, 128, seed.point_domain())
    );
    assert_ne!(
        make_deterministic_coefficients_bits(8, 64, seed),
        make_deterministic_coefficients_bits(8, 64, DeterministicSeed::new(8))
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn deterministic_binary_field_generation_should_match_raw_bits() {
    let seed = placeholder_seed();
    let bit_rows = make_deterministic_coefficients_bits(8, 64, seed);
    let field_rows = make_deterministic_coefficients::<BinaryTowerField64>(8, seed);

    for (bits, value) in bit_rows.iter().zip(field_rows) {
        let expected = bits.iter().enumerate().fold(0_u64, |raw, (index, bit)| {
            raw | (u64::from(*bit != 0) << index)
        });
        assert_eq!(value.raw(), expected);
    }

    let point_bits = make_deterministic_point_bits(4, 128, seed.point_domain());
    let point = make_deterministic_point::<BinaryTowerField128>(4, seed.point_domain());
    for (bits, value) in point_bits.iter().zip(point) {
        let expected = bits.iter().enumerate().fold(0_u128, |raw, (index, bit)| {
            raw | (u128::from(*bit != 0) << index)
        });
        assert_eq!(value.raw(), expected);
    }
}

#[test]
fn deterministic_prime_generation_should_stay_inside_modulus() {
    let coefficients = make_deterministic_coefficients::<GoldilocksField>(16, placeholder_seed());
    let point = make_deterministic_point::<Mersenne127Field>(4, placeholder_seed().point_domain());

    assert!(coefficients
        .iter()
        .all(|value| value.raw() < GoldilocksField::MODULUS));
    assert!(point
        .iter()
        .all(|value| value.raw() < Mersenne127Field::MODULUS));
}

#[cfg(feature = "non-prime")]
#[test]
fn deterministic_galois_ring_generation_should_reduce_coefficients_mod_2k() {
    let gr16 = make_deterministic_coefficients::<GaloisRing2kBinary64<16>>(8, placeholder_seed());
    assert!(gr16
        .iter()
        .flat_map(|value| value.coefficients())
        .all(|coefficient| coefficient < (1_u64 << 16)));

    let gr32 =
        make_deterministic_point::<GaloisRing2kBinary128<32>>(4, placeholder_seed().point_domain());
    assert!(gr32
        .iter()
        .flat_map(|value| value.coefficients())
        .all(|coefficient| coefficient < (1_u64 << 32)));
}

#[cfg(feature = "non-prime")]
#[test]
fn deterministic_generation_should_cover_legacy_polynomial_lift_configs() {
    let gr64 = make_deterministic_coefficients::<
        basefold_field::GaloisRing2k<Binary64PolynomialLift, 16, 64>,
    >(2, placeholder_seed());
    let gr128 = make_deterministic_coefficients::<
        basefold_field::GaloisRing2k<Binary128AesPolynomialLift, 16, 128>,
    >(2, placeholder_seed());

    assert_eq!(gr64.len(), 2);
    assert_eq!(gr128.len(), 2);
}
