#![cfg(feature = "non-prime")]

use basefold_field::encoding::{fixed_merkle_bytes, transcript_bytes};
use basefold_field::galois_ring::{
    Binary128AesPolynomialLift, Binary162PolynomialLift, Binary64PolynomialLift, GaloisRing2k,
    GaloisRing2kConfig,
};
#[cfg(feature = "reference-gr-feanor")]
use basefold_field::reference_gr::ReferenceGaloisRing;
use basefold_field::traits::{BfEncodedElement, BfRingElement};
use basefold_field::{GaloisRing2kBinary128, GaloisRing2kBinary162, GaloisRing2kBinary64};

enum X2PlusXPlusOne {}

impl GaloisRing2kConfig for X2PlusXPlusOne {
    fn lower_coefficient(index: usize) -> u64 {
        match index {
            0 | 1 => 1,
            _ => 0,
        }
    }
}

enum X129PlusXPlusOne {}

impl GaloisRing2kConfig for X129PlusXPlusOne {
    fn lower_coefficient(index: usize) -> u64 {
        match index {
            0 | 1 => 1,
            _ => 0,
        }
    }
}

type Gr4_2 = GaloisRing2k<X2PlusXPlusOne, 2, 2>;

#[test]
fn generator_should_satisfy_the_lifted_defining_polynomial() {
    let theta = Gr4_2::generator();
    let relation = theta.square() + theta + Gr4_2::one();
    assert_eq!(relation, Gr4_2::zero());
}

#[test]
fn addition_should_use_z_2k_coefficients_not_characteristic_two() {
    let value = Gr4_2::from_coefficients([1, 2]);
    assert_eq!((value + value).coefficients(), [2, 0]);
    assert_eq!((value + value + value + value), Gr4_2::zero());
}

#[test]
fn multiplication_should_reduce_by_the_lifted_modulus() {
    let theta = Gr4_2::generator();
    assert_eq!(theta.square().coefficients(), [3, 3]);
}

#[test]
fn multiplication_should_cover_the_large_r_stack_buffer_path() {
    type Gr2p16_129 = GaloisRing2k<X129PlusXPlusOne, 16, 129>;

    let lhs_coefficients = sample_unit_coefficients::<16, 129>(0x243f_6a88_85a3_08d3);
    let rhs_coefficients = sample_coefficients::<16, 129>(0x1319_8a2e_0370_7344);
    let lhs = Gr2p16_129::from_coefficients(lhs_coefficients);
    let rhs = Gr2p16_129::from_coefficients(rhs_coefficients);

    assert_eq!(
        (lhs * rhs).coefficients(),
        quotient_oracle_mul::<X129PlusXPlusOne, 16, 129>(lhs_coefficients, rhs_coefficients)
    );
}

#[test]
fn inverse_should_exist_exactly_for_nonzero_mod_two_residue() {
    let unit = Gr4_2::from_coefficients([1, 2]);
    assert!(unit.is_unit());
    let inverse = unit.inverse_unit().expect("odd residue should be a unit");
    assert_eq!(unit * inverse, Gr4_2::one());

    let non_unit = Gr4_2::from_coefficients([2, 0]);
    assert!(!non_unit.is_zero());
    assert!(!non_unit.is_unit());
    assert_eq!(non_unit.inverse_unit(), None);
}

#[cfg(feature = "reference-gr-feanor")]
#[test]
fn gr4_2_operations_should_match_reference_oracle_for_many_samples() {
    let reference =
        ReferenceGaloisRing::new_2k(2, &[1, 1, 1]).expect("reference ring should build");

    for lhs_coefficients in all_gr4_2_coefficients() {
        let lhs = Gr4_2::from_coefficients(lhs_coefficients);
        let reference_lhs = reference
            .from_coefficients(&lhs.coefficients())
            .expect("lhs should parse");

        assert_eq!(
            lhs.inverse_unit()
                .map(|inverse| inverse.coefficients().to_vec()),
            reference
                .inverse(&reference_lhs)
                .map(|inverse| reference.coefficients(&inverse))
        );

        for rhs_coefficients in all_gr4_2_coefficients() {
            let rhs = Gr4_2::from_coefficients(rhs_coefficients);
            let reference_rhs = reference
                .from_coefficients(&rhs.coefficients())
                .expect("rhs should parse");

            assert_eq!(
                (lhs + rhs).coefficients().to_vec(),
                reference.coefficients(&reference.add(&reference_lhs, &reference_rhs))
            );
            assert_eq!(
                (lhs - rhs).coefficients().to_vec(),
                reference.coefficients(&reference.sub(&reference_lhs, &reference_rhs))
            );
            assert_eq!(
                (lhs * rhs).coefficients().to_vec(),
                reference.coefficients(&reference.mul(&reference_lhs, &reference_rhs))
            );
        }
    }
}

#[cfg(feature = "reference-gr-feanor")]
fn all_gr4_2_coefficients() -> impl Iterator<Item = [u64; 2]> {
    (0..4).flat_map(|constant| (0..4).map(move |linear| [constant, linear]))
}

#[test]
fn bf_field_encoding_should_use_fixed_width_z_2k_coefficients() {
    let value = Gr4_2::from_coefficients([3, 0]);
    assert_eq!(Gr4_2::FIXED_MERKLE_WIDTH, 2);
    assert_eq!(fixed_merkle_bytes(value), vec![3, 0]);
    assert_eq!(&transcript_bytes(value)[..8], &[0, 0, 0, 0, 0, 0, 0, 2]);
}

#[test]
fn fixed_merkle_bytes_should_left_pad_each_z2k_coefficient() {
    type Gr2p12_2 = GaloisRing2k<X2PlusXPlusOne, 12, 2>;

    let value = Gr2p12_2::from_coefficients([0x0abc, 1]);

    assert_eq!(Gr2p12_2::FIXED_MERKLE_WIDTH, 4);
    assert_eq!(fixed_merkle_bytes(value), vec![0x0a, 0xbc, 0x00, 0x01]);
}

#[test]
fn transcript_encoding_should_keep_ntl_little_endian_coefficients_separate_from_merkle_bytes() {
    let mut coefficients = [0; 64];
    coefficients[0] = 0x1234;
    let value = GaloisRing2kBinary64::<16>::from_coefficients(coefficients);

    let merkle_bytes = fixed_merkle_bytes(value);
    assert_eq!(&merkle_bytes[..2], &[0x12, 0x34]);

    let transcript = transcript_bytes(value);
    assert_eq!(&transcript[..8], &(64_u64.to_be_bytes()));
    assert_eq!(&transcript[8..16], &(2_u64.to_be_bytes()));
    assert_eq!(&transcript[16..18], &[0x34, 0x12]);
}

#[test]
fn fast_gr2k_f2p64_k16_should_cover_phase3_arithmetic_and_serialization() {
    let one: GaloisRing2kBinary64<16> = assert_phase3_ring::<Binary64PolynomialLift, 16, 64>(128);
    assert_eq!(one, GaloisRing2kBinary64::<16>::one());
}

#[test]
fn fast_gr2k_f2p128_k16_should_cover_phase3_arithmetic_and_serialization() {
    let one: GaloisRing2kBinary128<16> =
        assert_phase3_ring::<Binary128AesPolynomialLift, 16, 128>(256);
    assert_eq!(one, GaloisRing2kBinary128::<16>::one());
}

#[test]
fn fast_gr2k_f2p64_k32_should_cover_phase3_arithmetic_and_serialization() {
    let one: GaloisRing2kBinary64<32> = assert_phase3_ring::<Binary64PolynomialLift, 32, 64>(256);
    assert_eq!(one, GaloisRing2kBinary64::<32>::one());
}

#[test]
fn fast_gr2k_f2p128_k32_should_cover_phase3_arithmetic_and_serialization() {
    let one: GaloisRing2kBinary128<32> =
        assert_phase3_ring::<Binary128AesPolynomialLift, 32, 128>(512);
    assert_eq!(one, GaloisRing2kBinary128::<32>::one());
}

#[test]
fn fast_gr2k_f2p162_k16_should_cover_phase3_arithmetic_and_serialization() {
    let one: GaloisRing2kBinary162<16> =
        assert_phase3_ring::<Binary162PolynomialLift, 16, 162>(324);
    assert_eq!(one, GaloisRing2kBinary162::<16>::one());
}

#[test]
fn binary128_sparse_reduction_terms_should_match_lifted_polynomial() {
    assert_eq!(
        Binary128AesPolynomialLift::nonzero_lower_coefficients(),
        &[(0, 1), (1, 1), (2, 1), (7, 1)]
    );
    for index in 0..128 {
        let expected = if matches!(index, 0 | 1 | 2 | 7) { 1 } else { 0 };
        assert_eq!(
            Binary128AesPolynomialLift::lower_coefficient(index),
            expected
        );
    }
}

#[test]
fn binary162_sparse_reduction_terms_should_match_trinomial_shape() {
    let defining_polynomial = binary162_defining_polynomial_coefficients();

    assert_eq!(defining_polynomial.len(), 163);
    assert_eq!(defining_polynomial[162], 1);
    assert_eq!(
        Binary162PolynomialLift::nonzero_lower_coefficients().len(),
        2
    );
    assert_eq!(
        Binary162PolynomialLift::nonzero_lower_coefficients(),
        &[(0, 1), (27, 1)]
    );
    for index in 0..162 {
        let expected = if matches!(index, 0 | 27) { 1 } else { 0 };
        assert_eq!(
            Binary162PolynomialLift::lower_coefficient(index),
            expected,
            "coefficient mismatch at degree {index}",
        );
        assert_eq!(u8::from(expected != 0), defining_polynomial[index]);
    }
}

#[test]
fn gr2p16_162_defining_polynomial_should_be_irreducible_mod_two() {
    assert!(binary_polynomial_is_irreducible(
        &binary162_defining_polynomial_coefficients()
    ));
}

#[test]
fn gr2p16_162_transcript_encoding_should_keep_all_coefficients_separate() {
    let mut coefficients = [0; 162];
    coefficients[0] = 0x1234;
    coefficients[161] = 0xabcd;
    let value = GaloisRing2kBinary162::<16>::from_coefficients(coefficients);

    let transcript_coefficients = value.transcript_coefficients();
    assert_eq!(transcript_coefficients.len(), 162);
    assert_eq!(transcript_coefficients[0], vec![0x34, 0x12]);
    assert_eq!(transcript_coefficients[161], vec![0xcd, 0xab]);

    let transcript = transcript_bytes(value);
    assert_eq!(&transcript[..8], &(162_u64.to_be_bytes()));
}

#[test]
fn base_ring_scalar_multiplication_should_match_constant_gr_multiplication() {
    assert_gr_scalar_multiplication_matches_constant_product::<Binary64PolynomialLift, 16, 64>();
    assert_gr_scalar_multiplication_matches_constant_product::<Binary128AesPolynomialLift, 16, 128>(
    );
    assert_gr_scalar_multiplication_matches_constant_product::<Binary64PolynomialLift, 32, 64>();
    assert_gr_scalar_multiplication_matches_constant_product::<Binary128AesPolynomialLift, 32, 128>(
    );
}

#[test]
fn k1_f2p64_lift_should_keep_legacy_polynomial_arithmetic() {
    let lhs = 0x1234_5678_9abc_def0;
    let rhs = 0x0fed_cba9_8765_4321;
    let fast_lhs = gr64_from_raw(lhs);
    let fast_rhs = gr64_from_raw(rhs);

    assert_eq!(raw_from_gr64(fast_lhs * fast_rhs), 0x2861_584f_1a1f_6fc3);
    assert_eq!(raw_from_gr64(fast_lhs + fast_rhs), lhs ^ rhs);
}

#[test]
fn k1_f2p128_lift_should_keep_legacy_polynomial_arithmetic() {
    let lhs = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210_u128;
    let rhs = 0xfedc_ba98_7654_3210_0123_4567_89ab_cdef_u128;
    let fast_lhs = gr128_from_raw(lhs);
    let fast_rhs = gr128_from_raw(rhs);

    assert_eq!(
        raw_from_gr128(fast_lhs * fast_rhs),
        0x2709_abb0_624c_eeff_d3fd_5f44_96b8_1a0b_u128
    );
    assert_eq!(raw_from_gr128(fast_lhs + fast_rhs), lhs ^ rhs);
}

fn gr64_from_raw(raw: u64) -> GaloisRing2kBinary64<1> {
    let mut coefficients = [0; 64];
    for (index, coefficient) in coefficients.iter_mut().enumerate() {
        *coefficient = (raw >> index) & 1;
    }
    GaloisRing2kBinary64::from_coefficients(coefficients)
}

fn raw_from_gr64(value: GaloisRing2kBinary64<1>) -> u64 {
    value
        .coefficients()
        .into_iter()
        .enumerate()
        .fold(0, |raw, (index, coefficient)| {
            raw | ((coefficient & 1) << index)
        })
}

fn gr128_from_raw(raw: u128) -> GaloisRing2kBinary128<1> {
    let mut coefficients = [0; 128];
    for (index, coefficient) in coefficients.iter_mut().enumerate() {
        *coefficient = ((raw >> index) & 1) as u64;
    }
    GaloisRing2kBinary128::from_coefficients(coefficients)
}

fn raw_from_gr128(value: GaloisRing2kBinary128<1>) -> u128 {
    value
        .coefficients()
        .into_iter()
        .enumerate()
        .fold(0, |raw, (index, coefficient)| {
            raw | (u128::from(coefficient & 1) << index)
        })
}

fn assert_phase3_ring<Config, const K: u32, const R: usize>(
    expected_merkle_width: usize,
) -> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    assert_generator_satisfies_lifted_defining_polynomial::<Config, K, R>();
    assert_inverse_matches_unit_predicate::<Config, K, R>();
    assert_explicit_zero_divisors_are_non_units::<Config, K, R>();
    assert_characteristic_is_2k_not_two::<Config, K, R>();
    assert_representative_multiplication_matches_quotient_oracle::<Config, K, R>();
    assert_fixed_merkle_width::<Config, K, R>(expected_merkle_width);
    GaloisRing2k::<Config, K, R>::one()
}

fn assert_generator_satisfies_lifted_defining_polynomial<Config, const K: u32, const R: usize>()
where
    Config: GaloisRing2kConfig,
{
    let theta = GaloisRing2k::<Config, K, R>::generator();
    let mut theta_power = GaloisRing2k::<Config, K, R>::one();
    let mut relation = GaloisRing2k::<Config, K, R>::zero();

    for degree in 0..R {
        let coefficient = Config::lower_coefficient(degree);
        if coefficient != 0 {
            relation = relation + scalar::<Config, K, R>(coefficient) * theta_power;
        }
        theta_power = theta_power * theta;
    }

    assert_eq!(relation + theta_power, GaloisRing2k::<Config, K, R>::zero());
}

fn assert_inverse_matches_unit_predicate<Config, const K: u32, const R: usize>()
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    let samples = [
        GaloisRing2k::<Config, K, R>::zero(),
        scalar::<Config, K, R>(2),
        sample_unit::<Config, K, R>(0x6a09_e667_f3bc_c909),
        sample_unit::<Config, K, R>(0xbb67_ae85_84ca_a73b),
        sample_element::<Config, K, R>(0x3c6e_f372_fe94_f82b),
        sample_even_element::<Config, K, R>(0xa54f_f53a_5f1d_36f1),
    ];

    for sample in samples {
        let inverse = sample.inverse_unit();
        assert_eq!(inverse.is_some(), sample.is_unit());
        if let Some(inverse) = inverse {
            assert_eq!(sample * inverse, GaloisRing2k::<Config, K, R>::one());
            assert_eq!(inverse * sample, GaloisRing2k::<Config, K, R>::one());
        }
    }
}

fn assert_explicit_zero_divisors_are_non_units<Config, const K: u32, const R: usize>()
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    let annihilator = scalar::<Config, K, R>(1_u64 << (K - 1));
    let zero_divisors = [
        scalar::<Config, K, R>(2),
        scalar::<Config, K, R>(2) * GaloisRing2k::<Config, K, R>::generator(),
        sample_even_element::<Config, K, R>(0x510e_527f_ade6_82d1),
    ];

    for zero_divisor in zero_divisors {
        assert!(!zero_divisor.is_zero());
        assert_eq!(
            zero_divisor * annihilator,
            GaloisRing2k::<Config, K, R>::zero()
        );
        assert!(!zero_divisor.is_unit());
        assert_eq!(zero_divisor.inverse_unit(), None);
    }
}

fn assert_characteristic_is_2k_not_two<Config, const K: u32, const R: usize>()
where
    Config: GaloisRing2kConfig,
{
    let one = GaloisRing2k::<Config, K, R>::one();
    assert_ne!(one + one, GaloisRing2k::<Config, K, R>::zero());
    assert_eq!(
        scalar::<Config, K, R>(coefficient_mask::<K>()) + one,
        GaloisRing2k::<Config, K, R>::zero()
    );
}

fn assert_representative_multiplication_matches_quotient_oracle<
    Config,
    const K: u32,
    const R: usize,
>()
where
    Config: GaloisRing2kConfig,
{
    let sample_pairs = [
        (
            sample_coefficients::<K, R>(0x1f83_d9ab_fb41_bd6b),
            sample_coefficients::<K, R>(0x5be0_cd19_137e_2179),
        ),
        (
            sample_unit_coefficients::<K, R>(0xcbbb_9d5d_c105_9ed8),
            sample_even_coefficients::<K, R>(0x629a_292a_367c_d507),
        ),
        (
            edge_coefficients::<K, R>(),
            sample_coefficients::<K, R>(0x9159_015a_3070_dd17),
        ),
        (
            generator_coefficients::<R>(),
            sample_unit_coefficients::<K, R>(0x152f_ecd8_f70e_5939),
        ),
    ];

    for (lhs_coefficients, rhs_coefficients) in sample_pairs {
        let lhs = GaloisRing2k::<Config, K, R>::from_coefficients(lhs_coefficients);
        let rhs = GaloisRing2k::<Config, K, R>::from_coefficients(rhs_coefficients);
        assert_eq!(
            (lhs * rhs).coefficients(),
            quotient_oracle_mul::<Config, K, R>(lhs_coefficients, rhs_coefficients)
        );
    }
}

fn assert_fixed_merkle_width<Config, const K: u32, const R: usize>(expected_width: usize)
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    let value = sample_unit::<Config, K, R>(0x6733_2612_67ff_0a6c);
    assert_eq!(
        <GaloisRing2k<Config, K, R> as BfEncodedElement>::FIXED_MERKLE_WIDTH,
        expected_width
    );
    assert_eq!(fixed_merkle_bytes(value).len(), expected_width);
}

fn assert_gr_scalar_multiplication_matches_constant_product<Config, const K: u32, const R: usize>()
where
    Config: GaloisRing2kConfig,
{
    let samples = [
        (sample_coefficients::<K, R>(0x7cc4_9653_eb7b_1b1d), 0),
        (sample_coefficients::<K, R>(0x9e37_79b9_7f4a_7c15), 1),
        (sample_coefficients::<K, R>(0xbf58_476d_1ce4_e5b9), 3),
        (sample_coefficients::<K, R>(0x94d0_49bb_1331_11eb), u64::MAX),
    ];

    for (coefficients, scalar_coefficient) in samples {
        let value = GaloisRing2k::<Config, K, R>::from_coefficients(coefficients);
        assert_eq!(
            value.mul_base_ring_scalar(scalar_coefficient),
            value * scalar::<Config, K, R>(scalar_coefficient)
        );
    }
}

fn quotient_oracle_mul<Config, const K: u32, const R: usize>(
    lhs: [u64; R],
    rhs: [u64; R],
) -> [u64; R]
where
    Config: GaloisRing2kConfig,
{
    let mask = u128::from(coefficient_mask::<K>());
    let modulus = mask + 1;
    let mut product = vec![0_u128; R.saturating_mul(2).saturating_sub(1)];

    for (lhs_index, lhs_coefficient) in lhs.into_iter().enumerate() {
        for (rhs_index, rhs_coefficient) in rhs.into_iter().enumerate() {
            let product_index = lhs_index + rhs_index;
            let term = u128::from(lhs_coefficient) * u128::from(rhs_coefficient);
            product[product_index] = (product[product_index] + term) & mask;
        }
    }

    for degree in (R..product.len()).rev() {
        let high_coefficient = product[degree];
        if high_coefficient == 0 {
            continue;
        }

        product[degree] = 0;
        let shift = degree - R;
        for lower_index in 0..R {
            let lower_coefficient = u128::from(Config::lower_coefficient(lower_index)) & mask;
            if lower_coefficient == 0 {
                continue;
            }
            let reduction = (high_coefficient * lower_coefficient) & mask;
            product[shift + lower_index] =
                (product[shift + lower_index] + modulus - reduction) & mask;
        }
    }

    let mut coefficients = [0; R];
    for (coefficient, product_coefficient) in coefficients.iter_mut().zip(product) {
        *coefficient = product_coefficient as u64;
    }
    coefficients
}

fn sample_element<Config, const K: u32, const R: usize>(seed: u64) -> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    GaloisRing2k::<Config, K, R>::from_coefficients(sample_coefficients::<K, R>(seed))
}

fn sample_unit<Config, const K: u32, const R: usize>(seed: u64) -> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    GaloisRing2k::<Config, K, R>::from_coefficients(sample_unit_coefficients::<K, R>(seed))
}

fn sample_even_element<Config, const K: u32, const R: usize>(
    seed: u64,
) -> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    GaloisRing2k::<Config, K, R>::from_coefficients(sample_even_coefficients::<K, R>(seed))
}

fn scalar<Config, const K: u32, const R: usize>(coefficient: u64) -> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    let mut coefficients = [0; R];
    coefficients[0] = coefficient & coefficient_mask::<K>();
    GaloisRing2k::<Config, K, R>::from_coefficients(coefficients)
}

fn sample_coefficients<const K: u32, const R: usize>(seed: u64) -> [u64; R] {
    let mut state = seed;
    let mut coefficients = [0; R];
    let mask = coefficient_mask::<K>();
    for coefficient in &mut coefficients {
        *coefficient = next_splitmix64(&mut state) & mask;
    }
    coefficients
}

fn sample_unit_coefficients<const K: u32, const R: usize>(seed: u64) -> [u64; R] {
    let mut coefficients = sample_coefficients::<K, R>(seed);
    coefficients[0] |= 1;
    coefficients
}

fn sample_even_coefficients<const K: u32, const R: usize>(seed: u64) -> [u64; R] {
    let mut coefficients = sample_coefficients::<K, R>(seed);
    for coefficient in &mut coefficients {
        *coefficient &= !1;
    }
    if coefficients.iter().all(|coefficient| *coefficient == 0) {
        coefficients[0] = 2;
    }
    coefficients
}

fn edge_coefficients<const K: u32, const R: usize>() -> [u64; R] {
    let mut coefficients = [0; R];
    let mask = coefficient_mask::<K>();
    for (index, coefficient) in coefficients.iter_mut().enumerate() {
        *coefficient = match index % 4 {
            0 => mask,
            1 => mask - 1,
            2 => 1_u64 << (K - 1),
            _ => index as u64 & mask,
        };
    }
    coefficients
}

fn generator_coefficients<const R: usize>() -> [u64; R] {
    let mut coefficients = [0; R];
    if R == 1 {
        coefficients[0] = 1;
    } else {
        coefficients[1] = 1;
    }
    coefficients
}

fn coefficient_mask<const K: u32>() -> u64 {
    if K >= 64 {
        u64::MAX
    } else {
        (1_u64 << K) - 1
    }
}

fn next_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn binary162_defining_polynomial_coefficients() -> Vec<u8> {
    let mut coefficients = (0..162)
        .map(|index| u8::from(Binary162PolynomialLift::lower_coefficient(index) != 0))
        .collect::<Vec<_>>();
    coefficients.push(1);
    coefficients
}

fn binary_polynomial_is_irreducible(modulus: &[u8]) -> bool {
    let Some(degree) = binary_degree(modulus) else {
        return false;
    };
    if degree == 0 || modulus[degree] != 1 {
        return false;
    }

    let x = vec![0, 1];
    for prime_divisor in distinct_prime_divisors(degree) {
        let power = binary_frobenius_power_x_mod(degree / prime_divisor, modulus);
        if binary_gcd(binary_add(&power, &x), modulus.to_vec()) != vec![1] {
            return false;
        }
    }

    binary_add(&binary_frobenius_power_x_mod(degree, modulus), &x).is_empty()
}

fn distinct_prime_divisors(mut value: usize) -> Vec<usize> {
    let mut divisors = Vec::new();
    let mut candidate = 2;
    while candidate * candidate <= value {
        if value % candidate == 0 {
            divisors.push(candidate);
            while value % candidate == 0 {
                value /= candidate;
            }
        }
        candidate += 1;
    }
    if value > 1 {
        divisors.push(value);
    }
    divisors
}

fn binary_frobenius_power_x_mod(squarings: usize, modulus: &[u8]) -> Vec<u8> {
    let mut power = vec![0, 1];
    for _ in 0..squarings {
        power = binary_mul_mod(&power, &power, modulus);
    }
    power
}

fn binary_gcd(mut lhs: Vec<u8>, mut rhs: Vec<u8>) -> Vec<u8> {
    lhs = binary_trim(lhs);
    rhs = binary_trim(rhs);
    while !rhs.is_empty() {
        let remainder = binary_rem(lhs, &rhs);
        lhs = rhs;
        rhs = remainder;
    }
    lhs
}

fn binary_mul_mod(lhs: &[u8], rhs: &[u8], modulus: &[u8]) -> Vec<u8> {
    let lhs = binary_trim(lhs.to_vec());
    let rhs = binary_trim(rhs.to_vec());
    if lhs.is_empty() || rhs.is_empty() {
        return Vec::new();
    }

    let mut product = vec![0; lhs.len() + rhs.len() - 1];
    for (lhs_index, lhs_coefficient) in lhs.into_iter().enumerate() {
        if lhs_coefficient == 0 {
            continue;
        }
        for (rhs_index, rhs_coefficient) in rhs.iter().copied().enumerate() {
            if rhs_coefficient != 0 {
                product[lhs_index + rhs_index] ^= 1;
            }
        }
    }
    binary_rem(product, modulus)
}

fn binary_rem(mut value: Vec<u8>, modulus: &[u8]) -> Vec<u8> {
    let Some(modulus_degree) = binary_degree(modulus) else {
        return binary_trim(value);
    };
    while let Some(value_degree) = binary_degree(&value) {
        if value_degree < modulus_degree {
            break;
        }
        let shift = value_degree - modulus_degree;
        for (index, coefficient) in modulus.iter().copied().enumerate().take(modulus_degree + 1) {
            if coefficient != 0 {
                value[shift + index] ^= 1;
            }
        }
        value = binary_trim(value);
    }
    value
}

fn binary_add(lhs: &[u8], rhs: &[u8]) -> Vec<u8> {
    let len = lhs.len().max(rhs.len());
    let mut out = vec![0; len];
    for index in 0..len {
        let lhs_coefficient = lhs.get(index).copied().unwrap_or(0);
        let rhs_coefficient = rhs.get(index).copied().unwrap_or(0);
        out[index] = lhs_coefficient ^ rhs_coefficient;
    }
    binary_trim(out)
}

fn binary_degree(value: &[u8]) -> Option<usize> {
    value.iter().rposition(|coefficient| coefficient & 1 != 0)
}

fn binary_trim(mut value: Vec<u8>) -> Vec<u8> {
    while value.last().copied() == Some(0) {
        value.pop();
    }
    value
}
