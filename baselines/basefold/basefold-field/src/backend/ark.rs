use ark_ff::models::cubic_extension::{CubicExtConfig, CubicExtField};
use ark_ff::models::quadratic_extension::{QuadExtConfig, QuadExtField};
use ark_ff::{MontBackend, MontConfig, SmallFp, SmallFpConfig, SqrtPrecomputation};

#[derive(SmallFpConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub(crate) struct GoldilocksConfig;

pub(crate) type ArkFp64 = SmallFp<GoldilocksConfig>;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "43"]
pub(crate) struct Mersenne127Config;

pub(crate) type ArkFp128 = ark_ff::Fp<MontBackend<Mersenne127Config, 2>, 2>;

pub(crate) struct GoldilocksCubicConfig;

impl CubicExtConfig for GoldilocksCubicConfig {
    type BasePrimeField = ArkFp64;
    type BaseField = ArkFp64;
    type FrobCoeff = ArkFp64;

    const SQRT_PRECOMP: Option<SqrtPrecomputation<CubicExtField<Self>>> = None;
    const DEGREE_OVER_BASE_PRIME_FIELD: usize = 3;
    const NONRESIDUE: Self::BaseField = GoldilocksConfig::from_u128(2);
    const FROBENIUS_COEFF_C1: &[Self::FrobCoeff] = &[
        GoldilocksConfig::from_u128(1),
        GoldilocksConfig::from_u128(4_294_967_295),
        GoldilocksConfig::from_u128(18_446_744_065_119_617_025),
    ];
    const FROBENIUS_COEFF_C2: &[Self::FrobCoeff] = &[
        GoldilocksConfig::from_u128(1),
        GoldilocksConfig::from_u128(18_446_744_065_119_617_025),
        GoldilocksConfig::from_u128(4_294_967_295),
    ];

    #[inline(always)]
    fn mul_base_field_by_nonresidue_in_place(fe: &mut Self::BaseField) -> &mut Self::BaseField {
        let old = *fe;
        *fe += old;
        fe
    }

    fn mul_base_field_by_frob_coeff(
        c1: &mut Self::BaseField,
        c2: &mut Self::BaseField,
        power: usize,
    ) {
        *c1 *= &Self::FROBENIUS_COEFF_C1[power % Self::DEGREE_OVER_BASE_PRIME_FIELD];
        *c2 *= &Self::FROBENIUS_COEFF_C2[power % Self::DEGREE_OVER_BASE_PRIME_FIELD];
    }
}

pub(crate) type ArkExt3Fp64 = CubicExtField<GoldilocksCubicConfig>;

pub(crate) struct Mersenne127QuadConfig;

impl QuadExtConfig for Mersenne127QuadConfig {
    type BasePrimeField = ArkFp128;
    type BaseField = ArkFp128;
    type FrobCoeff = ArkFp128;

    const DEGREE_OVER_BASE_PRIME_FIELD: usize = 2;
    const NONRESIDUE: Self::BaseField = ark_ff::MontFp!("-1");
    const FROBENIUS_COEFF_C1: &[Self::FrobCoeff] = &[ark_ff::MontFp!("1"), ark_ff::MontFp!("-1")];

    #[inline(always)]
    fn mul_base_field_by_nonresidue_in_place(fe: &mut Self::BaseField) -> &mut Self::BaseField {
        *fe = -*fe;
        fe
    }

    #[inline(always)]
    fn mul_base_field_by_nonresidue_and_add(y: &mut Self::BaseField, x: &Self::BaseField) {
        *y = *x - *y;
    }

    #[inline(always)]
    fn mul_base_field_by_nonresidue_plus_one_and_add(y: &mut Self::BaseField, x: &Self::BaseField) {
        *y = *x;
    }

    #[inline(always)]
    fn sub_and_mul_base_field_by_nonresidue(y: &mut Self::BaseField, x: &Self::BaseField) {
        *y += x;
    }

    fn mul_base_field_by_frob_coeff(fe: &mut Self::BaseField, power: usize) {
        *fe *= &Self::FROBENIUS_COEFF_C1[power % Self::DEGREE_OVER_BASE_PRIME_FIELD];
    }
}

pub(crate) type ArkExt2Fp128 = QuadExtField<Mersenne127QuadConfig>;

#[cfg(test)]
mod tests {
    use ark_ff::{FftField, Field, One, PrimeField, Zero};

    use super::{ArkExt2Fp128, ArkExt3Fp64, ArkFp128, ArkFp64};
    use crate::encoding::{canonical_uncompressed_bytes, ArkCanonicalBytes};
    use crate::traits::BfElement;
    use crate::{
        GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
    };

    const GOLDILOCKS_MODULUS: u64 = 18_446_744_069_414_584_321;
    const GOLDILOCKS_P_MINUS_ONE_FACTORS: [u64; 6] = [2, 3, 5, 17, 257, 65_537];

    const MERSENNE127_MODULUS: u128 = 170_141_183_460_469_231_731_687_303_715_884_105_727;
    const MERSENNE127_P_MINUS_ONE_FACTORS: [u128; 12] = [
        2,
        3,
        7,
        19,
        43,
        73,
        127,
        337,
        5_419,
        92_737,
        649_657,
        77_158_673_929,
    ];

    fn compare_arithmetic<F: BfElement + ArkCanonicalBytes, A: Field>(x: F, y: F, ax: A, ay: A) {
        for (operation, actual, expected) in [
            ("encode", x, ax),
            ("add", x + y, ax + ay),
            ("subtract", x - y, ax - ay),
            ("multiply", x * y, ax * ay),
            ("negate", -x, -ax),
        ] {
            assert_eq!(
                actual.ark_canonical_bytes(),
                canonical_uncompressed_bytes(&expected),
                "{operation}: {x:?}, {y:?}"
            );
        }
        assert_eq!(
            x.inverse_unit()
                .as_ref()
                .map(ArkCanonicalBytes::ark_canonical_bytes),
            ax.inverse().as_ref().map(canonical_uncompressed_bytes),
        );
    }

    #[test]
    fn native_goldilocks_arithmetic_matches_ark() {
        let p = GOLDILOCKS_MODULUS;
        let elements = [0, 1, 2, p - 1, p, p + 1, u64::MAX, 0xf123_4567_89ab_cdef];
        for (i, &a) in elements.iter().enumerate() {
            let b = elements[(i + 1) % elements.len()];
            let c = elements[(i + 2) % elements.len()];
            let f = GoldilocksField::from;
            let ark = ArkFp64::from;
            compare_arithmetic(f(a), f(b), ark(a), ark(b));
            compare_arithmetic(
                GoldilocksCubicExtension::new(f(a), f(b), f(c)),
                GoldilocksCubicExtension::new(f(c), f(a), f(b)),
                ArkExt3Fp64::new(ark(a), ark(b), ark(c)),
                ArkExt3Fp64::new(ark(c), ark(a), ark(b)),
            );
        }
        compare_arithmetic(
            GoldilocksCubicExtension::zero(),
            GoldilocksCubicExtension::one(),
            ArkExt3Fp64::zero(),
            ArkExt3Fp64::one(),
        );
    }

    #[test]
    fn native_m127_arithmetic_matches_ark() {
        let p = MERSENNE127_MODULUS;
        let elements = [
            0,
            1,
            2,
            p - 1,
            p,
            p + 1,
            u128::MAX,
            0x7123_4567_89ab_cdef_fedc_ba98_7654_3210,
        ];
        for (i, &a) in elements.iter().enumerate() {
            let b = elements[(i + 1) % elements.len()];
            let f = Mersenne127Field::from;
            let ark = ArkFp128::from;
            compare_arithmetic(f(a), f(b), ark(a), ark(b));
            compare_arithmetic(
                Mersenne127QuadraticExtension::new(f(a), f(b)),
                Mersenne127QuadraticExtension::new(f(b), f(a)),
                ArkExt2Fp128::new(ark(a), ark(b)),
                ArkExt2Fp128::new(ark(b), ark(a)),
            );
        }
        compare_arithmetic(
            Mersenne127QuadraticExtension::zero(),
            Mersenne127QuadraticExtension::one(),
            ArkExt2Fp128::zero(),
            ArkExt2Fp128::one(),
        );
    }

    fn u128_limbs(value: u128) -> [u64; 2] {
        [value as u64, (value >> 64) as u64]
    }

    #[test]
    fn goldilocks_generator_should_have_full_multiplicative_order() {
        let generator = <ArkFp64 as FftField>::GENERATOR;

        assert_eq!(generator.pow([GOLDILOCKS_MODULUS - 1]), ArkFp64::one());
        for factor in GOLDILOCKS_P_MINUS_ONE_FACTORS {
            assert_ne!(
                generator.pow([(GOLDILOCKS_MODULUS - 1) / factor]),
                ArkFp64::one()
            );
        }
    }

    #[test]
    fn mersenne127_generator_should_have_full_multiplicative_order() {
        let generator = <ArkFp128 as FftField>::GENERATOR;

        assert_eq!(
            generator.pow(u128_limbs(MERSENNE127_MODULUS - 1)),
            ArkFp128::one()
        );
        for factor in MERSENNE127_P_MINUS_ONE_FACTORS {
            assert_ne!(
                generator.pow(u128_limbs((MERSENNE127_MODULUS - 1) / factor)),
                ArkFp128::one()
            );
        }
    }

    #[test]
    fn goldilocks_backend_should_compute_over_the_expected_modulus() {
        let wrapped = ArkFp64::from(GOLDILOCKS_MODULUS - 1) + ArkFp64::from(2_u64);
        let product = ArkFp64::from(GOLDILOCKS_MODULUS - 2) * ArkFp64::from(GOLDILOCKS_MODULUS - 2);

        assert_eq!(wrapped, ArkFp64::one());
        assert_eq!(product, ArkFp64::from(4_u64));
        assert_eq!(ArkFp64::from(u64::MAX).into_bigint().0[0], 4_294_967_294);
        assert_ne!(
            ArkFp64::from(2_u64).pow([(GOLDILOCKS_MODULUS - 1) / 3]),
            ArkFp64::one()
        );
        assert!(ArkFp64::zero().inverse().is_none());
    }

    #[test]
    fn mersenne127_backend_should_compute_over_the_expected_modulus() {
        let wrapped = ArkFp128::from(MERSENNE127_MODULUS - 1) + ArkFp128::from(2_u64);
        let product =
            ArkFp128::from(MERSENNE127_MODULUS - 2) * ArkFp128::from(MERSENNE127_MODULUS - 2);
        let neg_one = -ArkFp128::one();

        assert_eq!(wrapped, ArkFp128::one());
        assert_eq!(product, ArkFp128::from(4_u64));
        assert_eq!(ArkFp128::from(u128::MAX).into_bigint().0, [1, 0]);
        assert_eq!(
            neg_one.pow(u128_limbs((MERSENNE127_MODULUS - 1) / 2)),
            neg_one
        );
        assert!(ArkFp128::zero().inverse().is_none());
    }
}
