//! Fast in-repo arithmetic for `GR(2^k, r)`.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Mul, Neg, Sub};

use crate::traits::{BfEncodedElement, BfRingElement};

/// Static defining-polynomial configuration for [`GaloisRing2k`].
///
/// The represented modulus is
/// `X^R + lower_coefficient(R - 1) X^{R - 1} + ... + lower_coefficient(0)`.
pub trait GaloisRing2kConfig {
    /// Returns the coefficient of `X^index` in the lower-degree part.
    fn lower_coefficient(index: usize) -> u64;

    /// Returns nonzero lower-degree coefficients when the defining polynomial is sparse.
    fn nonzero_lower_coefficients() -> &'static [(usize, u64)] {
        &[]
    }

    /// Returns true when every entry from [`Self::nonzero_lower_coefficients`] has coefficient one.
    fn nonzero_lower_coefficients_are_one() -> bool {
        false
    }
}

/// `GR(2^K, R) = (Z / 2^K Z)[X] / (F)`.
///
/// Coefficients are stored in ascending canonical-basis order. `Config`
/// supplies the monic defining polynomial, and the type parameters keep the
/// context static enough to implement the existing [`BfElement`] trait.
pub struct GaloisRing2k<Config, const K: u32, const R: usize> {
    coefficients: [u64; R],
    _config: PhantomData<Config>,
}

/// Defining polynomial used by the release `BinaryTowerField64` lift.
pub enum Binary64PolynomialLift {}

/// Defining polynomial used by the release `BinaryTowerField128` lift.
pub enum Binary128AesPolynomialLift {}

/// Trinomial defining polynomial used by the `ring-gr-2p16-162` release context.
pub enum Binary162PolynomialLift {}

const BINARY128_AES_LOWER_COEFFICIENTS: [(usize, u64); 4] = [(0, 1), (1, 1), (2, 1), (7, 1)];

const BINARY162_LOWER_COEFFICIENTS: [(usize, u64); 2] = [(0, 1), (27, 1)];

/// Legacy lower-degree terms for the `BinaryTowerField64` polynomial lifted by `GaloisRing2k`.
///
/// This constant intentionally stays with the Galois-ring configuration so the
/// pure `BinaryTowerField64` field wrapper can migrate to a Hekate tower basis without
/// changing `ring-gr-*` semantics.
pub const LEGACY_BINARY64_POLYNOMIAL_LOWER: u64 = 0x4195_c80b_0514_dee7;

/// Legacy beta used by the degree-2 `GaloisRing2kBinary128` challenge extension.
///
/// This is separate from the pure `BinaryTowerField128` wrapper for the same reason as
/// [`LEGACY_BINARY64_POLYNOMIAL_LOWER`].
pub const LEGACY_BINARY128_BETA_TRACE_1: u128 = 0xe435_b845_1362_d7e1_602b_4a60_dc61_90f9_u128;

/// `GR(2^K, 64)` over the `BinaryTowerField64` polynomial lift.
pub type GaloisRing2kBinary64<const K: u32> = GaloisRing2k<Binary64PolynomialLift, K, 64>;

/// `GR(2^K, 128)` over the `BinaryTowerField128` polynomial lift.
pub type GaloisRing2kBinary128<const K: u32> = GaloisRing2k<Binary128AesPolynomialLift, K, 128>;

/// `GR(2^K, 162)` over the irreducible trinomial `X^162 + X^27 + 1`.
pub type GaloisRing2kBinary162<const K: u32> = GaloisRing2k<Binary162PolynomialLift, K, 162>;

impl GaloisRing2kConfig for Binary64PolynomialLift {
    fn lower_coefficient(index: usize) -> u64 {
        if index < 64 {
            (LEGACY_BINARY64_POLYNOMIAL_LOWER >> index) & 1
        } else {
            0
        }
    }
}

impl GaloisRing2kConfig for Binary128AesPolynomialLift {
    fn lower_coefficient(index: usize) -> u64 {
        match index {
            0 | 1 | 2 | 7 => 1,
            _ => 0,
        }
    }

    fn nonzero_lower_coefficients() -> &'static [(usize, u64)] {
        &BINARY128_AES_LOWER_COEFFICIENTS
    }

    fn nonzero_lower_coefficients_are_one() -> bool {
        true
    }
}

impl GaloisRing2kConfig for Binary162PolynomialLift {
    fn lower_coefficient(index: usize) -> u64 {
        BINARY162_LOWER_COEFFICIENTS
            .iter()
            .find_map(|&(term_index, coefficient)| (term_index == index).then_some(coefficient))
            .unwrap_or(0)
    }

    fn nonzero_lower_coefficients() -> &'static [(usize, u64)] {
        &BINARY162_LOWER_COEFFICIENTS
    }

    fn nonzero_lower_coefficients_are_one() -> bool {
        true
    }
}

impl<Config, const K: u32, const R: usize> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    /// Builds an element from canonical coefficients.
    pub fn from_coefficients(coefficients: [u64; R]) -> Self {
        assert!(K > 0, "GR(2^k, r) requires k > 0");
        assert!(K <= 64, "GaloisRing2k stores each coefficient in u64");
        assert!(R > 0, "GR(2^k, r) requires r > 0");

        let mut reduced = coefficients;
        for coefficient in &mut reduced {
            *coefficient = reduce_coefficient::<K>(*coefficient);
        }
        Self {
            coefficients: reduced,
            _config: PhantomData,
        }
    }

    /// Returns canonical coefficients in ascending basis order.
    pub const fn coefficients(self) -> [u64; R] {
        self.coefficients
    }

    /// Returns the polynomial indeterminate `X`.
    pub fn generator() -> Self {
        let mut coefficients = [0; R];
        if R == 1 {
            coefficients[0] =
                reduce_coefficient::<K>(neg_coefficient::<K>(Config::lower_coefficient(0)));
        } else {
            coefficients[1] = 1;
        }
        Self::from_coefficients(coefficients)
    }

    /// Returns the additive identity.
    pub fn zero() -> Self {
        Self::from_coefficients([0; R])
    }

    /// Returns the multiplicative identity.
    pub fn one() -> Self {
        let mut coefficients = [0; R];
        coefficients[0] = 1;
        Self::from_coefficients(coefficients)
    }

    /// Returns `true` iff the modulo-2 residue is nonzero.
    pub fn has_nonzero_residue_mod_two(self) -> bool {
        self.coefficients
            .into_iter()
            .any(|coefficient| coefficient & 1 != 0)
    }

    /// Returns `true` iff the element is a unit of `GR(2^K, R)`.
    pub fn is_unit(self) -> bool {
        self.has_nonzero_residue_mod_two()
    }

    /// Exponentiates by repeated squaring.
    pub fn pow(self, mut exponent: usize) -> Self {
        let mut base = self;
        let mut accumulator = Self::one();
        while exponent != 0 {
            if exponent & 1 != 0 {
                accumulator = accumulator * base;
            }
            base = base * base;
            exponent >>= 1;
        }
        accumulator
    }

    /// Multiplies by a scalar from the base ring `Z/(2^K)Z`.
    pub fn mul_base_ring_scalar(self, scalar: u64) -> Self {
        let scalar = reduce_coefficient::<K>(scalar);
        if scalar == 0 {
            return Self::zero();
        }
        if scalar == 1 {
            return self;
        }

        let mut coefficients = self.coefficients;
        for coefficient in &mut coefficients {
            *coefficient = mul_coefficients::<K>(*coefficient, scalar);
        }
        Self::from_coefficients(coefficients)
    }

    fn inverse_mod_two(self) -> Option<Self> {
        let modulus = binary_modulus::<Config, R>();
        let value = trim_binary(
            self.coefficients
                .iter()
                .map(|coefficient| (coefficient & 1) as u8)
                .collect(),
        );
        if value.is_empty() {
            return None;
        }

        let (gcd, inverse, _) = binary_extended_gcd(value, modulus);
        if gcd != vec![1] {
            return None;
        }

        let reduced = binary_rem(inverse, &binary_modulus::<Config, R>());
        let mut coefficients = [0; R];
        for (index, coefficient) in reduced.into_iter().enumerate().take(R) {
            coefficients[index] = u64::from(coefficient & 1);
        }
        Some(Self::from_coefficients(coefficients))
    }

    fn two() -> Self {
        let mut coefficients = [0; R];
        coefficients[0] = reduce_coefficient::<K>(2);
        Self::from_coefficients(coefficients)
    }
}

impl<Config, const K: u32, const R: usize> Clone for GaloisRing2k<Config, K, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Config, const K: u32, const R: usize> Copy for GaloisRing2k<Config, K, R> {}

impl<Config, const K: u32, const R: usize> Default for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    fn default() -> Self {
        Self::zero()
    }
}

impl<Config, const K: u32, const R: usize> PartialEq for GaloisRing2k<Config, K, R> {
    fn eq(&self, other: &Self) -> bool {
        self.coefficients == other.coefficients
    }
}

impl<Config, const K: u32, const R: usize> Eq for GaloisRing2k<Config, K, R> {}

impl<Config, const K: u32, const R: usize> fmt::Debug for GaloisRing2k<Config, K, R> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("GaloisRing2k")
            .field(&self.coefficients)
            .finish()
    }
}

impl<Config, const K: u32, const R: usize> Add for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let mut coefficients = [0; R];
        for (out, (lhs_coefficient, rhs_coefficient)) in coefficients
            .iter_mut()
            .zip(self.coefficients.into_iter().zip(rhs.coefficients))
        {
            *out = add_coefficients::<K>(lhs_coefficient, rhs_coefficient);
        }
        Self::from_coefficients(coefficients)
    }
}

impl<Config, const K: u32, const R: usize> Sub for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut coefficients = [0; R];
        for (out, (lhs_coefficient, rhs_coefficient)) in coefficients
            .iter_mut()
            .zip(self.coefficients.into_iter().zip(rhs.coefficients))
        {
            *out = sub_coefficients::<K>(lhs_coefficient, rhs_coefficient);
        }
        Self::from_coefficients(coefficients)
    }
}

impl<Config, const K: u32, const R: usize> Neg for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        let mut coefficients = [0; R];
        for (out, coefficient) in coefficients.iter_mut().zip(self.coefficients) {
            *out = neg_coefficient::<K>(coefficient);
        }
        Self::from_coefficients(coefficients)
    }
}

impl<Config, const K: u32, const R: usize> Mul for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let product_len = R.saturating_mul(2).saturating_sub(1);
        if product_len <= 255 {
            let mut product = [0_u64; 255];
            return multiply_with_product_buffer::<Config, K, R>(
                self,
                rhs,
                &mut product[..product_len],
            );
        }
        if product_len <= 511 {
            let mut product = [0_u64; 511];
            return multiply_with_product_buffer::<Config, K, R>(
                self,
                rhs,
                &mut product[..product_len],
            );
        }

        let mut product = vec![0; product_len];
        multiply_with_product_buffer::<Config, K, R>(self, rhs, &mut product)
    }
}

fn multiply_with_product_buffer<Config, const K: u32, const R: usize>(
    lhs: GaloisRing2k<Config, K, R>,
    rhs: GaloisRing2k<Config, K, R>,
    product: &mut [u64],
) -> GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig,
{
    debug_assert_eq!(product.len(), R.saturating_mul(2).saturating_sub(1));
    product.fill(0);
    for (lhs_index, lhs_coefficient) in lhs.coefficients.into_iter().enumerate() {
        for (rhs_index, rhs_coefficient) in rhs.coefficients.into_iter().enumerate() {
            let product_index = lhs_index + rhs_index;
            product[product_index] = add_coefficients::<K>(
                product[product_index],
                mul_coefficients::<K>(lhs_coefficient, rhs_coefficient),
            );
        }
    }

    for degree in (R..product.len()).rev() {
        let high_coefficient = product[degree];
        if high_coefficient == 0 {
            continue;
        }

        product[degree] = 0;
        let shift = degree - R;
        let sparse_lower_coefficients = Config::nonzero_lower_coefficients();
        if sparse_lower_coefficients.is_empty() {
            for lower_index in 0..R {
                let lower_coefficient =
                    reduce_coefficient::<K>(Config::lower_coefficient(lower_index));
                if lower_coefficient == 0 {
                    continue;
                }
                let reduction = mul_coefficients::<K>(high_coefficient, lower_coefficient);
                product[shift + lower_index] =
                    sub_coefficients::<K>(product[shift + lower_index], reduction);
            }
            continue;
        }

        if Config::nonzero_lower_coefficients_are_one() {
            for &(lower_index, _) in sparse_lower_coefficients {
                debug_assert!(lower_index < R);
                product[shift + lower_index] =
                    sub_coefficients::<K>(product[shift + lower_index], high_coefficient);
            }
            continue;
        }

        for &(lower_index, lower_coefficient) in sparse_lower_coefficients {
            if lower_index >= R {
                continue;
            }
            let lower_coefficient = reduce_coefficient::<K>(lower_coefficient);
            if lower_coefficient == 0 {
                continue;
            }
            let reduction = mul_coefficients::<K>(high_coefficient, lower_coefficient);
            product[shift + lower_index] =
                sub_coefficients::<K>(product[shift + lower_index], reduction);
        }
    }

    let mut coefficients = [0; R];
    coefficients.copy_from_slice(&product[..R]);
    GaloisRing2k::<Config, K, R>::from_coefficients(coefficients)
}

impl<Config, const K: u32, const R: usize> BfRingElement for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    fn zero() -> Self {
        Self::zero()
    }

    fn one() -> Self {
        Self::one()
    }

    fn is_zero(self) -> bool {
        self.coefficients
            .into_iter()
            .all(|coefficient| coefficient == 0)
    }

    fn is_unit(self) -> bool {
        self.has_nonzero_residue_mod_two()
    }

    fn inverse_unit(self) -> Option<Self> {
        let mut inverse = self.inverse_mod_two()?;
        if K == 1 {
            return Some(inverse);
        }

        let two = Self::two();
        let mut precision = 1;
        while precision < K {
            inverse = inverse * (two - (self * inverse));
            precision *= 2;
        }
        Some(inverse)
    }
}

impl<Config, const K: u32, const R: usize> BfEncodedElement for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    const FIXED_MERKLE_WIDTH: usize = R * coefficient_width(K);

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        self.coefficients
            .into_iter()
            .map(coefficient_to_minimal_le_bytes)
            .collect()
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        let width = coefficient_width(K);
        let mut out = Vec::with_capacity(R * width);
        for coefficient in self.coefficients {
            let bytes = coefficient.to_be_bytes();
            out.extend_from_slice(&bytes[(bytes.len() - width)..]);
        }
        out
    }
}

const fn coefficient_mask(k: u32) -> u64 {
    if k >= 64 {
        u64::MAX
    } else {
        (1_u64 << k) - 1
    }
}

const fn coefficient_width(k: u32) -> usize {
    (k as usize).div_ceil(8)
}

fn reduce_coefficient<const K: u32>(coefficient: u64) -> u64 {
    coefficient & coefficient_mask(K)
}

fn add_coefficients<const K: u32>(lhs: u64, rhs: u64) -> u64 {
    reduce_coefficient::<K>(lhs.wrapping_add(rhs))
}

fn sub_coefficients<const K: u32>(lhs: u64, rhs: u64) -> u64 {
    reduce_coefficient::<K>(lhs.wrapping_sub(rhs))
}

fn neg_coefficient<const K: u32>(coefficient: u64) -> u64 {
    sub_coefficients::<K>(0, coefficient)
}

fn mul_coefficients<const K: u32>(lhs: u64, rhs: u64) -> u64 {
    reduce_coefficient::<K>(lhs.wrapping_mul(rhs))
}

fn coefficient_to_minimal_le_bytes(coefficient: u64) -> Vec<u8> {
    if coefficient == 0 {
        return Vec::new();
    }
    let bytes = coefficient.to_le_bytes();
    let last_nonzero = bytes
        .iter()
        .rposition(|byte| *byte != 0)
        .expect("nonzero coefficient has a nonzero byte");
    bytes[..=last_nonzero].to_vec()
}

fn binary_modulus<Config, const R: usize>() -> Vec<u8>
where
    Config: GaloisRing2kConfig,
{
    let mut modulus = Vec::with_capacity(R + 1);
    for index in 0..R {
        modulus.push((Config::lower_coefficient(index) & 1) as u8);
    }
    modulus.push(1);
    trim_binary(modulus)
}

fn binary_extended_gcd(mut lhs: Vec<u8>, mut rhs: Vec<u8>) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut old_lhs_coefficient = vec![1];
    let mut lhs_coefficient = Vec::new();
    let mut old_rhs_coefficient = Vec::new();
    let mut rhs_coefficient = vec![1];

    while !rhs.is_empty() {
        let (quotient, remainder) = binary_div_rem(lhs, &rhs);
        lhs = rhs;
        rhs = remainder;

        let next_lhs_coefficient = binary_add(
            &old_lhs_coefficient,
            &binary_mul(&quotient, &lhs_coefficient),
        );
        old_lhs_coefficient = lhs_coefficient;
        lhs_coefficient = next_lhs_coefficient;

        let next_rhs_coefficient = binary_add(
            &old_rhs_coefficient,
            &binary_mul(&quotient, &rhs_coefficient),
        );
        old_rhs_coefficient = rhs_coefficient;
        rhs_coefficient = next_rhs_coefficient;
    }

    (
        trim_binary(lhs),
        trim_binary(old_lhs_coefficient),
        trim_binary(old_rhs_coefficient),
    )
}

fn binary_div_rem(mut dividend: Vec<u8>, divisor: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let divisor_degree = binary_degree(divisor).expect("divisor must be nonzero");
    let mut quotient = Vec::new();

    while let Some(dividend_degree) = binary_degree(&dividend) {
        if dividend_degree < divisor_degree {
            break;
        }
        let shift = dividend_degree - divisor_degree;
        if quotient.len() <= shift {
            quotient.resize(shift + 1, 0);
        }
        quotient[shift] ^= 1;
        for (index, coefficient) in divisor.iter().enumerate() {
            dividend[index + shift] ^= coefficient & 1;
        }
        dividend = trim_binary(dividend);
    }

    (trim_binary(quotient), trim_binary(dividend))
}

fn binary_rem(dividend: Vec<u8>, divisor: &[u8]) -> Vec<u8> {
    binary_div_rem(dividend, divisor).1
}

fn binary_add(lhs: &[u8], rhs: &[u8]) -> Vec<u8> {
    let len = lhs.len().max(rhs.len());
    let mut sum = vec![0; len];
    for (index, coefficient) in sum.iter_mut().enumerate() {
        *coefficient = lhs.get(index).copied().unwrap_or_default()
            ^ rhs.get(index).copied().unwrap_or_default();
    }
    trim_binary(sum)
}

fn binary_mul(lhs: &[u8], rhs: &[u8]) -> Vec<u8> {
    if lhs.is_empty() || rhs.is_empty() {
        return Vec::new();
    }

    let mut product = vec![0; lhs.len() + rhs.len() - 1];
    for (lhs_index, lhs_coefficient) in lhs.iter().enumerate() {
        if lhs_coefficient & 1 == 0 {
            continue;
        }
        for (rhs_index, rhs_coefficient) in rhs.iter().enumerate() {
            if rhs_coefficient & 1 != 0 {
                product[lhs_index + rhs_index] ^= 1;
            }
        }
    }
    trim_binary(product)
}

fn binary_degree(poly: &[u8]) -> Option<usize> {
    poly.iter().rposition(|coefficient| coefficient & 1 != 0)
}

fn trim_binary(mut poly: Vec<u8>) -> Vec<u8> {
    while poly.last().is_some_and(|coefficient| coefficient & 1 == 0) {
        poly.pop();
    }
    poly
}
