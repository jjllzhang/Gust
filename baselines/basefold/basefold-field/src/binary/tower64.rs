//! Hekate-backed `GF(2^64)` wrapper for the pure binary-field PCS path.

use core::ops::{Add, Mul, Neg, Sub};

use hekate_math::{Block64, CanonicalSerialize, TowerField};

use crate::traits::{BfBinaryField, BfEncodedElement, BfFieldElement, BfRingElement};

/// `GF(2^64)` using Hekate's tower-basis `Block64` field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BinaryTowerField64(Block64);

impl BinaryTowerField64 {
    /// Builds a field element from Hekate tower-basis raw bits.
    pub const fn from_raw(raw: u64) -> Self {
        Self(Block64(raw))
    }

    /// Returns Hekate tower-basis raw bits.
    pub const fn raw(self) -> u64 {
        let Block64(raw) = self.0;
        raw
    }

    pub(crate) fn from_hekate(value: Block64) -> Self {
        Self(value)
    }

    pub(crate) fn into_hekate(self) -> Block64 {
        self.0
    }

    /// Returns Hekate tower-basis raw value `0b10`.
    pub const fn generator() -> Self {
        Self::from_raw(0b10)
    }

    fn canonical_bytes(self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

impl Add for BinaryTowerField64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

#[expect(
    clippy::suspicious_arithmetic_impl,
    reason = "subtraction equals addition in characteristic two"
)]
impl Sub for BinaryTowerField64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + rhs
    }
}

impl Neg for BinaryTowerField64 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self
    }
}

impl Mul for BinaryTowerField64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl BfRingElement for BinaryTowerField64 {
    fn zero() -> Self {
        Self::from_raw(0)
    }

    fn one() -> Self {
        Self::from_raw(1)
    }

    fn is_zero(self) -> bool {
        self.raw() == 0
    }

    fn inverse_unit(self) -> Option<Self> {
        (!self.is_zero()).then(|| Self(self.0.invert()))
    }
}

impl BfEncodedElement for BinaryTowerField64 {
    const FIXED_MERKLE_WIDTH: usize = 8;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.canonical_bytes()
    }
}

impl BfFieldElement for BinaryTowerField64 {}

impl BfBinaryField for BinaryTowerField64 {
    const DEGREE_OVER_F2: usize = 64;
}
