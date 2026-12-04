//! Hekate-backed `GF(2^128)` wrapper for the pure binary-field PCS path.

use core::ops::{Add, Mul, Neg, Sub};

use hekate_math::{Block128, CanonicalSerialize, TowerField};

use crate::traits::{BfBinaryField, BfEncodedElement, BfFieldElement, BfRingElement};

/// `GF(2^128)` using Hekate's tower-basis `Block128` field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BinaryTowerField128(Block128);

impl BinaryTowerField128 {
    /// Builds a field element from Hekate tower-basis raw bits.
    pub const fn from_raw(raw: u128) -> Self {
        Self(Block128(raw))
    }

    /// Returns Hekate tower-basis raw bits.
    pub const fn raw(self) -> u128 {
        let Block128(raw) = self.0;
        raw
    }

    pub(crate) fn from_hekate(value: Block128) -> Self {
        Self(value)
    }

    pub(crate) fn into_hekate(self) -> Block128 {
        self.0
    }

    /// Returns Hekate tower-basis raw value `0b10`.
    pub const fn generator() -> Self {
        Self::from_raw(0b10)
    }

    /// Returns the legacy `beta` retained for unmigrated `GaloisRing2k` configs.
    pub const fn beta_trace_1_default() -> Self {
        Self::from_raw(0xe435_b845_1362_d7e1_602b_4a60_dc61_90f9_u128)
    }

    fn canonical_bytes(self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

impl Add for BinaryTowerField128 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

#[expect(
    clippy::suspicious_arithmetic_impl,
    reason = "subtraction equals addition in characteristic two"
)]
impl Sub for BinaryTowerField128 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + rhs
    }
}

impl Neg for BinaryTowerField128 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self
    }
}

impl Mul for BinaryTowerField128 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl BfRingElement for BinaryTowerField128 {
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

impl BfEncodedElement for BinaryTowerField128 {
    const FIXED_MERKLE_WIDTH: usize = 16;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.canonical_bytes()
    }
}

impl BfFieldElement for BinaryTowerField128 {}

impl BfBinaryField for BinaryTowerField128 {
    const DEGREE_OVER_F2: usize = 128;
}
