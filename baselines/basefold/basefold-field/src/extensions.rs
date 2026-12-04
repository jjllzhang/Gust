//! Challenge extensions for the current BaseFold field targets.

use core::ops::{Add, Mul, Neg, Sub};

#[cfg(feature = "non-prime")]
use hekate_math::{Block128, Block256, Block64, CanonicalSerialize, TowerField};

use crate::encoding::ArkCanonicalBytes;
#[cfg(feature = "non-prime")]
use crate::galois_ring::{
    GaloisRing2kBinary128, GaloisRing2kBinary64, LEGACY_BINARY128_BETA_TRACE_1,
};
use crate::traits::{BfElement, BfEncodedElement, BfFieldElement, BfRingElement};
#[cfg(feature = "non-prime")]
use crate::{traits::BfBinaryField, BinaryTowerField128, BinaryTowerField64};
use crate::{GoldilocksField, Mersenne127Field};

fn extend_transcript_coefficients<F: BfElement>(values: &[F]) -> Vec<Vec<u8>> {
    let mut coefficients = Vec::new();
    for value in values {
        coefficients.extend(value.transcript_coefficients());
    }
    coefficients
}

fn extend_fixed_merkle_bytes<F: BfElement>(values: &[F]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * F::FIXED_MERKLE_WIDTH);
    for value in values {
        bytes.extend(value.fixed_merkle_bytes());
    }
    bytes
}

fn solve_linear_system_3<F: BfElement>(mut augmented: [[F; 4]; 3]) -> Option<[F; 3]> {
    for pivot in 0..3 {
        let pivot_row = (pivot..3).find(|&row| augmented[row][pivot].is_unit())?;
        if pivot_row != pivot {
            augmented.swap(pivot, pivot_row);
        }

        let pivot_inverse = augmented[pivot][pivot].inverse_unit()?;
        for entry in augmented[pivot][pivot..].iter_mut() {
            *entry = *entry * pivot_inverse;
        }
        let pivot_entries = augmented[pivot];

        for (row_index, row) in augmented.iter_mut().enumerate() {
            if row_index == pivot {
                continue;
            }

            let factor = row[pivot];
            if factor.is_zero() {
                continue;
            }

            for (entry, pivot_entry) in row[pivot..].iter_mut().zip(pivot_entries[pivot..].iter()) {
                *entry = *entry - (factor * *pivot_entry);
            }
        }
    }

    Some([augmented[0][3], augmented[1][3], augmented[2][3]])
}

/// Degree-3 challenge extension with modulus `U^3 + U + 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ext3<F> {
    /// Constant coefficient.
    pub c0: F,
    /// `U` coefficient.
    pub c1: F,
    /// `U^2` coefficient.
    pub c2: F,
}

impl<F> Ext3<F>
where
    F: BfElement,
{
    /// Builds a new extension element.
    pub const fn new(c0: F, c1: F, c2: F) -> Self {
        Self { c0, c1, c2 }
    }

    /// Returns the extension indeterminate `U`.
    pub fn generator() -> Self {
        Self::new(F::zero(), F::one(), F::zero())
    }
}

impl<F> Add for Ext3<F>
where
    F: BfElement,
{
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1, self.c2 + rhs.c2)
    }
}

impl<F> Sub for Ext3<F>
where
    F: BfElement,
{
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.c0 - rhs.c0, self.c1 - rhs.c1, self.c2 - rhs.c2)
    }
}

impl<F> Neg for Ext3<F>
where
    F: BfElement,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.c0, -self.c1, -self.c2)
    }
}

impl<F> Mul for Ext3<F>
where
    F: BfElement,
{
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let d0 = self.c0 * rhs.c0;
        let d1 = (self.c0 * rhs.c1) + (self.c1 * rhs.c0);
        let d2 = (self.c0 * rhs.c2) + (self.c1 * rhs.c1) + (self.c2 * rhs.c0);
        let d3 = (self.c1 * rhs.c2) + (self.c2 * rhs.c1);
        let d4 = self.c2 * rhs.c2;

        Self::new(d0 - d3, d1 - d3 - d4, d2 - d4)
    }
}

impl<F> BfRingElement for Ext3<F>
where
    F: BfElement,
{
    fn zero() -> Self {
        Self::new(F::zero(), F::zero(), F::zero())
    }

    fn one() -> Self {
        Self::new(F::one(), F::zero(), F::zero())
    }

    fn is_zero(self) -> bool {
        self.c0.is_zero() && self.c1.is_zero() && self.c2.is_zero()
    }

    fn is_unit(self) -> bool {
        self.inverse_unit().is_some()
    }

    fn inverse_unit(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }

        let [x, y, z] = solve_linear_system_3([
            [self.c0, -self.c2, -self.c1, F::one()],
            [self.c1, self.c0 - self.c2, -(self.c1 + self.c2), F::zero()],
            [self.c2, self.c1, self.c0 - self.c2, F::zero()],
        ])?;

        Some(Self::new(x, y, z))
    }
}

impl<F> BfEncodedElement for Ext3<F>
where
    F: BfElement,
{
    const FIXED_MERKLE_WIDTH: usize = 3 * F::FIXED_MERKLE_WIDTH;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        extend_transcript_coefficients(&[self.c0, self.c1, self.c2])
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        extend_fixed_merkle_bytes(&[self.c0, self.c1, self.c2])
    }
}

/// Provides the constant term for a degree-2 extension `U^2 + U + beta`.
pub trait Ext2Beta<F> {
    /// Returns `beta`.
    fn beta() -> F;
}

/// Degree-2 challenge extension with modulus `U^2 + U + beta`.
pub struct Ext2<F, Beta> {
    /// Constant coefficient.
    pub c0: F,
    /// `U` coefficient.
    pub c1: F,
    _beta: core::marker::PhantomData<Beta>,
}

impl<F, Beta> Ext2<F, Beta>
where
    F: BfElement,
{
    /// Builds a new extension element.
    pub const fn new(c0: F, c1: F) -> Self {
        Self {
            c0,
            c1,
            _beta: core::marker::PhantomData,
        }
    }

    /// Returns the extension indeterminate `U`.
    pub fn generator() -> Self {
        Self::new(F::zero(), F::one())
    }
}

impl<F, Beta> Clone for Ext2<F, Beta>
where
    F: BfElement,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<F, Beta> Copy for Ext2<F, Beta> where F: BfElement {}

impl<F, Beta> Default for Ext2<F, Beta>
where
    F: BfElement,
{
    fn default() -> Self {
        Self::new(F::zero(), F::zero())
    }
}

impl<F, Beta> PartialEq for Ext2<F, Beta>
where
    F: BfElement,
{
    fn eq(&self, other: &Self) -> bool {
        self.c0 == other.c0 && self.c1 == other.c1
    }
}

impl<F, Beta> Eq for Ext2<F, Beta> where F: BfElement {}

impl<F, Beta> core::fmt::Debug for Ext2<F, Beta>
where
    F: BfElement,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Ext2")
            .field("c0", &self.c0)
            .field("c1", &self.c1)
            .finish()
    }
}

impl<F, Beta> Add for Ext2<F, Beta>
where
    F: BfElement,
{
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1)
    }
}

impl<F, Beta> Sub for Ext2<F, Beta>
where
    F: BfElement,
{
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.c0 - rhs.c0, self.c1 - rhs.c1)
    }
}

impl<F, Beta> Neg for Ext2<F, Beta>
where
    F: BfElement,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.c0, -self.c1)
    }
}

impl<F, Beta> Mul for Ext2<F, Beta>
where
    F: BfElement,
    Beta: Ext2Beta<F>,
{
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let beta = Beta::beta();
        let d0 = self.c0 * rhs.c0;
        let d1 = (self.c0 * rhs.c1) + (self.c1 * rhs.c0);
        let d2 = self.c1 * rhs.c1;

        Self::new(d0 - (beta * d2), d1 - d2)
    }
}

impl<F, Beta> BfRingElement for Ext2<F, Beta>
where
    F: BfElement,
    Beta: Ext2Beta<F> + Send + Sync,
{
    fn zero() -> Self {
        Self::new(F::zero(), F::zero())
    }

    fn one() -> Self {
        Self::new(F::one(), F::zero())
    }

    fn is_zero(self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    fn is_unit(self) -> bool {
        self.inverse_unit().is_some()
    }

    fn inverse_unit(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }

        let beta = Beta::beta();
        let norm = self.c0.square() - (self.c0 * self.c1) + (beta * self.c1.square());
        let inverse_norm = norm.inverse_unit()?;
        Some(Self::new(
            (self.c0 - self.c1) * inverse_norm,
            (-self.c1) * inverse_norm,
        ))
    }
}

impl<F, Beta> BfEncodedElement for Ext2<F, Beta>
where
    F: BfElement,
    Beta: Ext2Beta<F> + Send + Sync,
{
    const FIXED_MERKLE_WIDTH: usize = 2 * F::FIXED_MERKLE_WIDTH;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        extend_transcript_coefficients(&[self.c0, self.c1])
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        extend_fixed_merkle_bytes(&[self.c0, self.c1])
    }
}

/// `beta` provider for the `GaloisRing2kBinary128` lift of the binary-field extension.
#[cfg(feature = "non-prime")]
pub enum FastGr2kF2p128Beta {}

#[cfg(feature = "non-prime")]
impl<const K: u32> Ext2Beta<GaloisRing2kBinary128<K>> for FastGr2kF2p128Beta {
    fn beta() -> GaloisRing2kBinary128<K> {
        let mut coefficients = [0; 128];
        for (index, coefficient) in coefficients.iter_mut().enumerate() {
            *coefficient = ((LEGACY_BINARY128_BETA_TRACE_1 >> index) & 1) as u64;
        }
        GaloisRing2kBinary128::from_coefficients(coefficients)
    }
}

/// Degree-3 challenge extension over `GaloisRing2kBinary64`.
#[cfg(feature = "non-prime")]
pub type GaloisRingBinary64CubicExtension<const K: u32> = Ext3<GaloisRing2kBinary64<K>>;

/// Degree-2 challenge extension over `GaloisRing2kBinary128`.
#[cfg(feature = "non-prime")]
pub type GaloisRingBinary128QuadraticExtension<const K: u32> =
    Ext2<GaloisRing2kBinary128<K>, FastGr2kF2p128Beta>;

/// Historical `BinaryTower64QuarticExtension` name for the Hekate degree-4 tower extension over `BinaryTowerField64`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg(feature = "non-prime")]
pub struct BinaryTower64QuarticExtension(Block256);

#[cfg(feature = "non-prime")]
impl BinaryTower64QuarticExtension {
    /// Builds a new extension element.
    pub fn new(
        c0: BinaryTowerField64,
        c1: BinaryTowerField64,
        c2: BinaryTowerField64,
        c3: BinaryTowerField64,
    ) -> Self {
        let lo = Block128::new(c0.into_hekate(), c1.into_hekate());
        let hi = Block128::new(c2.into_hekate(), c3.into_hekate());
        Self(Block256::new(lo, hi))
    }

    /// Returns the constant coefficient.
    pub fn c0(self) -> BinaryTowerField64 {
        let (lo, _) = self.0.split();
        BinaryTowerField64::from_hekate(lo.split().0)
    }

    /// Returns the first-degree coefficient.
    pub fn c1(self) -> BinaryTowerField64 {
        let (lo, _) = self.0.split();
        BinaryTowerField64::from_hekate(lo.split().1)
    }

    /// Returns the second-degree coefficient.
    pub fn c2(self) -> BinaryTowerField64 {
        let (_, hi) = self.0.split();
        BinaryTowerField64::from_hekate(hi.split().0)
    }

    /// Returns the third-degree coefficient.
    pub fn c3(self) -> BinaryTowerField64 {
        let (_, hi) = self.0.split();
        BinaryTowerField64::from_hekate(hi.split().1)
    }

    fn canonical_bytes(self) -> Vec<u8> {
        self.0.to_bytes()
    }

    /// Returns the degree-4 modulus coefficients over `BinaryTowerField64`.
    pub fn tower_modulus_coefficients() -> [BinaryTowerField64; 5] {
        let tau = BinaryTowerField64::from_hekate(Block64::TAU);
        [
            tau.square() * tau,
            tau,
            BinaryTowerField64::one() + tau,
            BinaryTowerField64::zero(),
            BinaryTowerField64::one(),
        ]
    }

    /// Returns the additive identity.
    pub fn zero() -> Self {
        Self::new(
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
        )
    }

    /// Returns the multiplicative identity.
    pub fn one() -> Self {
        Self::new(
            BinaryTowerField64::one(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
        )
    }

    /// Returns the Hekate `Block256` tower indeterminate over `Block128`.
    pub fn generator() -> Self {
        Self::new(
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::one(),
            BinaryTowerField64::zero(),
        )
    }

    /// Squares the element.
    pub fn square(self) -> Self {
        self * self
    }

    /// Returns `true` when the element is zero.
    pub fn is_zero(self) -> bool {
        self.0 == <Block256 as TowerField>::ZERO
    }

    /// Returns the multiplicative inverse when it exists.
    pub fn inverse(self) -> Option<Self> {
        <Self as BfRingElement>::inverse_unit(self)
    }
}

#[cfg(feature = "non-prime")]
impl Add for BinaryTower64QuarticExtension {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

#[expect(
    clippy::suspicious_arithmetic_impl,
    reason = "subtraction equals addition in characteristic two"
)]
#[cfg(feature = "non-prime")]
impl Sub for BinaryTower64QuarticExtension {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + rhs
    }
}

#[cfg(feature = "non-prime")]
impl Neg for BinaryTower64QuarticExtension {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self
    }
}

#[cfg(feature = "non-prime")]
impl Mul for BinaryTower64QuarticExtension {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

#[cfg(feature = "non-prime")]
impl BfRingElement for BinaryTower64QuarticExtension {
    fn zero() -> Self {
        Self::zero()
    }

    fn one() -> Self {
        Self::one()
    }

    fn is_zero(self) -> bool {
        self.is_zero()
    }

    fn inverse_unit(self) -> Option<Self> {
        (!self.is_zero()).then(|| Self(self.0.invert()))
    }
}

#[cfg(feature = "non-prime")]
impl BfEncodedElement for BinaryTower64QuarticExtension {
    const FIXED_MERKLE_WIDTH: usize = 32;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.canonical_bytes()
    }
}

#[cfg(feature = "non-prime")]
impl BfFieldElement for BinaryTower64QuarticExtension {}

#[cfg(feature = "non-prime")]
impl BfBinaryField for BinaryTower64QuarticExtension {
    const DEGREE_OVER_F2: usize = 4 * BinaryTowerField64::DEGREE_OVER_F2;
}

/// Hekate degree-2 tower extension over `BinaryTowerField128`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg(feature = "non-prime")]
pub struct BinaryTower128QuadraticExtension(Block256);

#[cfg(feature = "non-prime")]
impl BinaryTower128QuadraticExtension {
    /// Builds a new extension element.
    pub fn new(c0: BinaryTowerField128, c1: BinaryTowerField128) -> Self {
        Self(Block256::new(c0.into_hekate(), c1.into_hekate()))
    }

    /// Returns the constant coefficient.
    pub fn c0(self) -> BinaryTowerField128 {
        BinaryTowerField128::from_hekate(self.0.split().0)
    }

    /// Returns the `U` coefficient.
    pub fn c1(self) -> BinaryTowerField128 {
        BinaryTowerField128::from_hekate(self.0.split().1)
    }

    fn canonical_bytes(self) -> Vec<u8> {
        self.0.to_bytes()
    }

    /// Returns the degree-2 modulus coefficients over `BinaryTowerField128`.
    pub fn tower_modulus_coefficients() -> [BinaryTowerField128; 3] {
        [
            BinaryTowerField128::from_hekate(<Block128 as TowerField>::EXTENSION_TAU),
            BinaryTowerField128::one(),
            BinaryTowerField128::one(),
        ]
    }

    /// Returns the additive identity.
    pub fn zero() -> Self {
        Self::new(BinaryTowerField128::zero(), BinaryTowerField128::zero())
    }

    /// Returns the multiplicative identity.
    pub fn one() -> Self {
        Self::new(BinaryTowerField128::one(), BinaryTowerField128::zero())
    }

    /// Returns the extension indeterminate `U`.
    pub fn generator() -> Self {
        Self::new(BinaryTowerField128::zero(), BinaryTowerField128::one())
    }

    /// Squares the element.
    pub fn square(self) -> Self {
        self * self
    }

    /// Returns `true` when the element is zero.
    pub fn is_zero(self) -> bool {
        self.0 == <Block256 as TowerField>::ZERO
    }

    /// Returns the multiplicative inverse when it exists.
    pub fn inverse(self) -> Option<Self> {
        <Self as BfRingElement>::inverse_unit(self)
    }
}

#[cfg(feature = "non-prime")]
impl Add for BinaryTower128QuadraticExtension {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

#[expect(
    clippy::suspicious_arithmetic_impl,
    reason = "subtraction equals addition in characteristic two"
)]
#[cfg(feature = "non-prime")]
impl Sub for BinaryTower128QuadraticExtension {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + rhs
    }
}

#[cfg(feature = "non-prime")]
impl Neg for BinaryTower128QuadraticExtension {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self
    }
}

#[cfg(feature = "non-prime")]
impl Mul for BinaryTower128QuadraticExtension {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

#[cfg(feature = "non-prime")]
impl BfRingElement for BinaryTower128QuadraticExtension {
    fn zero() -> Self {
        Self::zero()
    }

    fn one() -> Self {
        Self::one()
    }

    fn is_zero(self) -> bool {
        self.is_zero()
    }

    fn inverse_unit(self) -> Option<Self> {
        (!self.is_zero()).then(|| Self(self.0.invert()))
    }
}

#[cfg(feature = "non-prime")]
impl BfEncodedElement for BinaryTower128QuadraticExtension {
    const FIXED_MERKLE_WIDTH: usize = 32;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.canonical_bytes()
    }
}

#[cfg(feature = "non-prime")]
impl BfFieldElement for BinaryTower128QuadraticExtension {}

#[cfg(feature = "non-prime")]
impl BfBinaryField for BinaryTower128QuadraticExtension {
    const DEGREE_OVER_F2: usize = 2 * BinaryTowerField128::DEGREE_OVER_F2;
}

/// Degree-3 extension over Goldilocks with upstream modulus `U^3 - 2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GoldilocksCubicExtension([GoldilocksField; 3]);

impl GoldilocksCubicExtension {
    /// Builds a new extension element.
    pub fn new(c0: GoldilocksField, c1: GoldilocksField, c2: GoldilocksField) -> Self {
        Self([c0, c1, c2])
    }

    /// Returns the constant coefficient.
    pub fn c0(self) -> GoldilocksField {
        self.0[0]
    }

    /// Returns the `U` coefficient.
    pub fn c1(self) -> GoldilocksField {
        self.0[1]
    }

    /// Returns the `U^2` coefficient.
    pub fn c2(self) -> GoldilocksField {
        self.0[2]
    }

    /// Returns the additive identity.
    pub fn zero() -> Self {
        Self::new(
            GoldilocksField::zero(),
            GoldilocksField::zero(),
            GoldilocksField::zero(),
        )
    }

    /// Returns the multiplicative identity.
    pub fn one() -> Self {
        Self::new(
            GoldilocksField::one(),
            GoldilocksField::zero(),
            GoldilocksField::zero(),
        )
    }

    /// Returns the extension indeterminate `U`.
    pub fn generator() -> Self {
        Self::new(
            GoldilocksField::zero(),
            GoldilocksField::one(),
            GoldilocksField::zero(),
        )
    }

    /// Returns `true` when the element is zero.
    pub fn is_zero(self) -> bool {
        self.0.iter().copied().all(BfRingElement::is_zero)
    }

    /// Returns the multiplicative inverse when it exists.
    pub fn inverse(self) -> Option<Self> {
        <Self as BfRingElement>::inverse_unit(self)
    }
}

impl Add for GoldilocksCubicExtension {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl Sub for GoldilocksCubicExtension {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }
}

impl Neg for GoldilocksCubicExtension {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(self.0.map(Neg::neg))
    }
}

impl Mul for GoldilocksCubicExtension {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let [a, b, c] = self.0;
        let [d, e, f] = rhs.0;
        let ad = a * d;
        let be = b * e;
        let cf = c * f;
        let ae_bd = (a + b) * (d + e) - ad - be;
        let af_cd = (a + c) * (d + f) - ad - cf;
        let bf_ce = (b + c) * (e + f) - be - cf;

        // Reduce the degree-3 and degree-4 terms using U^3 = 2.
        Self::new(ad + bf_ce + bf_ce, ae_bd + cf + cf, af_cd + be)
    }
}

impl BfRingElement for GoldilocksCubicExtension {
    fn zero() -> Self {
        Self::zero()
    }

    fn one() -> Self {
        Self::one()
    }

    fn is_zero(self) -> bool {
        self.is_zero()
    }

    fn inverse_unit(self) -> Option<Self> {
        let [a, b, c] = self.0;
        // Adjugate of multiplication by a + bU + cU² in the power basis.
        let bc = b * c;
        let cc = c.square();
        let u = a.square() - (bc + bc);
        let v = cc + cc - a * b;
        let w = b.square() - a * c;
        let cross = b * w + c * v;
        let inv_norm = (a * u + cross + cross).inverse_unit()?;
        Some(Self::new(u * inv_norm, v * inv_norm, w * inv_norm))
    }
}

impl BfEncodedElement for GoldilocksCubicExtension {
    const FIXED_MERKLE_WIDTH: usize = 3 * GoldilocksField::FIXED_MERKLE_WIDTH;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.ark_canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::FIXED_MERKLE_WIDTH);
        self.append_fixed_merkle_bytes(&mut bytes);
        bytes
    }

    fn append_fixed_merkle_bytes(self, out: &mut Vec<u8>) {
        for coefficient in self.0 {
            coefficient.append_fixed_merkle_bytes(out);
        }
    }
}

impl BfFieldElement for GoldilocksCubicExtension {}

impl ArkCanonicalBytes for GoldilocksCubicExtension {
    fn ark_canonical_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::FIXED_MERKLE_WIDTH);
        for coefficient in self.0 {
            bytes.extend_from_slice(&coefficient.ark_canonical_limb());
        }
        bytes
    }
}

/// Degree-2 extension over Mersenne127 with upstream modulus `U^2 + 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mersenne127QuadraticExtension([Mersenne127Field; 2]);

impl Mersenne127QuadraticExtension {
    /// Builds a new extension element.
    pub fn new(c0: Mersenne127Field, c1: Mersenne127Field) -> Self {
        Self([c0, c1])
    }

    /// Returns the constant coefficient.
    pub fn c0(self) -> Mersenne127Field {
        self.0[0]
    }

    /// Returns the `U` coefficient.
    pub fn c1(self) -> Mersenne127Field {
        self.0[1]
    }

    /// Returns the additive identity.
    pub fn zero() -> Self {
        Self::new(Mersenne127Field::zero(), Mersenne127Field::zero())
    }

    /// Returns the multiplicative identity.
    pub fn one() -> Self {
        Self::new(Mersenne127Field::one(), Mersenne127Field::zero())
    }

    /// Returns the extension indeterminate `U`.
    pub fn generator() -> Self {
        Self::new(Mersenne127Field::zero(), Mersenne127Field::one())
    }

    /// Returns `true` when the element is zero.
    pub fn is_zero(self) -> bool {
        self.0.iter().copied().all(BfRingElement::is_zero)
    }

    /// Returns the multiplicative inverse when it exists.
    pub fn inverse(self) -> Option<Self> {
        <Self as BfRingElement>::inverse_unit(self)
    }
}

impl Add for Mersenne127QuadraticExtension {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl Sub for Mersenne127QuadraticExtension {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }
}

impl Neg for Mersenne127QuadraticExtension {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(self.0.map(Neg::neg))
    }
}

impl Mul for Mersenne127QuadraticExtension {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let [a, b] = self.0;
        let [c, d] = rhs.0;
        // Karatsuba in the same U^2 = -1 basis as upstream.
        let ac = a * c;
        let bd = b * d;
        Self::new(ac - bd, (a + b) * (c + d) - ac - bd)
    }
}

impl BfRingElement for Mersenne127QuadraticExtension {
    fn zero() -> Self {
        Self::zero()
    }

    fn one() -> Self {
        Self::one()
    }

    fn is_zero(self) -> bool {
        self.is_zero()
    }

    fn inverse_unit(self) -> Option<Self> {
        let [a, b] = self.0;
        let inv_norm = (a.square() + b.square()).inverse_unit()?;
        Some(Self::new(a * inv_norm, -b * inv_norm))
    }
}

impl BfEncodedElement for Mersenne127QuadraticExtension {
    const FIXED_MERKLE_WIDTH: usize = 2 * Mersenne127Field::FIXED_MERKLE_WIDTH;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.ark_canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.ark_canonical_bytes()
    }

    fn append_fixed_merkle_bytes(self, out: &mut Vec<u8>) {
        // Upstream Ark encodes little-endian coefficients in basis order.
        for coefficient in self.0 {
            coefficient.append_fixed_merkle_bytes(out);
        }
    }
}

impl BfFieldElement for Mersenne127QuadraticExtension {}

impl ArkCanonicalBytes for Mersenne127QuadraticExtension {
    fn ark_canonical_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::FIXED_MERKLE_WIDTH);
        self.append_fixed_merkle_bytes(&mut bytes);
        bytes
    }
}

#[cfg(all(test, feature = "non-prime"))]
mod tests {
    use super::solve_linear_system_3;
    use crate::galois_ring::{GaloisRing2k, GaloisRing2kConfig};

    enum X2PlusXPlusOne {}

    impl GaloisRing2kConfig for X2PlusXPlusOne {
        fn lower_coefficient(index: usize) -> u64 {
            match index {
                0 | 1 => 1,
                _ => 0,
            }
        }
    }

    type Gr4_2 = GaloisRing2k<X2PlusXPlusOne, 2, 2>;

    #[test]
    fn linear_solver_should_skip_nonunit_pivots_over_galois_rings() {
        let zero = Gr4_2::zero();
        let one = Gr4_2::one();
        let two = Gr4_2::from_coefficients([2, 0]);
        let expected_y = one - two;

        let solution = solve_linear_system_3([
            [two, one, zero, one],
            [one, zero, zero, one],
            [zero, zero, one, one],
        ])
        .expect("unit pivot exists below the nonunit entry");

        assert_eq!(solution, [one, expected_y, one]);
    }
}
