//! Reference Galois-ring arithmetic backed by `feanor-math`.
//!
//! This module is a correctness oracle for `GR(2^k, r)` experiments. It is
//! intentionally gated behind `reference-gr-feanor` because `feanor-math`
//! currently requires a nightly-capable compiler configuration.

use core::fmt;
use std::error::Error;

use feanor_math::divisibility::DivisibilityRingStore;
use feanor_math::ring::{El, RingExtensionStore, RingStore};
use feanor_math::rings::extension::extension_impl::FreeAlgebraImpl;
use feanor_math::rings::extension::FreeAlgebraStore;
use feanor_math::rings::zn::zn_64::{Zn, ZnEl};
use feanor_math::rings::zn::{ZnRing, ZnRingStore};
use feanor_math::seq::VectorFn;

type FeanorGrRing = FreeAlgebraImpl<Zn, Vec<ZnEl>>;
type FeanorGrEl = El<FeanorGrRing>;

/// Errors raised while constructing a reference `GR(2^k, r)` context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReferenceGrError {
    /// The coefficient modulus is outside the current `zn_64` reference range.
    UnsupportedTwoPower { k: u32 },
    /// A monic polynomial of positive degree is required.
    InvalidModulusPolynomial,
    /// The defining polynomial must be monic modulo `2^k`.
    NonMonicModulusPolynomial,
    /// The defining polynomial must remain irreducible modulo 2.
    ReducibleModuloTwo,
    /// Element constructors require exactly `r` canonical coefficients.
    WrongCoefficientCount { expected: usize, actual: usize },
}

impl fmt::Display for ReferenceGrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTwoPower { k } => write!(
                f,
                "unsupported 2-power modulus: k={k}; feanor zn_64 reference backend supports k <= 58"
            ),
            Self::InvalidModulusPolynomial => {
                write!(f, "modulus polynomial must be a non-constant monic polynomial")
            }
            Self::NonMonicModulusPolynomial => {
                write!(f, "modulus polynomial leading coefficient must be 1 modulo 2^k")
            }
            Self::ReducibleModuloTwo => {
                write!(f, "modulus polynomial must be irreducible modulo 2")
            }
            Self::WrongCoefficientCount { expected, actual } => write!(
                f,
                "wrong coefficient count: expected {expected}, got {actual}"
            ),
        }
    }
}

impl Error for ReferenceGrError {}

/// Reference context for `GR(2^k, r) = (Z / 2^k Z)[X] / (F)`.
#[derive(Debug, Clone)]
pub struct ReferenceGaloisRing {
    k: u32,
    modulus: u64,
    modulus_polynomial: Vec<u64>,
    ring: FeanorGrRing,
}

/// Element of a [`ReferenceGaloisRing`].
#[derive(Debug)]
pub struct ReferenceGaloisRingElement {
    inner: FeanorGrEl,
}

impl ReferenceGaloisRing {
    /// Constructs `GR(2^k, r)` from a monic defining polynomial in ascending
    /// coefficient order.
    ///
    /// For example, `x^2 + x + 1` is represented as `[1, 1, 1]`.
    pub fn new_2k(k: u32, modulus_polynomial: &[u64]) -> Result<Self, ReferenceGrError> {
        if !(1..=58).contains(&k) {
            return Err(ReferenceGrError::UnsupportedTwoPower { k });
        }
        if modulus_polynomial.len() < 2 {
            return Err(ReferenceGrError::InvalidModulusPolynomial);
        }

        let modulus = 1_u64 << k;
        let degree = modulus_polynomial.len() - 1;
        if modulus_polynomial[degree] % modulus != 1 {
            return Err(ReferenceGrError::NonMonicModulusPolynomial);
        }
        if !is_irreducible_mod_two(modulus_polynomial) {
            return Err(ReferenceGrError::ReducibleModuloTwo);
        }

        let base_ring = Zn::new(modulus);
        let overflow = modulus_polynomial[..degree]
            .iter()
            .map(|&coefficient| {
                let reduced = coefficient % modulus;
                let negated = if reduced == 0 { 0 } else { modulus - reduced };
                base_ring
                    .get_ring()
                    .from_int_promise_reduced(negated as i64)
            })
            .collect::<Vec<_>>();
        let ring = FreeAlgebraImpl::new(base_ring, degree, overflow);

        Ok(Self {
            k,
            modulus,
            modulus_polynomial: modulus_polynomial
                .iter()
                .map(|coefficient| coefficient % modulus)
                .collect(),
            ring,
        })
    }

    /// Returns the nilpotence exponent `k` of the coefficient modulus `2^k`.
    pub const fn k(&self) -> u32 {
        self.k
    }

    /// Returns the extension degree `r`.
    pub fn degree(&self) -> usize {
        self.modulus_polynomial.len() - 1
    }

    /// Returns the coefficient modulus `2^k`.
    pub const fn modulus(&self) -> u64 {
        self.modulus
    }

    /// Returns the defining polynomial in ascending coefficient order.
    pub fn modulus_polynomial(&self) -> &[u64] {
        &self.modulus_polynomial
    }

    /// Returns the additive identity.
    pub fn zero(&self) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.zero(),
        }
    }

    /// Returns the multiplicative identity.
    pub fn one(&self) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.one(),
        }
    }

    /// Returns the image of the canonical generator `X`.
    pub fn generator(&self) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.canonical_gen(),
        }
    }

    /// Builds an element from canonical coefficients in ascending basis order.
    pub fn from_coefficients(
        &self,
        coefficients: &[u64],
    ) -> Result<ReferenceGaloisRingElement, ReferenceGrError> {
        if coefficients.len() != self.degree() {
            return Err(ReferenceGrError::WrongCoefficientCount {
                expected: self.degree(),
                actual: coefficients.len(),
            });
        }

        let base_ring = self.ring.base_ring();
        Ok(ReferenceGaloisRingElement {
            inner: self
                .ring
                .from_canonical_basis(coefficients.iter().map(|coefficient| {
                    base_ring
                        .get_ring()
                        .from_int_promise_reduced((coefficient % self.modulus) as i64)
                })),
        })
    }

    /// Samples an element by independently reducing each little-endian
    /// coefficient byte string modulo `2^k`.
    pub fn sample_from_le_coefficients(
        &self,
        coefficient_bytes: &[&[u8]],
    ) -> Result<ReferenceGaloisRingElement, ReferenceGrError> {
        let coefficients = coefficient_bytes
            .iter()
            .map(|bytes| {
                bytes
                    .iter()
                    .take(8)
                    .enumerate()
                    .fold(0_u64, |acc, (index, byte)| {
                        acc | (u64::from(*byte) << (8 * index))
                    })
                    % self.modulus
            })
            .collect::<Vec<_>>();
        self.from_coefficients(&coefficients)
    }

    /// Adds two elements in this reference context.
    pub fn add(
        &self,
        lhs: &ReferenceGaloisRingElement,
        rhs: &ReferenceGaloisRingElement,
    ) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.add_ref(&lhs.inner, &rhs.inner),
        }
    }

    /// Subtracts two elements in this reference context.
    pub fn sub(
        &self,
        lhs: &ReferenceGaloisRingElement,
        rhs: &ReferenceGaloisRingElement,
    ) -> ReferenceGaloisRingElement {
        self.add(lhs, &self.neg(rhs))
    }

    /// Multiplies two elements in this reference context.
    pub fn mul(
        &self,
        lhs: &ReferenceGaloisRingElement,
        rhs: &ReferenceGaloisRingElement,
    ) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.mul_ref(&lhs.inner, &rhs.inner),
        }
    }

    /// Negates an element in this reference context.
    pub fn neg(&self, value: &ReferenceGaloisRingElement) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.negate(self.ring.clone_el(&value.inner)),
        }
    }

    /// Returns `base^exponent`.
    pub fn pow(
        &self,
        base: &ReferenceGaloisRingElement,
        exponent: usize,
    ) -> ReferenceGaloisRingElement {
        ReferenceGaloisRingElement {
            inner: self.ring.pow(self.ring.clone_el(&base.inner), exponent),
        }
    }

    /// Returns the inverse of a unit, or `None` for a non-unit.
    pub fn inverse(
        &self,
        value: &ReferenceGaloisRingElement,
    ) -> Option<ReferenceGaloisRingElement> {
        self.ring
            .invert(&value.inner)
            .map(|inner| ReferenceGaloisRingElement { inner })
    }

    /// Returns `true` exactly when `value` is a unit.
    pub fn is_unit(&self, value: &ReferenceGaloisRingElement) -> bool {
        self.ring.is_unit(&value.inner)
    }

    /// Returns `true` when the element is zero.
    pub fn is_zero(&self, value: &ReferenceGaloisRingElement) -> bool {
        self.ring.is_zero(&value.inner)
    }

    /// Compares two elements in this reference context.
    pub fn eq(&self, lhs: &ReferenceGaloisRingElement, rhs: &ReferenceGaloisRingElement) -> bool {
        self.ring.eq_el(&lhs.inner, &rhs.inner)
    }

    /// Returns canonical coefficients in ascending basis order.
    pub fn coefficients(&self, value: &ReferenceGaloisRingElement) -> Vec<u64> {
        let coefficients = self.ring.wrt_canonical_basis(&value.inner);
        (0..self.degree())
            .map(|index| {
                self.ring
                    .base_ring()
                    .smallest_positive_lift(coefficients.at(index)) as u64
            })
            .collect()
    }

    /// Returns `true` iff at least one coefficient is odd.
    ///
    /// In an unramified `GR(2^k, r)`, this is equivalent to the element being a unit.
    pub fn has_nonzero_residue_mod_two(&self, value: &ReferenceGaloisRingElement) -> bool {
        self.coefficients(value)
            .into_iter()
            .any(|coefficient| (coefficient & 1) != 0)
    }
}

fn is_irreducible_mod_two(coefficients: &[u64]) -> bool {
    let degree = coefficients.len() - 1;
    if degree == 0 || (coefficients[degree] & 1) == 0 {
        return false;
    }

    let modulus = trim_mod_two(
        coefficients
            .iter()
            .map(|coefficient| (coefficient & 1) as u8)
            .collect(),
    );
    if modulus.first().copied().unwrap_or_default() == 0 {
        return false;
    }

    let x = vec![0, 1];
    let mut power = x.clone();
    for _ in 0..(degree / 2) {
        power = poly_square_mod_two(&power, &modulus);
        let gcd = poly_gcd_mod_two(poly_add_mod_two(&power, &x), modulus.clone());
        if gcd != vec![1] {
            return false;
        }
    }

    power = x.clone();
    for _ in 0..degree {
        power = poly_square_mod_two(&power, &modulus);
    }
    power == x
}

fn poly_square_mod_two(poly: &[u8], modulus: &[u8]) -> Vec<u8> {
    let mut squared = vec![0; poly.len().saturating_mul(2).saturating_sub(1)];
    for (index, coefficient) in poly.iter().enumerate() {
        if coefficient & 1 != 0 {
            squared[2 * index] ^= 1;
        }
    }
    poly_rem_mod_two(squared, modulus)
}

fn poly_add_mod_two(lhs: &[u8], rhs: &[u8]) -> Vec<u8> {
    let len = lhs.len().max(rhs.len());
    let mut sum = vec![0; len];
    for (index, coefficient) in sum.iter_mut().enumerate() {
        *coefficient = lhs.get(index).copied().unwrap_or_default()
            ^ rhs.get(index).copied().unwrap_or_default();
    }
    trim_mod_two(sum)
}

fn poly_rem_mod_two(mut value: Vec<u8>, modulus: &[u8]) -> Vec<u8> {
    let modulus_degree = poly_degree(modulus).expect("modulus must be nonzero");
    while let Some(value_degree) = poly_degree(&value) {
        if value_degree < modulus_degree {
            break;
        }
        let shift = value_degree - modulus_degree;
        for (index, coefficient) in modulus.iter().enumerate() {
            value[index + shift] ^= coefficient & 1;
        }
        value = trim_mod_two(value);
    }
    trim_mod_two(value)
}

fn poly_gcd_mod_two(mut lhs: Vec<u8>, mut rhs: Vec<u8>) -> Vec<u8> {
    lhs = trim_mod_two(lhs);
    rhs = trim_mod_two(rhs);
    while !rhs.is_empty() {
        let remainder = poly_rem_mod_two(lhs, &rhs);
        lhs = rhs;
        rhs = remainder;
    }
    lhs
}

fn poly_degree(poly: &[u8]) -> Option<usize> {
    poly.iter().rposition(|coefficient| coefficient & 1 != 0)
}

fn trim_mod_two(mut poly: Vec<u8>) -> Vec<u8> {
    while poly.last().is_some_and(|coefficient| coefficient & 1 == 0) {
        poly.pop();
    }
    poly
}
