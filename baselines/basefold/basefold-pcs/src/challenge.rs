//! Extension-challenge helpers for the compact Phase 4 path.

use basefold_field::encoding::{append_u64_be, transcript_bytes};
#[cfg(feature = "non-prime")]
use basefold_field::galois_ring::{
    Binary128AesPolynomialLift, Binary162PolynomialLift, Binary64PolynomialLift,
    LEGACY_BINARY128_BETA_TRACE_1,
};
use basefold_field::traits::{BfElement, BfEncodedElement, BfRingElement};
#[cfg(feature = "non-prime")]
use basefold_field::{
    BinaryTower128QuadraticExtension, BinaryTower64QuarticExtension, BinaryTowerField128,
    BinaryTowerField64, GaloisRing2k, GaloisRingBinary128QuadraticExtension,
    GaloisRingBinary64CubicExtension,
};
use basefold_field::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
};

use crate::error::BaseFoldPcsError;
use crate::proof::ExtensionQuadraticPoly;
use crate::transcript::{
    serialize_field_element, HashTranscript, TranscriptByteOrder, TranscriptFieldElement,
};

/// Fixed challenge-extension contract for the current field targets.
pub trait ExtensionChallengeField<F: BfElement>: BfElement {
    /// Degree of the outer challenge extension over the base field.
    const EXTENSION_DEGREE: usize;

    /// Lifts one base-field element into the challenge extension.
    fn lift_base(value: F) -> Self;

    /// Multiplies this extension element by one base-field scalar.
    #[inline]
    fn mul_base(self, scalar: F) -> Self {
        self * Self::lift_base(scalar)
    }

    /// Builds an extension element from its base-field coefficients.
    fn from_base_coefficients(coefficients: &[F]) -> Option<Self>;

    /// Returns the canonical base-field coefficients in ascending degree order.
    fn base_coefficients(self) -> Vec<F>;

    /// Returns the defining extension polynomial coefficients in ascending degree order.
    fn modulus_coefficients() -> Vec<F>;

    /// Serializes this extension element for transcript absorption.
    fn extension_transcript_bytes(self) -> Vec<u8> {
        serialize_extension_element_from_base_coefficients::<F, Self>(self)
    }

    /// Serializes this extension element for Merkle leaf hashing.
    fn extension_merkle_bytes(self) -> Vec<u8> {
        serialize_extension_element_from_base_coefficients::<F, Self>(self)
    }

    /// Appends the extension leaf encoding to a caller-owned Merkle scratch buffer.
    fn append_extension_merkle_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.extension_merkle_bytes());
    }
}

#[cfg(feature = "non-prime")]
impl ExtensionChallengeField<BinaryTowerField64> for BinaryTower64QuarticExtension {
    const EXTENSION_DEGREE: usize = 4;

    fn lift_base(value: BinaryTowerField64) -> Self {
        Self::new(
            value,
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::zero(),
        )
    }

    #[inline]
    fn mul_base(self, scalar: BinaryTowerField64) -> Self {
        Self::new(
            self.c0() * scalar,
            self.c1() * scalar,
            self.c2() * scalar,
            self.c3() * scalar,
        )
    }

    fn from_base_coefficients(coefficients: &[BinaryTowerField64]) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE).then(|| {
            Self::new(
                coefficients[0],
                coefficients[1],
                coefficients[2],
                coefficients[3],
            )
        })
    }

    fn base_coefficients(self) -> Vec<BinaryTowerField64> {
        vec![self.c0(), self.c1(), self.c2(), self.c3()]
    }

    fn modulus_coefficients() -> Vec<BinaryTowerField64> {
        BinaryTower64QuarticExtension::tower_modulus_coefficients().to_vec()
    }

    fn extension_transcript_bytes(self) -> Vec<u8> {
        transcript_bytes(self)
    }

    fn extension_merkle_bytes(self) -> Vec<u8> {
        self.fixed_merkle_bytes()
    }
}

#[cfg(feature = "non-prime")]
impl<const K: u32> ExtensionChallengeField<GaloisRing2k<Binary64PolynomialLift, K, 64>>
    for GaloisRingBinary64CubicExtension<K>
{
    const EXTENSION_DEGREE: usize = 3;

    fn lift_base(value: GaloisRing2k<Binary64PolynomialLift, K, 64>) -> Self {
        Self::new(
            value,
            GaloisRing2k::<Binary64PolynomialLift, K, 64>::zero(),
            GaloisRing2k::<Binary64PolynomialLift, K, 64>::zero(),
        )
    }

    #[inline]
    fn mul_base(self, scalar: GaloisRing2k<Binary64PolynomialLift, K, 64>) -> Self {
        Self::new(self.c0 * scalar, self.c1 * scalar, self.c2 * scalar)
    }

    fn from_base_coefficients(
        coefficients: &[GaloisRing2k<Binary64PolynomialLift, K, 64>],
    ) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE)
            .then(|| Self::new(coefficients[0], coefficients[1], coefficients[2]))
    }

    fn base_coefficients(self) -> Vec<GaloisRing2k<Binary64PolynomialLift, K, 64>> {
        vec![self.c0, self.c1, self.c2]
    }

    fn modulus_coefficients() -> Vec<GaloisRing2k<Binary64PolynomialLift, K, 64>> {
        vec![
            GaloisRing2k::<Binary64PolynomialLift, K, 64>::one(),
            GaloisRing2k::<Binary64PolynomialLift, K, 64>::one(),
            GaloisRing2k::<Binary64PolynomialLift, K, 64>::zero(),
            GaloisRing2k::<Binary64PolynomialLift, K, 64>::one(),
        ]
    }
}

#[cfg(feature = "non-prime")]
impl ExtensionChallengeField<BinaryTowerField128> for BinaryTower128QuadraticExtension {
    const EXTENSION_DEGREE: usize = 2;

    fn lift_base(value: BinaryTowerField128) -> Self {
        Self::new(value, BinaryTowerField128::zero())
    }

    #[inline]
    fn mul_base(self, scalar: BinaryTowerField128) -> Self {
        Self::new(self.c0() * scalar, self.c1() * scalar)
    }

    fn from_base_coefficients(coefficients: &[BinaryTowerField128]) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE)
            .then(|| Self::new(coefficients[0], coefficients[1]))
    }

    fn base_coefficients(self) -> Vec<BinaryTowerField128> {
        vec![self.c0(), self.c1()]
    }

    fn modulus_coefficients() -> Vec<BinaryTowerField128> {
        BinaryTower128QuadraticExtension::tower_modulus_coefficients().to_vec()
    }

    fn extension_transcript_bytes(self) -> Vec<u8> {
        transcript_bytes(self)
    }

    fn extension_merkle_bytes(self) -> Vec<u8> {
        self.fixed_merkle_bytes()
    }
}

#[cfg(feature = "non-prime")]
impl<const K: u32> ExtensionChallengeField<GaloisRing2k<Binary128AesPolynomialLift, K, 128>>
    for GaloisRingBinary128QuadraticExtension<K>
{
    const EXTENSION_DEGREE: usize = 2;

    fn lift_base(value: GaloisRing2k<Binary128AesPolynomialLift, K, 128>) -> Self {
        Self::new(
            value,
            GaloisRing2k::<Binary128AesPolynomialLift, K, 128>::zero(),
        )
    }

    #[inline]
    fn mul_base(self, scalar: GaloisRing2k<Binary128AesPolynomialLift, K, 128>) -> Self {
        Self::new(self.c0 * scalar, self.c1 * scalar)
    }

    fn from_base_coefficients(
        coefficients: &[GaloisRing2k<Binary128AesPolynomialLift, K, 128>],
    ) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE)
            .then(|| Self::new(coefficients[0], coefficients[1]))
    }

    fn base_coefficients(self) -> Vec<GaloisRing2k<Binary128AesPolynomialLift, K, 128>> {
        vec![self.c0, self.c1]
    }

    fn modulus_coefficients() -> Vec<GaloisRing2k<Binary128AesPolynomialLift, K, 128>> {
        vec![
            base_f2p128_beta::<K>(),
            GaloisRing2k::<Binary128AesPolynomialLift, K, 128>::one(),
            GaloisRing2k::<Binary128AesPolynomialLift, K, 128>::one(),
        ]
    }
}

#[cfg(feature = "non-prime")]
impl<const K: u32> ExtensionChallengeField<GaloisRing2k<Binary162PolynomialLift, K, 162>>
    for GaloisRing2k<Binary162PolynomialLift, K, 162>
{
    const EXTENSION_DEGREE: usize = 1;

    fn lift_base(value: GaloisRing2k<Binary162PolynomialLift, K, 162>) -> Self {
        value
    }

    #[inline]
    fn mul_base(self, scalar: GaloisRing2k<Binary162PolynomialLift, K, 162>) -> Self {
        self * scalar
    }

    fn from_base_coefficients(
        coefficients: &[GaloisRing2k<Binary162PolynomialLift, K, 162>],
    ) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE).then(|| coefficients[0])
    }

    fn base_coefficients(self) -> Vec<GaloisRing2k<Binary162PolynomialLift, K, 162>> {
        vec![self]
    }

    fn modulus_coefficients() -> Vec<GaloisRing2k<Binary162PolynomialLift, K, 162>> {
        vec![
            GaloisRing2k::<Binary162PolynomialLift, K, 162>::zero(),
            GaloisRing2k::<Binary162PolynomialLift, K, 162>::one(),
        ]
    }
}

#[cfg(feature = "non-prime")]
fn base_f2p128_beta<const K: u32>() -> GaloisRing2k<Binary128AesPolynomialLift, K, 128> {
    let mut coefficients = [0; 128];
    for (index, coefficient) in coefficients.iter_mut().enumerate() {
        *coefficient = ((LEGACY_BINARY128_BETA_TRACE_1 >> index) & 1) as u64;
    }
    GaloisRing2k::<Binary128AesPolynomialLift, K, 128>::from_coefficients(coefficients)
}

impl ExtensionChallengeField<GoldilocksField> for GoldilocksCubicExtension {
    const EXTENSION_DEGREE: usize = 3;

    fn lift_base(value: GoldilocksField) -> Self {
        Self::new(value, GoldilocksField::zero(), GoldilocksField::zero())
    }

    #[inline]
    fn mul_base(self, scalar: GoldilocksField) -> Self {
        Self::new(self.c0() * scalar, self.c1() * scalar, self.c2() * scalar)
    }

    fn from_base_coefficients(coefficients: &[GoldilocksField]) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE)
            .then(|| Self::new(coefficients[0], coefficients[1], coefficients[2]))
    }

    fn base_coefficients(self) -> Vec<GoldilocksField> {
        vec![self.c0(), self.c1(), self.c2()]
    }

    fn modulus_coefficients() -> Vec<GoldilocksField> {
        vec![
            -GoldilocksField::from(2_u64),
            GoldilocksField::zero(),
            GoldilocksField::zero(),
            GoldilocksField::one(),
        ]
    }

    fn extension_transcript_bytes(self) -> Vec<u8> {
        transcript_bytes(self)
    }

    fn extension_merkle_bytes(self) -> Vec<u8> {
        self.fixed_merkle_bytes()
    }

    fn append_extension_merkle_bytes(self, out: &mut Vec<u8>) {
        self.append_fixed_merkle_bytes(out);
    }
}

impl ExtensionChallengeField<Mersenne127Field> for Mersenne127QuadraticExtension {
    const EXTENSION_DEGREE: usize = 2;

    fn lift_base(value: Mersenne127Field) -> Self {
        Self::new(value, Mersenne127Field::zero())
    }

    #[inline]
    fn mul_base(self, scalar: Mersenne127Field) -> Self {
        Self::new(self.c0() * scalar, self.c1() * scalar)
    }

    fn from_base_coefficients(coefficients: &[Mersenne127Field]) -> Option<Self> {
        (coefficients.len() == Self::EXTENSION_DEGREE)
            .then(|| Self::new(coefficients[0], coefficients[1]))
    }

    fn base_coefficients(self) -> Vec<Mersenne127Field> {
        vec![self.c0(), self.c1()]
    }

    fn modulus_coefficients() -> Vec<Mersenne127Field> {
        vec![
            Mersenne127Field::one(),
            Mersenne127Field::zero(),
            Mersenne127Field::one(),
        ]
    }

    fn extension_transcript_bytes(self) -> Vec<u8> {
        transcript_bytes(self)
    }

    fn extension_merkle_bytes(self) -> Vec<u8> {
        self.fixed_merkle_bytes()
    }

    fn append_extension_merkle_bytes(self, out: &mut Vec<u8>) {
        self.append_fixed_merkle_bytes(out);
    }
}

/// Serializes the fixed extension polynomial under the transcript rules.
pub fn serialize_extension_polynomial<F, E>() -> Vec<u8>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let coefficients = E::modulus_coefficients();
    let mut out = Vec::new();
    append_u64_be(&mut out, coefficients.len() as u64);
    for coefficient in coefficients {
        let bytes = serialize_field_element(coefficient, TranscriptByteOrder::BigEndian);
        append_u64_be(&mut out, bytes.len() as u64);
        out.extend_from_slice(&bytes);
    }
    out
}

/// Absorbs the compact extension-challenge config bytes.
pub fn absorb_extension_challenge_config<F, E>(transcript: &mut HashTranscript)
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    transcript.absorb_bytes(&[1]);
    transcript.absorb_bytes(&serialize_extension_polynomial::<F, E>());
}

/// Absorbs the base-challenge config marker into the transcript.
pub fn absorb_base_challenge_config(transcript: &mut HashTranscript) {
    transcript.absorb_bytes(&[0]);
}

/// Serializes an extension element for transcript absorption.
pub fn serialize_extension_element<F, E>(value: E) -> Vec<u8>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    value.extension_transcript_bytes()
}

fn serialize_extension_element_from_base_coefficients<F, E>(value: E) -> Vec<u8>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let coefficients = value.base_coefficients();
    let mut out = Vec::new();
    append_u64_be(&mut out, coefficients.len() as u64);
    for coefficient in coefficients {
        let bytes = serialize_field_element(coefficient, TranscriptByteOrder::BigEndian);
        out.extend_from_slice(&bytes);
    }
    out
}

/// Absorbs one extension-field element into the transcript.
pub fn absorb_extension_element<F, E>(transcript: &mut HashTranscript, value: E)
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    transcript.absorb_bytes(&serialize_extension_element::<F, E>(value));
}

/// Absorbs a degree-2 extension polynomial coefficient-by-coefficient.
pub fn absorb_extension_quadratic_poly<F, E>(
    transcript: &mut HashTranscript,
    polynomial: &ExtensionQuadraticPoly<E>,
) where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    absorb_extension_element::<F, E>(transcript, polynomial.a0);
    absorb_extension_element::<F, E>(transcript, polynomial.a1);
    absorb_extension_element::<F, E>(transcript, polynomial.a2);
}

/// Samples one extension challenge from the transcript by sampling base coefficients.
pub fn sample_extension_challenge<F, E>(
    transcript: &HashTranscript,
    label: &str,
) -> Result<E, BaseFoldPcsError>
where
    F: TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let coefficients = (0..E::EXTENSION_DEGREE)
        .map(|index| transcript.challenge_field_element::<F>(&format!("ext/{label}/coeff/{index}")))
        .collect::<Vec<_>>();
    E::from_base_coefficients(&coefficients).ok_or(BaseFoldPcsError::InvalidExtensionCoefficients {
        expected: E::EXTENSION_DEGREE,
        actual: coefficients.len(),
    })
}

/// Lifts a base-field slice into the fixed extension type.
pub fn lift_base_slice<F, E>(values: &[F]) -> Vec<E>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    values.iter().copied().map(E::lift_base).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mul_base_matches_lifted_multiplication<F, E>(value: E, scalar: F)
    where
        F: BfElement,
        E: ExtensionChallengeField<F>,
    {
        assert_eq!(value.mul_base(scalar), value * E::lift_base(scalar));
    }

    #[test]
    fn mul_base_should_match_lifted_multiplication() {
        #[cfg(feature = "non-prime")]
        assert_mul_base_matches_lifted_multiplication::<
            BinaryTowerField64,
            BinaryTower64QuarticExtension,
        >(
            BinaryTower64QuarticExtension::new(
                BinaryTowerField64::from_raw(5),
                BinaryTowerField64::from_raw(7),
                BinaryTowerField64::from_raw(11),
                BinaryTowerField64::from_raw(13),
            ),
            BinaryTowerField64::from_raw(13),
        );
        #[cfg(feature = "non-prime")]
        assert_mul_base_matches_lifted_multiplication::<
            BinaryTowerField128,
            BinaryTower128QuadraticExtension,
        >(
            BinaryTower128QuadraticExtension::new(
                BinaryTowerField128::from_raw(5),
                BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
            ),
            BinaryTowerField128::from_raw(13),
        );
        assert_mul_base_matches_lifted_multiplication::<GoldilocksField, GoldilocksCubicExtension>(
            GoldilocksCubicExtension::new(
                GoldilocksField::from(5_u64),
                GoldilocksField::from(7_u64),
                GoldilocksField::from(11_u64),
            ),
            GoldilocksField::from(13_u64),
        );
        assert_mul_base_matches_lifted_multiplication::<
            Mersenne127Field,
            Mersenne127QuadraticExtension,
        >(
            Mersenne127QuadraticExtension::new(
                Mersenne127Field::from(5_u64),
                Mersenne127Field::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321_u128),
            ),
            Mersenne127Field::from(13_u64),
        );
        #[cfg(feature = "non-prime")]
        {
            let mut coefficients = [0; 162];
            coefficients[0] = 7;
            coefficients[1] = 11;
            let gr162_value =
                GaloisRing2k::<Binary162PolynomialLift, 16, 162>::from_coefficients(coefficients);
            assert_mul_base_matches_lifted_multiplication::<
                GaloisRing2k<Binary162PolynomialLift, 16, 162>,
                GaloisRing2k<Binary162PolynomialLift, 16, 162>,
            >(
                gr162_value,
                GaloisRing2k::<Binary162PolynomialLift, 16, 162>::generator(),
            );
        }
    }

    #[cfg(feature = "non-prime")]
    #[test]
    fn gr162_identity_challenge_should_roundtrip_one_base_coefficient() {
        type F = GaloisRing2k<Binary162PolynomialLift, 16, 162>;

        let value = F::generator() + F::one();
        assert_eq!(<F as ExtensionChallengeField<F>>::EXTENSION_DEGREE, 1);
        assert_eq!(<F as ExtensionChallengeField<F>>::lift_base(value), value);
        assert_eq!(
            <F as ExtensionChallengeField<F>>::from_base_coefficients(&[value]),
            Some(value)
        );
        assert_eq!(
            <F as ExtensionChallengeField<F>>::base_coefficients(value),
            vec![value]
        );
    }

    #[cfg(feature = "non-prime")]
    #[test]
    fn base_challenge_config_should_not_absorb_extension_modulus_config() {
        type F = GaloisRing2k<Binary162PolynomialLift, 16, 162>;

        let untouched = HashTranscript::new(crate::transcript::HashTranscriptConfig::default());
        let mut base_mode = untouched.clone();
        absorb_base_challenge_config(&mut base_mode);
        let mut extension_mode = untouched.clone();
        absorb_extension_challenge_config::<F, F>(&mut extension_mode);

        assert_ne!(base_mode.state(), untouched.state());
        assert_ne!(base_mode.state(), extension_mode.state());
    }
}
