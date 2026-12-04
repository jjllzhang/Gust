//! Helpers for byte-level encodings and ark canonical serialization adapters.

use ark_serialize::{CanonicalSerialize, Compress};

use crate::traits::BfElement;

/// Appends a big-endian `u64`.
pub fn append_u64_be(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_be_bytes());
}

/// Builds fixed-width bytes for Merkle hashing from coefficient bytes.
pub fn encode_fixed_merkle(coefficients: &[Vec<u8>], coeff_width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(coefficients.len() * coeff_width);
    for coefficient in coefficients {
        let start = coeff_width.saturating_sub(coefficient.len());
        out.resize(out.len() + start, 0);
        out.extend_from_slice(coefficient);
    }
    out
}

/// Builds transcript bytes from coefficient bytes.
pub fn encode_transcript(coefficients: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    append_u64_be(&mut out, coefficients.len() as u64);
    for coefficient in coefficients {
        append_u64_be(&mut out, coefficient.len() as u64);
        out.extend_from_slice(coefficient);
    }
    out
}

/// Serializes any current BaseFold field element for transcript absorption.
pub fn transcript_bytes<F: BfElement>(value: F) -> Vec<u8> {
    encode_transcript(&value.transcript_coefficients())
}

/// Serializes any current BaseFold field element for fixed-width Merkle hashing.
pub fn fixed_merkle_bytes<F: BfElement>(value: F) -> Vec<u8> {
    value.fixed_merkle_bytes()
}

/// Adapter for wrappers using the upstream ark-compatible encoding.
pub trait ArkCanonicalBytes {
    /// Returns the upstream ark canonical uncompressed bytes used by the
    /// prime-field transcript. The Goldilocks Merkle payload is separate.
    fn ark_canonical_bytes(&self) -> Vec<u8>;
}

/// Serializes an ark-backed value with uncompressed canonical serialization.
pub fn canonical_uncompressed_bytes<T: CanonicalSerialize>(value: &T) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(value.serialized_size(Compress::No));
    value
        .serialize_uncompressed(&mut bytes)
        .expect("canonical serialization to Vec should not fail");
    bytes
}

#[cfg(test)]
mod tests {
    use super::{append_u64_be, encode_fixed_merkle, encode_transcript};

    #[test]
    fn append_u64_be_should_use_big_endian_layout() {
        let mut out = Vec::new();
        append_u64_be(&mut out, 0x0102_0304_0506_0708);
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn encode_fixed_merkle_should_left_pad_each_coefficient_to_requested_width() {
        let coefficients = vec![vec![1], Vec::new(), vec![0xaa, 0xbb]];
        let encoded = encode_fixed_merkle(&coefficients, 2);
        assert_eq!(encoded, vec![0, 1, 0, 0, 0xaa, 0xbb]);
    }

    #[test]
    fn encode_transcript_should_prefix_degree_and_each_coefficient_length() {
        let coefficients = vec![vec![1], Vec::new(), vec![0xaa, 0xbb]];
        let encoded = encode_transcript(&coefficients);
        assert_eq!(
            encoded,
            vec![
                0, 0, 0, 0, 0, 0, 0, 3, //
                0, 0, 0, 0, 0, 0, 0, 1, 1, //
                0, 0, 0, 0, 0, 0, 0, 0, //
                0, 0, 0, 0, 0, 0, 0, 2, 0xaa, 0xbb,
            ]
        );
    }
}
