//! Error types for the Phase 4 BaseFold PCS path.

use core::fmt;

use basefold_code::foldable::FoldableError;

use crate::transcript::TranscriptError;

/// Errors returned by the Rust BaseFold PCS implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BaseFoldPcsError {
    /// Foldable-code parameter validation failed downstream.
    Foldable(FoldableError),
    /// An input length did not match the expected shape.
    InvalidLength {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A vector dimension did not match the protocol shape.
    InvalidDimension {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A length that must be a power of two was not.
    InvalidPowerOfTwo { what: &'static str, actual: usize },
    /// The current Phase 4 path only supports the implemented `k0`.
    UnsupportedK0 { actual: usize },
    /// A requested Merkle opening index was outside the tree range.
    MerkleIndexOutOfRange { leaf_count: usize, index: usize },
    /// Commit artifacts were malformed.
    InvalidCommitArtifacts { message: &'static str },
    /// One folding denominator was not a unit.
    NonInvertibleDenominator { level: usize, index: usize },
    /// The challenge extension type could not be reconstructed from sampled base coefficients.
    InvalidExtensionCoefficients { expected: usize, actual: usize },
    /// Transcript challenge derivation failed.
    Transcript(TranscriptError),
}

impl fmt::Display for BaseFoldPcsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Foldable(error) => write!(formatter, "{error}"),
            Self::InvalidLength {
                what,
                expected,
                actual,
            } => write!(
                formatter,
                "{what} has wrong length: expected {expected}, got {actual}"
            ),
            Self::InvalidDimension {
                what,
                expected,
                actual,
            } => write!(
                formatter,
                "{what} has wrong dimension: expected {expected}, got {actual}"
            ),
            Self::InvalidPowerOfTwo { what, actual } => {
                write!(formatter, "{what} is not a power of two: {actual}")
            }
            Self::UnsupportedK0 { actual } => {
                write!(
                    formatter,
                    "unsupported k0 for current phase 4 path: {actual}"
                )
            }
            Self::MerkleIndexOutOfRange { leaf_count, index } => write!(
                formatter,
                "merkle index out of range: leaf_count={leaf_count}, index={index}"
            ),
            Self::InvalidCommitArtifacts { message } => formatter.write_str(message),
            Self::NonInvertibleDenominator { level, index } => write!(
                formatter,
                "folding denominator is not a unit at level {level}, index {index}"
            ),
            Self::InvalidExtensionCoefficients { expected, actual } => write!(
                formatter,
                "invalid extension coefficient count: expected {expected}, got {actual}"
            ),
            Self::Transcript(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for BaseFoldPcsError {}

impl From<FoldableError> for BaseFoldPcsError {
    fn from(error: FoldableError) -> Self {
        Self::Foldable(error)
    }
}

impl From<TranscriptError> for BaseFoldPcsError {
    fn from(error: TranscriptError) -> Self {
        Self::Transcript(error)
    }
}
