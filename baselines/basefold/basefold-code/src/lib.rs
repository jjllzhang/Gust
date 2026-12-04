//! Deterministic inputs and foldable-code encoding for finite-field and
//! Galois-ring single-point BaseFold PCS targets.

pub mod deterministic;
pub mod foldable;

/// Reports the current implementation milestone for this crate.
pub fn status() -> &'static str {
    "finite-field-and-galois-ring-code-accepted"
}

/// Exposes the lower crate status used by integration checks.
pub fn field_status() -> &'static str {
    basefold_field::status()
}
