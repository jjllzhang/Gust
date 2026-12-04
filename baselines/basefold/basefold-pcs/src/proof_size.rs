//! Proof-size counting from each field type's current fixed Merkle bytes.

use basefold_field::traits::BfElement;

use crate::proof::{
    BaseFoldPcsEvalProof, BaseFoldPcsExtensionProof, ExtensionMerkleMultiproof,
    ExtensionQuadraticPoly, IoppMerkleCommitments, MerkleMultiproof, QuadraticPoly,
};

const DIGEST_BYTES: u64 = 32;
const U8_BYTES: u64 = 1;
const U64_BYTES: u64 = 8;
const QUADRATIC_TERMS: u64 = 3;

/// Errors returned by the proof-size counter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofSizeError {
    LengthOverflow,
    InvalidBaseMultiproofValueCount {
        queried_indices: usize,
        values: usize,
    },
    InvalidExtensionMultiproofValueCount {
        queried_indices: usize,
        values: usize,
    },
}

impl core::fmt::Display for ProofSizeError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthOverflow => formatter.write_str("proof-size length overflow"),
            Self::InvalidBaseMultiproofValueCount {
                queried_indices,
                values,
            } => write!(
                formatter,
                "base multiproof value count mismatch: queried_indices={queried_indices}, values={values}"
            ),
            Self::InvalidExtensionMultiproofValueCount {
                queried_indices,
                values,
            } => write!(
                formatter,
                "extension multiproof value count mismatch: queried_indices={queried_indices}, values={values}"
            ),
        }
    }
}

impl std::error::Error for ProofSizeError {}

/// Serializer options for the fixed proof-size counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedProofEncodingOptions {
    pub include_version_byte: bool,
}

impl Default for FixedProofEncodingOptions {
    fn default() -> Self {
        Self {
            include_version_byte: true,
        }
    }
}

/// Returns the encoded size in bytes.
pub fn count_basefold_pcs_eval_proof_fixed_bytes<F: BfElement, E: BfElement>(
    proof: &BaseFoldPcsEvalProof<F, E>,
    options: FixedProofEncodingOptions,
) -> Result<u64, ProofSizeError> {
    let base_bytes = element_bytes::<F>()?;
    let extension_bytes = element_bytes::<E>()?;

    let mut total = 0_u64;
    if options.include_version_byte {
        total = checked_add(total, U8_BYTES)?;
    }
    total = checked_add(total, count_commitments(&proof.commitments)?)?;
    total = checked_add(
        total,
        count_quadratic_polys::<F>(&proof.h_by_level, base_bytes)?,
    )?;
    total = checked_add(total, count_oracle::<F>(&proof.pi0_codeword, base_bytes)?)?;
    total = checked_add(
        total,
        count_base_multiproofs::<F>(&proof.query_multiproofs, base_bytes)?,
    )?;
    total = checked_add(total, U8_BYTES)?;
    if proof.extension.has_extension_payload {
        total = checked_add(
            total,
            count_extension_payload::<F, E>(&proof.extension, base_bytes, extension_bytes)?,
        )?;
    }
    Ok(total)
}

/// Serialize the transmitted fixed-width payload in the counter's section order.
/// Query indices and sampled challenges are reconstructed by the verifier.
pub fn encode_basefold_pcs_eval_proof_fixed<F: BfElement, E: BfElement>(
    proof: &BaseFoldPcsEvalProof<F, E>,
    options: FixedProofEncodingOptions,
) -> Result<Vec<u8>, ProofSizeError> {
    fn count(out: &mut Vec<u8>, n: usize) {
        out.extend_from_slice(&(n as u64).to_le_bytes());
    }
    fn roots(out: &mut Vec<u8>, rs: &[crate::merkle::MerkleRoot]) {
        count(out, rs.len());
        for r in rs {
            out.extend_from_slice(&r.as_bytes());
        }
    }
    fn values<T: BfElement>(out: &mut Vec<u8>, vs: &[T]) {
        count(out, vs.len());
        for &v in vs {
            v.append_fixed_merkle_bytes(out);
        }
    }
    fn opening<T: BfElement>(out: &mut Vec<u8>, vs: &[T], siblings: &[[u8; 32]]) {
        values(out, vs);
        count(out, siblings.len());
        for hash in siblings {
            out.extend_from_slice(hash);
        }
    }
    let expected = usize::try_from(count_basefold_pcs_eval_proof_fixed_bytes(proof, options)?)
        .map_err(|_| ProofSizeError::LengthOverflow)?;
    let mut out = Vec::with_capacity(expected);
    if options.include_version_byte {
        out.push(1);
    }
    roots(&mut out, &proof.commitments.roots_by_level);
    count(&mut out, proof.h_by_level.len());
    for h in &proof.h_by_level {
        for x in [h.a0, h.a1, h.a2] {
            x.append_fixed_merkle_bytes(&mut out);
        }
    }
    values(&mut out, &proof.pi0_codeword);
    count(&mut out, proof.query_multiproofs.len());
    for p in &proof.query_multiproofs {
        opening(&mut out, &p.values, &p.sibling_hashes);
    }
    let e = &proof.extension;
    out.push(u8::from(e.has_extension_payload));
    if e.has_extension_payload {
        roots(&mut out, &e.roots_by_level);
        count(&mut out, e.h_by_level.len());
        for h in &e.h_by_level {
            for x in [h.a0, h.a1, h.a2] {
                x.append_fixed_merkle_bytes(&mut out);
            }
        }
        values(&mut out, &e.msg0_coeffs);
        values(&mut out, &e.pi0_codeword);
        opening(
            &mut out,
            &e.base_top_query_multiproof.values,
            &e.base_top_query_multiproof.sibling_hashes,
        );
        count(&mut out, e.query_multiproofs.len());
        for p in &e.query_multiproofs {
            opening(&mut out, &p.values, &p.sibling_hashes);
        }
    }
    assert_eq!(out.len(), expected);
    Ok(out)
}

/// Returns the fixed-width encoded size in kibibytes.
pub fn count_basefold_pcs_eval_proof_fixed_kib<F: BfElement, E: BfElement>(
    proof: &BaseFoldPcsEvalProof<F, E>,
    options: FixedProofEncodingOptions,
) -> Result<f64, ProofSizeError> {
    Ok(count_basefold_pcs_eval_proof_fixed_bytes(proof, options)? as f64 / 1024.0)
}

fn count_extension_payload<F: BfElement, E: BfElement>(
    extension: &BaseFoldPcsExtensionProof<F, E>,
    base_bytes: u64,
    extension_bytes: u64,
) -> Result<u64, ProofSizeError> {
    let mut total = 0_u64;
    total = checked_add(total, count_roots(extension.roots_by_level.len())?)?;
    total = checked_add(
        total,
        count_extension_quadratic_polys::<E>(&extension.h_by_level, extension_bytes)?,
    )?;
    total = checked_add(
        total,
        count_extension_oracle::<E>(&extension.msg0_coeffs, extension_bytes)?,
    )?;
    total = checked_add(
        total,
        count_extension_oracle::<E>(&extension.pi0_codeword, extension_bytes)?,
    )?;
    total = checked_add(
        total,
        count_base_multiproof::<F>(&extension.base_top_query_multiproof, base_bytes)?,
    )?;
    total = checked_add(
        total,
        count_extension_multiproofs::<E>(&extension.query_multiproofs, extension_bytes)?,
    )?;
    Ok(total)
}

fn count_commitments(commitments: &IoppMerkleCommitments) -> Result<u64, ProofSizeError> {
    count_roots(commitments.roots_by_level.len())
}

fn count_roots(count: usize) -> Result<u64, ProofSizeError> {
    checked_add(U64_BYTES, checked_mul(as_u64(count)?, DIGEST_BYTES)?)
}

fn count_quadratic_polys<F>(
    polynomials: &[QuadraticPoly<F>],
    element_bytes: u64,
) -> Result<u64, ProofSizeError> {
    checked_add(
        U64_BYTES,
        checked_mul(
            as_u64(polynomials.len())?,
            checked_mul(QUADRATIC_TERMS, element_bytes)?,
        )?,
    )
}

fn count_extension_quadratic_polys<E>(
    polynomials: &[ExtensionQuadraticPoly<E>],
    element_bytes: u64,
) -> Result<u64, ProofSizeError> {
    checked_add(
        U64_BYTES,
        checked_mul(
            as_u64(polynomials.len())?,
            checked_mul(QUADRATIC_TERMS, element_bytes)?,
        )?,
    )
}

fn count_oracle<F>(oracle: &[F], element_bytes: u64) -> Result<u64, ProofSizeError> {
    checked_add(
        U64_BYTES,
        checked_mul(as_u64(oracle.len())?, element_bytes)?,
    )
}

fn count_extension_oracle<E>(oracle: &[E], element_bytes: u64) -> Result<u64, ProofSizeError> {
    checked_add(
        U64_BYTES,
        checked_mul(as_u64(oracle.len())?, element_bytes)?,
    )
}

fn count_base_multiproofs<F>(
    proofs: &[MerkleMultiproof<F>],
    element_bytes: u64,
) -> Result<u64, ProofSizeError> {
    let mut total = U64_BYTES;
    for proof in proofs {
        total = checked_add(total, count_base_multiproof::<F>(proof, element_bytes)?)?;
    }
    Ok(total)
}

fn count_base_multiproof<F>(
    proof: &MerkleMultiproof<F>,
    element_bytes: u64,
) -> Result<u64, ProofSizeError> {
    if !proof.queried_indices.is_empty() && proof.queried_indices.len() != proof.values.len() {
        return Err(ProofSizeError::InvalidBaseMultiproofValueCount {
            queried_indices: proof.queried_indices.len(),
            values: proof.values.len(),
        });
    }

    let values_bytes = checked_mul(as_u64(proof.values.len())?, element_bytes)?;
    let siblings_bytes = checked_mul(as_u64(proof.sibling_hashes.len())?, DIGEST_BYTES)?;
    let value_section = checked_add(U64_BYTES, values_bytes)?;
    let sibling_section = checked_add(U64_BYTES, siblings_bytes)?;
    checked_add(value_section, sibling_section)
}

fn count_extension_multiproofs<E>(
    proofs: &[ExtensionMerkleMultiproof<E>],
    element_bytes: u64,
) -> Result<u64, ProofSizeError> {
    let mut total = U64_BYTES;
    for proof in proofs {
        total = checked_add(
            total,
            count_extension_multiproof::<E>(proof, element_bytes)?,
        )?;
    }
    Ok(total)
}

fn count_extension_multiproof<E>(
    proof: &ExtensionMerkleMultiproof<E>,
    element_bytes: u64,
) -> Result<u64, ProofSizeError> {
    if !proof.queried_indices.is_empty() && proof.queried_indices.len() != proof.values.len() {
        return Err(ProofSizeError::InvalidExtensionMultiproofValueCount {
            queried_indices: proof.queried_indices.len(),
            values: proof.values.len(),
        });
    }

    let values_bytes = checked_mul(as_u64(proof.values.len())?, element_bytes)?;
    let siblings_bytes = checked_mul(as_u64(proof.sibling_hashes.len())?, DIGEST_BYTES)?;
    let value_section = checked_add(U64_BYTES, values_bytes)?;
    let sibling_section = checked_add(U64_BYTES, siblings_bytes)?;
    checked_add(value_section, sibling_section)
}

fn element_bytes<F: BfElement>() -> Result<u64, ProofSizeError> {
    as_u64(F::zero().fixed_merkle_bytes().len())
}

fn as_u64(value: usize) -> Result<u64, ProofSizeError> {
    value.try_into().map_err(|_| ProofSizeError::LengthOverflow)
}

fn checked_add(lhs: u64, rhs: u64) -> Result<u64, ProofSizeError> {
    lhs.checked_add(rhs).ok_or(ProofSizeError::LengthOverflow)
}

fn checked_mul(lhs: u64, rhs: u64) -> Result<u64, ProofSizeError> {
    lhs.checked_mul(rhs).ok_or(ProofSizeError::LengthOverflow)
}
