//! Proof data structures shared by proof-size counting and future PCS paths.

use basefold_field::traits::BfElement;

use crate::merkle::MerkleRoot;

/// Challenge/evaluation path used by the PCS eval protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvalChallengeMode {
    /// Sample folding/sumcheck challenges in the fixed extension field.
    #[default]
    Extension,
    /// Sample folding/sumcheck challenges directly in the base field.
    Base,
}

/// Options for proving and verifying PCS evaluation proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BaseFoldPcsEvalOptions {
    pub challenge_mode: EvalChallengeMode,
}

/// Degree-2 univariate polynomial over the base field.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuadraticPoly<F> {
    pub a0: F,
    pub a1: F,
    pub a2: F,
}

impl<F: BfElement> QuadraticPoly<F> {
    /// Evaluates the quadratic polynomial at `x`.
    pub fn eval(&self, x: F) -> F {
        self.a0 + ((self.a1 + (self.a2 * x)) * x)
    }
}

/// Degree-2 univariate polynomial over the extension challenge field.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExtensionQuadraticPoly<E> {
    pub a0: E,
    pub a1: E,
    pub a2: E,
}

impl<E: BfElement> ExtensionQuadraticPoly<E> {
    /// Evaluates the quadratic polynomial at `x`.
    pub fn eval(&self, x: E) -> E {
        self.a0 + ((self.a1 + (self.a2 * x)) * x)
    }
}

/// Merkle openings into a base-field oracle.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MerkleMultiproof<F> {
    pub queried_indices: Vec<usize>,
    pub values: Vec<F>,
    pub sibling_hashes: Vec<[u8; 32]>,
}

/// Merkle openings into an extension-field oracle.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExtensionMerkleMultiproof<E> {
    pub queried_indices: Vec<usize>,
    pub values: Vec<E>,
    pub sibling_hashes: Vec<[u8; 32]>,
}

/// Merkle roots for `pi_0 .. pi_d`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IoppMerkleCommitments {
    pub roots_by_level: Vec<MerkleRoot>,
}

/// Extension-only proof payload for the compact extension-challenge path.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BaseFoldPcsExtensionProof<F, E> {
    pub has_extension_payload: bool,
    pub roots_by_level: Vec<MerkleRoot>,
    pub h_by_level: Vec<ExtensionQuadraticPoly<E>>,
    pub r_by_level: Vec<E>,
    pub msg0_coeffs: Vec<E>,
    pub pi0_codeword: Vec<E>,
    pub base_top_query_multiproof: MerkleMultiproof<F>,
    pub query_multiproofs: Vec<ExtensionMerkleMultiproof<E>>,
}

/// Non-interactive BaseFold PCS evaluation proof.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BaseFoldPcsEvalProof<F, E> {
    pub commitments: IoppMerkleCommitments,
    pub h_by_level: Vec<QuadraticPoly<F>>,
    pub pi0_codeword: Vec<F>,
    pub query_multiproofs: Vec<MerkleMultiproof<F>>,
    pub extension: BaseFoldPcsExtensionProof<F, E>,
}
