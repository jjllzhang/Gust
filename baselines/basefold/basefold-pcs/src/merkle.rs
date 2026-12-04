//! Merkle commitment logic for both base and extension BaseFold oracles.

use core::fmt::Write;

use basefold_field::encoding::append_u64_be;
use basefold_field::traits::BfElement;
use rayon::prelude::*;

use crate::challenge::ExtensionChallengeField;
use crate::error::BaseFoldPcsError;
use crate::proof::{ExtensionMerkleMultiproof, MerkleMultiproof};

const DIGEST_BYTES: usize = 32;
const LEAF_TAG: u8 = 0x00;
const NODE_TAG: u8 = 0x01;
const ROOT_WITH_COUNT_TAG: u8 = 0x03;
const EMPTY_RAW_ROOT_TAG: u8 = 0x04;

const EXTENSION_LEAF_TAG: u8 = 0x30;
const EXTENSION_NODE_TAG: u8 = 0x31;
const EXTENSION_EMPTY_RAW_ROOT_TAG: u8 = 0x32;
const EXTENSION_ROOT_WITH_COUNT_TAG: u8 = 0x33;

#[derive(Debug, Clone, PartialEq, Eq)]
struct MultiproofPlanLevel {
    node_indices: Vec<usize>,
    sibling_indices: Vec<usize>,
    parent_indices: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MultiproofPlan {
    queried_indices: Vec<usize>,
    unique_sibling_count: usize,
    levels: Vec<MultiproofPlanLevel>,
}

/// Final Merkle commitment root including the root-with-count wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MerkleRoot([u8; DIGEST_BYTES]);

impl MerkleRoot {
    /// Zero root used by tests and default-initialized proof payloads.
    pub const ZERO: Self = Self([0; DIGEST_BYTES]);

    /// Returns the raw digest bytes.
    pub const fn as_bytes(self) -> [u8; DIGEST_BYTES] {
        self.0
    }

    /// Returns a lowercase hexadecimal rendering.
    pub fn to_hex(self) -> String {
        let mut hex = String::with_capacity(self.0.len() * 2);
        for byte in self.0 {
            write!(&mut hex, "{byte:02x}").expect("formatting hex should succeed");
        }
        hex
    }
}

/// Base-oracle Merkle tree handle storing full levels for multiproofs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MerkleTree {
    leaf_count: usize,
    raw_root: [u8; DIGEST_BYTES],
    levels: Vec<Vec<[u8; DIGEST_BYTES]>>,
}

/// Extension-oracle Merkle tree handle storing full levels for multiproofs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExtensionMerkleTree {
    leaf_count: usize,
    raw_root: [u8; DIGEST_BYTES],
    levels: Vec<Vec<[u8; DIGEST_BYTES]>>,
}

impl MerkleTree {
    /// Builds a base-oracle commitment directly from field-element leaves.
    pub fn build<F: BfElement>(leaves: &[F]) -> Self {
        let leaf_hashes = leaves
            .par_iter()
            .enumerate()
            .map_init(Vec::new, |scratch, (index, value)| {
                hash_leaf(index as u64, *value, scratch)
            })
            .collect::<Vec<_>>();
        build_tree(leaves.len(), leaf_hashes, empty_raw_root(), hash_node).into_base()
    }

    /// Returns the number of committed leaves.
    pub const fn leaf_count(&self) -> usize {
        self.leaf_count
    }

    /// Returns the unwrapped raw root before the root-with-count hash.
    pub const fn raw_root(&self) -> [u8; DIGEST_BYTES] {
        self.raw_root
    }

    /// Returns the final root committed by the tree.
    pub fn root(&self) -> MerkleRoot {
        root_with_count(self.leaf_count as u64, self.raw_root)
    }

    /// Opens many leaves using the stable multiproof sibling ordering.
    pub fn open_many<F: BfElement>(
        &self,
        oracle: &[F],
        queried_indices: &[usize],
    ) -> Result<MerkleMultiproof<F>, BaseFoldPcsError> {
        if oracle.len() != self.leaf_count {
            return Err(BaseFoldPcsError::InvalidLength {
                what: "oracle",
                expected: self.leaf_count,
                actual: oracle.len(),
            });
        }
        let unique = sort_and_validate_indices(self.leaf_count, queried_indices)?;
        let values = unique
            .iter()
            .map(|index| oracle[*index])
            .collect::<Vec<_>>();
        let sibling_hashes = if unique.is_empty() {
            Vec::new()
        } else {
            let plan = build_plan_from_sorted_unique(self.leaf_count, unique.clone());
            collect_sibling_hashes_for_plan(&plan, &self.levels)
        };
        Ok(MerkleMultiproof {
            queried_indices: unique,
            values,
            sibling_hashes,
        })
    }
}

impl ExtensionMerkleTree {
    /// Builds an extension-oracle commitment using the release hashing rules.
    pub fn build<F, E>(leaves: &[E]) -> Self
    where
        F: BfElement,
        E: ExtensionChallengeField<F>,
    {
        let leaf_hashes = leaves
            .par_iter()
            .enumerate()
            .map_init(Vec::new, |scratch, (index, value)| {
                hash_extension_leaf::<F, E>(index as u64, *value, scratch)
            })
            .collect::<Vec<_>>();
        build_tree(
            leaves.len(),
            leaf_hashes,
            extension_empty_raw_root(),
            hash_extension_node,
        )
        .into_extension()
    }

    /// Returns the final root committed by the extension tree.
    pub fn root(&self) -> MerkleRoot {
        extension_root_with_count(self.leaf_count as u64, self.raw_root)
    }

    /// Opens many extension leaves using the stable multiproof sibling ordering.
    pub fn open_many<F, E>(
        &self,
        oracle: &[E],
        queried_indices: &[usize],
    ) -> Result<ExtensionMerkleMultiproof<E>, BaseFoldPcsError>
    where
        F: BfElement,
        E: ExtensionChallengeField<F>,
    {
        if oracle.len() != self.leaf_count {
            return Err(BaseFoldPcsError::InvalidLength {
                what: "extension oracle",
                expected: self.leaf_count,
                actual: oracle.len(),
            });
        }
        let unique = sort_and_validate_indices(self.leaf_count, queried_indices)?;
        let values = unique
            .iter()
            .map(|index| oracle[*index])
            .collect::<Vec<_>>();
        let sibling_hashes = if unique.is_empty() {
            Vec::new()
        } else {
            let plan = build_plan_from_sorted_unique(self.leaf_count, unique.clone());
            collect_sibling_hashes_for_plan(&plan, &self.levels)
        };
        Ok(ExtensionMerkleMultiproof {
            queried_indices: unique,
            values,
            sibling_hashes,
        })
    }
}

/// Commits a top-level base-ring foldable codeword.
pub fn commit_oracle<F: BfElement>(leaves: &[F]) -> MerkleRoot {
    MerkleTree::build(leaves).root()
}

/// Builds the base leaf-hash input bytes.
pub fn leaf_hash_input<F: BfElement>(index: u64, value: F) -> Vec<u8> {
    let mut input = Vec::with_capacity(1 + 8 + F::FIXED_MERKLE_WIDTH);
    write_leaf_hash_input(index, value, &mut input);
    input
}

fn write_leaf_hash_input<F: BfElement>(index: u64, value: F, input: &mut Vec<u8>) {
    input.clear();
    input.push(LEAF_TAG);
    append_u64_be(input, index);
    value.append_fixed_merkle_bytes(input);
}

/// Builds the base root-with-count wrapper bytes.
pub fn root_with_count_input(leaf_count: u64, raw_root: [u8; DIGEST_BYTES]) -> Vec<u8> {
    let mut input = Vec::with_capacity(1 + 8 + DIGEST_BYTES);
    input.push(ROOT_WITH_COUNT_TAG);
    append_u64_be(&mut input, leaf_count);
    input.extend_from_slice(&raw_root);
    input
}

/// Returns the raw empty-tree digest for the base Merkle tree.
pub fn empty_raw_root() -> [u8; DIGEST_BYTES] {
    hash_single_tag(EMPTY_RAW_ROOT_TAG)
}

/// Wraps a base raw root with the root-with-count rule.
pub fn root_with_count(leaf_count: u64, raw_root: [u8; DIGEST_BYTES]) -> MerkleRoot {
    hash_root_with_count(ROOT_WITH_COUNT_TAG, leaf_count, raw_root)
}

/// Verifies a base-field multiproof against explicitly reconstructed indices.
pub fn verify_multiproof<F: BfElement>(
    root: MerkleRoot,
    leaf_count: usize,
    queried_indices: &[usize],
    proof: &MerkleMultiproof<F>,
) -> bool {
    verify_base_multiproof_impl(
        root,
        leaf_count,
        queried_indices,
        &proof.values,
        &proof.sibling_hashes,
    )
}

/// Verifies an extension-field multiproof against explicitly reconstructed indices.
pub fn verify_extension_multiproof<F, E>(
    root: MerkleRoot,
    leaf_count: usize,
    queried_indices: &[usize],
    proof: &ExtensionMerkleMultiproof<E>,
) -> bool
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    verify_extension_multiproof_impl::<F, E>(
        root,
        leaf_count,
        queried_indices,
        &proof.values,
        &proof.sibling_hashes,
    )
}

fn verify_base_multiproof_impl<T: BfElement>(
    root: MerkleRoot,
    leaf_count: usize,
    queried_indices: &[usize],
    values: &[T],
    sibling_hashes: &[[u8; 32]],
) -> bool {
    if values.len() != queried_indices.len() {
        return false;
    }
    if leaf_count == 0 {
        return queried_indices.is_empty() && values.is_empty() && sibling_hashes.is_empty();
    }
    if !is_sorted_unique_indices_in_range(leaf_count, queried_indices) {
        return false;
    }

    let plan = build_plan_from_sorted_unique(leaf_count, queried_indices.to_vec());
    if sibling_hashes.len() != plan.unique_sibling_count {
        return false;
    }
    if queried_indices.is_empty() {
        return sibling_hashes.is_empty();
    }

    let current = queried_indices
        .par_iter()
        .copied()
        .zip(values.par_iter().copied())
        .map_init(Vec::new, |scratch, (index, value)| {
            (index, hash_leaf(index as u64, value, scratch))
        })
        .collect::<Vec<_>>();
    let raw_root = match replay_plan_to_raw_root(&plan, sibling_hashes, current, hash_node) {
        Some(raw_root) => raw_root,
        None => return false,
    };
    root_with_count(leaf_count as u64, raw_root) == root
}

fn verify_extension_multiproof_impl<F, E>(
    root: MerkleRoot,
    leaf_count: usize,
    queried_indices: &[usize],
    values: &[E],
    sibling_hashes: &[[u8; 32]],
) -> bool
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    if values.len() != queried_indices.len() || leaf_count == 0 {
        return false;
    }
    if !is_sorted_unique_indices_in_range(leaf_count, queried_indices) {
        return false;
    }

    let plan = build_plan_from_sorted_unique(leaf_count, queried_indices.to_vec());
    if sibling_hashes.len() != plan.unique_sibling_count {
        return false;
    }
    if queried_indices.is_empty() {
        return sibling_hashes.is_empty();
    }

    let current = queried_indices
        .par_iter()
        .copied()
        .zip(values.par_iter().copied())
        .map_init(Vec::new, |scratch, (index, value)| {
            (
                index,
                hash_extension_leaf::<F, E>(index as u64, value, scratch),
            )
        })
        .collect::<Vec<_>>();
    let raw_root =
        match replay_plan_to_raw_root(&plan, sibling_hashes, current, hash_extension_node) {
            Some(raw_root) => raw_root,
            None => return false,
        };
    extension_root_with_count(leaf_count as u64, raw_root) == root
}

fn extension_empty_raw_root() -> [u8; DIGEST_BYTES] {
    hash_single_tag(EXTENSION_EMPTY_RAW_ROOT_TAG)
}

fn extension_root_with_count(leaf_count: u64, raw_root: [u8; DIGEST_BYTES]) -> MerkleRoot {
    hash_root_with_count(EXTENSION_ROOT_WITH_COUNT_TAG, leaf_count, raw_root)
}

fn hash_digest(bytes: &[u8]) -> [u8; DIGEST_BYTES] {
    *blake3::hash(bytes).as_bytes()
}

fn hash_single_tag(tag: u8) -> [u8; DIGEST_BYTES] {
    hash_digest(&[tag])
}

fn hash_leaf<F: BfElement>(index: u64, value: F, scratch: &mut Vec<u8>) -> [u8; DIGEST_BYTES] {
    write_leaf_hash_input(index, value, scratch);
    hash_digest(scratch)
}

fn hash_extension_leaf<F, E>(index: u64, value: E, scratch: &mut Vec<u8>) -> [u8; DIGEST_BYTES]
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    scratch.clear();
    scratch.push(EXTENSION_LEAF_TAG);
    append_u64_be(scratch, index);
    let len_offset = scratch.len();
    append_u64_be(scratch, 0);
    let value_offset = scratch.len();
    value.append_extension_merkle_bytes(scratch);
    let value_len = (scratch.len() - value_offset) as u64;
    scratch[len_offset..value_offset].copy_from_slice(&value_len.to_be_bytes());
    hash_digest(scratch)
}

fn hash_root_with_count(tag: u8, leaf_count: u64, raw_root: [u8; DIGEST_BYTES]) -> MerkleRoot {
    let mut input = [0_u8; 1 + 8 + DIGEST_BYTES];
    input[0] = tag;
    input[1..9].copy_from_slice(&leaf_count.to_be_bytes());
    input[9..].copy_from_slice(&raw_root);
    MerkleRoot(hash_digest(&input))
}

fn hash_node(left: [u8; DIGEST_BYTES], right: [u8; DIGEST_BYTES]) -> [u8; DIGEST_BYTES] {
    let mut input = [0_u8; 1 + 2 * DIGEST_BYTES];
    input[0] = NODE_TAG;
    input[1..1 + DIGEST_BYTES].copy_from_slice(&left);
    input[1 + DIGEST_BYTES..].copy_from_slice(&right);
    hash_digest(&input)
}

fn hash_extension_node(left: [u8; DIGEST_BYTES], right: [u8; DIGEST_BYTES]) -> [u8; DIGEST_BYTES] {
    let mut input = [0_u8; 1 + 2 * DIGEST_BYTES];
    input[0] = EXTENSION_NODE_TAG;
    input[1..1 + DIGEST_BYTES].copy_from_slice(&left);
    input[1 + DIGEST_BYTES..].copy_from_slice(&right);
    hash_digest(&input)
}

fn next_power_of_two(mut value: usize) -> usize {
    if value <= 1 {
        return 1;
    }
    value -= 1;
    value |= value >> 1;
    value |= value >> 2;
    value |= value >> 4;
    value |= value >> 8;
    value |= value >> 16;
    if usize::BITS > 32 {
        value |= value >> 32;
    }
    value + 1
}

fn is_sorted_unique_indices_in_range(leaf_count: usize, indices: &[usize]) -> bool {
    indices
        .iter()
        .copied()
        .enumerate()
        .all(|(position, index)| {
            index < leaf_count && (position == 0 || indices[position - 1] < index)
        })
}

fn sort_and_validate_indices(
    leaf_count: usize,
    queried_indices: &[usize],
) -> Result<Vec<usize>, BaseFoldPcsError> {
    let mut unique = queried_indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    for index in &unique {
        if *index >= leaf_count {
            return Err(BaseFoldPcsError::MerkleIndexOutOfRange {
                leaf_count,
                index: *index,
            });
        }
    }
    Ok(unique)
}

fn build_plan_from_sorted_unique(leaf_count: usize, queried_indices: Vec<usize>) -> MultiproofPlan {
    if leaf_count == 0 || queried_indices.is_empty() {
        return MultiproofPlan {
            queried_indices,
            unique_sibling_count: 0,
            levels: Vec::new(),
        };
    }

    let mut unique_sibling_count = 0_usize;
    let mut levels = Vec::new();
    let mut current = queried_indices.clone();
    let mut level_width = next_power_of_two(leaf_count);
    while level_width > 1 {
        let mut sibling_indices = Vec::with_capacity(current.len().div_ceil(2));
        let mut parent_indices = Vec::with_capacity(current.len().div_ceil(2));
        let node_indices = current.clone();

        let mut cursor = 0_usize;
        while cursor < current.len() {
            let node = current[cursor];
            let has_paired_sibling = cursor + 1 < current.len()
                && node.is_multiple_of(2)
                && current[cursor + 1] == node + 1;
            if !has_paired_sibling {
                sibling_indices.push(node ^ 1);
            }
            parent_indices.push(node / 2);
            cursor += if has_paired_sibling { 2 } else { 1 };
        }

        unique_sibling_count += sibling_indices.len();
        current = parent_indices.clone();
        levels.push(MultiproofPlanLevel {
            node_indices,
            sibling_indices,
            parent_indices,
        });
        level_width /= 2;
    }

    MultiproofPlan {
        queried_indices,
        unique_sibling_count,
        levels,
    }
}

fn collect_sibling_hashes_for_plan(
    plan: &MultiproofPlan,
    levels: &[Vec<[u8; DIGEST_BYTES]>],
) -> Vec<[u8; DIGEST_BYTES]> {
    let mut sibling_hashes = Vec::with_capacity(plan.unique_sibling_count);
    for (level_index, level) in plan.levels.iter().enumerate() {
        for sibling in &level.sibling_indices {
            sibling_hashes.push(levels[level_index][*sibling]);
        }
    }
    sibling_hashes
}

fn replay_plan_to_raw_root(
    plan: &MultiproofPlan,
    sibling_hashes: &[[u8; DIGEST_BYTES]],
    mut current: Vec<(usize, [u8; DIGEST_BYTES])>,
    hash_node_fn: impl Fn([u8; DIGEST_BYTES], [u8; DIGEST_BYTES]) -> [u8; DIGEST_BYTES],
) -> Option<[u8; DIGEST_BYTES]> {
    if current.len() != plan.queried_indices.len() {
        return None;
    }
    if current
        .iter()
        .zip(plan.queried_indices.iter())
        .any(|((index, _), expected)| index != expected)
    {
        return None;
    }

    let mut sibling_cursor = 0_usize;
    for level in &plan.levels {
        if current.len() != level.node_indices.len() {
            return None;
        }
        if current
            .iter()
            .zip(level.node_indices.iter())
            .any(|((index, _), expected)| index != expected)
        {
            return None;
        }

        let mut parents = Vec::with_capacity(level.parent_indices.len());
        let mut cursor = 0_usize;
        while cursor < current.len() {
            let (index, hash) = current[cursor];
            let has_adjacent = cursor + 1 < current.len()
                && index.is_multiple_of(2)
                && current[cursor + 1].0 == index + 1;
            let parent_index = index / 2;
            let parent_hash = if has_adjacent {
                let sibling_hash = current[cursor + 1].1;
                cursor += 2;
                hash_node_fn(hash, sibling_hash)
            } else {
                let sibling_hash = *sibling_hashes.get(sibling_cursor)?;
                sibling_cursor += 1;
                cursor += 1;
                if index.is_multiple_of(2) {
                    hash_node_fn(hash, sibling_hash)
                } else {
                    hash_node_fn(sibling_hash, hash)
                }
            };
            parents.push((parent_index, parent_hash));
        }
        if parents.len() != level.parent_indices.len() {
            return None;
        }
        if parents
            .iter()
            .zip(level.parent_indices.iter())
            .any(|((index, _), expected)| index != expected)
        {
            return None;
        }
        current = parents;
    }

    if sibling_cursor != sibling_hashes.len() || current.len() != 1 {
        return None;
    }
    Some(current[0].1)
}

struct BuiltTree {
    leaf_count: usize,
    raw_root: [u8; DIGEST_BYTES],
    levels: Vec<Vec<[u8; DIGEST_BYTES]>>,
}

impl BuiltTree {
    fn into_base(self) -> MerkleTree {
        MerkleTree {
            leaf_count: self.leaf_count,
            raw_root: self.raw_root,
            levels: self.levels,
        }
    }

    fn into_extension(self) -> ExtensionMerkleTree {
        ExtensionMerkleTree {
            leaf_count: self.leaf_count,
            raw_root: self.raw_root,
            levels: self.levels,
        }
    }
}

fn build_tree(
    leaf_count: usize,
    mut level: Vec<[u8; DIGEST_BYTES]>,
    empty_raw_root: [u8; DIGEST_BYTES],
    hash_node_fn: impl Fn([u8; DIGEST_BYTES], [u8; DIGEST_BYTES]) -> [u8; DIGEST_BYTES] + Sync,
) -> BuiltTree {
    let mut tree = BuiltTree {
        leaf_count,
        raw_root: empty_raw_root,
        levels: Vec::new(),
    };
    if leaf_count == 0 {
        return tree;
    }

    while level.len() > 1 {
        if !level.len().is_multiple_of(2) {
            let last = *level
                .last()
                .expect("non-empty level should have a last node");
            level.push(last);
        }

        let next = level
            .par_chunks_exact(2)
            .map(|chunk| hash_node_fn(chunk[0], chunk[1]))
            .collect::<Vec<_>>();
        tree.levels.push(level);
        level = next;
    }

    tree.raw_root = level[0];
    tree
}
