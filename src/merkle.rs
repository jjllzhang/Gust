use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use p3_commit::Mmcs;
use p3_matrix::{Dimensions, dense::RowMajorMatrix};
use p3_merkle_tree::{MerkleTree, MerkleTreeMmcs, PrunedMerklePaths};
use p3_symmetric::{CryptographicHasher, MerkleCap, PseudoCompressionFunction};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fields::Sample;

pub type Digest = [u8; 32];
pub type Tree<T> = MerkleTree<T, u8, RowMajorMatrix<T>, 2, 32>;
pub type BlakeMmcs<T> = MerkleTreeMmcs<T, u8, LeafHash, NodeHash, 2, 32>;

#[derive(Clone, Default)]
pub struct HashCounts(Option<Arc<AtomicUsize>>);

impl HashCounts {
    pub fn enabled() -> Self {
        Self(Some(Arc::new(AtomicUsize::new(0))))
    }
    fn count(&self) {
        if let Some(count) = &self.0 {
            count.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn total(&self) -> usize {
        self.0
            .as_ref()
            .map_or(0, |count| count.load(Ordering::Relaxed))
    }
    pub fn reset(&self) {
        if let Some(count) = &self.0 {
            count.store(0, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Default)]
pub struct LeafHash(HashCounts);

impl<T: Sample> CryptographicHasher<T, Digest> for LeafHash {
    fn hash_iter<I: IntoIterator<Item = T>>(&self, input: I) -> Digest {
        self.0.count();
        let mut hash = blake3::Hasher::new();
        hash.update(b"gust/merkle/v1/leaf");
        hash.update(&(T::DOMAIN.len() as u64).to_le_bytes());
        hash.update(T::DOMAIN);
        hash.update(&(T::NUM_BYTES as u64).to_le_bytes());
        let mut buffer = [0u8; 1024];
        let mut used = 0;
        let mut size = 0u64;
        for elt in input {
            for b in elt.into_bytes() {
                buffer[used] = b;
                used += 1;
                if used == buffer.len() {
                    hash.update(&buffer);
                    used = 0;
                }
            }
            size += 1;
        }
        hash.update(&buffer[..used]);
        hash.update(&size.to_le_bytes());
        *hash.finalize().as_bytes()
    }
}

#[derive(Clone, Default)]
pub struct NodeHash(HashCounts);

impl PseudoCompressionFunction<Digest, 2> for NodeHash {
    fn compress(&self, children: [Digest; 2]) -> Digest {
        self.0.count();
        let mut hash = blake3::Hasher::new();
        hash.update(b"gust/merkle/v1/node");
        hash.update(&children[0]);
        hash.update(&children[1]);
        *hash.finalize().as_bytes()
    }
}

pub(crate) fn mmcs<T: Sample>(counts: HashCounts) -> BlakeMmcs<T> {
    MerkleTreeMmcs::new(LeafHash(counts.clone()), NodeHash(counts), 0)
}

pub(crate) fn matrix<T: Sample>(tree: &Tree<T>) -> &RowMajorMatrix<T> {
    mmcs::<T>(HashCounts::default()).get_matrices(tree)[0]
}

/// Commit a nonempty, power-of-two oracle.
pub fn commit<T: Sample>(matrix: RowMajorMatrix<T>) -> (Digest, Tree<T>) {
    assert!(matrix.width.is_power_of_two());
    assert_eq!(matrix.values.len() % matrix.width, 0);
    assert!((matrix.values.len() / matrix.width).is_power_of_two());
    let leaf = LeafHash::default();
    let digests = matrix
        .values
        .par_chunks_exact(matrix.width)
        .map(|row| leaf.hash_iter(row.iter().copied()))
        .collect();
    let tree = MerkleTree::new_over_leaf_digests::<T, u8, _, _>(
        &leaf,
        &NodeHash::default(),
        matrix,
        digests,
    );
    (tree.cap(0).roots()[0], tree)
}

#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct OpenRows<T: Sample> {
    #[serde(with = "crate::wire::rows")]
    pub rows: Vec<Vec<T>>,
    pub paths: PrunedMerklePaths<u8, 32>,
}

impl<T: Sample> OpenRows<T> {
    pub fn open(tree: &Tree<T>, unique_indices: &[usize]) -> Self {
        let (rows, paths) = mmcs::<T>(HashCounts::default()).open_multi_batch(unique_indices, tree);
        Self {
            rows: rows.into_iter().map(|mut row| row.pop().unwrap()).collect(),
            paths,
        }
    }

    pub(crate) fn has_shape(&self, queries: usize, width: usize) -> bool {
        self.rows.len() == queries && self.rows.iter().all(|row| row.len() == width)
    }

    pub fn verify(
        &self,
        counts: &HashCounts,
        root: Digest,
        height: usize,
        width: usize,
        unique_indices: &[usize],
    ) -> bool {
        if !height.is_power_of_two() || !self.has_shape(unique_indices.len(), width) {
            return false;
        }
        let rows = self
            .rows
            .iter()
            .map(|row| vec![row.as_slice()])
            .collect::<Vec<_>>();
        mmcs::<T>(counts.clone())
            .verify_multi_batch(
                &MerkleCap::new(vec![root]),
                &[Dimensions { height, width }],
                unique_indices,
                &rows,
                &self.paths,
            )
            .is_ok()
    }
}

pub fn unique(raw: &[usize]) -> Vec<usize> {
    let mut indices = raw.to_vec();
    indices.sort_unstable();
    indices.dedup();
    indices
}
