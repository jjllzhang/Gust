#![cfg(feature = "non-prime")]

use basefold_code::deterministic::{make_deterministic_coefficients, DeterministicSeed};
use basefold_code::foldable::{build_foldable_params, encode_foldable};
use basefold_field::traits::BfRingElement;
use basefold_field::{BinaryTower64QuarticExtension, BinaryTowerField128, BinaryTowerField64};
use basefold_pcs::merkle::{commit_oracle, MerkleTree};
use basefold_pcs::{build_commit_artifacts, build_commit_artifacts_from_top_oracle, commit};

#[test]
fn binary_field_commit_root_should_be_deterministic() {
    let leaves =
        make_deterministic_coefficients::<BinaryTowerField64>(64, DeterministicSeed::new(11));

    let first = MerkleTree::build(&leaves);
    let second = MerkleTree::build(&leaves);

    assert_eq!(first.leaf_count(), leaves.len());
    assert_eq!(first.root(), second.root());
    assert_eq!(commit_oracle(&leaves), first.root());
}

#[test]
fn binary_field128_commit_root_should_be_deterministic() {
    let leaves =
        make_deterministic_coefficients::<BinaryTowerField128>(64, DeterministicSeed::new(13));

    let first = MerkleTree::build(&leaves);
    let second = MerkleTree::build(&leaves);

    assert_eq!(first.leaf_count(), leaves.len());
    assert_eq!(first.root(), second.root());
    assert_eq!(commit_oracle(&leaves), first.root());
}

fn k0_eq2_params() -> basefold_code::foldable::FoldableCodeParams<BinaryTowerField64> {
    let zeta = BinaryTowerField64::generator();
    build_foldable_params(
        2,
        2,
        0,
        zeta,
        vec![
            vec![
                BinaryTowerField64::one(),
                BinaryTowerField64::zero(),
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
            ],
            vec![
                BinaryTowerField64::zero(),
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
                zeta,
            ],
        ],
        Vec::new(),
    )
    .expect("params should build")
}

#[test]
fn commit_should_support_k0_gt1() {
    let params = k0_eq2_params();
    let root = commit(
        &[
            BinaryTowerField64::from_raw(3),
            BinaryTowerField64::from_raw(5),
        ],
        &params,
    )
    .expect("commit should support k0 > 1");

    assert_ne!(root, basefold_pcs::merkle::MerkleRoot::ZERO);
}

#[test]
fn build_commit_artifacts_should_support_k0_gt1() {
    let params = k0_eq2_params();
    let artifacts = build_commit_artifacts::<BinaryTowerField64, BinaryTower64QuarticExtension>(
        &[
            BinaryTowerField64::from_raw(3),
            BinaryTowerField64::from_raw(5),
        ],
        &params,
    )
    .expect("commit artifacts should support k0 > 1");

    assert_eq!(artifacts.pi_d.len(), 4);
    assert_eq!(artifacts.merkle_d.root(), artifacts.root_d);
    assert_eq!(artifacts.base_eval_table.len(), 2);
    assert_eq!(artifacts.extension_lifted_pi_d.len(), 4);
}

#[test]
fn commit_artifacts_from_top_oracle_should_match_full_build() {
    let params = k0_eq2_params();
    let coefficients = [
        BinaryTowerField64::from_raw(3),
        BinaryTowerField64::from_raw(5),
    ];
    let full = build_commit_artifacts::<BinaryTowerField64, BinaryTower64QuarticExtension>(
        &coefficients,
        &params,
    )
    .expect("commit artifacts should build");
    let pi_d = encode_foldable(&coefficients, &params).expect("top oracle should encode");
    let merkle_d = MerkleTree::build(&pi_d);
    let reused = build_commit_artifacts_from_top_oracle::<
        BinaryTowerField64,
        BinaryTower64QuarticExtension,
    >(&coefficients, &params, pi_d, merkle_d)
    .expect("commit artifacts should rebuild from top oracle");

    assert_eq!(reused, full);
}
