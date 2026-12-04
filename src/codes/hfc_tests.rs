use super::*;
use crate::{beep::eq_table, fields::GoldExt2};
use hyperfold_pcs::{
    base_code::BaseCode,
    encoder::{beta, encode_raw_top, encode_top, fold_level, gust_index},
    field_m127::{M127Quad, Mersenne127 as NativeM127},
    matrix_h::LocalMatrix,
    pcs::HyperFoldPcs,
    sampling::SampleBase,
    sumcheck,
};
use p3_field::{ExtensionField, extension::CubicTrinomialExtensionField};

fn check<F, G, E>(
    cfg: HyperFoldConfig,
    make: impl Fn(HyperFoldConfig, &[u8; 32]) -> Code<F>,
    lift: impl Fn(F) -> G,
) where
    F: Sample,
    G: SampleBase,
    E: ExtensionField<G>,
{
    let seed = [95; 32];
    let pcs = HyperFoldPcs::<G, E>::setup_raw_columns(cfg, seed, [0; 32]).unwrap();
    let mut code = make(cfg, &seed);
    assert_eq!(pcs.diagonals.levels.len(), cfg.depth() - 1);
    let mut rng = blake3::Hasher::new_derive_key("Gust raw HFC chain check").finalize_xof();
    let mut g: Vec<_> = (0..cfg.k()).map(|_| F::sample(&mut rng)).collect();
    let native: Vec<_> = (0..cfg.k()).map(|i| lift(g[gust_index(cfg, i)])).collect();
    let mut matrix = encode_raw_top(cfg, &pcs.base, &pcs.h, &pcs.diagonals, &native);
    let gust_top = code.encode_rows(g.clone(), cfg.radix(cfg.depth()));
    assert_eq!(
        matrix.values,
        gust_top
            .values
            .iter()
            .copied()
            .map(&lift)
            .collect::<Vec<_>>()
    );

    let z: Vec<_> = (0..cfg.mu)
        .map(|_| E::from_basis_coefficients_fn(|_| G::sample(&mut rng)))
        .collect();
    let native_z: Vec<_> = (0..cfg.mu)
        .map(|j| z[gust_index(cfg, 1 << j).ilog2() as usize])
        .collect();
    let canonical_native: Vec<_> = g.iter().copied().map(&lift).collect();
    let value = sumcheck::evaluate(&canonical_native, &z);
    assert_eq!(value, sumcheck::evaluate(&native, &native_z));
    let (cm, data) = pcs.commit(native.clone()).unwrap();
    let (root, _) = hyperfold_pcs::merkle_commitment::commit(matrix.clone());
    assert_eq!(cm.root, root);
    let (proof, _) = pcs.open(&cm, &data, &native_z, value).unwrap();
    pcs.verify(&cm, &native_z, value, &proof).unwrap();
    let cm_wire = hyperfold_pcs::codec::encode(&cm).unwrap();
    let proof_wire = hyperfold_pcs::codec::encode(&proof).unwrap();
    eprintln!(
        "raw {:?} mu={} chain={}: commitment={} B, opening={} B",
        cfg.backend,
        cfg.mu,
        blake3::Hash::from(cfg.chain_id(&seed, true)),
        cm_wire.len(),
        proof_wire.len()
    );

    for i in (1..=cfg.depth()).rev() {
        let r = cfg.radix(i);
        let alpha: Vec<_> = (0..r.ilog2()).map(|_| F::sample(&mut rng)).collect();
        let w = eq_table::<_, false>(&alpha);
        let b = beta(&alpha.into_iter().map(&lift).collect::<Vec<_>>());
        let mixer = LocalMatrix::new(r);
        matrix = fold_level(cfg, &mixer, &pcs.diagonals, &matrix, i, &b);
        g = g
            .chunks_exact(r)
            .map(|row| row.iter().zip(&w).map(|(&a, &b)| a * b).sum())
            .collect();
        let word = code.encode(g.clone());
        if i == 1 {
            let mut bottom = vec![G::ZERO; cfg.n(0)];
            pcs.base.encode_slice(
                &g.iter().copied().map(&lift).collect::<Vec<_>>(),
                &mut bottom,
            );
            assert_eq!(bottom, matrix.values);
            assert_eq!(bottom, word.iter().copied().map(&lift).collect::<Vec<_>>());
            break;
        }
        let expected: Vec<_> = code
            .decompose(&word, 3)
            .values
            .into_iter()
            .map(&lift)
            .collect();
        let next = code.child(3);
        assert_eq!(
            expected,
            next.encode_rows(g.clone(), 8)
                .values
                .into_iter()
                .map(&lift)
                .collect::<Vec<_>>()
        );
        // Recover both coordinate maps from native row address h and sublane s.
        let height = matrix.values.len() / 8;
        for h in 0..height {
            let mut fiber = [G::ZERO; 8];
            fiber.copy_from_slice(&matrix.values[8 * h..][..8]);
            let diags = &pcs.diagonals.levels[i - 2];
            pcs.h
                .unscale_inverse(&mut fiber, &diags.inverse[7 * h..][..7]);
            assert_eq!(fiber, expected[8 * h..][..8]);
            assert!((0..8).all(|s| matrix.values[8 * h + s] == lift(word[h + s * height])));
        }
        code = next;
    }
    // Independent lower native encoding after reindexing is exercised by the
    // top comparison; depth-zero also checks compatibility with Gold's Fp2.
    let seed_msg = vec![F::ONE; cfg.k0()];
    let native_seed = seed_msg.into_iter().map(lift).collect::<Vec<_>>();
    assert_eq!(
        encode_top(cfg, &pcs.base, &pcs.h, &pcs.diagonals, &native_seed, 0).height(),
        cfg.n(0)
    );
}

#[test]
fn raw_hyperfold_chain_matches_gust() {
    type GoldCubic = CubicTrinomialExtensionField<Goldilocks>;
    assert_eq!(<GoldExt2 as BasedVectorSpace<Goldilocks>>::DIMENSION, 2);
    for mu in [15, 16, 17] {
        let gold =
            HyperFoldConfig::testing(BaseFieldKind::Goldilocks, BaseCodeKind::Rs, mu, 8, 8, 2, 3)
                .unwrap();
        check::<Goldilocks, Goldilocks, GoldCubic>(gold, Code::hfc_rs, |x| x);
        let m127 = HyperFoldConfig::testing(BaseFieldKind::M127, BaseCodeKind::Qa, mu, 8, 8, 2, 2)
            .unwrap();
        check::<Mersenne127, NativeM127, M127Quad>(m127, Code::hfc_qa, |x| {
            NativeM127::new(x.canonical())
        });
    }
}
