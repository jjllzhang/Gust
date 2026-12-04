use std::{array, collections::BTreeSet};

use gust::{
    codes::Code,
    fields::{Fp64, Fp64Quad, GOLD_MODULUS, GoldExt2, Goldilocks, Mersenne127, Sample},
    gust::{Commitment, OpenTimings, Pcs, Proof, Variant, VerifyMode},
    inflate::SparseParity,
    merkle::{HashCounts, OpenRows, commit, unique},
    params::{Profile, Rate, TERMINAL_K},
};
use p3_field::{
    Algebra, BasedVectorSpace, ExtensionField, Field, PrimeCharacteristicRing, TwoAdicField,
};
use p3_matrix::{Matrix, dense::RowMajorMatrix};

const SEED: [u8; 32] = [17; 32];

fn fixture(label: &[u8]) -> blake3::OutputReader {
    let mut hash = blake3::Hasher::new_keyed(&SEED);
    hash.update(label);
    hash.finalize_xof()
}

fn gold_column(k: usize, h: usize) -> Vec<Goldilocks> {
    let exponent = (GOLD_MODULUS - 1) / (2 * k) as u64;
    let g = Goldilocks::new(7).exp_u64(exponent);
    g.exp_u64(h as u64).powers().take(k).collect()
}

fn setup_tape(role: &[u8], level: usize, address: usize) -> blake3::OutputReader {
    let mut hash = blake3::Hasher::new_keyed(&SEED);
    hash.update(b"gust/setup/v1");
    hash.update(&(role.len() as u64).to_le_bytes());
    hash.update(role);
    hash.update(&(level as u64).to_le_bytes());
    hash.update(&(address as u64).to_le_bytes());
    hash.finalize_xof()
}

fn nonzero<F: Sample>(tape: &mut blake3::OutputReader) -> F {
    std::iter::repeat_with(|| F::sample(tape))
        .find(|v| *v != F::ZERO)
        .unwrap()
}

fn p8qa_column<F: Sample>(k: usize, seed_k: usize, mut h: usize) -> Vec<F> {
    let seed_n = 2 * seed_k;
    let mut stride = 2 * k;
    let mut factors = Vec::new();
    while stride > seed_n {
        stride /= 8;
        let s = h / stride;
        h %= stride;
        let level = ((stride / seed_n).ilog2() / 3) as usize;
        let mut tape = setup_tape(b"p8qa-diagonal", level, h);
        let coeffs: [F; 8] = array::from_fn(|b| {
            let scale = if b == 0 { F::ONE } else { nonzero(&mut tape) };
            let pascal = (0..b).fold(1, |c, i| c * (s + b - i) / (i + 1));
            scale * F::from_usize(pascal)
        });
        factors.push(coeffs);
    }
    let kernel: Vec<F> = if h >= seed_k {
        let units: Vec<F> = (0..seed_k)
            .map(|u| nonzero(&mut setup_tape(b"p8qa-base", 0, u)))
            .collect();
        (0..seed_k)
            .map(|v| {
                let mask = (h - seed_k) ^ v;
                units
                    .iter()
                    .enumerate()
                    .map(|(u, &x)| {
                        if (u & mask).count_ones().is_multiple_of(2) {
                            x
                        } else {
                            -x
                        }
                    })
                    .sum::<F>()
                    * F::from_usize(seed_k).inverse()
            })
            .collect()
    } else {
        (0..seed_k)
            .map(|v| if v == h { F::ONE } else { F::ZERO })
            .collect()
    };
    (0..k)
        .map(|mut v| {
            let mut coeff = F::ONE;
            for factor in &factors {
                coeff *= factor[v % 8];
                v /= 8;
            }
            coeff * kernel[v]
        })
        .collect()
}

fn dot_base<F: Field, E: Field + Algebra<F>>(a: &[E], b: &[F]) -> E {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn check_encode<F: Sample, E: Sample + Algebra<F> + BasedVectorSpace<F>>(
    code: &Code<F>,
    column: impl Fn(usize) -> Vec<F>,
    rows: usize,
    bits: usize,
) {
    let k = code.dimension();
    let mut tape = fixture(b"layout/encode");
    let msg: Vec<E> = (0..rows * k).map(|_| E::sample(&mut tape)).collect();
    let encoded = code.encode_rows(msg.clone(), rows);
    assert_eq!((encoded.height(), encoded.width), (2 * k, rows));
    for (h, row) in encoded.values.chunks_exact(rows).enumerate() {
        let g = column(h);
        for u in 0..rows {
            let want = (0..k).map(|v| msg[rows * v + u] * g[v]).sum::<E>();
            assert_eq!(row[u], want, "coordinate {h}, lane {u}");
        }
    }
    let scalar: Vec<E> = (0..k).map(|_| E::sample(&mut tape)).collect();
    let word = code.encode(scalar.clone());
    for (h, &symbol) in word.iter().enumerate() {
        assert_eq!(symbol, dot_base(&scalar, &column(h)));
    }
    let decomposed = code.decompose(&word, bits);
    let reencoded = code.child(bits).encode_rows(scalar, 1 << bits);
    assert_eq!(decomposed, reencoded);
}

#[test]
fn encode_decompose_matches_naive() {
    for log_n in 1..=25 {
        let n = 1u64 << log_n;
        let g = Goldilocks::new(7).exp_u64((GOLD_MODULUS - 1) / n);
        assert_eq!(g, Goldilocks::two_adic_generator(log_n));
        assert_eq!(g.exp_u64(n), Goldilocks::ONE);
        assert_ne!(g.exp_u64(n / 2), Goldilocks::ONE);
    }

    let x = GoldExt2::from_basis_coefficients_fn(Goldilocks::from_usize);
    assert_eq!(x.square(), GoldExt2::from(Goldilocks::new(7)));
    let u = Fp64Quad::from_basis_coefficients_fn(Fp64::from_usize);
    assert_eq!(u.square(), Fp64Quad::from(Fp64::new(2)));

    let rs = Code::rs(32);
    check_encode::<_, Goldilocks>(&rs, |h| gold_column(32, h), 16, 4);
    check_encode::<_, GoldExt2>(&rs, |h| gold_column(32, h), 4, 2);

    let fp64 = Code::<Fp64>::p8qa(128, 2, &SEED);
    check_encode::<_, Fp64>(&fp64, |h| p8qa_column(128, 2, h), 2, 3);
    check_encode::<_, Fp64Quad>(&fp64, |h| p8qa_column(128, 2, h), 8, 3);

    let m127 = Code::<Mersenne127>::p8qa(128, 2, &SEED);
    check_encode::<_, Mersenne127>(&m127, |h| p8qa_column(128, 2, h), 4, 3);
}

fn check_inflate<F: Sample, E: Sample + Algebra<F>>(rows: usize, weight: usize) {
    let mut tape = fixture(b"inflate/message");
    let n = 32;
    let height = 2 * n;
    let native: Vec<E> = (0..n * rows).map(|_| E::sample(&mut tape)).collect();
    let mut actual = RowMajorMatrix::new(native.clone(), rows);
    for stage in [0, 2] {
        SparseParity::<F>::new(n, n, 0, stage, &SEED).fill_parity(&mut actual);
        assert_eq!(actual.values, native);
    }

    let parity = SparseParity::<F>::new(n, height, weight, 1, &SEED);
    parity.fill_parity(&mut actual);
    assert_eq!(&actual.values[..n * rows], &native);
    for address in 0..height {
        let mut dense = vec![F::ZERO; n];
        let terms: Vec<_> = parity.column_terms(address).collect();
        if address < n {
            assert_eq!(terms, [(address, F::ONE)]);
        } else {
            assert_eq!(terms.len(), weight);
            assert_eq!(
                terms.iter().map(|&(i, _)| i).collect::<BTreeSet<_>>().len(),
                weight
            );
        }
        for (r, coeff) in terms {
            dense[r] = coeff;
        }
        for u in 0..rows {
            let want: E = (0..n).map(|r| native[r * rows + u] * dense[r]).sum();
            assert_eq!(actual.values[address * rows + u], want);
        }
    }

    // Honest packed-column authentication; paths are deduped, not the algebraic queries.
    let queries = [n + 3, 0, height - 1, n + 3];
    let indices = unique(&queries);
    let selected: Vec<_> = indices
        .iter()
        .map(|&i| actual.values[i * rows..][..rows].to_vec())
        .collect();
    let (root, tree) = commit(actual);
    let opening = OpenRows::open(&tree, &indices);
    assert_eq!(opening.rows, selected);
    let counts = HashCounts::enabled();
    assert!(opening.verify(&counts, root, height, rows, &indices));
    assert!(counts.total() >= indices.len());
}

#[test]
fn inflate_matches_naive() {
    check_inflate::<Goldilocks, Goldilocks>(4, 16);
    check_inflate::<Goldilocks, GoldExt2>(16, 12);
    check_inflate::<Fp64, Fp64Quad>(8, 25);
    check_inflate::<Mersenne127, Mersenne127>(8, 17);
}

fn check_columns<F: Sample, E: Sample + Algebra<F> + BasedVectorSpace<F>>(
    code: &Code<F>,
    reference_column: impl Fn(usize) -> Vec<F>,
    bits: usize,
) {
    let rows = 1 << bits;
    let n = code.length();
    let k = code.dimension();
    let parity = SparseParity::<F>::new(n, 2 * n, 16, 1, &SEED);
    let mut tape = fixture(b"column/message");
    let msg: Vec<E> = (0..k).map(|_| E::sample(&mut tape)).collect();
    let encoded = code.encode(msg.clone());
    let alpha: Vec<E> = (0..bits).map(|_| E::sample(&mut tape)).collect();
    let eq: Vec<_> = (0..rows).map(|u| naive_eq(&alpha, u)).collect();
    let mut folded = msg.clone();
    for &a in &alpha {
        folded = folded
            .chunks_exact(2)
            .map(|v| (E::ONE - a) * v[0] + a * v[1])
            .collect();
    }
    let child = code.child(bits);
    let child_encoded = child.encode(folded.clone());
    for _ in 0..6 {
        let mut bytes = [0; 8];
        tape.fill(&mut bytes);
        let h = (u64::from_le_bytes(bytes) as usize) & (n - 1);
        for address in [h, n + h] {
            let mut y = vec![E::ZERO; n];
            let mut expanded = vec![F::ZERO; k];
            let mut contraction = vec![E::ZERO; folded.len()];
            let mut encoded_sum = E::ZERO;
            let mut folded_sum = E::ZERO;
            let scale = E::sample(&mut tape);
            for (r, p) in parity.column_terms(address) {
                y[r] += scale * p;
                encoded_sum += encoded[r] * p;
                let dense = reference_column(r);
                assert_eq!(code.column(r), dense);
                for (w, c) in expanded.iter_mut().zip(dense) {
                    *w += c * p;
                }
                let (at, factor) = code.contract_column(r, &alpha, &eq);
                folded_sum += child_encoded[at] * factor * p;
                for (w, c) in contraction.iter_mut().zip(child.column(at)) {
                    *w += factor * c * p;
                }
            }
            let transposed = code.transpose_encode(y);
            assert_eq!(
                transposed,
                expanded.iter().map(|&c| scale * c).collect::<Vec<_>>()
            );
            assert_eq!(
                msg.iter().zip(transposed).map(|(&a, b)| a * b).sum::<E>(),
                scale * encoded_sum
            );
            let folded_column: Vec<E> = expanded
                .chunks_exact(rows)
                .map(|row| dot_base(&eq, row))
                .collect();
            assert_eq!(contraction, folded_column);
            assert_eq!(
                folded
                    .iter()
                    .zip(folded_column)
                    .map(|(&a, b)| a * b)
                    .sum::<E>(),
                folded_sum
            );
        }
    }
}

#[test]
fn column_matches_naive() {
    for bits in [2, 4] {
        check_columns::<_, GoldExt2>(&Code::rs(32), |h| gold_column(32, h), bits);
    }
    check_columns::<_, Fp64Quad>(
        &Code::<Fp64>::p8qa(128, 2, &SEED),
        |h| p8qa_column(128, 2, h),
        3,
    );
    check_columns::<_, Mersenne127>(
        &Code::<Mersenne127>::p8qa(128, 2, &SEED),
        |h| p8qa_column(128, 2, h),
        3,
    );
}

fn naive_eq<E: Field>(point: &[E], index: usize) -> E {
    point
        .iter()
        .enumerate()
        .map(|(bit, &x)| {
            if index & (1 << bit) != 0 {
                x
            } else {
                E::ONE - x
            }
        })
        .product()
}

fn setup_seed(field: &[u8], mu: usize) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("Gust correctness fixture only");
    h.update(&(mu as u64).to_le_bytes());
    h.update(field);
    *h.finalize().as_bytes()
}

// An independent multilinear evaluator: fold adjacent values directly instead
// of forming the equality table used by the prover.
fn naive_evaluation<F: Sample, E: Sample + Algebra<F>>(message: &[F], point: &[E]) -> E {
    let first = point[0];
    let mut g: Vec<_> = message
        .chunks_exact(2)
        .map(|x| (E::ONE - first) * x[0] + first * x[1])
        .collect();
    for &a in &point[1..] {
        for i in 0..g.len() / 2 {
            g[i] = (E::ONE - a) * g[2 * i] + a * g[2 * i + 1];
        }
        g.truncate(g.len() / 2);
    }
    g[0]
}

fn check_pcs<F: Sample, E: Sample + ExtensionField<F>>(
    pcs: Pcs<F, E>,
    pools: (&rayon::ThreadPool, &rayon::ThreadPool),
    expected_queries: usize,
) {
    let mu = pcs.profile().mu;
    let mut tape = fixture(b"pcs/table-and-point");
    let message: Vec<_> = (0..1 << mu).map(|_| F::sample(&mut tape)).collect();
    let point: Vec<_> = (0..mu).map(|_| E::sample(&mut tape)).collect();
    let value = naive_evaluation(&message, &point);
    assert_eq!(pcs.evaluate(&message, &point), value);
    let (cm, data) = pcs.commit(message);
    let cm_wire = cm.to_bytes();
    let points = pcs.profile().commit_points;
    assert!(points > 0);
    assert_eq!(cm_wire.len(), 32 + points * E::NUM_BYTES);
    assert_eq!(Commitment::from_bytes(&cm_wire, points).unwrap(), cm);

    let mut gust_parts = OpenTimings::default();
    let (proof, digest) = pcs.open_profiled(&data, &point, value, Variant::Gust, &mut gust_parts);
    assert!(!gust_parts.fold.is_zero());
    assert_eq!(proof.terminal_message().len(), TERMINAL_K);
    let wire = proof.to_bytes();
    let decoded = Proof::from_bytes(&wire).unwrap();
    assert_eq!(wire, decoded.to_bytes());

    let mut parts = OpenTimings::default();
    let (reencoded, transcript) =
        pcs.open_profiled(&data, &point, value, Variant::Reencode, &mut parts);
    assert!(parts.fold.is_zero());
    assert_eq!(transcript, digest);
    assert_eq!(wire, reencoded.to_bytes());

    let verify = |mode| pcs.verify(&cm, &point, value, &decoded, mode).unwrap();
    let reference = pools.0.install(|| verify(VerifyMode::Naive));
    for pool in [pools.0, pools.1] {
        for mode in [VerifyMode::Dedup, VerifyMode::Naive] {
            let result = pool.install(|| verify(mode));
            assert_eq!(result.transcript, digest);
            assert_eq!(result.queries, expected_queries);
            assert_eq!(result.terminal_weights, reference.terminal_weights);
            assert_eq!(result.hashes, reference.hashes);
            assert!(result.hashes > 0);
        }
    }
}

#[test]
fn e2e_completeness_and_variants_agree() {
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let pools = (&serial, &parallel);
    check_pcs(
        Pcs::<Goldilocks, GoldExt2>::setup(20, &setup_seed(b"goldilocks", 20)),
        pools,
        400,
    );
    check_pcs(
        Pcs::<Fp64, Fp64Quad>::setup(20, &setup_seed(b"p64", 20)),
        pools,
        882,
    );
    check_pcs(
        Pcs::<Mersenne127, Mersenne127>::setup(20, &setup_seed(b"m127", 20)),
        pools,
        518,
    );
}

#[test]
fn frozen_fold_schedules() {
    let rows = |p: &Profile| p.stages.iter().map(|s| s.rows()).collect::<Vec<_>>();
    for (mu, expected) in [
        (20, vec![16, 16, 16]),
        (22, vec![16, 16, 16, 4]),
        (24, vec![16; 4]),
        (26, vec![16, 16, 16, 16, 4]),
        (28, vec![16; 5]),
    ] {
        assert_eq!(rows(&Profile::inflated("goldilocks", mu)), expected);
        if mu >= 24 {
            for field in ["goldilocks", "M127"] {
                assert_eq!(rows(&Profile::basefold(field, mu)), expected);
            }
        }
    }
    for field in ["p64", "M127"] {
        for (mu, top, later) in [(20, 8, 3), (22, 4, 4), (24, 2, 5), (26, 8, 5), (28, 4, 6)] {
            let p = Profile::inflated(field, mu);
            assert_eq!(p.stages[0].rows(), top);
            assert_eq!(p.stages.len(), later + 1);
            assert!(p.stages[1..].iter().all(|s| s.rows() == 8));
        }
    }
    for field in ["goldilocks", "p64", "M127"] {
        for mu in [24, 28] {
            let p = Profile::load(field, mu, Rate::Fixed);
            let a = Profile::inflated(field, mu);
            assert_eq!(rows(&p), rows(&a));
            assert_eq!(p.commit_points, a.commit_points);
            assert!(p.stages.iter().all(|s| s.sigma == 1 && s.w == 0));
        }
    }
}
