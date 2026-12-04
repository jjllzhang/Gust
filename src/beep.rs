//! One low-bit binary BEEP reduction.

use p3_field::{ExtensionField, Field};
use p3_multilinear_util::{point::Point, poly::PolyView, split_eq::SplitEq};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{fields::Sample, transcript::Transcript};

#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Message<E: Sample> {
    #[serde(with = "crate::wire::vector")]
    pub b0: Vec<E>,
    #[serde(with = "crate::wire::vector")]
    pub b1: Vec<E>,
    #[serde(with = "crate::wire::pair")]
    pub c0c2: [E; 2],
}

impl<E: Sample> Message<E> {
    pub fn coefficients(&self, claim: E) -> [E; 3] {
        let [c0, c2] = self.c0c2;
        [c0, claim - c0.double() - c2, c2]
    }
}

pub struct VerifierStep<E> {
    pub points: Vec<Vec<E>>,
    pub alpha: E,
    pub beta: Vec<E>,
    pub claim: E,
}

pub(crate) struct ProverStep<E: Sample> {
    pub message: Message<E>,
    pub folded: Vec<E>,
    pub alpha: E,
    pub claim: E,
}

/// A weight term a(u)b(v), and y(u) = sum_v M[u,v] b(v). Only the
/// low-bit lane vectors change during a macro-stage; b is carried onward.
pub(crate) struct RankOne<E> {
    pub a: Vec<E>,
    pub y: Vec<E>,
    pub tail: Tail<E>,
}

pub(crate) enum Tail<E> {
    Equality(Vec<E>),
    Native(usize),
}

impl<E: Field> RankOne<E> {
    pub fn equality<T: Field>(g: &[T], point: &[E], rows: usize, coefficient: E) -> Self
    where
        E: ExtensionField<T>,
    {
        let (low, high) = point.split_at(rows.ilog2() as usize);
        let mut term = Self {
            a: eq_table::<_, false>(low),
            y: project(g, high, rows),
            tail: Tail::Equality(high.to_vec()),
        };
        term.scale(coefficient);
        term
    }

    pub fn value(&self) -> E {
        self.a.iter().zip(&self.y).map(|(&a, &y)| a * y).sum()
    }

    pub fn scale(&mut self, scale: E) {
        for a in &mut self.a {
            *a *= scale;
        }
    }

    fn coefficients(&self) -> (E, E) {
        self.a
            .chunks_exact(2)
            .zip(self.y.chunks_exact(2))
            .fold((E::ZERO, E::ZERO), |(c0, c2), (a, y)| {
                (c0 + a[0] * y[0], c2 + (a[1] - a[0]) * (y[1] - y[0]))
            })
    }

    fn restrict(&mut self, alpha: E) {
        fold_lanes(&mut self.a, alpha);
        fold_lanes(&mut self.y, alpha);
    }
}

fn fold_lanes<E: Field>(lane: &mut Vec<E>, alpha: E) {
    let half = lane.len() / 2;
    for i in 0..half {
        let (even, odd) = (lane[2 * i], lane[2 * i + 1]);
        lane[i] = even + alpha * (odd - even);
    }
    lane.truncate(half);
}

fn project<T: Field, E: ExtensionField<T>>(g: &[T], high: &[E], rows: usize) -> Vec<E> {
    assert_eq!(g.len(), rows << high.len());
    // Plonky3 binds a high-bit prefix in MSB order. Reverse the view,
    // not the transcript point, leaving the low lanes in Gust order.
    let prefix = Point::new(high.iter().rev().copied().collect());
    SplitEq::<T, E>::new_packed(&prefix, E::ONE)
        .compress_prefix(PolyView::new(g))
        .as_slice()
        .to_vec()
}

fn reduce<E: Sample>(
    transcript: &mut Transcript,
    msg: &Message<E>,
    points: Vec<Vec<E>>,
    old_claim: E,
) -> VerifierStep<E> {
    transcript.scalars(b"beep-even-fingerprints", &msg.b0);
    transcript.scalars(b"beep-odd-fingerprints", &msg.b1);
    transcript.scalars(b"beep-c0-c2", &msg.c0c2);
    let alpha = transcript.vector::<E>(b"beep-alpha", 1)[0];
    let beta = transcript.vector::<E>(b"beep-batch", 1 + points.len());
    let [c0, c1, c2] = msg.coefficients(old_claim);
    let h_alpha = c0 + alpha * (c1 + alpha * c2);
    let claim = beta[0] * h_alpha
        + msg
            .b0
            .iter()
            .zip(&msg.b1)
            .zip(&beta[1..])
            .map(|((&a, &b), &s)| (a + alpha * (b - a)) * s)
            .sum::<E>();
    VerifierStep {
        points,
        alpha,
        beta,
        claim,
    }
}

pub fn verifier_step<E: Sample>(
    transcript: &mut Transcript,
    msg: &Message<E>,
    log_k: usize,
    fingerprints: usize,
    claim: E,
) -> Option<VerifierStep<E>> {
    if msg.b0.len() != fingerprints || msg.b1.len() != fingerprints {
        return None;
    }
    let points = transcript.points(b"beep-fingerprint-points", fingerprints, log_k);
    Some(reduce(transcript, msg, points, claim))
}

/// `T` is the base field only in the first round; the first fold produces E.
pub(crate) fn prover_step<T: Field, E: Sample + ExtensionField<T>>(
    transcript: &mut Transcript,
    g: &[T],
    terms: &mut Vec<RankOne<E>>,
    fingerprints: usize,
    claim: E,
) -> ProverStep<E> {
    assert!(g.len() >= 2 && g.len().is_power_of_two());
    let rows = terms[0].a.len();
    let log_k = (g.len().ilog2() - 1) as usize;
    let points = transcript.points(b"beep-fingerprint-points", fingerprints, log_k);
    let mut added = Vec::with_capacity(fingerprints);
    let (b0, b1) = points
        .iter()
        .map(|point| {
            // The fingerprint does not bind the parity bit. Compress the high
            // coordinates once and retain the lane contractions for the new term.
            let (low, high) = point.split_at(rows.ilog2() as usize - 1);
            let a = eq_table::<_, false>(low);
            let y = project(g, high, rows);
            let mut b = [E::ZERO; 2];
            for (&x, y) in a.iter().zip(y.chunks_exact(2)) {
                b[0] += x * y[0];
                b[1] += x * y[1];
            }
            added.push(RankOne {
                a,
                y,
                tail: Tail::Equality(high.to_vec()),
            });
            (b[0], b[1])
        })
        .unzip();
    let (c0, c2) = terms
        .iter()
        .map(RankOne::coefficients)
        .fold((E::ZERO, E::ZERO), |(a, b), (c, d)| (a + c, b + d));
    let message = Message {
        b0,
        b1,
        c0c2: [c0, c2],
    };
    let result = reduce(transcript, &message, points, claim);
    let alpha = result.alpha;
    for term in terms.iter_mut() {
        term.restrict(alpha);
        term.scale(result.beta[0]);
    }
    terms.extend(
        added
            .into_iter()
            .zip(&result.beta[1..])
            .map(|(mut term, &beta)| {
                fold_lanes(&mut term.y, alpha);
                term.scale(beta);
                term
            }),
    );
    let folded = g
        .par_chunks_exact(2)
        .map(|a| E::from(a[0]) + alpha * (a[1] - a[0]))
        .collect();
    ProverStep {
        message,
        folded,
        alpha,
        claim: result.claim,
    }
}

/// Equality weights with point coordinate zero binding the least significant bit.
pub(crate) fn eq_table<E: Field, const PARALLEL: bool>(point: &[E]) -> Vec<E> {
    let mut eq = Vec::with_capacity(1 << point.len());
    eq.push(E::ONE);
    for &a in point {
        let n = eq.len();
        eq.resize(2 * n, E::ZERO);
        let (low, high) = eq.split_at_mut(n);
        let split = |(l, h): (&mut E, &mut E)| {
            *h = *l * a;
            *l -= *h;
        };
        if PARALLEL && n >= 1024 {
            low.par_iter_mut().zip(high).for_each(split);
        } else {
            low.iter_mut().zip(high).for_each(split);
        }
    }
    eq
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::{
        BinaryField64, BinaryField128, Fp64, Fp64Quad, GoldExt2, Goldilocks, Mersenne127,
    };

    fn dense_eq<E: Field>(p: &[E], i: usize) -> E {
        p.iter()
            .enumerate()
            .map(|(b, &x)| if i >> b & 1 == 0 { E::ONE - x } else { x })
            .product()
    }

    fn check<F: Sample, E: Sample + ExtensionField<F>>() {
        let mut rng = blake3::Hasher::new_derive_key("Gust BEEP rank-one test").finalize_xof();
        let g: Vec<_> = (0..128).map(|_| F::sample(&mut rng)).collect();
        let p: Vec<_> = (0..7).map(|_| E::sample(&mut rng)).collect();
        let a: Vec<_> = (0..8).map(|_| E::sample(&mut rng)).collect();
        let b: Vec<_> = (0..16).map(|_| F::sample(&mut rng)).collect();
        let y = (0..8)
            .map(|u| {
                b.iter()
                    .enumerate()
                    .map(|(v, &x)| E::from(x * g[8 * v + u]))
                    .sum()
            })
            .collect();
        let mut terms = vec![
            RankOne::equality(&g, &p, 8, E::ONE),
            RankOne {
                a: a.clone(),
                y,
                tail: Tail::Native(0),
            },
        ];
        let mut w: Vec<_> = (0..g.len())
            .map(|i| dense_eq(&p, i) + a[i % 8] * b[i / 8])
            .collect();
        let mut claim: E = w.iter().zip(&g).map(|(&a, &x)| a * x).sum();
        let mut prover = Transcript::new();
        let mut verifier = Transcript::new();

        fn round<T: Field, E: Sample + ExtensionField<T>>(
            g: &[T],
            w: &mut Vec<E>,
            terms: &mut Vec<RankOne<E>>,
            claim: &mut E,
            prover: &mut Transcript,
            verifier: &mut Transcript,
            count: usize,
        ) -> Vec<E> {
            let step = prover_step(prover, g, terms, count, *claim);
            let next = verifier_step(
                verifier,
                &step.message,
                step.folded.len().ilog2() as usize,
                count,
                *claim,
            )
            .unwrap();
            let dense = |x: E| {
                g.chunks_exact(2)
                    .zip(w.chunks_exact(2))
                    .map(|(g, w)| (E::from(g[0]) + x * (g[1] - g[0])) * (w[0] + x * (w[1] - w[0])))
                    .sum::<E>()
            };
            let [c0, c1, c2] = step.message.coefficients(*claim);
            for x in [E::ZERO, E::ONE, next.alpha] {
                assert_eq!(c0 + x * (c1 + x * c2), dense(x));
            }
            for (j, p) in next.points.iter().enumerate() {
                for (bit, got) in [step.message.b0[j], step.message.b1[j]]
                    .into_iter()
                    .enumerate()
                {
                    assert_eq!(
                        got,
                        (0..g.len() / 2)
                            .map(|i| dense_eq(p, i) * g[2 * i + bit])
                            .sum()
                    );
                }
            }
            fold_lanes(w, next.alpha);
            for (i, x) in w.iter_mut().enumerate() {
                *x *= next.beta[0];
                for (p, &c) in next.points.iter().zip(&next.beta[1..]) {
                    *x += c * dense_eq(p, i);
                }
            }
            *claim = next.claim;
            assert_eq!(step.claim, next.claim);
            assert_eq!(*claim, terms.iter().map(RankOne::value).sum());
            assert_eq!(
                *claim,
                w.iter().zip(&step.folded).map(|(&a, &b)| a * b).sum()
            );
            assert_eq!(prover.digest(), verifier.digest());
            step.folded
        }

        let mut folded = round(
            &g,
            &mut w,
            &mut terms,
            &mut claim,
            &mut prover,
            &mut verifier,
            3,
        );
        for count in [1, 2] {
            folded = round::<E, E>(
                &folded,
                &mut w,
                &mut terms,
                &mut claim,
                &mut prover,
                &mut verifier,
                count,
            );
        }
    }

    #[test]
    fn beep_step_matches_naive() {
        check::<Goldilocks, GoldExt2>();
        check::<Fp64, Fp64Quad>();
        check::<Mersenne127, Mersenne127>();
        check::<BinaryField64, BinaryField128>();
    }
}
