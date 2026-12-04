//! Runtime profiles and geometry checks for Gust and matched HyperFold.

use hyperfold_pcs::params::{BaseCodeKind, BaseFieldKind, HyperFoldConfig};
use serde::Serialize;

use crate::params::{Ledger, Profile, Rate, TERMINAL_K};

pub const TOTALS: &str = include_str!("../params/profiles/totals.tsv");
pub const EVENTS: &str = include_str!("../params/profiles/events.tsv");
pub const PARAMETERS: &str = include_str!("../params/profiles/parameters.tsv");
const NATIVE_TOTALS: &str = include_str!("../params/profiles/native/totals.tsv");
const NATIVE_STAGES: &str = include_str!("../params/profiles/native/stages.tsv");

macro_rules! ledger {
    ($family:literal, $rate:literal) => {
        Ledger {
            path: concat!("params/profiles/runtime/", $family, "/", $rate),
            params: include_str!(concat!(
                "../params/profiles/runtime/",
                $family,
                "/",
                $rate,
                "/params.tsv"
            )),
            totals: include_str!(concat!(
                "../params/profiles/runtime/",
                $family,
                "/",
                $rate,
                "/totals.tsv"
            )),
            challenges: include_str!(concat!(
                "../params/profiles/runtime/",
                $family,
                "/",
                $rate,
                "/challenges.tsv"
            )),
            inflation: include_str!(concat!(
                "../params/profiles/runtime/",
                $family,
                "/",
                $rate,
                "/inflation.tsv"
            )),
        }
    };
}

macro_rules! rate_ledger {
    ($family:literal, $rate:expr) => {
        match $rate {
            Rate::Inflated => ledger!($family, "inflated"),
            Rate::Fixed => ledger!($family, "fixed"),
        }
    };
}

const PROGRESSIVE: [usize; 5] = [1, 16, 64, 256, 1024];

pub const ADD_RS128_STATUS: &str = "certified";
pub const ADD_RS128_SECURITY_BITS: u64 = 100;

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Code {
    GoldRs,
    GoldHfcRs,
    M127HfcQa,
    M127BaseFold,
    AddRs,
    AddRs128,
}

impl Code {
    pub fn family(self) -> &'static str {
        match self {
            Self::GoldRs => "RS",
            Self::GoldHfcRs => "HFC-RS",
            Self::M127HfcQa => "P8-QA",
            Self::M127BaseFold => "BaseFold",
            Self::AddRs | Self::AddRs128 => "Add-RS",
        }
    }

    pub fn security(self) -> &'static str {
        match self {
            Self::GoldRs | Self::GoldHfcRs | Self::M127HfcQa => {
                "RBR-100 (ideal interactive, per challenge)"
            }
            Self::M127BaseFold | Self::AddRs | Self::AddRs128 => {
                "100-bit ideal interactive two-opening incl. setup"
            }
        }
    }

    pub fn ledger(self, rate: Rate) -> Ledger {
        match self {
            Self::GoldRs => rate_ledger!("RS", rate),
            Self::GoldHfcRs => rate_ledger!("HFC-RS", rate),
            Self::M127HfcQa => rate_ledger!("P8-QA", rate),
            Self::M127BaseFold => rate_ledger!("BaseFold", rate),
            Self::AddRs => rate_ledger!("Add-RS", rate),
            Self::AddRs128 => rate_ledger!("Add-RS-BF128", rate),
        }
    }

    pub fn field(self) -> &'static str {
        match self {
            Self::GoldRs | Self::GoldHfcRs => "goldilocks",
            Self::M127HfcQa | Self::M127BaseFold => "M127",
            Self::AddRs => "binary64",
            Self::AddRs128 => "binary128",
        }
    }

    /// Native map and field selection only, not a selectable benchmark preset.
    pub fn native_hfc_geometry(self, mu: usize) -> Option<HyperFoldConfig> {
        let (field, base, degree) = match self {
            Self::GoldHfcRs => (BaseFieldKind::Goldilocks, BaseCodeKind::Rs, 3),
            Self::M127HfcQa => (BaseFieldKind::M127, BaseCodeKind::Qa, 2),
            _ => return None,
        };
        assert!([24, 26, 28].contains(&mu));
        Some(HyperFoldConfig::testing(field, base, mu, 8, 8, 2, degree).unwrap())
    }

    pub fn geometry(self, mu: usize, rate: Rate) -> Vec<StageGeometry> {
        assert!([24, 26, 28].contains(&mu));
        let remaining = mu - TERMINAL_K.ilog2() as usize;
        let bits = match self {
            // The residual is at the top; the remaining mother-code maps are P8.
            Self::GoldHfcRs | Self::M127HfcQa => (remaining % 3 != 0)
                .then_some(remaining % 3)
                .into_iter()
                .chain(std::iter::repeat_n(3, remaining / 3))
                .collect::<Vec<_>>(),
            _ => std::iter::repeat_n(4, remaining / 4)
                .chain((remaining % 4 != 0).then_some(remaining % 4))
                .collect(),
        };
        let mut k = 1usize << mu;
        bits.into_iter()
            .enumerate()
            .map(|(j, bits)| {
                k >>= bits;
                let n = 2 * k;
                let sigma = match rate {
                    Rate::Fixed => 1,
                    Rate::Inflated => PROGRESSIVE[j.min(PROGRESSIVE.len() - 1)],
                };
                let symbol_bytes = if j == 0
                    && !matches!(self, Self::M127HfcQa | Self::M127BaseFold | Self::AddRs128)
                {
                    8
                } else {
                    16
                };
                let height = n * sigma;
                let rows = 1 << bits;
                StageGeometry {
                    k,
                    n,
                    bits,
                    rows,
                    height,
                    sigma,
                    symbol_bytes,
                }
            })
            .collect()
    }

    pub fn profile(self, mu: usize, rate: Rate) -> Profile {
        let profile = Profile::parse(self.field(), mu, rate, 2, self.ledger(rate).params);
        let geometry = self.geometry(mu, rate);
        assert_eq!(profile.stages.len(), geometry.len());
        assert_eq!(profile.commit_points, 1);
        for (s, g) in profile.stages.iter().zip(geometry) {
            assert_eq!(
                (s.k, s.n, s.rows(), s.sigma, s.height),
                (g.k, g.n, g.rows, g.sigma, g.height)
            );
        }
        profile
    }
}

/// Verbatim native receipt and reconciled runtime geometry. The native legacy
/// `certified` flag stays false: that flag only recognizes the old preset table.
pub struct NativeHfc {
    pub config: HyperFoldConfig,
    pub total: &'static str,
    pub stages: Vec<&'static str>,
    pub two_open_bits: &'static str,
}

impl NativeHfc {
    pub fn digest(&self) -> [u8; 32] {
        // The original domain binds the native setup ID.
        let mut h = blake3::Hasher::new_derive_key("Gust Section 7 matched HyperFold receipt v1");
        for line in std::iter::once(self.total).chain(self.stages.iter().copied()) {
            h.update(line.as_bytes());
            h.update(b"\n");
        }
        *h.finalize().as_bytes()
    }

    pub fn load(code: Code, mu: usize) -> Self {
        let mut config = code.native_hfc_geometry(mu).expect("paired HFC family");
        let chosen = |tsv: &'static str| {
            tsv.lines()
                .skip(1)
                .filter(|row| {
                    let mut cols = row.split('\t');
                    cols.next() == Some(code.field())
                        && cols.next().unwrap().parse::<usize>().unwrap() == mu
                })
                .collect::<Vec<_>>()
        };
        let totals = chosen(NATIVE_TOTALS);
        let [total] = totals[..] else {
            panic!("missing or duplicate native totals")
        };
        let stages = chosen(NATIVE_STAGES);
        let c: Vec<_> = total.split('\t').collect();
        assert_eq!(
            (c.len(), c[2], c[4], c[12], c[14], c[15]),
            (25, "raw-interleaved-column", "0", "1/1048576", "1", "1")
        );
        let num = |j: usize| c[j].parse::<usize>().unwrap();
        assert_eq!(num(3), config.extension_degree);
        assert_eq!(
            (num(5), num(6), num(7), num(8)),
            (
                config.n(config.depth()),
                config.n(config.depth() - 1),
                config.radix(config.depth()),
                config.k0()
            )
        );
        assert_eq!(stages.len(), num(23));
        config.num_queries = num(18);
        config.validate().unwrap();
        assert_eq!(num(24), stages.len() * config.num_queries);
        assert!(c[20].parse::<f64>().unwrap() >= 100.0);
        let radices = (1..=config.depth()).rev().map(|i| config.radix(i));
        assert!(
            radices
                .clone()
                .eq(c[9].split(',').map(|x| x.parse::<usize>().unwrap()))
        );
        let gust = code.profile(mu, Rate::Inflated);
        for (j, ((row, r), gs)) in stages.iter().zip(radices).zip(gust.stages).enumerate() {
            let cells: Vec<_> = row.split('\t').collect();
            let n = |i: usize| cells[i].parse::<usize>().unwrap();
            assert_eq!(
                (n(2), n(3), n(4), n(5), n(6), n(7), n(9)),
                (j, r, gs.bits(), gs.n, gs.k, gs.d_base, config.num_queries)
            );
            assert_eq!(cells[10], if j == 0 { "base" } else { "challenge" });
        }
        Self {
            config,
            total,
            stages,
            two_open_bits: c[20],
        }
    }
}

#[derive(Serialize)]
pub struct StageGeometry {
    pub k: usize,
    pub n: usize,
    pub bits: usize,
    pub rows: usize,
    pub height: usize,
    pub sigma: usize,
    pub symbol_bytes: usize,
}
