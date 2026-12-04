//! Frozen Johnson profiles. Round budgets are read verbatim from the ledger.

use crate::basefold::EXPANSION;

pub const TERMINAL_K: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rate {
    Inflated,
    Fixed,
}

/// The verbatim parameter rows and accompanying interactive error receipts.
pub struct Ledger {
    pub path: &'static str,
    pub params: &'static str,
    pub totals: &'static str,
    pub challenges: &'static str,
    pub inflation: &'static str,
}

macro_rules! ledger {
    ($dir:literal) => {
        Ledger {
            path: concat!("params/johnson/", $dir),
            params: include_str!(concat!("../params/johnson/", $dir, "/params.tsv")),
            totals: include_str!(concat!("../params/johnson/", $dir, "/totals.tsv")),
            challenges: include_str!(concat!("../params/johnson/", $dir, "/challenges.tsv")),
            inflation: include_str!(concat!("../params/johnson/", $dir, "/inflation.tsv")),
        }
    };
}

impl Ledger {
    pub fn select(field: &str, rate: Rate) -> Self {
        match (field, rate) {
            ("goldilocks", Rate::Inflated) => ledger!("rs"),
            ("goldilocks", Rate::Fixed) => ledger!("fixed-rate/rs"),
            ("p64" | "M127", Rate::Inflated) => ledger!("p8qa"),
            ("p64" | "M127", Rate::Fixed) => ledger!("fixed-rate/p8qa"),
            _ => panic!("unknown Gust field {field}"),
        }
    }

    pub fn basefold() -> Self {
        ledger!("basefold")
    }
}

#[derive(Clone, Debug)]
pub struct Stage {
    pub k: usize,
    pub n: usize,
    pub sigma: usize,
    pub w: usize,
    pub height: usize,
    pub d_base: usize,
    pub d_hat: usize,
    pub radius: usize,
    pub agreement: usize,
    pub list_size: usize,
    pub queries: usize,
    pub beep_points: Vec<usize>,
    pub shift_points: usize,
    pub degree: usize,
    pub pow_bits: usize,
}

impl Stage {
    pub fn bits(&self) -> usize {
        self.beep_points.len()
    }

    pub fn rows(&self) -> usize {
        1 << self.bits()
    }
}

pub struct Profile {
    pub rate: Rate,
    pub field: &'static str,
    pub mu: usize,
    pub commit_points: usize,
    pub stages: Vec<Stage>,
    pub(crate) header: &'static str,
    pub(crate) rows: Vec<&'static str>,
}

impl Profile {
    pub fn inflated(field: &'static str, mu: usize) -> Self {
        Self::load(field, mu, Rate::Inflated)
    }

    pub fn load(field: &'static str, mu: usize, rate: Rate) -> Self {
        let profile = Self::frozen(field, mu, rate, 2, Ledger::select(field, rate));
        if field != "goldilocks" {
            assert!(profile.stages[1..].iter().all(|s| s.bits() == 3));
        }
        profile
    }

    pub fn basefold(field: &'static str, mu: usize) -> Self {
        Self::frozen(field, mu, Rate::Inflated, EXPANSION, Ledger::basefold())
    }

    fn frozen(
        field: &'static str,
        mu: usize,
        rate: Rate,
        expansion: usize,
        ledger: Ledger,
    ) -> Self {
        let profile = Self::parse(field, mu, rate, expansion, ledger.params);
        assert_eq!(profile.stages.last().unwrap().k, TERMINAL_K);
        profile
    }

    pub(crate) fn parse(
        field: &'static str,
        mu: usize,
        rate: Rate,
        native_expansion: usize,
        tsv: &'static str,
    ) -> Self {
        let mut lines = tsv.lines();
        let header = lines.next().unwrap();
        let mut stages = Vec::new();
        let mut rows = Vec::new();
        let mut commit_points = 0;
        for line in lines {
            let mut col = line.split('\t');
            if col.next() != Some(field) || number(col.next()) != mu {
                continue;
            }
            assert_eq!(number(col.next()), stages.len());
            let stage = Stage {
                k: number(col.next()),
                n: number(col.next()),
                sigma: number(col.next()),
                w: number(col.next()),
                height: number(col.next()),
                d_base: number(col.next()),
                d_hat: number(col.next()),
                radius: number(col.next()),
                agreement: number(col.next()),
                list_size: number(col.next()),
                queries: number(col.next()),
                beep_points: col
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|v| number(Some(v)))
                    .collect(),
                shift_points: number(col.next()),
                degree: number(col.next()),
                pow_bits: number(col.next()),
            };
            assert!((1..=5).contains(&stage.bits()));
            assert_eq!(number(col.next()), stage.rows());
            let points = number(col.next());
            if stages.is_empty() {
                commit_points = points;
            } else {
                assert_eq!(points, 0);
            }
            assert!(col.next().is_none());
            rows.push(line);
            stages.push(stage);
        }
        assert!(
            !stages.is_empty(),
            "unknown Gust profile: {field} mu={mu} {rate:?}"
        );
        let mut old_k = 1 << mu;
        for (j, s) in stages.iter().enumerate() {
            assert_eq!(old_k, s.rows() * s.k);
            assert!(s.k.is_power_of_two());
            assert_eq!(s.n, native_expansion * s.k);
            assert_eq!(s.height, s.sigma * s.n);
            assert!(s.height.is_power_of_two());
            assert_eq!(s.pow_bits, 0);
            assert!(s.queries != 0 && s.beep_points.iter().all(|&m| m != 0));
            if j + 1 == stages.len() {
                assert_eq!(s.shift_points, 0);
            }
            assert!(s.d_hat <= s.height && s.radius < s.d_hat && s.list_size > 0);
            assert_eq!(s.agreement, s.height - s.radius);
            if j == 0 || rate == Rate::Fixed {
                assert_eq!((s.sigma, s.w, s.d_hat), (1, 0, s.d_base));
            }
            if j == 0 {
                let a = s.agreement as u128;
                let m = s.height as u128;
                let z = (s.height - s.d_hat) as u128;
                assert!(a * a > m * z);
                assert!(s.list_size == 1 || commit_points > 0);
            }
            old_k = s.k;
        }
        Self {
            rate,
            field,
            mu,
            commit_points,
            stages,
            header,
            rows,
        }
    }
}

fn number(value: Option<&str>) -> usize {
    value.unwrap().parse().unwrap()
}
