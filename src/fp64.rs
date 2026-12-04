//! Canonical scalar arithmetic modulo 2^64-59, with quadratic basis U²=2.
//! This implementation is not claimed constant-time. No SIMD representation is assumed.
use core::{
    fmt,
    iter::{Product, Sum},
    ops::*,
};
use num_bigint::BigUint;
use p3_field::extension::{
    Binomial, BinomialExtensionField, BinomiallyExtendable, ExtensionAlgebra,
};
use p3_field::integers::QuotientMap;
use p3_field::{Field, Packable, PrimeCharacteristicRing, PrimeField, RawDataSerializable};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const P: u64 = u64::MAX - 58;
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct Fp64(u64);
pub type Fp64Quad = BinomialExtensionField<Fp64, 2>;
impl Fp64 {
    #[inline]
    pub const fn new(x: u64) -> Self {
        Self(if x >= P { x - P } else { x })
    }
    #[inline]
    pub const fn canonical(self) -> u64 {
        self.0
    }
    #[inline]
    const fn reduce(z: u128) -> Self {
        let t = (z as u64 as u128) + (z >> 64) * 59;
        let (s, carry) = (t as u64).overflowing_add(((t >> 64) as u64) * 59);
        if carry { Self(s + 59) } else { Self::new(s) }
    }
    pub fn pow_u128(mut self, mut e: u128) -> Self {
        let mut y = Self::ONE;
        while e != 0 {
            if e & 1 != 0 {
                y *= self;
            }
            self *= self;
            e >>= 1;
        }
        y
    }
}
impl fmt::Display for Fp64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl Serialize for Fp64 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.to_le_bytes().serialize(s)
    }
}
impl<'de> Deserialize<'de> for Fp64 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let x = u64::from_le_bytes(<[u8; 8]>::deserialize(d)?);
        if x >= P {
            return Err(serde::de::Error::custom("noncanonical Fp64"));
        }
        Ok(Self(x))
    }
}
impl Add for Fp64 {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        let (s, carry) = self.0.overflowing_add(b.0);
        Self::new(s + u64::from(carry) * 59)
    }
}
impl Sub for Fp64 {
    type Output = Self;
    #[inline]
    fn sub(self, b: Self) -> Self {
        if self.0 >= b.0 {
            Self(self.0 - b.0)
        } else {
            Self(P - (b.0 - self.0))
        }
    }
}
impl Neg for Fp64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        if self.0 == 0 { self } else { Self(P - self.0) }
    }
}
impl Mul for Fp64 {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self::reduce(u128::from(self.0) * u128::from(b.0))
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Fp64 {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self * b.inverse()
    }
}
macro_rules! assign {($t:ident,$f:ident,$op:tt)=>{impl $t for Fp64 {#[inline] fn $f(&mut self,b:Self){*self=*self $op b;}}};}
assign!(AddAssign,add_assign,+);
assign!(SubAssign,sub_assign,-);
assign!(MulAssign,mul_assign,*);
assign!(DivAssign,div_assign,/);
impl Sum for Fp64 {
    fn sum<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::ZERO, |a, b| a + b)
    }
}
impl Product for Fp64 {
    fn product<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::ONE, |a, b| a * b)
    }
}
impl PrimeCharacteristicRing for Fp64 {
    type PrimeSubfield = Self;
    const ZERO: Self = Self(0);
    const ONE: Self = Self(1);
    const TWO: Self = Self(2);
    const NEG_ONE: Self = Self(P - 1);
    fn from_prime_subfield(f: Self) -> Self {
        f
    }
    #[inline]
    fn halve(&self) -> Self {
        Self((self.0 >> 1) + (self.0 & 1) * ((P + 1) >> 1))
    }
}
impl Packable for Fp64 {}
impl RawDataSerializable for Fp64 {
    const NUM_BYTES: usize = 8;
    fn into_bytes(self) -> impl IntoIterator<Item = u8> {
        self.0.to_le_bytes()
    }
}
impl Field for Fp64 {
    type Packing = Self;
    const GENERATOR: Self = Self(2);
    fn try_inverse(&self) -> Option<Self> {
        if self.0 == 0 {
            None
        } else {
            Some(self.exp_u64(P - 2))
        }
    }
    fn order() -> BigUint {
        BigUint::from(P)
    }
}
macro_rules! unsigned {($($t:ty),*)=>{$(impl QuotientMap<$t> for Fp64 {
    fn from_int(x:$t)->Self{Self::reduce(x as u128)}
    fn from_canonical_checked(x:$t)->Option<Self>{((x as u128)<P as u128).then_some(Self(x as u64))}
    unsafe fn from_canonical_unchecked(x:$t)->Self{Self(x as u64)}
})*};}
unsigned!(u8, u16, u32, u64, u128);
macro_rules! signed {($($t:ty),*)=>{$(impl QuotientMap<$t> for Fp64 {
    fn from_int(x:$t)->Self{let x=x as i128;if x>=0{Self::reduce(x as u128)}else{-Self::reduce(x.unsigned_abs())}}
    fn from_canonical_checked(x:$t)->Option<Self>{let x=x as i128;(x.unsigned_abs()<=(P/2) as u128).then(||Self::from_int(x))}
    unsafe fn from_canonical_unchecked(x:$t)->Self{Self::from_int(x)}
})*};}
signed!(i8, i16, i32, i64, i128);
impl PrimeField for Fp64 {
    fn as_canonical_biguint(&self) -> BigUint {
        BigUint::from(self.0)
    }
}
impl ExtensionAlgebra<Self, 2, Binomial<Self>> for Fp64 {
    fn ext_mul(a: &[Self; 2], b: &[Self; 2], out: &mut [Self; 2]) {
        let ac = a[0] * b[0];
        let bd = a[1] * b[1];
        out[0] = ac + bd.double();
        out[1] = (a[0] + a[1]) * (b[0] + b[1]) - ac - bd;
    }
}
impl BinomiallyExtendable<2> for Fp64 {
    fn binomial_algebra_id() -> Vec<u8> {
        b"structured-no-table-fp64-power-basis-v1:2^64-59:X^2-2".to_vec()
    }
    const W: Self = Self::TWO;
    const DTH_ROOT: Self = Self::NEG_ONE;
    const EXT_GENERATOR: [Self; 2] = [Self(3), Self(1)];
}
