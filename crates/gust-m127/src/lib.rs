//! Canonical scalar M127 arithmetic.
//! This implementation is not claimed constant-time. No SIMD representation is assumed.
use core::{
    fmt,
    iter::{Product, Sum},
    ops::*,
};
use num_bigint::BigUint;
use p3_field::integers::QuotientMap;
use p3_field::{Field, Packable, PrimeCharacteristicRing, PrimeField, RawDataSerializable};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const P: u128 = (1u128 << 127) - 1;
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct Mersenne127(u128);
impl Mersenne127 {
    pub const fn new(x: u128) -> Self {
        let s = (x & P) + (x >> 127);
        Self(if s >= P { s - P } else { s })
    }
    pub const fn canonical(self) -> u128 {
        self.0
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
impl fmt::Display for Mersenne127 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl Serialize for Mersenne127 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.to_le_bytes().serialize(s)
    }
}
impl<'de> Deserialize<'de> for Mersenne127 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let x = u128::from_le_bytes(<[u8; 16]>::deserialize(d)?);
        if x >= P {
            return Err(serde::de::Error::custom("noncanonical M127"));
        }
        Ok(Self(x))
    }
}
impl Add for Mersenne127 {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        Self::new(self.0 + b.0)
    }
}
impl Sub for Mersenne127 {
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
impl Neg for Mersenne127 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        if self.0 == 0 { self } else { Self(P - self.0) }
    }
}
impl Mul for Mersenne127 {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        // Exact 128×128 ->256 via four 64-bit products, with explicit carries.
        let mask = u64::MAX as u128;
        let (a0, a1) = (self.0 & mask, self.0 >> 64);
        let (b0, b1) = (b.0 & mask, b.0 >> 64);
        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;
        let mid = (p00 >> 64) + (p01 & mask) + (p10 & mask);
        let lo = (p00 & mask) | ((mid & mask) << 64);
        let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
        // hi < 2^126, so the following 127-bit fold cannot overflow u128.
        Self::new((lo & P) + ((hi << 1) | (lo >> 127)))
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Mersenne127 {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self * b.inverse()
    }
}
macro_rules! assign {($t:ident,$f:ident,$op:tt)=>{impl $t for Mersenne127 {#[inline] fn $f(&mut self,b:Self){*self=*self $op b;}}};}
assign!(AddAssign,add_assign,+);
assign!(SubAssign,sub_assign,-);
assign!(MulAssign,mul_assign,*);
assign!(DivAssign,div_assign,/);
impl Sum for Mersenne127 {
    fn sum<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::ZERO, |a, b| a + b)
    }
}
impl Product for Mersenne127 {
    fn product<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::ONE, |a, b| a * b)
    }
}
impl PrimeCharacteristicRing for Mersenne127 {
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
        Self((self.0 >> 1) | ((self.0 & 1) << 126))
    }
}
impl Packable for Mersenne127 {}
impl RawDataSerializable for Mersenne127 {
    const NUM_BYTES: usize = 16;
    fn into_bytes(self) -> impl IntoIterator<Item = u8> {
        self.0.to_le_bytes()
    }
}
impl Field for Mersenne127 {
    type Packing = Self;
    // Sage GF(2^127-1).multiplicative_generator(), order checked in tests.
    const GENERATOR: Self = Self(43);
    fn try_inverse(&self) -> Option<Self> {
        if self.0 == 0 {
            None
        } else {
            Some(self.pow_u128(P - 2))
        }
    }
    fn order() -> BigUint {
        BigUint::from(P)
    }
}
macro_rules! unsigned {($($t:ty),*)=>{$(impl QuotientMap<$t> for Mersenne127 {
    fn from_int(x:$t)->Self{Self::new(x as u128)}
    fn from_canonical_checked(x:$t)->Option<Self>{((x as u128)<P).then_some(Self(x as u128))}
    unsafe fn from_canonical_unchecked(x:$t)->Self{Self(x as u128)}
})*};}
unsigned!(u8, u16, u32, u64, u128);
macro_rules! signed {($($t:ty),*)=>{$(impl QuotientMap<$t> for Mersenne127 {
    fn from_int(x:$t)->Self{let x=x as i128;if x>=0{Self::new(x as u128)}else{-Self::new(x.unsigned_abs())}}
    fn from_canonical_checked(x:$t)->Option<Self>{let x=x as i128;(x.unsigned_abs()<=P/2).then(||Self::from_int(x))}
    unsafe fn from_canonical_unchecked(x:$t)->Self{Self::from_int(x)}
})*};}
signed!(i8, i16, i32, i64, i128);
impl PrimeField for Mersenne127 {
    fn as_canonical_biguint(&self) -> BigUint {
        BigUint::from(self.0)
    }
}
