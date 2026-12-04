//! Preserve the prime-field postcard format; binary scalars use canonical LE tuples.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::fields::Sample;

#[derive(Clone, Copy)]
struct Scalar<T>(T);

impl<T: Sample> Serialize for Scalar<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if !T::FIXED_BINARY_WIRE {
            return self.0.serialize(s);
        }
        use serde::ser::SerializeTuple;
        let mut tuple = s.serialize_tuple(T::NUM_BYTES)?;
        for b in self.0.into_bytes() {
            tuple.serialize_element(&b)?;
        }
        tuple.end()
    }
}

impl<'de, T: Sample> Deserialize<'de> for Scalar<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if !T::FIXED_BINARY_WIRE {
            return T::deserialize(d).map(Self);
        }
        let value = match T::NUM_BYTES {
            8 => T::from_commitment_bytes(&<[u8; 8]>::deserialize(d)?),
            16 => T::from_commitment_bytes(&<[u8; 16]>::deserialize(d)?),
            _ => None,
        };
        value
            .map(Self)
            .ok_or_else(|| serde::de::Error::custom("invalid binary scalar"))
    }
}

pub(crate) mod vector {
    use super::*;

    pub fn serialize<T: Sample, S: Serializer>(v: &[T], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(v.iter().copied().map(Scalar))
    }

    pub fn deserialize<'de, T: Sample, D: Deserializer<'de>>(d: D) -> Result<Vec<T>, D::Error> {
        Ok(Vec::<Scalar<T>>::deserialize(d)?
            .into_iter()
            .map(|x| x.0)
            .collect())
    }
}

pub(crate) mod pair {
    use super::*;

    pub fn serialize<T: Sample, S: Serializer>(v: &[T; 2], s: S) -> Result<S::Ok, S::Error> {
        v.map(Scalar).serialize(s)
    }

    pub fn deserialize<'de, T: Sample, D: Deserializer<'de>>(d: D) -> Result<[T; 2], D::Error> {
        Ok(<[Scalar<T>; 2]>::deserialize(d)?.map(|x| x.0))
    }
}

pub(crate) mod rows {
    use super::*;

    pub fn serialize<T: Sample, S: Serializer>(v: &[Vec<T>], s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(transparent, bound = "")]
        struct Row<'a, T: Sample>(#[serde(serialize_with = "vector::serialize")] &'a [T]);
        s.collect_seq(v.iter().map(|row| Row(row)))
    }

    pub fn deserialize<'de, T: Sample, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<Vec<T>>, D::Error> {
        #[derive(Deserialize)]
        #[serde(transparent, bound = "")]
        struct Row<T: Sample>(#[serde(deserialize_with = "vector::deserialize")] Vec<T>);
        Ok(Vec::<Row<T>>::deserialize(d)?
            .into_iter()
            .map(|row| row.0)
            .collect())
    }
}
