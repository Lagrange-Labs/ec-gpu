//! GPU names and field constants for the arkworks BLS12-381 types.
//!
//! Mirrors [`crate::arkworks_bn254`]. The base field `Fq` is 381 bits (6 × 64-bit limbs), the
//! scalar field `Fr` 255 bits (4 × 64-bit limbs).

use std::ops::{Deref, DerefMut};

use ark_bls12_381::{Fq, Fq2, FqConfig, Fr, FrConfig};
use ark_ec::short_weierstrass::Affine;

use crate::{impl_gpu_field_arkworks, impl_gpu_field_arkworks_ext2, GpuName};

impl_gpu_field_arkworks!(Fq, FqConfig);
impl_gpu_field_arkworks_ext2!(Fq2, FqConfig, Fq);
impl_gpu_field_arkworks!(Fr, FrConfig);

/// A transparent wrapper around an arkworks affine point, so that it can carry a [`GpuName`].
macro_rules! affine_wrapper {
    ($(#[$doc:meta])* $name:ident, $config:ty) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
        #[repr(transparent)]
        pub struct $name(pub Affine<$config>);

        impl Deref for $name {
            type Target = Affine<$config>;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl DerefMut for $name {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.0
            }
        }

        impl From<Affine<$config>> for $name {
            fn from(p: Affine<$config>) -> Self {
                Self(p)
            }
        }

        impl From<$name> for Affine<$config> {
            fn from(p: $name) -> Self {
                p.0
            }
        }

        impl GpuName for $name {
            fn name() -> String {
                crate::name!()
            }
        }
    };
}

affine_wrapper!(
    /// A BLS12-381 G1 affine point.
    G1Affine,
    ark_bls12_381::g1::Config
);
affine_wrapper!(
    /// A BLS12-381 G2 affine point.
    G2Affine,
    ark_bls12_381::g2::Config
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuField;

    #[test]
    fn limb_counts_match_the_field_sizes() {
        // 381-bit base field: 12 × 32-bit limbs; 255-bit scalar field: 8.
        assert_eq!(Fq::modulus().len(), 12);
        assert_eq!(Fq2::modulus().len(), 12);
        assert_eq!(Fq2::one().len(), 24);
        assert_eq!(Fr::modulus().len(), 8);
        assert_eq!(Fq2::sub_field_name(), Some(Fq::name()));
    }

    #[test]
    fn names_are_distinct_from_bn254() {
        assert_ne!(Fq::name(), ark_bn254::Fq::name());
        assert_ne!(Fr::name(), ark_bn254::Fr::name());
        assert_ne!(G1Affine::name(), crate::arkworks_bn254::G1Affine::name());
        assert_ne!(G2Affine::name(), crate::arkworks_bn254::G2Affine::name());
    }
}
