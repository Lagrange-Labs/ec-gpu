#[cfg(not(any(feature = "cuda", feature = "opencl")))]
fn main() {}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn main() {
    use ark_bn254::{Fq, Fq2, Fr};
    use ec_gpu::{
        arkworks_bls12_381,
        arkworks_bn254::{G1Affine, G2Affine},
    };
    use ec_gpu_gen::SourceBuilder;

    let source_builder = SourceBuilder::new()
        .add_fft::<Fr>()
        .add_multiexp::<G1Affine, Fq, Fr>()
        .add_multiexp::<G2Affine, Fq2, Fr>()
        .add_fft::<ark_bls12_381::Fr>()
        .add_multiexp::<arkworks_bls12_381::G1Affine, ark_bls12_381::Fq, ark_bls12_381::Fr>()
        .add_multiexp::<arkworks_bls12_381::G2Affine, ark_bls12_381::Fq2, ark_bls12_381::Fr>();
    ec_gpu_gen::generate(&source_builder);
}
