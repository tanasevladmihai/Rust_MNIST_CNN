use crate::utils::tensor::Tensor;

pub trait Loss {
    fn forward(&self, logits: &Tensor, targets: &Tensor) -> f32;
    fn backward(&self, logits: &Tensor, targets: &Tensor) -> Tensor;
}
