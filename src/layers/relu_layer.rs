use crate::{core::activation, layers::layer::Layer, utils::tensor::Tensor};

#[derive(Default)]
pub struct ReluLayer {
    input_cache: Option<Tensor>,
}

impl ReluLayer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Layer for ReluLayer {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        self.input_cache = Some(input.clone());
        activation::relu_forward(input)
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self
            .input_cache
            .as_ref()
            .expect("ReLU backward called before forward");
        activation::relu_backward(input, grad_output)
    }

    fn parameters_and_grads(&mut self) -> Vec<(&mut Tensor, &Tensor)> {
        Vec::new()
    }

    fn name(&self) -> &str {
        "relu"
    }
}
