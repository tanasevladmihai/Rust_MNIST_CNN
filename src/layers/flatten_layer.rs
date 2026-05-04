use crate::{layers::layer::Layer, utils::tensor::Tensor};
use ndarray::{Ix2, IxDyn};

#[derive(Default)]
pub struct FlattenLayer {
    input_shape: Option<Vec<usize>>,
}

impl FlattenLayer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Layer for FlattenLayer {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let shape = input.shape().to_vec();
        assert!(
            !shape.is_empty(),
            "flatten input must have at least a batch dimension"
        );
        let batch = shape[0];
        let features = input.len() / batch.max(1);

        self.input_shape = Some(shape);
        input
            .clone()
            .into_shape_clone(Ix2(batch, features))
            .expect("flatten should reshape input into (batch, features)")
            .into_dyn()
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let shape = self
            .input_shape
            .as_ref()
            .expect("flatten backward called before forward")
            .clone();
        grad_output
            .clone()
            .into_shape_clone(IxDyn(&shape))
            .expect("flatten backward should restore original input shape")
    }

    fn parameters_and_grads(&mut self) -> Vec<(&mut Tensor, &Tensor)> {
        Vec::new()
    }

    fn name(&self) -> &str {
        "flatten"
    }
}
