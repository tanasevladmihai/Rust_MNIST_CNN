use crate::{
    core::{init, linear},
    layers::layer::{Layer, LayerCheckpoint, assign_tensor_from_checkpoint, tensor_to_checkpoint},
    utils::tensor::Tensor,
};
use ndarray::{Ix1, Ix2};

pub struct LinearLayer {
    name: String,
    weights: Tensor,
    bias: Tensor,
    grad_weights: Tensor,
    grad_bias: Tensor,
    input_cache: Option<ndarray::Array2<f32>>,
}

impl LinearLayer {
    pub fn new(name: impl Into<String>, input_features: usize, output_features: usize) -> Self {
        let weights = init::he_uniform_2d(input_features, output_features).into_dyn();
        let bias = init::zeros_1d(output_features).into_dyn();
        let grad_weights = ndarray::Array2::zeros((input_features, output_features)).into_dyn();
        let grad_bias = ndarray::Array1::zeros(output_features).into_dyn();

        Self {
            name: name.into(),
            weights,
            bias,
            grad_weights,
            grad_bias,
            input_cache: None,
        }
    }
}

impl Layer for LinearLayer {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let input = input
            .view()
            .into_dimensionality::<Ix2>()
            .expect("linear layer expects input with shape (batch, features)")
            .to_owned();
        let weights = self
            .weights
            .view()
            .into_dimensionality::<Ix2>()
            .expect("linear weights must be 2D");
        let bias = self
            .bias
            .view()
            .into_dimensionality::<Ix1>()
            .expect("linear bias must be 1D");

        let output = linear::linear_forward(&input, &weights.to_owned(), &bias.to_owned());
        self.input_cache = Some(input);
        output.into_dyn()
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self
            .input_cache
            .as_ref()
            .expect("linear backward called before forward");
        let weights = self
            .weights
            .view()
            .into_dimensionality::<Ix2>()
            .expect("linear weights must be 2D");
        let grad_output = grad_output
            .view()
            .into_dimensionality::<Ix2>()
            .expect("linear grad_output must be 2D");

        let (grad_input, grad_weights, grad_bias) =
            linear::linear_backward(input, &weights.to_owned(), &grad_output.to_owned());

        self.grad_weights = grad_weights.into_dyn();
        self.grad_bias = grad_bias.into_dyn();
        grad_input.into_dyn()
    }

    fn parameters_and_grads(&mut self) -> Vec<(&mut Tensor, &Tensor)> {
        vec![
            (&mut self.weights, &self.grad_weights),
            (&mut self.bias, &self.grad_bias),
        ]
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &str {
        "linear"
    }

    fn checkpoint(&self) -> Option<LayerCheckpoint> {
        Some(LayerCheckpoint {
            name: self.name.clone(),
            layer_type: "linear".to_string(),
            parameters: vec![
                tensor_to_checkpoint("weights", &self.weights),
                tensor_to_checkpoint("bias", &self.bias),
            ],
        })
    }

    fn load_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        if checkpoint.layer_type != "linear" {
            return Err(format!(
                "expected linear checkpoint for {}, found {}",
                self.name, checkpoint.layer_type
            ));
        }
        if checkpoint.parameters.len() != 2 {
            return Err(format!(
                "linear layer {} expected 2 parameter tensors",
                self.name
            ));
        }

        assign_tensor_from_checkpoint(&mut self.weights, &checkpoint.parameters[0], "weights")?;
        assign_tensor_from_checkpoint(&mut self.bias, &checkpoint.parameters[1], "bias")?;
        Ok(())
    }
}
