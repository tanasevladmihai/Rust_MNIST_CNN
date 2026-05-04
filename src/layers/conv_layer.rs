use crate::{
    core::{conv, init},
    layers::layer::{Layer, LayerCheckpoint, assign_tensor_from_checkpoint, tensor_to_checkpoint},
    utils::tensor::Tensor,
};
use ndarray::{Ix1, Ix4};

pub struct Conv2DLayer {
    name: String,
    weights: Tensor,
    bias: Tensor,
    grad_weights: Tensor,
    grad_bias: Tensor,
    stride: usize,
    padding: usize,
    input_cache: Option<ndarray::Array4<f32>>,
}

impl Conv2DLayer {
    pub fn new(
        name: impl Into<String>,
        kernel_h: usize,
        kernel_w: usize,
        in_channels: usize,
        out_channels: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        let weights = init::he_uniform_4d(kernel_h, kernel_w, in_channels, out_channels).into_dyn();
        let bias = init::zeros_1d(out_channels).into_dyn();
        let grad_weights =
            ndarray::Array4::zeros((kernel_h, kernel_w, in_channels, out_channels)).into_dyn();
        let grad_bias = ndarray::Array1::zeros(out_channels).into_dyn();

        Self {
            name: name.into(),
            weights,
            bias,
            grad_weights,
            grad_bias,
            stride,
            padding,
            input_cache: None,
        }
    }
}

impl Layer for Conv2DLayer {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let input = input
            .view()
            .into_dimensionality::<Ix4>()
            .expect("conv layer expects NHWC input with shape (batch, height, width, channels)")
            .to_owned();
        let weights = self
            .weights
            .view()
            .into_dimensionality::<Ix4>()
            .expect("conv weights must be 4D")
            .to_owned();
        let bias = self
            .bias
            .view()
            .into_dimensionality::<Ix1>()
            .expect("conv bias must be 1D")
            .to_owned();

        let output = conv::conv2d_forward(&input, &weights, &bias, self.stride, self.padding);
        self.input_cache = Some(input);
        output.into_dyn()
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self
            .input_cache
            .as_ref()
            .expect("conv backward called before forward");
        let weights = self
            .weights
            .view()
            .into_dimensionality::<Ix4>()
            .expect("conv weights must be 4D")
            .to_owned();
        let grad_output = grad_output
            .view()
            .into_dimensionality::<Ix4>()
            .expect("conv grad_output must be 4D")
            .to_owned();

        let (grad_input, grad_weights, grad_bias) =
            conv::conv2d_backward(input, &weights, &grad_output, self.stride, self.padding);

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
        "conv2d"
    }

    fn checkpoint(&self) -> Option<LayerCheckpoint> {
        Some(LayerCheckpoint {
            name: self.name.clone(),
            layer_type: "conv2d".to_string(),
            parameters: vec![
                tensor_to_checkpoint("weights", &self.weights),
                tensor_to_checkpoint("bias", &self.bias),
            ],
        })
    }

    fn load_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        if checkpoint.layer_type != "conv2d" {
            return Err(format!(
                "expected conv2d checkpoint for {}, found {}",
                self.name, checkpoint.layer_type
            ));
        }
        if checkpoint.parameters.len() != 2 {
            return Err(format!(
                "conv2d layer {} expected 2 parameter tensors",
                self.name
            ));
        }

        assign_tensor_from_checkpoint(&mut self.weights, &checkpoint.parameters[0], "weights")?;
        assign_tensor_from_checkpoint(&mut self.bias, &checkpoint.parameters[1], "bias")?;
        Ok(())
    }
}
