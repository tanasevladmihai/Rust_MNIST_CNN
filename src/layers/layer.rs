use crate::utils::tensor::Tensor;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorCheckpoint {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerCheckpoint {
    pub name: String,
    pub layer_type: String,
    pub parameters: Vec<TensorCheckpoint>,
}

pub trait Layer {
    fn forward(&mut self, input: &Tensor) -> Tensor;
    fn backward(&mut self, grad_output: &Tensor) -> Tensor;
    fn parameters_and_grads(&mut self) -> Vec<(&mut Tensor, &Tensor)>;
    fn name(&self) -> &str;

    fn layer_type(&self) -> &str {
        self.name()
    }

    fn checkpoint(&self) -> Option<LayerCheckpoint> {
        None
    }

    fn load_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        if checkpoint.parameters.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "layer {} does not accept trainable parameters",
                self.name()
            ))
        }
    }
}

pub fn tensor_to_checkpoint(name: &str, tensor: &Tensor) -> TensorCheckpoint {
    TensorCheckpoint {
        name: name.to_string(),
        shape: tensor.shape().to_vec(),
        values: tensor.iter().copied().collect(),
    }
}

pub fn assign_tensor_from_checkpoint(
    tensor: &mut Tensor,
    checkpoint: &TensorCheckpoint,
    expected_name: &str,
) -> Result<(), String> {
    if checkpoint.name != expected_name {
        return Err(format!(
            "expected parameter {expected_name}, found {}",
            checkpoint.name
        ));
    }

    if checkpoint.shape != tensor.shape() {
        return Err(format!(
            "parameter {expected_name} shape mismatch: expected {:?}, found {:?}",
            tensor.shape(),
            checkpoint.shape
        ));
    }

    if checkpoint.values.len() != tensor.len() {
        return Err(format!(
            "parameter {expected_name} value count mismatch: expected {}, found {}",
            tensor.len(),
            checkpoint.values.len()
        ));
    }

    for (slot, value) in tensor.iter_mut().zip(checkpoint.values.iter()) {
        *slot = *value;
    }

    Ok(())
}
