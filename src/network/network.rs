use crate::{
    layers::{
        Conv2DLayer, FlattenLayer, Layer, LayerCheckpoint, LinearLayer, MaxPool2DLayer, ReluLayer,
    },
    network::checkpoint::{CHECKPOINT_FORMAT_VERSION, Checkpoint, LENET5_ARCHITECTURE},
    utils::tensor::Tensor,
};

pub struct Network {
    architecture: String,
    layers: Vec<Box<dyn Layer>>,
}

impl Network {
    pub fn new(architecture: impl Into<String>, layers: Vec<Box<dyn Layer>>) -> Self {
        Self {
            architecture: architecture.into(),
            layers,
        }
    }

    pub fn lenet5() -> Self {
        Self::new(
            LENET5_ARCHITECTURE,
            vec![
                Box::new(Conv2DLayer::new("conv1", 5, 5, 1, 6, 1, 2)),
                Box::new(ReluLayer::new()),
                Box::new(MaxPool2DLayer::new(2, 2, 2)),
                Box::new(Conv2DLayer::new("conv2", 5, 5, 6, 16, 1, 0)),
                Box::new(ReluLayer::new()),
                Box::new(MaxPool2DLayer::new(2, 2, 2)),
                Box::new(FlattenLayer::new()),
                Box::new(LinearLayer::new("fc1", 400, 120)),
                Box::new(ReluLayer::new()),
                Box::new(LinearLayer::new("fc2", 120, 84)),
                Box::new(ReluLayer::new()),
                Box::new(LinearLayer::new("fc3", 84, 10)),
            ],
        )
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut activation = input.clone();
        for layer in self.layers.iter_mut() {
            activation = layer.forward(&activation);
        }
        activation
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let mut gradient = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            gradient = layer.backward(&gradient);
        }
        gradient
    }

    pub fn layers_mut(&mut self) -> &mut [Box<dyn Layer>] {
        &mut self.layers
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    pub fn checkpoint(
        &self,
        epoch: usize,
        learning_rate: f32,
        train_accuracy: Option<f32>,
        test_accuracy: Option<f32>,
    ) -> Checkpoint {
        Checkpoint {
            format_version: CHECKPOINT_FORMAT_VERSION,
            architecture: self.architecture.clone(),
            epoch,
            learning_rate,
            train_accuracy,
            test_accuracy,
            layers: self
                .layers
                .iter()
                .filter_map(|layer| layer.checkpoint())
                .collect(),
        }
    }

    pub fn load_checkpoint(&mut self, checkpoint: &Checkpoint) -> Result<(), String> {
        if checkpoint.format_version != CHECKPOINT_FORMAT_VERSION {
            return Err(format!(
                "unsupported checkpoint format version {}, expected {}",
                checkpoint.format_version, CHECKPOINT_FORMAT_VERSION
            ));
        }

        if checkpoint.architecture != self.architecture {
            return Err(format!(
                "checkpoint architecture mismatch: expected {}, found {}",
                self.architecture, checkpoint.architecture
            ));
        }

        let trainable_layers: Vec<&mut Box<dyn Layer>> = self
            .layers
            .iter_mut()
            .filter(|layer| layer.checkpoint().is_some())
            .collect();

        if trainable_layers.len() != checkpoint.layers.len() {
            return Err(format!(
                "checkpoint layer count mismatch: expected {}, found {}",
                trainable_layers.len(),
                checkpoint.layers.len()
            ));
        }

        for (layer, layer_checkpoint) in trainable_layers.into_iter().zip(checkpoint.layers.iter())
        {
            validate_layer_identity(layer.as_ref(), layer_checkpoint)?;
            layer.load_checkpoint(layer_checkpoint)?;
        }

        Ok(())
    }
}

fn validate_layer_identity(layer: &dyn Layer, checkpoint: &LayerCheckpoint) -> Result<(), String> {
    if layer.name() != checkpoint.name {
        return Err(format!(
            "checkpoint layer mismatch: expected {}, found {}",
            layer.name(),
            checkpoint.name
        ));
    }

    if layer.layer_type() != checkpoint.layer_type {
        return Err(format!(
            "checkpoint layer type mismatch for {}: expected {}, found {}",
            layer.name(),
            layer.layer_type(),
            checkpoint.layer_type
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::{CrossEntropyLoss, Loss};
    use ndarray::{Array4, arr1};

    #[test]
    fn lenet_forward_backward_and_checkpoint_load() {
        let mut network = Network::lenet5();
        let input = Array4::zeros((2, 28, 28, 1)).into_dyn();
        let targets = arr1(&[0.0, 1.0]).into_dyn();
        let loss = CrossEntropyLoss;

        let logits = network.forward(&input);
        assert_eq!(logits.shape(), &[2, 10]);

        let grad_logits = loss.backward(&logits, &targets);
        let grad_input = network.backward(&grad_logits);
        assert_eq!(grad_input.shape(), &[2, 28, 28, 1]);

        let checkpoint = network.checkpoint(3, 0.01, Some(0.5), Some(0.6));
        let mut restored = Network::lenet5();
        restored.load_checkpoint(&checkpoint).unwrap();
    }
}
