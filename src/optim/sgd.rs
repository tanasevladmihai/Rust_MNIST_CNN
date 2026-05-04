use crate::{layers::Layer, optim::optimizer::Optimizer};
use ndarray::Zip;

pub struct Sgd {
    initial_lr: f32,
    current_lr: f32,
    step_size: Option<usize>,
    gamma: f32,
}

impl Sgd {
    pub fn new(initial_lr: f32, step_size: Option<usize>, gamma: f32) -> Self {
        assert!(initial_lr > 0.0, "learning rate must be positive");
        assert!(gamma > 0.0, "learning-rate decay gamma must be positive");

        Self {
            initial_lr,
            current_lr: initial_lr,
            step_size,
            gamma,
        }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, layers: &mut [Box<dyn Layer>]) {
        for layer in layers.iter_mut() {
            for (parameter, gradient) in layer.parameters_and_grads() {
                assert_eq!(
                    parameter.shape(),
                    gradient.shape(),
                    "optimizer parameter and gradient shapes must match"
                );
                Zip::from(parameter)
                    .and(gradient)
                    .for_each(|param, grad| *param -= self.current_lr * *grad);
            }
        }
    }

    fn current_lr(&self) -> f32 {
        self.current_lr
    }

    fn on_epoch_end(&mut self, epoch: usize) {
        if let Some(step_size) = self.step_size {
            if step_size > 0 {
                let steps = epoch / step_size;
                self.current_lr = self.initial_lr * self.gamma.powi(steps as i32);
            }
        }
    }
}
