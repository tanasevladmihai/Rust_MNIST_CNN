use crate::{
    core::pool::{self, MaxPoolCache},
    layers::layer::Layer,
    utils::tensor::Tensor,
};
use ndarray::Ix4;

pub struct MaxPool2DLayer {
    pool_h: usize,
    pool_w: usize,
    stride: usize,
    cache: Option<MaxPoolCache>,
}

impl MaxPool2DLayer {
    pub fn new(pool_h: usize, pool_w: usize, stride: usize) -> Self {
        Self {
            pool_h,
            pool_w,
            stride,
            cache: None,
        }
    }
}

impl Layer for MaxPool2DLayer {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let input = input
            .view()
            .into_dimensionality::<Ix4>()
            .expect("max pool expects NHWC input with shape (batch, height, width, channels)")
            .to_owned();
        let (output, cache) =
            pool::max_pool2d_forward(&input, self.pool_h, self.pool_w, self.stride);
        self.cache = Some(cache);
        output.into_dyn()
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let grad_output = grad_output
            .view()
            .into_dimensionality::<Ix4>()
            .expect("max pool grad_output must be 4D")
            .to_owned();
        let cache = self
            .cache
            .as_ref()
            .expect("max pool backward called before forward");
        pool::max_pool2d_backward(&grad_output, cache).into_dyn()
    }

    fn parameters_and_grads(&mut self) -> Vec<(&mut Tensor, &Tensor)> {
        Vec::new()
    }

    fn name(&self) -> &str {
        "max_pool2d"
    }
}
