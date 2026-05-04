use crate::utils::tensor::Tensor;

pub fn relu_forward(input: &Tensor) -> Tensor {
    input.mapv(|value| value.max(0.0))
}

pub fn relu_backward(input: &Tensor, grad_output: &Tensor) -> Tensor {
    assert_eq!(
        input.shape(),
        grad_output.shape(),
        "ReLU backward requires matching input and gradient shapes"
    );

    let mut grad_input = grad_output.clone();
    grad_input.zip_mut_with(input, |grad, value| {
        if *value <= 0.0 {
            *grad = 0.0;
        }
    });
    grad_input
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr1;

    #[test]
    fn relu_masks_non_positive_gradients() {
        let input = arr1(&[-1.0, 0.0, 2.0]).into_dyn();
        let grad = arr1(&[3.0, 4.0, 5.0]).into_dyn();

        let result = relu_backward(&input, &grad);

        assert_eq!(result, arr1(&[0.0, 0.0, 5.0]).into_dyn());
    }
}
