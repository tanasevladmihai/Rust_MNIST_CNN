use ndarray::{Array1, Array2, Axis};

pub fn linear_forward(
    input: &Array2<f32>,
    weights: &Array2<f32>,
    bias: &Array1<f32>,
) -> Array2<f32> {
    assert_eq!(
        input.len_of(Axis(1)),
        weights.len_of(Axis(0)),
        "linear input feature count must match weight rows"
    );
    assert_eq!(
        weights.len_of(Axis(1)),
        bias.len(),
        "linear output feature count must match bias length"
    );

    let mut output = input.dot(weights);
    output += bias;
    output
}

pub fn linear_backward(
    input: &Array2<f32>,
    weights: &Array2<f32>,
    grad_output: &Array2<f32>,
) -> (Array2<f32>, Array2<f32>, Array1<f32>) {
    assert_eq!(
        grad_output.len_of(Axis(1)),
        weights.len_of(Axis(1)),
        "linear gradient output features must match weight columns"
    );

    let grad_weights = input.t().dot(grad_output);
    let grad_bias = grad_output.sum_axis(Axis(0));
    let grad_input = grad_output.dot(&weights.t());

    (grad_input, grad_weights, grad_bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, arr2};

    #[test]
    fn linear_forward_applies_affine_transform() {
        let input = arr2(&[[1.0, 2.0]]);
        let weights = arr2(&[[3.0, 4.0], [5.0, 6.0]]);
        let bias = arr1(&[0.5, -0.5]);

        let output = linear_forward(&input, &weights, &bias);

        assert_eq!(output, arr2(&[[13.5, 15.5]]));
    }
}
