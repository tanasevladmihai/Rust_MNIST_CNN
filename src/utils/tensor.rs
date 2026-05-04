use ndarray::{ArrayD, IxDyn};

pub type Tensor = ArrayD<f32>;

pub fn tensor_shape(tensor: &Tensor) -> Vec<usize> {
    tensor.shape().to_vec()
}

pub fn zeros(shape: &[usize]) -> Tensor {
    ArrayD::zeros(IxDyn(shape))
}

pub fn assert_shape(tensor: &Tensor, expected: &[usize], context: &str) {
    assert_eq!(
        tensor.shape(),
        expected,
        "{context}: expected shape {:?}, got {:?}",
        expected,
        tensor.shape()
    );
}
