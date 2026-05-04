use ndarray::{Array1, Array2, Array4};

pub fn he_uniform_limit(fan_in: usize) -> f32 {
    (6.0_f32 / fan_in.max(1) as f32).sqrt()
}

pub fn he_uniform_2d(input_features: usize, output_features: usize) -> Array2<f32> {
    let limit = he_uniform_limit(input_features);
    Array2::from_shape_fn((input_features, output_features), |_| {
        rand::random_range(-limit..limit)
    })
}

pub fn he_uniform_4d(
    kernel_h: usize,
    kernel_w: usize,
    in_channels: usize,
    out_channels: usize,
) -> Array4<f32> {
    let fan_in = kernel_h * kernel_w * in_channels;
    let limit = he_uniform_limit(fan_in);
    Array4::from_shape_fn((kernel_h, kernel_w, in_channels, out_channels), |_| {
        rand::random_range(-limit..limit)
    })
}

pub fn zeros_1d(size: usize) -> Array1<f32> {
    Array1::zeros(size)
}
