use ndarray::{Array1, Array2, Array4, Axis};

pub fn conv2d_output_shape(
    input_h: usize,
    input_w: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride: usize,
    padding: usize,
) -> (usize, usize) {
    assert!(stride > 0, "convolution stride must be positive");
    assert!(
        kernel_h > 0 && kernel_w > 0,
        "convolution kernels must be non-empty"
    );
    assert!(
        input_h + 2 * padding >= kernel_h && input_w + 2 * padding >= kernel_w,
        "padded input must be at least as large as kernel"
    );

    (
        (input_h + 2 * padding - kernel_h) / stride + 1,
        (input_w + 2 * padding - kernel_w) / stride + 1,
    )
}

pub fn pad_nhwc(input: &Array4<f32>, padding: usize) -> Array4<f32> {
    if padding == 0 {
        return input.clone();
    }

    let (batch, height, width, channels) = input.dim();
    let mut padded = Array4::zeros((batch, height + 2 * padding, width + 2 * padding, channels));

    for n in 0..batch {
        for h in 0..height {
            for w in 0..width {
                for c in 0..channels {
                    padded[[n, h + padding, w + padding, c]] = input[[n, h, w, c]];
                }
            }
        }
    }

    padded
}

pub fn unpad_nhwc(input: &Array4<f32>, padding: usize) -> Array4<f32> {
    if padding == 0 {
        return input.clone();
    }

    let (batch, height, width, channels) = input.dim();
    assert!(
        height >= 2 * padding && width >= 2 * padding,
        "padding is larger than input"
    );
    let out_h = height - 2 * padding;
    let out_w = width - 2 * padding;
    let mut unpadded = Array4::zeros((batch, out_h, out_w, channels));

    for n in 0..batch {
        for h in 0..out_h {
            for w in 0..out_w {
                for c in 0..channels {
                    unpadded[[n, h, w, c]] = input[[n, h + padding, w + padding, c]];
                }
            }
        }
    }

    unpadded
}

pub fn im2col_nhwc(
    input: &Array4<f32>,
    kernel_h: usize,
    kernel_w: usize,
    stride: usize,
    padding: usize,
) -> Array2<f32> {
    let padded = pad_nhwc(input, padding);
    let (batch, padded_h, padded_w, channels) = padded.dim();
    let out_h = (padded_h - kernel_h) / stride + 1;
    let out_w = (padded_w - kernel_w) / stride + 1;
    let rows = batch * out_h * out_w;
    let cols = kernel_h * kernel_w * channels;
    let mut col = Array2::zeros((rows, cols));

    for n in 0..batch {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let row = (n * out_h + oh) * out_w + ow;
                for kh in 0..kernel_h {
                    for kw in 0..kernel_w {
                        for c in 0..channels {
                            let col_index = (kh * kernel_w + kw) * channels + c;
                            let ih = oh * stride + kh;
                            let iw = ow * stride + kw;
                            col[[row, col_index]] = padded[[n, ih, iw, c]];
                        }
                    }
                }
            }
        }
    }

    col
}

pub fn col2im_nhwc(
    cols: &Array2<f32>,
    input_shape: (usize, usize, usize, usize),
    kernel_h: usize,
    kernel_w: usize,
    stride: usize,
    padding: usize,
) -> Array4<f32> {
    let (batch, height, width, channels) = input_shape;
    let padded_h = height + 2 * padding;
    let padded_w = width + 2 * padding;
    let out_h = (padded_h - kernel_h) / stride + 1;
    let out_w = (padded_w - kernel_w) / stride + 1;

    assert_eq!(
        cols.dim(),
        (batch * out_h * out_w, kernel_h * kernel_w * channels)
    );

    let mut padded_grad = Array4::zeros((batch, padded_h, padded_w, channels));

    for n in 0..batch {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let row = (n * out_h + oh) * out_w + ow;
                for kh in 0..kernel_h {
                    for kw in 0..kernel_w {
                        for c in 0..channels {
                            let col_index = (kh * kernel_w + kw) * channels + c;
                            let ih = oh * stride + kh;
                            let iw = ow * stride + kw;
                            padded_grad[[n, ih, iw, c]] += cols[[row, col_index]];
                        }
                    }
                }
            }
        }
    }

    unpad_nhwc(&padded_grad, padding)
}

pub fn conv2d_forward(
    input: &Array4<f32>,
    weights: &Array4<f32>,
    bias: &Array1<f32>,
    stride: usize,
    padding: usize,
) -> Array4<f32> {
    let (batch, height, width, in_channels) = input.dim();
    let (kernel_h, kernel_w, weight_channels, out_channels) = weights.dim();
    assert_eq!(
        in_channels, weight_channels,
        "convolution input channels must match weights"
    );
    assert_eq!(
        bias.len(),
        out_channels,
        "convolution bias length must match output channels"
    );

    let (out_h, out_w) = conv2d_output_shape(height, width, kernel_h, kernel_w, stride, padding);
    let input_cols = im2col_nhwc(input, kernel_h, kernel_w, stride, padding);
    let weight_cols = weights
        .clone()
        .into_shape_clone((kernel_h * kernel_w * in_channels, out_channels))
        .expect("conv weights should reshape to im2col matrix");
    let mut output_cols = input_cols.dot(&weight_cols);
    output_cols += bias;

    let mut output = Array4::zeros((batch, out_h, out_w, out_channels));
    for n in 0..batch {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let row = (n * out_h + oh) * out_w + ow;
                for oc in 0..out_channels {
                    output[[n, oh, ow, oc]] = output_cols[[row, oc]];
                }
            }
        }
    }

    output
}

pub fn conv2d_backward(
    input: &Array4<f32>,
    weights: &Array4<f32>,
    grad_output: &Array4<f32>,
    stride: usize,
    padding: usize,
) -> (Array4<f32>, Array4<f32>, Array1<f32>) {
    let (batch, height, width, in_channels) = input.dim();
    let (kernel_h, kernel_w, weight_channels, out_channels) = weights.dim();
    assert_eq!(
        in_channels, weight_channels,
        "convolution input channels must match weights"
    );

    let (out_h, out_w) = conv2d_output_shape(height, width, kernel_h, kernel_w, stride, padding);
    assert_eq!(
        grad_output.dim(),
        (batch, out_h, out_w, out_channels),
        "convolution grad_output shape must match forward output shape"
    );

    let input_cols = im2col_nhwc(input, kernel_h, kernel_w, stride, padding);
    let mut grad_output_cols = Array2::zeros((batch * out_h * out_w, out_channels));
    for n in 0..batch {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let row = (n * out_h + oh) * out_w + ow;
                for oc in 0..out_channels {
                    grad_output_cols[[row, oc]] = grad_output[[n, oh, ow, oc]];
                }
            }
        }
    }

    let grad_weights_cols = input_cols.t().dot(&grad_output_cols);
    let grad_weights = grad_weights_cols
        .into_shape_clone((kernel_h, kernel_w, in_channels, out_channels))
        .expect("conv grad weights should reshape back to filter tensor");
    let grad_bias = grad_output_cols.sum_axis(Axis(0));

    let weight_cols = weights
        .clone()
        .into_shape_clone((kernel_h * kernel_w * in_channels, out_channels))
        .expect("conv weights should reshape to im2col matrix");
    let grad_input_cols = grad_output_cols.dot(&weight_cols.t());
    let grad_input = col2im_nhwc(
        &grad_input_cols,
        input.dim(),
        kernel_h,
        kernel_w,
        stride,
        padding,
    );

    (grad_input, grad_weights, grad_bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array, arr1};

    #[test]
    fn conv_forward_preserves_nhwc_output_shape_with_padding() {
        let input = Array4::zeros((2, 28, 28, 1));
        let weights = Array4::zeros((5, 5, 1, 6));
        let bias = Array1::zeros(6);

        let output = conv2d_forward(&input, &weights, &bias, 1, 2);

        assert_eq!(output.dim(), (2, 28, 28, 6));
    }

    #[test]
    fn conv_forward_matches_simple_valid_convolution() {
        let input = Array::from_shape_vec((1, 2, 2, 1), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let weights = Array::from_shape_vec((2, 2, 1, 1), vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let bias = arr1(&[0.5]);

        let output = conv2d_forward(&input, &weights, &bias, 1, 0);

        assert_eq!(output[[0, 0, 0, 0]], 5.5);
    }
}
