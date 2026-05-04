use ndarray::Array4;

#[derive(Clone, Debug)]
pub struct MaxPoolCache {
    pub input_shape: [usize; 4],
    pub argmax_indices: Array4<usize>,
    pub pool_h: usize,
    pub pool_w: usize,
    pub stride: usize,
}

pub fn max_pool2d_forward(
    input: &Array4<f32>,
    pool_h: usize,
    pool_w: usize,
    stride: usize,
) -> (Array4<f32>, MaxPoolCache) {
    let (batch, height, width, channels) = input.dim();
    assert!(
        pool_h > 0 && pool_w > 0 && stride > 0,
        "pool dimensions and stride must be positive"
    );
    assert!(
        height >= pool_h && width >= pool_w,
        "pool window must fit input"
    );

    let out_h = (height - pool_h) / stride + 1;
    let out_w = (width - pool_w) / stride + 1;
    let mut output = Array4::zeros((batch, out_h, out_w, channels));
    let mut argmax_indices = Array4::zeros((batch, out_h, out_w, channels));

    for n in 0..batch {
        for oh in 0..out_h {
            for ow in 0..out_w {
                for c in 0..channels {
                    let mut best_value = f32::NEG_INFINITY;
                    let mut best_index = 0;

                    for ph in 0..pool_h {
                        for pw in 0..pool_w {
                            let ih = oh * stride + ph;
                            let iw = ow * stride + pw;
                            let value = input[[n, ih, iw, c]];
                            if value > best_value {
                                best_value = value;
                                best_index = ((n * height + ih) * width + iw) * channels + c;
                            }
                        }
                    }

                    output[[n, oh, ow, c]] = best_value;
                    argmax_indices[[n, oh, ow, c]] = best_index;
                }
            }
        }
    }

    let cache = MaxPoolCache {
        input_shape: [batch, height, width, channels],
        argmax_indices,
        pool_h,
        pool_w,
        stride,
    };

    (output, cache)
}

pub fn max_pool2d_backward(grad_output: &Array4<f32>, cache: &MaxPoolCache) -> Array4<f32> {
    assert_eq!(
        grad_output.dim(),
        cache.argmax_indices.dim(),
        "max pool backward gradient shape must match cached output shape"
    );

    let [batch, height, width, channels] = cache.input_shape;
    let mut grad_input = Array4::zeros((batch, height, width, channels));

    for ((n, oh, ow, c), grad) in grad_output.indexed_iter() {
        let flat_index = cache.argmax_indices[[n, oh, ow, c]];
        let channel = flat_index % channels;
        let without_channel = flat_index / channels;
        let iw = without_channel % width;
        let without_width = without_channel / width;
        let ih = without_width % height;
        let batch_index = without_width / height;
        grad_input[[batch_index, ih, iw, channel]] += *grad;
    }

    grad_input
}

pub fn output_shape(
    input: &Array4<f32>,
    pool_h: usize,
    pool_w: usize,
    stride: usize,
) -> (usize, usize, usize, usize) {
    let (batch, height, width, channels) = input.dim();
    (
        batch,
        (height - pool_h) / stride + 1,
        (width - pool_w) / stride + 1,
        channels,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array, Axis};

    #[test]
    fn max_pool_backward_routes_to_cached_argmax() {
        let input = Array::from_shape_vec((1, 2, 2, 1), vec![1.0, 4.0, 2.0, 3.0]).unwrap();
        let (output, cache) = max_pool2d_forward(&input, 2, 2, 2);

        assert_eq!(output[[0, 0, 0, 0]], 4.0);

        let grad = Array4::from_elem(output.dim(), 7.0);
        let grad_input = max_pool2d_backward(&grad, &cache);

        assert_eq!(grad_input[[0, 0, 1, 0]], 7.0);
        assert_eq!(grad_input.sum_axis(Axis(3)).sum(), 7.0);
    }
}
