use crate::{loss::loss::Loss, utils::tensor::Tensor};
use ndarray::{Array1, Array2, Axis, Ix1, Ix2};

#[derive(Clone, Copy, Debug, Default)]
pub struct CrossEntropyLoss;

impl CrossEntropyLoss {
    fn logits_2d<'a>(&self, logits: &'a Tensor) -> ndarray::ArrayView2<'a, f32> {
        logits
            .view()
            .into_dimensionality::<Ix2>()
            .expect("cross entropy expects logits with shape (batch, classes)")
    }

    pub fn target_indices(&self, targets: &Tensor) -> Array1<usize> {
        match targets.ndim() {
            1 => targets
                .view()
                .into_dimensionality::<Ix1>()
                .expect("1D targets should contain class indices")
                .mapv(|value| {
                    assert!(value >= 0.0, "target class index must be non-negative");
                    value as usize
                }),
            2 => {
                let one_hot = targets
                    .view()
                    .into_dimensionality::<Ix2>()
                    .expect("2D targets should be one-hot rows");
                let mut indices = Array1::zeros(one_hot.len_of(Axis(0)));
                for (row_index, row) in one_hot.axis_iter(Axis(0)).enumerate() {
                    let class = row
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(index, _)| index)
                        .unwrap_or(0);
                    indices[row_index] = class;
                }
                indices
            }
            _ => panic!("targets must have shape (batch) or (batch, classes)"),
        }
    }

    pub fn probabilities(&self, logits: &Tensor) -> Array2<f32> {
        let logits = self.logits_2d(logits);
        let (batch, classes) = logits.dim();
        let mut probabilities = Array2::zeros((batch, classes));

        for (row_index, row) in logits.axis_iter(Axis(0)).enumerate() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;

            for class in 0..classes {
                let value = (row[class] - max).exp();
                probabilities[[row_index, class]] = value;
                sum += value;
            }

            assert!(
                sum.is_finite() && sum > 0.0,
                "softmax denominator must be positive"
            );
            for class in 0..classes {
                probabilities[[row_index, class]] /= sum;
            }
        }

        probabilities
    }
}

impl Loss for CrossEntropyLoss {
    fn forward(&self, logits: &Tensor, targets: &Tensor) -> f32 {
        let probabilities = self.probabilities(logits);
        let target_indices = self.target_indices(targets);
        let batch = probabilities.len_of(Axis(0));

        assert_eq!(
            batch,
            target_indices.len(),
            "cross entropy requires one target per logit row"
        );

        let mut loss = 0.0;
        for n in 0..batch {
            let class = target_indices[n];
            assert!(
                class < probabilities.len_of(Axis(1)),
                "target class index {class} is outside logits class range"
            );
            loss -= probabilities[[n, class]].max(f32::MIN_POSITIVE).ln();
        }

        loss / batch.max(1) as f32
    }

    fn backward(&self, logits: &Tensor, targets: &Tensor) -> Tensor {
        let mut probabilities = self.probabilities(logits);
        let target_indices = self.target_indices(targets);
        let batch = probabilities.len_of(Axis(0));

        assert_eq!(
            batch,
            target_indices.len(),
            "cross entropy requires one target per logit row"
        );

        for n in 0..batch {
            let class = target_indices[n];
            assert!(
                class < probabilities.len_of(Axis(1)),
                "target class index {class} is outside logits class range"
            );
            probabilities[[n, class]] -= 1.0;
        }

        probabilities /= batch.max(1) as f32;
        probabilities.into_dyn()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, arr2};

    #[test]
    fn softmax_cross_entropy_is_row_wise_stable() {
        let loss = CrossEntropyLoss;
        let logits = arr2(&[[1000.0, 999.0], [1.0, 4.0]]).into_dyn();
        let targets = arr1(&[0.0, 1.0]).into_dyn();

        let value = loss.forward(&logits, &targets);
        let grad = loss.backward(&logits, &targets);

        assert!(value.is_finite());
        assert_eq!(grad.shape(), &[2, 2]);
    }
}
