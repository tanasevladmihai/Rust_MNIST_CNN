use crate::utils::tensor::Tensor;
use ndarray::{Array1, Array4};
use rand::prelude::*;

#[derive(Clone)]
pub struct Dataset {
    pub images: Array4<f32>,
    pub labels: Array1<usize>,
}

pub struct MiniBatch {
    pub images: Tensor,
    pub labels: Tensor,
    pub label_indices: Vec<usize>,
}

pub struct MiniBatchIter<'a> {
    dataset: &'a Dataset,
    indices: Vec<usize>,
    batch_size: usize,
    position: usize,
}

impl Dataset {
    pub fn new(images: Array4<f32>, labels: Array1<usize>) -> Self {
        assert_eq!(
            images.dim().0,
            labels.len(),
            "dataset image count must match label count"
        );
        Self { images, labels }
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn batches(&self, batch_size: usize, shuffle: bool) -> MiniBatchIter<'_> {
        assert!(batch_size > 0, "batch size must be positive");
        let mut indices: Vec<usize> = (0..self.len()).collect();
        if shuffle {
            let mut rng = rand::rng();
            indices.shuffle(&mut rng);
        }

        MiniBatchIter {
            dataset: self,
            indices,
            batch_size,
            position: 0,
        }
    }
}

impl Iterator for MiniBatchIter<'_> {
    type Item = MiniBatch;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.indices.len() {
            return None;
        }

        let end = (self.position + self.batch_size).min(self.indices.len());
        let batch_indices = &self.indices[self.position..end];
        self.position = end;

        let (_, height, width, channels) = self.dataset.images.dim();
        let mut images = Array4::zeros((batch_indices.len(), height, width, channels));
        let mut labels = Array1::zeros(batch_indices.len());
        let mut label_indices = Vec::with_capacity(batch_indices.len());

        for (batch_row, dataset_index) in batch_indices.iter().copied().enumerate() {
            for h in 0..height {
                for w in 0..width {
                    for c in 0..channels {
                        images[[batch_row, h, w, c]] =
                            self.dataset.images[[dataset_index, h, w, c]];
                    }
                }
            }
            let label = self.dataset.labels[dataset_index];
            labels[batch_row] = label as f32;
            label_indices.push(label);
        }

        Some(MiniBatch {
            images: images.into_dyn(),
            labels: labels.into_dyn(),
            label_indices,
        })
    }
}
