use ndarray::{Array2, Axis};

pub fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

pub fn accuracy_from_logits(logits: &Array2<f32>, labels: &[usize]) -> f32 {
    assert_eq!(
        logits.len_of(Axis(0)),
        labels.len(),
        "accuracy requires one label per logit row"
    );

    let correct = logits
        .axis_iter(Axis(0))
        .zip(labels.iter())
        .filter(|(row, label)| {
            let predicted = argmax(row.as_slice().expect("logit rows must be contiguous"));
            predicted == **label
        })
        .count();

    correct as f32 / labels.len().max(1) as f32
}
