use crate::{
    data::dataset::Dataset,
    loss::Loss,
    network::{Network, checkpoint::save_checkpoint_file},
    optim::Optimizer,
    utils::{math::accuracy_from_logits, tensor::Tensor},
};
use anyhow::Result;
use ndarray::{Axis, Ix2};
use std::{path::PathBuf, time::Instant};

#[derive(Clone, Debug)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub save_path: Option<PathBuf>,
    pub save_best: bool,
}

#[derive(Clone, Debug)]
pub struct EvaluationMetrics {
    pub loss: f32,
    pub accuracy: f32,
    pub samples: usize,
}

#[derive(Clone, Debug)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub learning_rate: f32,
    pub train_loss: f32,
    pub train_accuracy: f32,
    pub test_loss: f32,
    pub test_accuracy: f32,
    pub elapsed_seconds: f32,
}

pub fn train(
    network: &mut Network,
    train_dataset: &Dataset,
    test_dataset: &Dataset,
    loss: &dyn Loss,
    optimizer: &mut dyn Optimizer,
    config: &TrainingConfig,
) -> Result<Vec<EpochMetrics>> {
    assert!(config.batch_size > 0, "batch size must be positive");

    let mut history = Vec::with_capacity(config.epochs);
    let mut best_accuracy = f32::NEG_INFINITY;

    for epoch in 1..=config.epochs {
        let started = Instant::now();
        let mut loss_sum = 0.0;
        let mut accuracy_sum = 0.0;
        let mut sample_count = 0usize;

        for batch in train_dataset.batches(config.batch_size, true) {
            let logits = network.forward(&batch.images);
            let batch_loss = loss.forward(&logits, &batch.labels);
            let grad_logits = loss.backward(&logits, &batch.labels);
            network.backward(&grad_logits);
            optimizer.step(network.layers_mut());

            let batch_len = batch.label_indices.len();
            loss_sum += batch_loss * batch_len as f32;
            accuracy_sum += batch_accuracy(&logits, &batch.label_indices) * batch_len as f32;
            sample_count += batch_len;
        }

        let train_loss = loss_sum / sample_count.max(1) as f32;
        let train_accuracy = accuracy_sum / sample_count.max(1) as f32;
        let test_metrics = evaluate(network, test_dataset, config.batch_size, loss);
        let elapsed_seconds = started.elapsed().as_secs_f32();

        let metrics = EpochMetrics {
            epoch,
            learning_rate: optimizer.current_lr(),
            train_loss,
            train_accuracy,
            test_loss: test_metrics.loss,
            test_accuracy: test_metrics.accuracy,
            elapsed_seconds,
        };

        println!(
            "epoch {:>3} lr {:.6} train_loss {:.4} train_acc {:.2}% test_loss {:.4} test_acc {:.2}% elapsed {:.1}s",
            metrics.epoch,
            metrics.learning_rate,
            metrics.train_loss,
            metrics.train_accuracy * 100.0,
            metrics.test_loss,
            metrics.test_accuracy * 100.0,
            metrics.elapsed_seconds
        );

        if let Some(save_path) = &config.save_path {
            let should_save = !config.save_best || metrics.test_accuracy >= best_accuracy;
            if should_save {
                best_accuracy = metrics.test_accuracy;
                let checkpoint = network.checkpoint(
                    epoch,
                    optimizer.current_lr(),
                    Some(metrics.train_accuracy),
                    Some(metrics.test_accuracy),
                );
                save_checkpoint_file(&checkpoint, save_path)?;
                println!("saved checkpoint to {}", save_path.display());
            }
        }

        history.push(metrics);
        optimizer.on_epoch_end(epoch);
    }

    Ok(history)
}

pub fn evaluate(
    network: &mut Network,
    dataset: &Dataset,
    batch_size: usize,
    loss: &dyn Loss,
) -> EvaluationMetrics {
    assert!(batch_size > 0, "batch size must be positive");

    let mut loss_sum = 0.0;
    let mut accuracy_sum = 0.0;
    let mut sample_count = 0usize;

    for batch in dataset.batches(batch_size, false) {
        let logits = network.forward(&batch.images);
        let batch_loss = loss.forward(&logits, &batch.labels);
        let batch_len = batch.label_indices.len();

        loss_sum += batch_loss * batch_len as f32;
        accuracy_sum += batch_accuracy(&logits, &batch.label_indices) * batch_len as f32;
        sample_count += batch_len;
    }

    EvaluationMetrics {
        loss: loss_sum / sample_count.max(1) as f32,
        accuracy: accuracy_sum / sample_count.max(1) as f32,
        samples: sample_count,
    }
}

fn batch_accuracy(logits: &Tensor, labels: &[usize]) -> f32 {
    let logits = logits
        .view()
        .into_dimensionality::<Ix2>()
        .expect("accuracy expects logits with shape (batch, classes)")
        .to_owned();
    assert_eq!(logits.len_of(Axis(0)), labels.len());
    accuracy_from_logits(&logits, labels)
}
