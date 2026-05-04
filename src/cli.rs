use crate::{
    data::mnist_loader::load_mnist,
    loss::CrossEntropyLoss,
    network::{
        Checkpoint, Network, evaluate, load_checkpoint_file, train, trainer::TrainingConfig,
    },
    optim::Sgd,
    utils::math::argmax,
};
use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use ndarray::{Array4, Axis};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(name = "rust-mnist-cnn")]
#[command(about = "Train and inspect a from-scratch Rust CNN for MNIST")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Train {
        #[arg(long, default_value = "data_storage/mnist")]
        data_dir: PathBuf,
        #[arg(long, default_value_t = 10)]
        epochs: usize,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.01)]
        lr: f32,
        #[arg(long)]
        lr_step: Option<usize>,
        #[arg(long, default_value_t = 0.5)]
        lr_gamma: f32,
        #[arg(long, default_value = "models/checkpoint.json")]
        save_path: PathBuf,
        #[arg(long, default_value_t = true)]
        save_best: bool,
    },
    Eval {
        #[arg(long, default_value = "data_storage/mnist")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/checkpoint.json")]
        model_path: PathBuf,
        #[arg(long, default_value_t = 128)]
        batch_size: usize,
    },
    Predict {
        #[arg(long, default_value = "models/checkpoint.json")]
        model_path: PathBuf,
        #[arg(long)]
        image_path: PathBuf,
    },
    Checkpoint {
        #[command(subcommand)]
        command: CheckpointCommand,
    },
}

#[derive(Subcommand)]
enum CheckpointCommand {
    Info {
        #[arg(long, default_value = "models/checkpoint.json")]
        model_path: PathBuf,
    },
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Train {
            data_dir,
            epochs,
            batch_size,
            lr,
            lr_step,
            lr_gamma,
            save_path,
            save_best,
        } => run_train(
            data_dir, epochs, batch_size, lr, lr_step, lr_gamma, save_path, save_best,
        ),
        Commands::Eval {
            data_dir,
            model_path,
            batch_size,
        } => run_eval(data_dir, model_path, batch_size),
        Commands::Predict {
            model_path,
            image_path,
        } => run_predict(model_path, image_path),
        Commands::Checkpoint { command } => match command {
            CheckpointCommand::Info { model_path } => run_checkpoint_info(model_path),
        },
    }
}

fn run_train(
    data_dir: PathBuf,
    epochs: usize,
    batch_size: usize,
    lr: f32,
    lr_step: Option<usize>,
    lr_gamma: f32,
    save_path: PathBuf,
    save_best: bool,
) -> Result<()> {
    println!("loading MNIST from {}", data_dir.display());
    let mnist = load_mnist(&data_dir)?;
    println!(
        "loaded {} training samples and {} test samples",
        mnist.train.len(),
        mnist.test.len()
    );

    let mut network = Network::lenet5();
    let loss = CrossEntropyLoss;
    let mut optimizer = Sgd::new(lr, lr_step, lr_gamma);
    let config = TrainingConfig {
        epochs,
        batch_size,
        save_path: Some(save_path),
        save_best,
    };

    train(
        &mut network,
        &mnist.train,
        &mnist.test,
        &loss,
        &mut optimizer,
        &config,
    )?;
    Ok(())
}

fn run_eval(data_dir: PathBuf, model_path: PathBuf, batch_size: usize) -> Result<()> {
    let mut network = Network::lenet5();
    let checkpoint = load_checkpoint_file(&model_path)?;
    network
        .load_checkpoint(&checkpoint)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("failed to load checkpoint {}", model_path.display()))?;

    let mnist = load_mnist(&data_dir)?;
    let loss = CrossEntropyLoss;
    let metrics = evaluate(&mut network, &mnist.test, batch_size, &loss);

    println!(
        "test_loss {:.4} test_acc {:.2}% samples {}",
        metrics.loss,
        metrics.accuracy * 100.0,
        metrics.samples
    );
    Ok(())
}

fn run_predict(model_path: PathBuf, image_path: PathBuf) -> Result<()> {
    let mut network = Network::lenet5();
    let checkpoint = load_checkpoint_file(&model_path)?;
    network
        .load_checkpoint(&checkpoint)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("failed to load checkpoint {}", model_path.display()))?;

    let absolute_path = image_path
        .canonicalize()
        .with_context(|| format!("failed to resolve image path {}", image_path.display()))?;
    let input = load_prediction_image(&absolute_path)?;
    let logits = network.forward(&input.into_dyn());
    let probabilities = CrossEntropyLoss.probabilities(&logits);
    let row = probabilities.index_axis(Axis(0), 0);
    let predicted = argmax(
        row.as_slice()
            .expect("probability row should be contiguous"),
    );
    let confidence = row[predicted];
    let file_name = absolute_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("<unknown>");

    println!("input_file {file_name}");
    println!("input_path {}", absolute_path.display());
    println!("predicted_digit {predicted}");
    println!("confidence {:.2}%", confidence * 100.0);
    Ok(())
}

fn run_checkpoint_info(model_path: PathBuf) -> Result<()> {
    let checkpoint = load_checkpoint_file(&model_path)?;
    print_checkpoint_info(&checkpoint);
    Ok(())
}

fn print_checkpoint_info(checkpoint: &Checkpoint) {
    println!("format_version {}", checkpoint.format_version);
    println!("architecture {}", checkpoint.architecture);
    println!("epoch {}", checkpoint.epoch);
    println!("learning_rate {:.6}", checkpoint.learning_rate);
    println!(
        "train_accuracy {}",
        checkpoint
            .train_accuracy
            .map(|value| format!("{:.2}%", value * 100.0))
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "test_accuracy {}",
        checkpoint
            .test_accuracy
            .map(|value| format!("{:.2}%", value * 100.0))
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!("trainable_layers {}", checkpoint.layers.len());
}

fn load_prediction_image(path: &Path) -> Result<Array4<f32>> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
        .as_deref()
    {
        Some("pgm") => load_pgm_28x28(path),
        Some("png" | "jpg" | "jpeg") => bail!(
            "PNG/JPEG prediction input is planned, but this first build only decodes PGM without adding an image framework"
        ),
        Some(other) => bail!("unsupported prediction image extension .{other}"),
        None => bail!("prediction image path has no extension"),
    }
}

fn load_pgm_28x28(path: &Path) -> Result<Array4<f32>> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read PGM image {}", path.display()))?;
    let mut cursor = 0;
    let magic = next_pgm_token(&bytes, &mut cursor).context("PGM file is missing magic header")?;
    let width: usize = next_pgm_token(&bytes, &mut cursor)
        .context("PGM file is missing width")?
        .parse()
        .context("invalid PGM width")?;
    let height: usize = next_pgm_token(&bytes, &mut cursor)
        .context("PGM file is missing height")?
        .parse()
        .context("invalid PGM height")?;
    let max_value: f32 = next_pgm_token(&bytes, &mut cursor)
        .context("PGM file is missing max value")?
        .parse::<u32>()
        .context("invalid PGM max value")? as f32;

    if width != 28 || height != 28 {
        bail!("prediction PGM must be 28x28, found {width}x{height}");
    }
    if max_value <= 0.0 {
        bail!("PGM max value must be positive");
    }

    let mut image = Array4::zeros((1, 28, 28, 1));
    match magic.as_str() {
        "P2" => {
            for h in 0..28 {
                for w in 0..28 {
                    let value: f32 = next_pgm_token(&bytes, &mut cursor)
                        .context("PGM file ended before all pixels were read")?
                        .parse::<u32>()
                        .context("invalid PGM pixel")? as f32;
                    image[[0, h, w, 0]] = (value / max_value).clamp(0.0, 1.0);
                }
            }
        }
        "P5" => {
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            let pixels = bytes
                .get(cursor..cursor + 28 * 28)
                .context("PGM file ended before all binary pixels were read")?;
            for h in 0..28 {
                for w in 0..28 {
                    image[[0, h, w, 0]] = (pixels[h * 28 + w] as f32 / max_value).clamp(0.0, 1.0);
                }
            }
        }
        _ => bail!("unsupported PGM magic {magic}; expected P2 or P5"),
    }

    Ok(image)
}

fn next_pgm_token(bytes: &[u8], cursor: &mut usize) -> Option<String> {
    while *cursor < bytes.len() {
        match bytes[*cursor] {
            b'#' => {
                while *cursor < bytes.len() && bytes[*cursor] != b'\n' {
                    *cursor += 1;
                }
            }
            byte if byte.is_ascii_whitespace() => *cursor += 1,
            _ => break,
        }
    }

    if *cursor >= bytes.len() {
        return None;
    }

    let start = *cursor;
    while *cursor < bytes.len() && !bytes[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }

    std::str::from_utf8(&bytes[start..*cursor])
        .ok()
        .map(str::to_string)
}
