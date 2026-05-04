pub mod dataset;
pub mod mnist_loader;

pub use dataset::{Dataset, MiniBatch, MiniBatchIter};
pub use mnist_loader::{MnistData, load_mnist};
