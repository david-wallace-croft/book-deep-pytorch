#![expect(unused)]

use ::anyhow::Result;
use ::candle_core::{DType, Device, IndexOp, Tensor, Var};
use ::candle_datasets::vision::{Dataset, cifar};
use ::candle_nn::loss;
use ::candle_nn::var_builder::{SimpleBackend, VarBuilderArgs};
use ::candle_nn::{
  AdamW, Module, Optimizer, ParamsAdamW, Sequential, VarBuilder, VarMap,
};
use ::csv::{Reader, ReaderBuilder, StringRecord};
use ::std::fs::{self, File};
use ::std::path::{Path, PathBuf};

fn main() -> Result<()> {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  // The binary version from https://www.cs.toronto.edu/~kriz/cifar.html

  let data_path: PathBuf = cargo_manifest_dir_path.join("cifar-10-batches-bin");

  let dataset: Dataset = cifar::load_dir(data_path)?;

  println!("dataset.train_images:\n{}\n", dataset.train_images);

  println!("dataset.train_labels:\n{}\n", dataset.train_labels);

  println!("dataset.test_images:\n{}\n", dataset.test_images);

  println!("dataset.test_labels:\n{}\n", dataset.test_labels);

  println!("dataset.labels:\n{}\n", dataset.labels);

  Ok(())
}
