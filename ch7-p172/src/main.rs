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
use ::std::io::{BufRead, BufReader};
use ::std::path::{Path, PathBuf};

const CLASS_NAMES_FILE: &str = "batches.meta.txt";
const DATA_DIR: &str = "cifar-10-batches-bin";

fn main() -> Result<()> {
  // page 172

  let dataset: Dataset = load_dataset()?;

  let Dataset {
    train_images: cifar10,
    train_labels: cifar10_labels,
    test_images: cifar10_val,
    test_labels: cifar10_val_labels,
    labels: label_count,
  } = dataset;

  println!("cifar10:\n{cifar10:?}\n");

  println!("cifar10_labels:\n{cifar10_labels:?}\n");

  println!("cifar10_val:\n{cifar10_val:?}\n");

  println!("cifar10_val_labels:\n{cifar10_val_labels:?}\n");

  println!("label_count:\n{label_count}\n");

  // page 173

  println!("len(cifar10): {}\n", cifar10.dim(0)?);

  let img: Tensor = cifar10.i(99)?;

  println!("cifar10[99]:\n{img:?}\n");

  let label: u8 = cifar10_labels.i(99)?.to_scalar()?;

  println!("cifar10_label[99]:\n{label}\n");

  let class_names: Vec<String> = load_class_names()?;

  println!("class_names:\n{class_names:?}\n");

  println!("class_names[label]:\n{}\n", class_names[label as usize]);

  save_tensor_as_image(&img);

  // page 177

  let imgs: Tensor = cifar10.permute([
    1, 2, 3, 0,
  ])?;

  println!("imgs:\n{imgs:?}\n");

  let reshaped: Tensor = imgs.reshape((3, 32 * 32 * 50_000))?;

  let mean: Tensor = reshaped.mean(1)?;

  println!("mean:\n{mean}\n");

  let std: Tensor = reshaped.var(1)?.sqrt()?;

  println!("std:\n{std}\n");

  Ok(())
}

fn load_class_names() -> Result<Vec<String>> {
  let data_dir_path: PathBuf = make_data_dir_path();

  // The binary version from https://www.cs.toronto.edu/~kriz/cifar.html

  let file_path: PathBuf = data_dir_path.join("batches.meta.txt");

  let file: File = File::open(file_path)?;

  let file_buf_reader: BufReader<File> = BufReader::new(file);

  let lines = file_buf_reader
    .lines()
    .collect::<Result<Vec<String>, _>>()?
    .into_iter()
    .filter(|line| !line.trim().is_empty())
    .collect();

  Ok(lines)
}

fn load_dataset() -> Result<Dataset> {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  // The binary version from https://www.cs.toronto.edu/~kriz/cifar.html

  let data_path: PathBuf = cargo_manifest_dir_path.join("cifar-10-batches-bin");

  let dataset: Dataset = cifar::load_dir(data_path)?;

  Ok(dataset)
}

fn make_data_dir_path() -> PathBuf {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  cargo_manifest_dir_path.join(DATA_DIR)
}

fn save_tensor_as_image(chw_image_tensor: &Tensor) -> Result<()> {
  let hwc_image_tensor = chw_image_tensor.permute((1, 2, 0))?;

  let image_tensor: Tensor = (hwc_image_tensor * 255_f64)?;

  let (height, width, channels) = image_tensor.dims3()?;

  println!("height: {height}, width: {width}, channels: {channels}\n");

  let buf: Vec<u8> = image_tensor
    .to_dtype(candle_core::DType::U8)?
    .flatten_all()?
    .to_vec1()?;

  let data_dir_path: PathBuf = make_data_dir_path();

  let image_path = data_dir_path.join("image.png");

  println!("\nSaving to {}...\n", image_path.display());

  image::save_buffer(
    image_path,
    &buf,
    u32::try_from(width)?,
    u32::try_from(height)?,
    image::ColorType::Rgb8,
  )?;

  Ok(())
}
