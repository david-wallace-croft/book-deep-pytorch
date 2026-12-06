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

  println!("cifar10:\n{:?}\n", &cifar10);

  println!("cifar10_labels:\n{:?}\n", &cifar10_labels);

  println!("cifar10_val:\n{:?}\n", &cifar10_val);

  println!("cifar10_val_labels:\n{:?}\n", &cifar10_val_labels);

  println!("label_count:\n{}\n", label_count);

  // page 173

  println!("len(cifar10): {}\n", cifar10.dim(0)?);

  let img: Tensor = cifar10.i(99)?;

  println!("cifar10[99]:\n{img}\n");

  let label: u8 = cifar10_labels.i(99)?.to_scalar()?;

  println!("cifar10_label[99]:\n{label}\n");

  let class_names: Vec<String> = load_class_names()?;

  println!("class_names:\n{class_names:?}\n");

  println!("class_names[label]:\n{}\n", class_names[label as usize]);

  save_tensor_as_image(&img);

  Ok(())
}

fn load_class_names() -> Result<Vec<String>> {
  let data_dir_path: PathBuf = make_data_dir_path()?;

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

fn make_data_dir_path() -> Result<PathBuf> {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  let data_dir_path: PathBuf = cargo_manifest_dir_path.join(DATA_DIR);

  Ok(data_dir_path)
}

fn save_tensor_as_image(chw_image_tensor: &Tensor) -> Result<()> {
  let hwc_image_tensor = chw_image_tensor.permute((1, 2, 0))?;

  let image_tensor: Tensor = (hwc_image_tensor * 255 as f64)?;

  let (height, width, channels) = image_tensor.dims3()?;

  println!("height: {height}, width: {width}, channels: {channels}\n");

  let buf: Vec<u8> = image_tensor
    .to_dtype(candle_core::DType::U8)?
    .flatten_all()?
    .to_vec1()?;

  let data_dir_path: PathBuf = make_data_dir_path()?;

  let image_path = data_dir_path.join("image.png");

  println!("\nSaving to {image_path:?}...\n");

  image::save_buffer(
    image_path,
    &buf,
    width as u32,
    height as u32,
    image::ColorType::Rgb8,
  )?;

  Ok(())
}
