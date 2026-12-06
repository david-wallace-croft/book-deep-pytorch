use ::anyhow::Result;
use ::candle_core::{Device, IndexOp, Tensor};
use ::candle_datasets::vision::{Dataset, cifar};
use ::std::fs::File;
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

  save_tensor_as_image(&img, "img.png")?;

  // page 177

  let imgs: Tensor = cifar10.permute([
    1, 2, 3, 0,
  ])?;

  println!("imgs:\n{imgs:?}\n");

  let imgs_reshaped: Tensor = imgs.reshape((3, 32 * 32 * 50_000))?;

  let mean: Tensor = imgs_reshaped.mean(1)?;

  println!("mean:\n{mean}\n");

  let std: Tensor = imgs_reshaped.var(1)?.sqrt()?;

  println!("std:\n{std}\n");

  // page 178

  let mean_reshaped = mean.reshape((3, 1, 1, 1))?;

  println!("mean_reshaped:\n{mean_reshaped}\n");

  let mean_expanded = mean_reshaped.expand(imgs.shape())?;

  println!("mean_expanded:\n{mean_expanded:?}\n");

  let std_reshaped = std.reshape((3, 1, 1, 1))?;

  println!("std_reshaped:\n{std_reshaped}\n");

  let std_expanded = std_reshaped.expand(imgs.shape())?;

  println!("std_expanded:\n{std_expanded:?}\n");

  let deviation = imgs.sub(&mean_expanded)?;

  println!("deviation:\n{deviation:?}\n");

  let transformed_cifar10 = deviation.div(&std_expanded)?;

  println!("transformed_cifar10:\n{transformed_cifar10:?}\n");

  let transformed_img: Tensor = transformed_cifar10.i((.., .., .., 99))?;

  println!("transformed_img:\n{transformed_img:?}\n");

  save_tensor_as_image(&transformed_img, "transformed_img.png")?;

  // page 179

  let cifar2: (Tensor, Tensor) = make_cifar2(&cifar10, &cifar10_labels)?;

  let (cifar2_images, cifar2_labels) = cifar2;

  println!("cifar2_images:\n{cifar2_images:?}\n");

  println!("cifar2_labels:\n{cifar2_labels}\n");

  let cifar2_val: (Tensor, Tensor) =
    make_cifar2(&cifar10_val, &cifar10_val_labels)?;

  let (cifar2_val_images, cifar2_val_labels) = cifar2_val;

  println!("cifar2_val_images:\n{cifar2_val_images:?}\n");

  println!("cifar2_val_labels:\n{cifar2_val_labels}\n");

  Ok(())
}

fn load_class_names() -> Result<Vec<String>> {
  let data_dir_path: PathBuf = make_data_dir_path();

  let file_path: PathBuf = data_dir_path.join(CLASS_NAMES_FILE);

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

fn make_cifar2(
  cifar10_images: &Tensor,
  cifar10_labels: &Tensor,
) -> Result<(Tensor, Tensor)> {
  #[expect(clippy::no_effect_underscore_binding)]
  let _class_names: [&str; 2] = [
    "airplane", "bird",
  ];

  let target_classes: [u8; 2] = [
    0, 2,
  ];

  let cifar10_labels_vec: Vec<u8> = cifar10_labels.to_vec1()?;

  let mut filtered_indices: Vec<u32> = Vec::new();

  let mut cifar2_labels_vec: Vec<u8> = Vec::new();

  for (index, &label) in cifar10_labels_vec.iter().enumerate() {
    if let Some(new_label) = target_classes.iter().position(|&c| c == label) {
      filtered_indices.push(u32::try_from(index)?);

      cifar2_labels_vec.push(u8::try_from(new_label)?);
    }
  }

  let count: usize = filtered_indices.len();

  let indices_tensor: Tensor =
    Tensor::from_vec(filtered_indices, count, &Device::Cpu)?;

  let cifar2_images: Tensor =
    cifar10_images.index_select(&indices_tensor, 0)?;

  let cifar2_labels: Tensor =
    Tensor::from_vec(cifar2_labels_vec, count, &Device::Cpu)?;

  Ok((cifar2_images, cifar2_labels))
}

fn make_data_dir_path() -> PathBuf {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  cargo_manifest_dir_path.join(DATA_DIR)
}

fn save_tensor_as_image(
  chw_image_tensor: &Tensor,
  filename: &str,
) -> Result<()> {
  let hwc_image_tensor = chw_image_tensor.permute((1, 2, 0))?;

  let image_tensor: Tensor = (hwc_image_tensor * 255_f64)?;

  let (height, width, channels) = image_tensor.dims3()?;

  println!("height: {height}, width: {width}, channels: {channels}\n");

  let buf: Vec<u8> = image_tensor
    .to_dtype(candle_core::DType::U8)?
    .flatten_all()?
    .to_vec1()?;

  let data_dir_path: PathBuf = make_data_dir_path();

  let image_path = data_dir_path.join(filename);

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
