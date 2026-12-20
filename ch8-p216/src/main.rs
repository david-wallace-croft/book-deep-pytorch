#![expect(unused)]

use self::net::Net;
use ::anyhow::anyhow;
use ::candle_core::{DType, Device, IndexOp, Module, Result, Tensor, Var};
use ::candle_datasets::vision::{Dataset, cifar};
use ::candle_nn::var_builder::{SimpleBackend, VarBuilderArgs};
use ::candle_nn::{
  AdamW, Conv2d, Conv2dConfig, Optimizer, ParamsAdamW, Sequential, VarBuilder,
  VarMap, loss,
};
use ::image::ColorType;
use ::jiff::ZonedDateTime;
use ::std::collections::HashMap;
use ::std::fs;
use ::std::path::{Path, PathBuf};
use ::std::sync::MutexGuard;
use ::std::time::{Duration, Instant, SystemTime};

mod net;

const DATA_DIR: &str = "cifar-10-batches-bin";
const IMAGE_DIR: &str = "image";
const PRINT_INTERVAL_DURATION: Duration = Duration::from_secs(10);

fn main() -> ::anyhow::Result<()> {
  // page 216

  let var_map: VarMap = VarMap::new();

  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::from_varmap(&var_map, DType::F32, &Device::Cpu);

  let model: Net = Net::new(&var_builder_args)?;

  println!("model:\n{model:?}\n");

  // page 218

  {
    let data: MutexGuard<'_, HashMap<String, Var>> =
      var_map.data().lock().unwrap();

    let numel_list: Vec<usize> =
      data.values().map(|var| var.elem_count()).collect();

    println!("numel_list:\n{numel_list:?}\n");

    let total: usize = numel_list.iter().sum();

    println!("total: {total}\n");
  }

  // page 220

  let (cifar2_images, cifar2_labels) = load_cifar2()?;

  println!("cifar2_images:\n{cifar2_images:?}\n");

  println!("cifar2_labels:\n{cifar2_labels:?}\n");

  let img: Tensor = cifar2_images.i(0)?;

  println!("img:\n{img:?}\n");

  save_tensor_as_image(&img, ColorType::Rgb8, "img.png")?;

  let bchw_img: Tensor = img.unsqueeze(0)?;

  println!("bchw_img:\n{bchw_img:?}\n");

  let output = model.forward(&bchw_img)?;

  println!("output2:\n{output}\n");

  // page 221

  let var_vec: Vec<Var> = var_map.all_vars();

  let params_adam_w: ParamsAdamW = ParamsAdamW {
    // beta1: 0.9,
    // beta2: 0.999,
    // eps: 1e-8,
    lr: 1e-3,
    weight_decay: 0.,
    ..Default::default()
  };

  println!("params_adam_w:\n{params_adam_w:?}\n");

  let mut optimizer: AdamW = AdamW::new(var_vec, params_adam_w)?;

  let n_epochs: usize = 100;

  let loss_fn = loss::cross_entropy;

  training_loop(
    n_epochs,
    &mut optimizer,
    &model,
    loss_fn,
    &cifar2_images,
    &cifar2_labels,
  )?;

  Ok(())
}

fn load_cifar2() -> Result<(Tensor, Tensor)> {
  let dataset: Dataset = load_dataset()?;

  let Dataset {
    train_images: cifar10,
    train_labels: cifar10_labels,
    test_images: _cifar10_val,
    test_labels: _cifar10_val_labels,
    labels: _label_count,
  } = dataset;

  let cifar2: (Tensor, Tensor) = make_cifar2(&cifar10, &cifar10_labels)?;

  Ok(cifar2)
}

fn load_dataset() -> Result<Dataset> {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  // The binary version from https://www.cs.toronto.edu/~kriz/cifar.html

  let data_path: PathBuf = cargo_manifest_dir_path.join(DATA_DIR);

  let dataset: Dataset = cifar::load_dir(data_path)?;

  Ok(dataset)
}

fn load_first_cifar2() -> Result<(Tensor, u8)> {
  let (cifar2_images, cifar2_labels) = load_cifar2()?;

  let first_cifar2_image: Tensor = cifar2_images.i(0)?;

  let first_cifar2_label: u8 = cifar2_labels.i(0)?.to_scalar()?;

  Ok((first_cifar2_image, first_cifar2_label))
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

fn make_image_dir_path() -> PathBuf {
  let cargo_manifest_dir: &str = env!("CARGO_MANIFEST_DIR");

  let cargo_manifest_dir_path: &Path = Path::new(cargo_manifest_dir);

  cargo_manifest_dir_path.join(IMAGE_DIR)
}

fn make_timestamp() -> String {
  let now = ZonedDateTime::now();

  now.strftime("%Y-%m-%d/%H:%M:%S%.3f").to_string()
}

fn save_tensor_as_image(
  chw_image_tensor: &Tensor,
  color_type: ColorType,
  filename: &str,
) -> ::anyhow::Result<()> {
  let hwc_image_tensor = chw_image_tensor.permute((1, 2, 0))?;

  let image_tensor: Tensor = (hwc_image_tensor * 255_f64)?;

  let (height, width, channels) = image_tensor.dims3()?;

  println!("height: {height}, width: {width}, channels: {channels}\n");

  let buf: Vec<u8> = image_tensor
    .to_dtype(candle_core::DType::U8)?
    .flatten_all()?
    .to_vec1()?;

  let image_dir_path: PathBuf = make_image_dir_path();

  fs::create_dir_all(&image_dir_path)?;

  let image_path = image_dir_path.join(filename);

  println!("Saving to {}...\n", image_path.display());

  image::save_buffer(
    image_path,
    &buf,
    u32::try_from(width)?,
    u32::try_from(height)?,
    color_type,
  )?;

  Ok(())
}

fn training_loop<F, M: Module, O: Optimizer>(
  n_epochs: usize,
  optimizer: &mut O,
  model: &M,
  loss_fn: F,
  cifar2_images: &Tensor,
  cifar2_labels: &Tensor,
) -> Result<()>
where
  F: Fn(&Tensor, &Tensor) -> ::candle_core::Result<Tensor>,
{
  let batch_size = 64;

  let n = cifar2_images.dim(0)?;

  let accuracy: f64 = validate_all(model, cifar2_images, cifar2_labels)?;

  println!("Initial Accuracy {accuracy:.6}\n");

  for epoch in 1..=n_epochs {
    let start_time = Instant::now();

    let mut start = 0;

    let mut loss_train = 0.;

    let mut count = 0;

    let mut last_print = Instant::now();

    while start < n {
      let len: usize = batch_size.min(n - start);

      count += len;

      let imgs: Tensor = cifar2_images.narrow(0, start, len)?;

      let cifar2_labels_batch: Tensor = cifar2_labels.narrow(0, start, len)?;

      // println!("cifar2_label: {cifar2_label}\n");

      // let img_batch: Tensor = cifar2_image.flatten_all()?.unsqueeze(0)?;

      let outputs: Tensor = model.forward(&imgs)?;

      // println!("out:\n{out}\n");

      // let label_tensor = Tensor::new(&[u32::from(cifar2_label)], &Device::Cpu)?;

      let loss_tensor: Tensor = loss_fn(&outputs, &cifar2_labels_batch)?;

      // println!("loss:\n{loss}\n");

      optimizer.backward_step(&loss_tensor)?;

      let loss: f32 = loss_tensor.to_scalar()?;

      loss_train += loss;

      let batch_finish = Instant::now();

      let time_since_last_print: Duration = batch_finish - last_print;

      #[expect(clippy::cast_precision_loss)]
      let average_loss = loss_train / (count as f32);

      if time_since_last_print >= PRINT_INTERVAL_DURATION {
        println!(
          "{} Epoch {}, Index {} of {}, Batch Loss {:.3}, Average Loss {:.6}",
          make_timestamp(),
          epoch,
          start,
          n,
          loss,
          average_loss,
        );

        last_print = Instant::now();
      }

      start += batch_size;
    }

    // #[expect(clippy::uninlined_format_args)]
    // if epoch == 1 || epoch % 10 == 9_999 {
    let end_time = Instant::now();

    #[expect(clippy::cast_precision_loss)]
    let average_loss_train = loss_train / (n as f32);

    let epoch_duration = end_time - start_time;

    let accuracy: f64 = validate_all(model, cifar2_images, cifar2_labels)?;

    println!(
      "\n{} Epoch {}, Accuracy {:.6}, Average Loss {:.6}, Epoch Time {:.2?}\n",
      make_timestamp(),
      epoch,
      accuracy,
      average_loss_train,
      epoch_duration,
    );
    // }
  }

  Ok(())
}

fn validate_all<M: Module>(
  model: &M,
  cifar2_images: &Tensor,
  cifar2_labels: &Tensor,
) -> Result<f64> {
  let n = cifar2_images.dim(0)?;

  let mut valid_count: usize = 0;

  for index in 0..n {
    let image: Tensor = cifar2_images.i(index)?;

    let label: Tensor = cifar2_labels.i(index)?;

    if validate_one(model, &image, &label)? {
      valid_count += 1;
    }
  }

  #[expect(clippy::cast_precision_loss)]
  let accuracy: f64 = valid_count as f64 / n as f64;

  Ok(accuracy)
}

fn validate_one<M: Module>(
  model: &M,
  chw_image: &Tensor,
  label_tensor: &Tensor,
) -> Result<bool> {
  let bchw_image: Tensor = chw_image.unsqueeze(0)?;

  let output = model.forward(&bchw_image)?;

  // println!("output:\n{output}\n");

  let argmax = output.argmax(1)?;

  // println!("argmax:\n{argmax}\n");

  let predicted: u32 = argmax.squeeze(0)?.to_scalar()?;

  // println!("predicted: {predicted}");

  let label: u8 = label_tensor.to_scalar()?;

  // println!("label: {label}");

  let valid: bool = predicted == u32::from(label);

  Ok(valid)
}
