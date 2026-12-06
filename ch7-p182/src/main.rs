use ::candle_core::{DType, Device, IndexOp, Module, Result, Tensor, Var};
use ::candle_datasets::vision::{Dataset, cifar};
use ::candle_nn::var_builder::{SimpleBackend, VarBuilderArgs};
use ::candle_nn::{
  AdamW, Optimizer, ParamsAdamW, Sequential, VarBuilder, VarMap, loss,
};
// use ::std::fs::File;
// use ::std::io::{BufRead, BufReader};
use ::std::path::{Path, PathBuf};

const DATA_DIR: &str = "cifar-10-batches-bin";

fn main() -> ::anyhow::Result<()> {
  // page 183

  let x: Tensor = Tensor::new(
    &[
      1., 2., 3.,
    ],
    &Device::Cpu,
  )?;

  let softmax_x = softmax(&x)?;

  println!("\nsoftmax(x):\n{softmax_x}\n");

  let softmax_x_sum = softmax_x.sum_all()?;

  println!("softmax(x).sum():\n{softmax_x_sum}\n");

  // page 184

  let x = Tensor::new(
    &[
      [
        1., 2., 3.,
      ],
      [
        3., 2., 1.,
      ],
    ],
    &Device::Cpu,
  )?;

  let softmax_x = ::candle_nn::ops::softmax(&x, 1)?;

  println!("softmax(x):\n{softmax_x}\n");

  let n_out = 2;

  let var_map: VarMap = VarMap::new();

  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::from_varmap(&var_map, DType::F32, &Device::Cpu);

  let model: Sequential = ::candle_nn::seq()
    .add(::candle_nn::linear(
      3_072,
      512,
      var_builder_args.pp("hidden_linear"),
    )?)
    .add_fn(|xs: &Tensor| xs.tanh())
    .add(::candle_nn::linear(
      512,
      n_out,
      var_builder_args.pp("output_linear"),
    )?)
    .add_fn(|xs: &Tensor| ::candle_nn::ops::softmax(xs, 1));

  let (img, label): (Tensor, u8) = load_first_cifar2()?;

  // TODO: normalize?

  save_tensor_as_image(&img, "img.png")?;

  let img_batch: Tensor = img.flatten_all()?.unsqueeze(0)?;

  println!("img_batch:\n{img_batch:?}\n");

  // page 185

  let out: Tensor = model.forward(&img_batch)?;

  println!("out:\n{out}\n");

  // page 186

  let index = out.argmax(1)?;

  println!("index: {index}");

  // page 188

  let var_map: VarMap = VarMap::new();

  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::from_varmap(&var_map, DType::F32, &Device::Cpu);

  let model: Sequential = ::candle_nn::seq()
    .add(::candle_nn::linear(
      3_072,
      512,
      var_builder_args.pp("hidden_linear"),
    )?)
    .add_fn(|xs: &Tensor| xs.tanh())
    .add(::candle_nn::linear(
      512,
      n_out,
      var_builder_args.pp("output_linear"),
    )?)
    .add_fn(|xs: &Tensor| ::candle_nn::ops::log_softmax(xs, 1));

  let out: Tensor = model.forward(&img_batch)?;

  println!("out:\n{out}\n");

  let label_tensor = Tensor::new(&[u32::from(label)], &Device::Cpu)?;

  println!("label_tensor:\n{label_tensor}\n");

  let loss = loss::nll(&out, &label_tensor)?;

  println!("loss:\n{loss}\n");

  // page 189

  let var_vec: Vec<Var> = var_map.all_vars();

  let params_adam_w: ParamsAdamW = ParamsAdamW {
    // beta1: 0.9,
    // beta2: 0.999,
    // eps: 1e-8,
    lr: 1e-3,
    weight_decay: 0.,
    ..Default::default()
  };

  let mut optimizer: AdamW = AdamW::new(var_vec, params_adam_w)?;

  let n_epochs: usize = 1_000;

  let loss_fn = loss::nll;

  let (cifar2_images, cifar2_labels) = load_cifar2()?;

  println!("cifar2_images:\n{cifar2_images:?}\n");

  println!("cifar2_labels:\n{cifar2_labels:?}\n");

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

fn save_tensor_as_image(
  chw_image_tensor: &Tensor,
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

fn softmax(x: &Tensor) -> Result<Tensor> {
  // page 182

  let exp_x = x.exp()?;

  let sum_exp = exp_x.sum_all()?;

  exp_x.broadcast_div(&sum_exp)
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
  for epoch in 1..=n_epochs {
    for index in 0..10_000 {
      let cifar2_image: Tensor = cifar2_images.i(index)?;

      let cifar2_label: u8 = cifar2_labels.i(index)?.to_scalar()?;

      // println!("cifar2_label: {cifar2_label}\n");

      let img_batch: Tensor = cifar2_image.flatten_all()?.unsqueeze(0)?;

      let out: Tensor = model.forward(&img_batch)?;

      // println!("out:\n{out}\n");

      let label_tensor = Tensor::new(&[u32::from(cifar2_label)], &Device::Cpu)?;

      let loss_tensor: Tensor = loss_fn(&out, &label_tensor)?;

      // println!("loss:\n{loss}\n");

      optimizer.backward_step(&loss_tensor)?;

      let loss: f32 = loss_tensor.to_scalar()?;

      #[expect(clippy::uninlined_format_args)]
      if index % 50 == 0 || index == 9_999 {
        println!(
          "Epoch {}, Index {:04}, Label: {}, Loss {:.6}",
          epoch, index, cifar2_label, loss
        );
      }
    }
  }

  Ok(())
}
