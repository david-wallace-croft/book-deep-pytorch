#![expect(clippy::similar_names)]
#![expect(unused)]

use ::anyhow::anyhow;
use ::candle_core::{DType, Device, IndexOp, Module, Result, Tensor, Var};
use ::candle_datasets::vision::{Dataset, cifar};
use ::candle_nn::var_builder::{SimpleBackend, VarBuilderArgs};
use ::candle_nn::{
  AdamW, Conv2d, Conv2dConfig, Optimizer, ParamsAdamW, Sequential, VarBuilder,
  VarMap, loss,
};
use ::image::ColorType;
use ::std::collections::HashMap;
use ::std::fs;
use ::std::path::{Path, PathBuf};

const DATA_DIR: &str = "cifar-10-batches-bin";
const IMAGE_DIR: &str = "image";

#[expect(clippy::too_many_lines)]
fn main() -> ::anyhow::Result<()> {
  // page 205

  let var_map = VarMap::new();

  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::from_varmap(&var_map, DType::F32, &Device::Cpu);

  let conv2d: Conv2d = ::candle_nn::conv2d(
    3,  // in_channels
    16, // out_channels
    3,  // kernel_size
    Conv2dConfig::default(),
    var_builder_args,
  )?;

  println!("\nconv:\n{conv2d:?}\n");

  println!("\nconv.weight:\n{}\n", conv2d.weight());

  let cifar2: (Tensor, u8) = load_first_cifar2()?;

  let img: Tensor = cifar2.0;

  println!("img:\n{img:?}\n");

  save_tensor_as_image(&img, ColorType::Rgb8, "img.png")?;

  let bchw_img = img.unsqueeze(0)?;

  println!("bchw_img:\n{bchw_img:?}\n");

  let output: Tensor = conv2d.forward(&bchw_img)?;

  println!("output:\n{output}\n");

  // page 206

  let img_mean: Tensor = img.mean(0)?;

  println!("img_mean:\n{img_mean:?}\n");

  let img_chw: Tensor = img_mean.unsqueeze(0)?;

  println!("img_chw:\n{img_chw:?}\n");

  save_tensor_as_image(&img_chw, ColorType::L8, "img-chw.png")?;

  let output_chw0: Tensor = output.i((0, 0, .., ..))?;

  println!("output_chw0:\n{output_chw0:?}\n");

  let output_bchw0: Tensor = output_chw0.unsqueeze(0)?;

  println!("output_bchw0:\n{output_bchw0:?}\n");

  save_tensor_as_image(&output_bchw0, ColorType::L8, "output-bchw0-30x30.png")?;

  // page 207

  let var_map = VarMap::new();

  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::from_varmap(&var_map, DType::F32, &Device::Cpu);

  let conv2d_config: Conv2dConfig = Conv2dConfig {
    padding: 1,
    ..Default::default()
  };

  let conv2d: Conv2d = ::candle_nn::conv2d(
    3, // in_channels
    1, // out_channels
    3, // kernel_size
    conv2d_config,
    var_builder_args,
  )?;

  println!("\nconv:\n{conv2d:?}\n");

  println!("\nconv.weight:\n{}\n", conv2d.weight());

  let bchw_img = img.unsqueeze(0)?;

  println!("bchw_img:\n{bchw_img:?}\n");

  let output: Tensor = conv2d.forward(&bchw_img)?;

  println!("output:\n{output}\n");

  let output_chw0: Tensor = output.i((0, 0, .., ..))?;

  println!("output_chw0:\n{output_chw0:?}\n");

  let output_bchw0: Tensor = output_chw0.unsqueeze(0)?;

  println!("output_bchw0:\n{output_bchw0:?}\n");

  save_tensor_as_image(&output_bchw0, ColorType::L8, "output-bchw0-32x32.png")?;

  // page 208

  let weight = Tensor::full(1_f32 / 9_f32, (1, 1, 3, 3), &Device::Cpu)?;

  println!("weight:\n{weight:?}\n");

  // let bias = Tensor::zeros((1), DType::F32, &Device::Cpu)?;

  // let mut tensors = HashMap::new();

  // tensors.insert("conv.weight".into(), weight);

  // tensors.insert("conv.bias".into(), bias);

  // let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
  //   VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu).pp("conv");

  let conv2d_config: Conv2dConfig = Conv2dConfig {
    padding: 1,
    ..Default::default()
  };

  // let conv2d: Conv2d = ::candle_nn::conv2d(
  //   3, // in_channels
  //   1, // out_channels
  //   3, // kernel_size
  //   conv2d_config,
  //   var_builder_args,
  // )?;

  let conv2d = Conv2d::new(weight, None, conv2d_config);

  println!("\nconv:\n{conv2d:?}\n");

  println!("\nconv.weight:\n{}\n", conv2d.weight());

  let img_bchw = img_chw.unsqueeze(0)?;

  println!("img_bchw:\n{img_bchw:?}\n");

  let output: Tensor = conv2d.forward(&img_bchw)?;

  println!("output:\n{output}\n");

  let output_chw0: Tensor = output.i((0, 0, .., ..))?;

  println!("output_chw0:\n{output_chw0:?}\n");

  let output_bchw0: Tensor = output_chw0.unsqueeze(0)?;

  println!("output_bchw0:\n{output_bchw0:?}\n");

  save_tensor_as_image(&output_bchw0, ColorType::L8, "output-bchw0-blur.png")?;

  // page 209

  let weight = Tensor::new(
    &[
      [[
        [
          -1_f32, 0., 1.,
        ],
        [
          -1_f32, 0., 1.,
        ],
        [
          -1_f32, 0., 1.,
        ],
        // [
        //   0_f32, 0., 0.,
        // ],
        // [
        //   0_f32, 1., 0.,
        // ],
        // [
        //   0_f32, 0., 0.,
        // ],
      ]],
    ],
    &Device::Cpu,
  )?;

  println!("weight:\n{weight:?}\n");

  let conv2d_config: Conv2dConfig = Conv2dConfig {
    padding: 1,
    ..Default::default()
  };

  let conv2d = Conv2d::new(weight, None, conv2d_config);

  println!("\nconv:\n{conv2d:?}\n");

  println!("\nconv.weight:\n{}\n", conv2d.weight());

  let output: Tensor = conv2d.forward(&img_bchw)?;

  println!("output:\n{output}\n");

  let output_chw0: Tensor = output.i((0, 0, .., ..))?;

  println!("output_chw0:\n{output_chw0:?}\n");

  let output_bchw0: Tensor = output_chw0.unsqueeze(0)?;

  println!("output_bchw0:\n{output_bchw0:?}\n");

  save_tensor_as_image(&output_bchw0, ColorType::L8, "output-bchw0-edge.png")?;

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
