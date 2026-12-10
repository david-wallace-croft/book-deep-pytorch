use ::candle_core::{DType, Device, Result, Tensor};
use ::candle_nn::var_builder::{SimpleBackend, VarBuilderArgs};
use ::candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

fn main() -> Result<()> {
  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::zeros(DType::F32, &Device::Cpu);

  let conv2d: Conv2d = ::candle_nn::conv2d(
    3,  // in_channels
    16, // out_channels
    3,  // kernel_size
    Conv2dConfig::default(),
    var_builder_args,
  )?;

  let x: Tensor = Tensor::zeros(
    (
      1,  // batch_size
      3,  // channels
      32, // height
      32, // width
    ),
    DType::F32,
    &Device::Cpu,
  )?;

  let out: Tensor = conv2d.forward(&x)?;

  println!("\nout.dims():\n{:?}\n", out.dims());

  Ok(())
}
