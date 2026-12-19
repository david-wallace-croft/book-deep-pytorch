use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
  Conv2d, Conv2dConfig, Linear, Module, VarBuilder, VarMap, conv2d, linear,
};

const CONV2D_1_IN_CHANNELS: usize = 3;
const CONV2D_1_OUT_CHANNELS: usize = 16;
const CONV2D_1_KERNEL_SIZE: usize = 3;
const CONV2D_2_IN_CHANNELS: usize = CONV2D_1_OUT_CHANNELS;
const CONV2D_2_OUT_CHANNELS: usize = 8;
const CONV2D_2_KERNEL_SIZE: usize = 3;
const IMAGE_0_SIZE: usize = 32;
const IMAGE_1_SIZE: usize = IMAGE_0_SIZE / MAX_POOL_2D_1_SIZE;
const IMAGE_2_SIZE: usize = IMAGE_1_SIZE / MAX_POOL_2D_2_SIZE;
const LINEAR_1_IN_DIMENSIONS: usize =
  CONV2D_2_OUT_CHANNELS * IMAGE_2_SIZE * IMAGE_2_SIZE;
const LINEAR_1_OUT_DIMENSIONS: usize = 32;
const LINEAR_2_IN_DIMENSIONS: usize = LINEAR_1_OUT_DIMENSIONS;
const LINEAR_2_OUT_DIMENSIONS: usize = 2;
const MAX_POOL_2D_1_SIZE: usize = 2;
const MAX_POOL_2D_2_SIZE: usize = 2;

#[derive(Debug)]
pub struct Net {
  conv2d_1: Conv2d,
  conv2d_2: Conv2d,
  fully_connected_1: Linear,
  fully_connected_2: Linear,
}

impl Net {
  pub fn new(var_builder: &VarBuilder) -> Result<Self> {
    let conv2d_cfg: Conv2dConfig = Conv2dConfig {
      padding: 1,
      ..Default::default()
    };

    let conv2d_1: Conv2d = conv2d(
      CONV2D_1_IN_CHANNELS,
      CONV2D_1_OUT_CHANNELS,
      CONV2D_1_KERNEL_SIZE,
      conv2d_cfg,
      var_builder.pp("conv1"),
    )?;

    let conv2d_2: Conv2d = conv2d(
      CONV2D_2_IN_CHANNELS,
      CONV2D_2_OUT_CHANNELS,
      CONV2D_2_KERNEL_SIZE,
      conv2d_cfg,
      var_builder.pp("conv2"),
    )?;

    let fully_connected_1: Linear = linear(
      LINEAR_1_IN_DIMENSIONS,
      LINEAR_1_OUT_DIMENSIONS,
      var_builder.pp("fc1"),
    )?;

    let fully_connected_2: Linear = linear(
      LINEAR_2_IN_DIMENSIONS,
      LINEAR_2_OUT_DIMENSIONS,
      var_builder.pp("fc2"),
    )?;

    let net = Self {
      conv2d_1,
      conv2d_2,
      fully_connected_1,
      fully_connected_2,
    };

    Ok(net)
  }
}

impl Module for Net {
  fn forward(
    &self,
    x: &Tensor,
  ) -> Result<Tensor> {
    let out: Tensor = self.conv2d_1.forward(x)?;

    // println!("conv2d_1.forward: {out:?}");

    let out: Tensor = out.tanh()?;

    // println!("tanh: {out:?}");

    let out: Tensor = out.max_pool2d(MAX_POOL_2D_1_SIZE)?;

    // println!("max_pool2d: {out:?}");

    let out: Tensor = self.conv2d_2.forward(&out)?;

    // println!("conv2d_2.forward: {out:?}");

    let out: Tensor = out.tanh()?;

    // println!("tanh: {out:?}");

    let out: Tensor = out.max_pool2d(MAX_POOL_2D_2_SIZE)?;

    // println!("max_pool2d: {out:?}");

    let batch_size: usize = out.dim(0)?;

    // println!("batch_size: {batch_size}");

    let out: Tensor = out.reshape((batch_size, LINEAR_1_IN_DIMENSIONS))?;

    // println!("reshape: {out:?}");

    let out: Tensor = self.fully_connected_1.forward(&out)?;

    // println!("fully_connected_1.forward: {out:?}");

    let out: Tensor = out.tanh()?;

    // println!("tanh: {out:?}");

    let out = self.fully_connected_2.forward(&out);

    // println!("fully_connected_2.forward: {out:?}");

    out
  }
}
