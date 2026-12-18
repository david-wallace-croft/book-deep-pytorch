use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
  Conv2d, Conv2dConfig, Linear, Module, VarBuilder, VarMap, conv2d, linear,
};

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

    let conv2d_1: Conv2d =
      conv2d(3, 16, 3, conv2d_cfg, var_builder.pp("conv1"))?;

    let conv2d_2: Conv2d =
      conv2d(16, 8, 3, conv2d_cfg, var_builder.pp("conv2"))?;

    let fully_connected_1: Linear =
      linear(8 * 8 * 8, 32, var_builder.pp("fc1"))?;

    let fully_connected_2: Linear = linear(32, 2, var_builder.pp("fc2"))?;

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
    let out: Tensor = self.conv2d_1.forward(x)?.tanh()?;

    let out: Tensor = out.max_pool2d(2)?;

    let out: Tensor = self.conv2d_2.forward(&out)?.tanh()?;

    let out: Tensor = out.max_pool2d(2)?;

    let batch_size: usize = out.dim(0)?;

    let out: Tensor = out.reshape((batch_size, 8 * 8 * 8))?;

    let out: Tensor = self.fully_connected_1.forward(&out)?.tanh()?;

    self.fully_connected_2.forward(&out)
  }
}
