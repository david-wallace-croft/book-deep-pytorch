use ::candle_core::{DType, Device, Tensor};
use ::candle_nn::var_builder::{SimpleBackend, VarBuilderArgs};
use ::candle_nn::{Sequential, VarBuilder, VarMap};

fn main() -> ::anyhow::Result<()> {
  // page 180

  let n_out = 2;

  let var_map: VarMap = VarMap::new();

  let var_builder_args: VarBuilderArgs<'_, Box<dyn SimpleBackend>> =
    VarBuilder::from_varmap(&var_map, DType::F64, &Device::Cpu);

  let _seq_model: Sequential = ::candle_nn::seq()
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
    )?);

  Ok(())
}
