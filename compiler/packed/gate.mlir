module {
  func.func @gate(%input: tensor<5120xsi8>, %weights: tensor<17408x40x28xui8>) -> tensor<17408xf32> {
    %result = "k2rt.block_gemv"(%input, %weights) {
      format = "ptq1_0", layout = "row_group_le", scale = "finite_nonnegative_f16",
      activation = "signed_unit", dot = "i32", reduction = "ordered_f32_rne_mul_add"
    } : (tensor<5120xsi8>, tensor<17408x40x28xui8>) -> tensor<17408xf32>
    return %result : tensor<17408xf32>
  }
}
