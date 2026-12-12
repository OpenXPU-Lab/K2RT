module {
  func.func @down(%input: tensor<17408xsi8>, %weights: tensor<5120x136x28xui8>) -> tensor<5120xf32> {
    %result = "k2rt.block_gemv"(%input, %weights) {
      format = "ptq1_0", layout = "row_group_le", scale = "finite_nonnegative_f16",
      activation = "signed_unit", dot = "i32", reduction = "ordered_f32_rne_mul_add"
    } : (tensor<17408xsi8>, tensor<5120x136x28xui8>) -> tensor<5120xf32>
    return %result : tensor<5120xf32>
  }
}
