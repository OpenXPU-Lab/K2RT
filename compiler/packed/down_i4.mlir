module {
  func.func @down_i4(%input: tensor<17408xsi8>, %weights: tensor<5120x136x68xui8>) -> tensor<5120xf32> {
    %result = "k2rt.block_gemv"(%input, %weights) {
      format = "i4_le_pad2", layout = "row_group_le", scale = "finite_nonnegative_f16",
      activation = "signed_unit", dot = "i32", reduction = "ordered_f32_rne_mul_add"
    } : (tensor<17408xsi8>, tensor<5120x136x68xui8>) -> tensor<5120xf32>
    return %result : tensor<5120xf32>
  }
}
