// Logical digit classifier. Weights are output-major; signed shifts are never used.
#id = affine_map<(d0) -> (d0)>
#row = affine_map<(d0,d1) -> (d0)>
#col = affine_map<(d0,d1) -> (d1)>
#matrix = affine_map<(d0,d1) -> (d0,d1)>
module {
  func.func @classify(%x: tensor<64xi8>, %w1: tensor<64x64xi8>, %shift: tensor<64xi8>, %w2: tensor<32x64xi8>) -> tensor<32xi32> {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %min = arith.constant -128 : i32
    %max = arith.constant 127 : i32
    %empty = tensor.empty() : tensor<64xi32>
    %zeros = linalg.fill ins(%zero : i32) outs(%empty : tensor<64xi32>) -> tensor<64xi32>
    %first = linalg.generic {indexing_maps=[#col,#matrix,#row],iterator_types=["parallel","reduction"]}
      ins(%x,%w1 : tensor<64xi8>, tensor<64x64xi8>) outs(%zeros : tensor<64xi32>) {
      ^bb0(%a:i8,%b:i8,%sum:i32):
        %ai = arith.extsi %a : i8 to i32
        %bi = arith.extsi %b : i8 to i32
        %p = arith.muli %ai,%bi : i32
        %next = arith.addi %sum,%p : i32
        linalg.yield %next : i32
      } -> tensor<64xi32>
    %tmp = tensor.empty() : tensor<64xi8>
    %h = linalg.generic {indexing_maps=[#id,#id,#id],iterator_types=["parallel"]}
      ins(%first,%shift : tensor<64xi32>, tensor<64xi8>) outs(%tmp : tensor<64xi8>) {
      ^bb0(%v:i32,%s:i8,%dest:i8):
        %shift32 = arith.extui %s : i8 to i32
        %denom = arith.shli %one,%shift32 : i32
        %half = arith.shrui %denom,%one : i32
        %neg = arith.subi %zero,%v : i32
        %abs = arith.maxsi %v,%neg : i32
        %biased = arith.addi %abs,%half : i32
        %mag = arith.shrui %biased,%shift32 : i32
        %negative = arith.cmpi slt,%v,%zero : i32
        %minus = arith.subi %zero,%mag : i32
        %signed = arith.select %negative,%minus,%mag : i32
        %lo = arith.maxsi %min,%signed : i32
        %cap = arith.minsi %max,%lo : i32
        %q = arith.trunci %cap : i32 to i8
        linalg.yield %q : i8
      } -> tensor<64xi8>
    %out = tensor.empty() : tensor<32xi32>
    %init = linalg.fill ins(%zero : i32) outs(%out : tensor<32xi32>) -> tensor<32xi32>
    %result = linalg.generic {indexing_maps=[#col,#matrix,#row],iterator_types=["parallel","reduction"]}
      ins(%h,%w2 : tensor<64xi8>,tensor<32x64xi8>) outs(%init : tensor<32xi32>) {
      ^bb0(%a:i8,%b:i8,%sum:i32):
        %ai = arith.extsi %a : i8 to i32
        %bi = arith.extsi %b : i8 to i32
        %p = arith.muli %ai,%bi : i32
        %next = arith.addi %sum,%p : i32
        linalg.yield %next : i32
      } -> tensor<32xi32>
    return %result : tensor<32xi32>
  }
}
