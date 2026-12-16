// SPDX-License-Identifier: Apache-2.0
#include "routes54.h"
#include <cassert>
#include <iostream>

static std::vector<int32_t> rotating(size_t rows) {
    std::vector<int32_t> ids(rows * 8);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = 1 + i % 255;
    }
    return ids;
}

int main() {
    auto ids = rotating(129);
    // Put one expert into alternating rows of each full 64-row tile.
    for (size_t row = 1; row < 128; row += 2) {
        ids[row * 8 + row % 8] = 0;
    }
    auto order = k54::permutation(ids);
    for (size_t row = 0; row < 32; ++row) {
        assert(order[row] == 2 * row + 1);
        assert(order[row + 32] == 2 * row);
        assert(order[row + 64] == 65 + 2 * row);
        assert(order[row + 96] == 64 + 2 * row);
    }
    assert(order.back() == 128);
    const auto original = ids;
    k54::pack(ids, 8, order);
    assert(k54::count(ids).g32 == 2);
    std::vector<float> coefficients(129 * 8);
    std::iota(coefficients.begin(), coefficients.end(), 1.0f);
    const auto original_coefficients = coefficients;
    k54::pack(coefficients, 8, order);
    std::vector<float> tensor(order.size() * 2048);
    std::iota(tensor.begin(), tensor.end(), 0.0f);
    const auto original_tensor = tensor;
    k54::pack(tensor, 2048, order);
    std::vector<float> output(tensor.size());
    for (size_t row = 0; row < order.size(); ++row) {
        assert(std::equal(ids.begin() + row * 8, ids.begin() + (row + 1) * 8,
                          original.begin() + order[row] * 8));
        assert(std::equal(coefficients.begin() + row * 8, coefficients.begin() + (row + 1) * 8,
                          original_coefficients.begin() + order[row] * 8));
        std::copy_n(tensor.data() + row * 2048, 2048, output.data() + order[row] * 2048);
    }
    assert(output == original_tensor);

    ids = rotating(80);
    for (size_t row = 48; row < 80; ++row) {
        ids[row * 8] = 0;
    }
    order = k54::permutation(ids);
    for (size_t row = 0; row < order.size(); ++row) {
        assert(order[row] == row);
    }
    assert(k54::count(ids).g32 == 1);

    ids = rotating(17);
    for (size_t row = 0; row < 16; ++row) {
        ids[row * 8] = 0;
        if (row < 8) {
            ids[row * 8 + 1] = 254;
        }
        if (row < 4) {
            ids[row * 8 + 2] = 255;
        }
    }
    const auto small = k54::count(ids);
    assert(small.g4 == 1 && small.g8 == 1 && small.g16 == 1 && small.g32 == 0 && small.total() == 3);

    ids = rotating(4096);
    order = k54::permutation(ids);
    assert(order.size() == 4096 && k54::count(ids).total() == 0);
    for (size_t row = 0; row < order.size(); ++row) {
        assert(order[row] == row);
    }
    bool rejected = false;
    ids[1] = ids[0];
    try {
        k54::permutation(ids);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    std::cout << "K54 PASS stable pack, inverse, cross-64 count, 4096 rows, duplicate rejection\n";
}
