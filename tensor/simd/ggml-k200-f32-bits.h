// SPDX-License-Identifier: MIT
// Copyright (c) 2026 OpenXPU-Lab contributors
// Portions derived from llama.cpp / ggml (MIT; Copyright (c) 2023-2026 The ggml authors).
#pragma once

// Integer IEEE-754 binary32 addition, round-to-nearest ties-to-even. Used on
// device only for lanes where KL1 floating-point ADD does not preserve IEEE
// semantics. NaNs are quieted; payload equality is not part of the contract.
#ifndef K200_F32_DEVICE
#define K200_F32_DEVICE
#endif

static K200_F32_DEVICE unsigned k200_f32_shift_jam(unsigned value, unsigned distance) {
    if (distance == 0) { return value; }
    if (distance >= 32) { return value != 0; }
    return (value >> distance) | ((value & ((1u << distance) - 1u)) != 0);
}

static K200_F32_DEVICE unsigned k200_f32_add_bits(unsigned a, unsigned b) {
    unsigned sa = a >> 31, sb = b >> 31;
    unsigned ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    unsigned ma = a & 0x7fffffu, mb = b & 0x7fffffu;
    if (ea == 255 && ma != 0) { return a | 0x00400000u; }
    if (eb == 255 && mb != 0) { return b | 0x00400000u; }
    if (ea == 255) { return eb == 255 && sa != sb ? 0x7fc00000u : a; }
    if (eb == 255) { return b; }
    if ((a & 0x7fffffffu) == 0 && (b & 0x7fffffffu) == 0) { return (a & b) & 0x80000000u; }
    if ((a & 0x7fffffffu) == 0) { return b; }
    if ((b & 0x7fffffffu) == 0) { return a; }
    if (ea != 0) { ma |= 0x800000u; } else { ea = 1; }
    if (eb != 0) { mb |= 0x800000u; } else { eb = 1; }
    ma <<= 3;
    mb <<= 3;
    if (ea < eb || (ea == eb && ma < mb)) {
        unsigned t = ea; ea = eb; eb = t;
        t = ma; ma = mb; mb = t;
        t = sa; sa = sb; sb = t;
    }
    mb = k200_f32_shift_jam(mb, ea - eb);
    unsigned sig;
    if (sa == sb) {
        sig = ma + mb;
        if (sig & 0x08000000u) { sig = k200_f32_shift_jam(sig, 1); ++ea; }
    } else {
        sig = ma - mb;
        if (sig == 0) { return 0; }
        while (sig < 0x04000000u && ea > 1) { sig <<= 1; --ea; }
    }
    unsigned rounded = sig >> 3;
    unsigned tail = sig & 7u;
    if (tail > 4 || (tail == 4 && (rounded & 1u))) { ++rounded; }
    if (rounded >= 0x01000000u) { rounded >>= 1; ++ea; }
    if (ea >= 255) { return (sa << 31) | 0x7f800000u; }
    if (ea == 1 && rounded < 0x800000u) { ea = 0; }
    return (sa << 31) | (ea << 23) | (rounded & 0x7fffffu);
}
