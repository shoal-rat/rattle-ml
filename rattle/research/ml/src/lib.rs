// SPDX-License-Identifier: Apache-2.0
//! Low precision storage and training kernels for the Rattle Rust dialect.
#[cfg(feature = "simd")]
use std::simd::prelude::*;

#[derive(Clone, Copy)]
pub enum Format {
    F16,
    BF16,
    E4M3FN,
    E5M2,
}

impl Format {
    // (fraction bits, bias, last finite positive encoding, quiet NaN)
    fn layout(self) -> (u32, i32, u32, u32) {
        match self {
            Format::F16 => (10, 15, 0x7bff, 0x7e00),
            Format::BF16 => (7, 127, 0x7f7f, 0x7fc0),
            Format::E4M3FN => (3, 7, 0x7e, 0x7f),
            Format::E5M2 => (2, 15, 0x7b, 0x7e),
        }
    }

    pub fn width(self) -> usize {
        match self {
            Format::F16 | Format::BF16 => 2,
            _ => 1,
        }
    }

    /// Decode raw storage. Preserve signed zero, canonicalize NaNs.
    pub fn decode(self, raw: u16) -> f32 {
        let (m, bias, last, nan) = self.layout();
        let sign_bit = 1u32 << (8 * self.width() - 1);
        let x = raw as u32 & (sign_bit - 1);
        let sign = if raw as u32 & sign_bit == 0 {
            0
        } else {
            0x80000000u32
        };
        if x > last {
            let inf = x == last + 1 && x != nan;
            return f32::from_bits(sign | if inf { 0x7f800000 } else { 0x7fc00000 });
        }
        if bias == 127 {
            return f32::from_bits(sign | (x << 16));
        }
        let exponent = x >> m;
        let fraction = x & ((1 << m) - 1);
        if exponent == 0 {
            if fraction == 0 {
                return f32::from_bits(sign);
            }
            let top = 31 - fraction.leading_zeros();
            let e = 128 - bias as u32 - m + top;
            return f32::from_bits(sign | (e << 23) | ((fraction ^ (1 << top)) << (23 - top)));
        }
        f32::from_bits(sign | ((exponent + 127 - bias as u32) << 23) | (fraction << (23 - m)))
    }

    /// Round once, ties to even. E4M3FN saturates at 448, even for infinity.
    pub fn encode(self, value: f32) -> u16 {
        let (m, bias, last, nan) = self.layout();
        let bits = value.to_bits();
        let sign = (bits >> 31) << (8 * self.width() - 1);
        let mag = bits & 0x7fffffff;
        let limit = if nan == last + 1 { last } else { last + 1 };
        if mag > 0x7f800000 {
            return (sign | nan) as u16;
        }
        if mag == 0x7f800000 {
            return (sign | limit) as u16;
        }
        let exp = (mag >> 23) as i32;
        let target = exp - 127 + bias;
        let fraction = mag & 0x7fffff;
        let rounded = if target > 0 {
            ((target as u32) << m) + round_shift(fraction, 23 - m)
        } else if exp == 0 {
            if bias == 127 {
                round_shift(fraction, 16)
            } else {
                0
            }
        } else {
            round_shift(fraction | 0x800000, (24 - target) as u32 - m)
        };
        (sign | rounded.min(limit)) as u16
    }
}

fn round_shift(x: u32, shift: u32) -> u32 {
    if shift > 24 {
        return 0;
    }
    let high = x >> shift;
    let low = x & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    high + (low > half || (low == half && high & 1 == 1)) as u32
}

/// Mixed unsigned activation and signed two's-complement weight bytes.
/// Widen before multiplying. Never saturate pairs of products to i16.
pub fn dot_u8_i8(a: &[u8], b: &[u8]) -> i64 {
    assert_eq!(a.len(), b.len());
    assert!(a.len() <= i64::MAX as usize / 32640);
    let mut total = 0i64;
    let mut i = 0;
    #[cfg(feature = "simd")]
    {
        while a.len() - i >= 16 {
            let x = u8x16::from_slice(&a[i..]).cast::<i32>();
            let y = u8x16::from_slice(&b[i..]).cast::<i8>().cast::<i32>();
            total += (x * y).reduce_sum() as i64;
            i += 16;
        }
    }
    while i < a.len() {
        total += a[i] as i64 * b[i] as i8 as i64;
        i += 1;
    }
    total
}

/// In-place stochastic gradient step. Accumulate in f32 even for packed checkpoints.
pub fn sgd(weights: &mut [f32], gradients: &[f32], rate: f32) {
    assert_eq!(weights.len(), gradients.len());
    let mut i = 0;
    #[cfg(feature = "simd")]
    {
        let eta = f32x8::splat(rate);
        while weights.len() - i >= 8 {
            let w = f32x8::from_slice(&weights[i..]);
            let g = f32x8::from_slice(&gradients[i..]);
            (w - eta * g).copy_to_slice(&mut weights[i..]);
            i += 8;
        }
    }
    while i < weights.len() {
        weights[i] -= rate * gradients[i];
        i += 1;
    }
}

/// Low-precision values store exactly their wire representation.
macro_rules! arithmetic {
    ($name:ident, $trait:ident, $method:ident, $op:tt) => {
        impl std::ops::$trait for $name {
            type Output = $name;
            fn $method(self, other: $name) -> $name {
                $name::from_f32(self.to_f32() $op other.to_f32())
            }
        }
    };
}

macro_rules! storage {
    ($name:ident, $bits:ty, $fmt:ident) => {
        #[repr(transparent)]
        #[derive(Clone, Copy)]
        pub struct $name(pub $bits);
        arithmetic!($name, Add, add, +);
        arithmetic!($name, Sub, sub, -);
        arithmetic!($name, Mul, mul, *);
        arithmetic!($name, Div, div, /);
        impl $name {
            pub fn from_f32(value: f32) -> Self {
                Self(Format::$fmt.encode(value) as $bits)
            }
            pub fn to_f32(self) -> f32 {
                Format::$fmt.decode(self.0 as u16)
            }
        }
    };
}

storage!(F16, u16, F16);
storage!(BF16, u16, BF16);
storage!(E4M3FN, u8, E4M3FN);
storage!(E5M2, u8, E5M2);

// All lanes are in 0..65536. Installing a binary32 exponent of 23
// makes the spacing exactly one. This needs only integer vector operations,
// bit reinterpretation and packed arithmetic, even without a MIR cast.
#[cfg(feature = "simd")]
fn exact_u16(x: u32x8) -> f32x8 {
    let v = (x | u32x8::splat(0x4b000000)).to_array();
    let bits = std::array::from_fn(|i| f32::from_bits(v[i]));
    f32x8::from_array(bits) - f32x8::splat(8388608.0)
}

/// Split at bit 16. The high term, its scale and the low term are
/// exactly representable. Only the final addition rounds.
pub fn cast_i32(input: &[i32], out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    let mut i = 0;
    #[cfg(feature = "simd")]
    {
        while input.len() - i >= 8 {
            let bits = i32x8::from_slice(&input[i..]).cast::<u32>();
            let lo = exact_u16(bits & u32x8::splat(65535));
            let hi = exact_u16((bits >> 16) ^ u32x8::splat(32768)) - f32x8::splat(32768.0);
            let floats = hi * f32x8::splat(65536.0) + lo;
            floats.copy_to_slice(&mut out[i..]);
            i += 8;
        }
    }
    while i < input.len() {
        out[i] = input[i] as f32;
        i += 1;
    }
}

/// Saturating truncation with the same NaN and overflow rules as `as i32`.
/// For unbiased exponents 0..30, shift the 24-bit significand to the
/// binary point. Masking both counts keeps even discarded lanes in range.
pub fn trunc_f32(input: &[f32], out: &mut [i32]) {
    assert_eq!(input.len(), out.len());
    let mut i = 0;
    #[cfg(feature = "simd")]
    {
        let zero = u32x8::splat(0);
        let point = u32x8::splat(127 + 23);
        let mask = u32x8::splat(31);
        while input.len() - i >= 8 {
            let v = f32x8::from_slice(&input[i..]).to_array();
            let bits = u32x8::from_array(std::array::from_fn(|j| v[j].to_bits()));
            let mag = bits & u32x8::splat(0x7fffffff);
            let exp = mag >> 23;
            let significand = (mag & u32x8::splat(0x7fffff)) | u32x8::splat(0x800000);
            let left = significand << ((exp - point) & mask);
            let right = significand >> ((point - exp) & mask);
            let abs = exp.simd_lt(u32x8::splat(127)).select(
                zero, exp.simd_gt(point).select(left, right));
            let negative = (bits >> 31).simd_ne(zero);
            let signed = negative.select(zero - abs, abs);
            let limit = negative.select(u32x8::splat(0x80000000), u32x8::splat(0x7fffffff));
            let saturated = exp.simd_ge(u32x8::splat(158)).select(limit, signed);
            let result = mag.simd_gt(u32x8::splat(0x7f800000)).select(zero, saturated);
            result.cast::<i32>().copy_to_slice(&mut out[i..]);
            i += 8;
        }
    }
    while i < input.len() {
        out[i] = input[i] as i32;
        i += 1;
    }
}

pub mod activation;
pub mod train;

/// Compute many raw quantized dot products while reusing one activation row.
pub fn matvec(a: &[u8], weights: &[u8], out: &mut [i64]) {
    assert!(!a.is_empty());
    assert_eq!(weights.len() % a.len(), 0);
    assert_eq!(weights.len() / a.len(), out.len());
    for i in 0..out.len() {
        out[i] = dot_u8_i8(a, &weights[i * a.len()..(i + 1) * a.len()]);
    }
}

/// Rank-two tensors with compile-time compatible inner dimensions.
/// The flat buffer lives on the heap. No generic constant expression or
/// per-layer nesting is required for a chain of products.
pub struct Matrix<const R: usize, const C: usize> {
    cells: Vec<f32>,
}

impl<const R: usize, const C: usize> Matrix<R, C> {
    pub fn from_vec(cells: Vec<f32>) -> Option<Self> {
        if R == 0 || C == 0 || R > usize::MAX / C || R * C != cells.len() {
            return None;
        }
        Some(Self { cells })
    }

    pub fn row(&self, index: usize) -> &[f32] {
        assert!(index < R);
        &self.cells[index * C..(index + 1) * C]
    }

    pub fn multiply<const N: usize>(&self, right: &Matrix<C, N>) -> Option<Matrix<R, N>> {
        if N == 0 || R > (isize::MAX as usize / 4) / N {
            return None;
        }
        let mut out = vec![0.0; R * N];
        for i in 0..R {
            for k in 0..C {
                let x = self.cells[i * C + k];
                let row = right.row(k);
                let mut j = 0;
                #[cfg(feature = "simd")]
                {
                    let scale = f32x8::splat(x);
                    while N - j >= 8 {
                        let at = i * N + j;
                        let v = f32x8::from_slice(&out[at..]);
                        (v + scale * f32x8::from_slice(&row[j..])).copy_to_slice(&mut out[at..]);
                        j += 8;
                    }
                }
                while j < N {
                    out[i * N + j] += x * row[j];
                    j += 1;
                }
            }
        }
        Matrix::<R, N>::from_vec(out)
    }
}
