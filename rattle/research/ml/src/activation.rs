// SPDX-License-Identifier: Apache-2.0
//! Reference FP32 activations. Evaluate the smaller tail directly in f64.
const INV_SQRT_PI: f64 = 0.5641895835477563;
const INV_SQRT_2: f64 = 0.7071067811865476;

// Series for P(1/2,x²) and continued fraction for Q(1/2,x²).
// Beyond 12 the tail rounds to zero for all FP32 callers here.
fn pair(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    let a = x.abs();
    let z = a * a;
    let (p, q) = if a >= 12.0 {
        (1.0, 0.0)
    } else if z < 1.5 {
        let mut term = 2.0 * a;
        let mut sum = term;
        for i in 1..48 {
            term *= z / (i as f64 + 0.5);
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        let v = sum * INV_SQRT_PI * (-z).exp();
        (v, 1.0 - v)
    } else {
        let mut b = z + 0.5;
        let mut c = 1e100;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..128 {
            let k = i as f64;
            let coefficient = -k * (k - 0.5);
            b += 2.0;
            d = 1.0 / (b + coefficient * d);
            c = b + coefficient / c;
            let factor = c * d;
            h *= factor;
            if (factor - 1.0).abs() < 5e-16 {
                break;
            }
        }
        let v = a * INV_SQRT_PI * (-z).exp() * h;
        (1.0 - v, v)
    };
    if x.is_sign_negative() {
        (-p, 2.0 - q)
    } else {
        (p, q)
    }
}

pub fn erf(x: f32) -> f32 {
    pair(x as f64).0 as f32
}

pub fn erfc(x: f32) -> f32 {
    pair(x as f64).1 as f32
}

pub fn gelu(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return -0.0;
    }
    let y = x as f64;
    (0.5 * y * pair(-y * INV_SQRT_2).1) as f32
}

pub fn gelu_grad(x: f32) -> f32 {
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { -0.0 };
    }
    let y = x as f64;
    let cdf = 0.5 * pair(-y * INV_SQRT_2).1;
    (cdf + y * (INV_SQRT_PI * INV_SQRT_2) * (-0.5 * y * y).exp()) as f32
}
