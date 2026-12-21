// SPDX-License-Identifier: Apache-2.0
//! A minimal feed-forward layer. Change the dimensions and the data together.
use ml::{BF16, Matrix, activation::gelu};

fn main() {
    let inputs = Matrix::<2, 3>::from_vec(vec![1., 0., -1., 0., 1., 1.]).unwrap();
    let weights = Matrix::<3, 2>::from_vec(vec![1., 0., 0., 1., -1., 1.]).unwrap();
    let output = inputs.multiply(&weights).unwrap();
    for row in 0..2 {
        let y = output.row(row);
        let a = BF16::from_f32(gelu(y[0]));
        let b = BF16::from_f32(gelu(y[1]));
        println!("{} {}", a.to_f32(), b.to_f32());
    }
}
