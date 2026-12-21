// SPDX-License-Identifier: Apache-2.0
use ml::Matrix;

fn main() {
    let a = Matrix::<2, 3>::from_vec(vec![1.; 6]).unwrap();
    let b = Matrix::<4, 2>::from_vec(vec![1.; 8]).unwrap();
    let _ = a.multiply(&b);
}
