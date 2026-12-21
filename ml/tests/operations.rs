// SPDX-License-Identifier: Apache-2.0
use ml::{BF16, E4M3FN, E5M2, F16, Format, Matrix, train::Bigram};

fn main() {
    macro_rules! arithmetic {
        ($t:ident, $size:literal) => {{
            assert_eq!(std::mem::size_of::<$t>(), $size);
            let a = $t::from_f32(3.0);
            let b = $t::from_f32(2.0);
            assert_eq!((a + b).to_f32(), 5.);
            assert_eq!((a - b).to_f32(), 1.);
            assert_eq!((a * b).to_f32(), 6.);
            assert_eq!((a / b).to_f32(), 1.5);
        }};
    }
    arithmetic!(F16, 2);
    arithmetic!(BF16, 2);
    arithmetic!(E4M3FN, 1);
    arithmetic!(E5M2, 1);
    let a = Matrix::<2, 3>::from_vec(vec![1., 2., 3., 4., 5., 6.]).unwrap();
    let b = Matrix::<3, 9>::from_vec((0..27).map(|x| x as f32).collect()).unwrap();
    let result = a.multiply(&b).unwrap();
    for j in 0..9 {
        assert_eq!(result.row(0)[j], (72 + 6 * j) as f32);
        assert_eq!(result.row(1)[j], (153 + 15 * j) as f32);
    }
    assert!(Matrix::<3, 1>::from_vec(vec![0.; 2]).is_none());
    assert!(Matrix::<0, 1>::from_vec(vec![]).is_none());
    assert!(Matrix::<{ usize::MAX }, 3>::from_vec(vec![]).is_none());
    let mut x = Bigram::new();
    x.observe(b"X");
    x.observe(b"YZ");
    x.end_document();
    x.observe(b"Q");
    assert_eq!(x.transitions(), 2);
    assert!((x.epoch(Format::BF16, 0.) - 256f64.ln()).abs() < 1e-10);
}
