// SPDX-License-Identifier: Apache-2.0
//! Read a corpus on stdin. Write raw logits to stdout and metrics to stderr.
use ml::{Format, train::Bigram};
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let choice = std::env::args()
        .nth(1)
        .unwrap_or_else(|| String::from("bf16"));
    let fmt = match choice.as_str() {
        "f16" => Format::F16,
        "bf16" => Format::BF16,
        "e4m3fn" => Format::E4M3FN,
        "e5m2" => Format::E5M2,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unknown format",
            ));
        }
    };
    let mut model = Bigram::new();
    let mut buf = [0u8; 8192];
    let mut input = io::stdin().lock();
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        model.observe(&buf[..n]);
    }
    if model.transitions() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "need at least two bytes",
        ));
    }
    let before = model.epoch(fmt, 0.0);
    for _ in 0..32 {
        model.epoch(fmt, 1.0);
    }
    let after = model.epoch(fmt, 0.0);
    eprintln!(
        "{{\"transitions\":{},\"initial_nll\":{},\"final_nll\":{}}}",
        model.transitions(),
        before,
        after
    );
    io::stdout().write_all(&model.checkpoint(fmt))
}
