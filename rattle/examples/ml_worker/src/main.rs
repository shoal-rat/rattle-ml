// SPDX-License-Identifier: Apache-2.0
//! Bounded requests over pipes. A bad frame terminates the worker.
use ml::{Format, dot_u8_i8, sgd};
use std::io::{self, Read, Write};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "invalid ML frame")
}

fn floats(data: &[u8]) -> Vec<f32> {
    let mut result = Vec::with_capacity(data.len() / 4);
    for chunk in data.chunks_exact(4) {
        result.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    result
}

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut header = [0u8; 5];
    let mut data = Vec::new();
    let mut result = Vec::new();
    while input.read(&mut header[..1])? != 0 {
        input.read_exact(&mut header[1..])?;
        let op = header[0];
        let n = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;
        if n > 65536 {
            return Err(invalid());
        }
        result.clear();
        match op {
            0..=7 => {
                let format = match op & 3 {
                    0 => Format::F16,
                    1 => Format::BF16,
                    2 => Format::E4M3FN,
                    _ => Format::E5M2,
                };
                let width = format.width();
                data.resize(n * if op < 4 { 4 } else { width }, 0);
                input.read_exact(&mut data)?;
                if op < 4 {
                    for &value in &floats(&data) {
                        result.extend_from_slice(&format.encode(value).to_le_bytes()[..width]);
                    }
                } else {
                    for chunk in data.chunks_exact(width) {
                        let high = if width == 2 { chunk[1] } else { 0 };
                        let value = format.decode(u16::from_le_bytes([chunk[0], high]));
                        result.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
            8 => {
                data.resize(2 * n, 0);
                input.read_exact(&mut data)?;
                let sum = dot_u8_i8(&data[..n], &data[n..]);
                result.extend_from_slice(&sum.to_le_bytes());
            }
            9 => {
                data.resize(4 + 8 * n, 0);
                input.read_exact(&mut data)?;
                let values = floats(&data);
                let mut weights = values[1..1 + n].to_vec();
                sgd(&mut weights, &values[1 + n..], values[0]);
                for &w in &weights {
                    result.extend_from_slice(&w.to_le_bytes());
                }
            }
            10 => {
                data.resize(4 * n, 0);
                input.read_exact(&mut data)?;
                let mut ints = Vec::with_capacity(n);
                for c in data.chunks_exact(4) {
                    ints.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                let mut out = vec![0.0; n];
                ml::cast_i32(&ints, &mut out);
                for &x in &out {
                    result.extend_from_slice(&x.to_le_bytes());
                }
            }
            11 => {
                let mut shape = [0; 4];
                input.read_exact(&mut shape)?;
                let rows = u32::from_le_bytes(shape) as usize;
                if n == 0 || rows == 0 || rows > 65536 / n {
                    return Err(invalid());
                }
                data.resize(n + n * rows, 0);
                input.read_exact(&mut data)?;
                let mut scores = vec![0i64; rows];
                ml::matvec(&data[..n], &data[n..], &mut scores);
                for &score in &scores {
                    result.extend_from_slice(&score.to_le_bytes());
                }
            }
            12..=15 => {
                use ml::activation::{erf, erfc, gelu, gelu_grad};
                data.resize(4 * n, 0);
                input.read_exact(&mut data)?;
                for x in floats(&data) {
                    let y = match op {
                        12 => erf(x),
                        13 => erfc(x),
                        14 => gelu(x),
                        _ => gelu_grad(x),
                    };
                    result.extend_from_slice(&y.to_le_bytes());
                }
            }
            16 => {
                data.resize(4 * n, 0);
                input.read_exact(&mut data)?;
                let mut out = vec![0i32; n];
                ml::trunc_f32(&floats(&data), &mut out);
                for &x in &out {
                    result.extend_from_slice(&x.to_le_bytes());
                }
            }
            _ => return Err(invalid()),
        }
        output.write_all(&result)?;
        output.flush()?;
    }
    Ok(())
}
