// SPDX-License-Identifier: Apache-2.0
//! Hold alternating normal and zeroed vectors while the parent counts VMAs.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut blocks = Vec::<Vec<u8>>::with_capacity(65_536);
    let mut cmd = [0u8; 1];
    let size = 2 * 1024 * 1024 - 4096;
    loop {
        output.write_all(&(blocks.len() as u32).to_le_bytes())?;
        output.flush()?;
        input.read_exact(&mut cmd)?;
        if cmd[0] == 0 {
            break;
        }
        assert!(blocks.len() + cmd[0] as usize <= 65_536);
        for _ in 0..cmd[0] {
            let i = blocks.len();
            let mut v = if i % 2 == 0 {
                Vec::with_capacity(size)
            } else {
                vec![0u8; size]
            };
            if v.is_empty() {
                v.push(i as u8);
            } else {
                assert_eq!(v[size - 1], 0);
                v[0] = i as u8;
            }
            blocks.push(v);
        }
    }
    for i in 0..blocks.len() {
        assert_eq!(blocks[i][0], i as u8);
        assert!(blocks[i].capacity() >= size);
    }
    Ok(())
}
