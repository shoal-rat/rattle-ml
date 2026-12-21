#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated test of the actual profile parser and flag validation functions."""
from pathlib import Path
import re
import subprocess
import tempfile

cli = (Path(__file__).resolve().parents[2] / "rattle/compiler/cli/src/arguments.rt").read_text()
def extract(name):
    return re.search(rf"    (?:pub )?fn {name}\(.*?\n    \}}", cli, re.S)[0]

source = cli[cli.index("#[derive(Clone, Copy)]"):cli.index("#[derive(Drop)]")]
source += re.search(r"fn parse_level\(.*?\n\}", cli, re.S)[0]
source += """
struct Arguments {
    step: Step, level: Option<Level>, fuel: Option<u32>,
    is_whole_program: bool, refuses_fallback: bool, is_incremental: bool,
}
impl Arguments {
"""
source += "\n".join(extract(f) for f in ("set_level", "level", "check_level"))
source += """
}
fn main() {
    for step in [Step::Build, Step::Object, Step::Verdict, Step::Link] {
        let mut a = Arguments {step, level:None, fuel:None, is_whole_program:false,
                               refuses_fallback:false, is_incremental:false};
        a.set_level("-Oml").unwrap();
        assert!(a.refuses_fallback && a.is_whole_program && matches!(a.level(),Level::O3));
        assert_eq!(a.check_level().is_err(), matches!(step, Step::Link));
        for other in ["--baseline","-Oml","-O3"] { assert!(a.set_level(other).is_err()); }
        a.is_incremental = true;
        assert!(a.check_level().is_err());
        a.is_incremental = false;
        a.fuel = Some(42);
        assert!(a.check_level().is_err());
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'profile.rs'
    path.write_text(source)
    exe = Path(tmp) / 'profile'
    subprocess.run(["rustc", "--edition=2024", str(path), "-o", str(exe)],check=True)
    subprocess.run([exe],check=True)
