"""Compile the self-owned Rust engine (`engine_rs`) with native CPU optimizations (AVX2/FMA3)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / 'engine_rs' / 'src'


def find_rustc(explicit=None):
    bundled = ROOT / 'build' / 'ref-rust' / 'bin' / 'rustc.exe'
    compiler = explicit or (str(bundled) if bundled.is_file() else shutil.which('rustc'))
    if not compiler:
        raise SystemExit('Rust compiler required (tested with bundled rustc 1.88.0)')
    return compiler


def build(rustc=None, out=None, skip_tests=False, target_cpu='native'):
    compiler = find_rustc(rustc)
    out = (Path(out) if out else ROOT / 'build' / 'Release').resolve()
    out.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output([compiler, '-vV'], text=True)
    common = [
        compiler,
        '--edition=2021',
        '-C', 'opt-level=3',
        '-C', f'target-cpu={target_cpu}',
        '-C', 'codegen-units=1',
    ]
    link = ['-C', 'link-self-contained=yes'] if 'host: x86_64-pc-windows-gnu' in version else []

    rlib = out / 'libspider_engine.rlib'
    dll_name = (
        'spider_engine.dll' if os.name == 'nt'
        else ('libspider_engine.dylib' if sys.platform == 'darwin' else 'libspider_engine.so')
    )
    dll = out / dll_name
    bench_exe = out / ('spider_bench.exe' if os.name == 'nt' else 'spider_bench')
    test_exe = out / ('spider_engine_test.exe' if os.name == 'nt' else 'spider_engine_test')

    # Build rlib (for bench.rs) and cdylib (for Python ctypes)
    subprocess.run([*common, '--crate-name', 'spider_engine', '--crate-type', 'rlib', SRC_DIR / 'lib.rs', '-o', rlib], check=True)
    subprocess.run([*common, *link, '--crate-name', 'spider_engine', '--crate-type', 'cdylib', SRC_DIR / 'lib.rs', '-o', dll], check=True)
    subprocess.run([*common, *link, '--extern', f'spider_engine={rlib}', '-L', f'dependency={out}', SRC_DIR / 'bin' / 'bench.rs', '-o', bench_exe], check=True)

    artifacts = [dll_name, bench_exe.name]
    if not skip_tests:
        subprocess.run([*common, *link, '--test', '--crate-name', 'spider_engine', SRC_DIR / 'lib.rs', '-o', test_exe], check=True)
        artifacts.append(test_exe.name)

    meta = dict(
        rustc=version.splitlines()[0],
        dll=dll_name,
        dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
        bench=bench_exe.name,
        bench_sha256=hashlib.sha256(bench_exe.read_bytes()).hexdigest(),
        sources={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(SRC_DIR.rglob('*.rs'))
        },
    )
    (out / 'engine-build.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    print(json.dumps({k: v for k, v in meta.items() if k != 'sources'}))
    return meta


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--rustc')
    cli.add_argument('--out', type=Path)
    cli.add_argument('--skip-tests', action='store_true')
    cli.add_argument('--target-cpu', default='native')
    args = cli.parse_args()
    build(args.rustc, args.out, args.skip_tests, args.target_cpu)
