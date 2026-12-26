"""Fetch a pinned upstream edition, verify every input, and build a local Rust adapter and baseline CLI."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/'benchmarks'/'ziegler-lock.json'


def build(rustc=None,web_only=False,out=None):
    lock=json.loads(LOCK.read_text(encoding='utf8'))
    source=ROOT/'build'/'reference'/lock['commit']
    out=(Path(out) if out else ROOT/'build'/'Release').resolve()
    out.mkdir(parents=True,exist_ok=True)
    def fetch(item):
        name,digest=item
        dest=source/name
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest()==digest: return
        url=f"https://raw.githubusercontent.com/daniel-ziegler/spider/{lock['commit']}/{name}"
        with urllib.request.urlopen(url,timeout=40) as response: data=response.read()
        if hashlib.sha256(data).hexdigest()!=digest: raise ValueError(f'hash mismatch: {name}')
        dest.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name,dest)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,lock['sha256'].items()))
    bundled=ROOT/'build'/'ref-rust'/'bin'/'rustc.exe'
    compiler=rustc or (str(bundled) if bundled.is_file() else shutil.which('rustc'))
    if not compiler: raise SystemExit('Rust compiler required (tested with Rust 1.88.0)')
    version=subprocess.check_output([compiler,'-vV'],text=True)
    common=[compiler,'--edition=2021','-C','opt-level=3']
    link=['-C','link-self-contained=yes'] if 'host: x86_64-pc-windows-gnu' in version else []
    rlib=out/'libspider_upstream.rlib'
    subprocess.run([*common,'--crate-name','spider','--crate-type','rlib','--cap-lints','allow',
                    source/'src/lib.rs','-o',rlib],check=True)
    dependency=['--extern',f'spider={rlib}']
    web=source/'web/wasm/src'
    web_lib=out/'libspider_wasm.rlib'
    subprocess.run([*common,'--crate-name','spider_wasm','--crate-type','rlib','--cap-lints','allow',
                    *dependency,web/'lib.rs','-o',web_lib],check=True)
    executable=out/('ziegler-web-strong.exe' if os.name=='nt' else 'ziegler-web-strong')
    web_deps=['--extern',f'spider_wasm={web_lib}','-L',f'dependency={out}']
    subprocess.run([*common,*link,*dependency,*web_deps,web/'bin/strong.rs','-o',executable],check=True)
    if web_only:
        print(str(executable))
        return
    dll='spider_ziegler.dll' if os.name=='nt' else ('libspider_ziegler.dylib' if sys.platform=='darwin' else 'libspider_ziegler.so')
    cli='ziegler-lines.exe' if os.name=='nt' else 'ziegler-lines'
    ranked_cli='ziegler-ranker.exe' if os.name=='nt' else 'ziegler-ranker'
    subprocess.run([*common,*link,*dependency,'--crate-type','cdylib',ROOT/'reference/bridge.rs','-o',out/dll],check=True)
    subprocess.run([*common,*link,*dependency,source/'src/bin/lines.rs','-o',out/cli],check=True)
    subprocess.run([*common,*link,*dependency,source/'src/bin/pimc.rs','-o',out/ranked_cli],check=True)
    meta=dict(upstream=lock['repository'],commit=lock['commit'],rustc=version.splitlines()[0],
              dll=dll,dll_sha256=hashlib.sha256((out/dll).read_bytes()).hexdigest(),
              bridge_sha256=hashlib.sha256((ROOT/'reference/bridge.rs').read_bytes()).hexdigest(),
              baseline=cli,baseline_sha256=hashlib.sha256((out/cli).read_bytes()).hexdigest())
    (out/'ziegler-build.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    artifacts={n:hashlib.sha256((out/n).read_bytes()).hexdigest()
               for n in [dll,cli,ranked_cli,executable.name]}
    (out/'ziegler-artifacts.json').write_text(json.dumps(dict(
        commit=lock['commit'],rustc=version.splitlines()[0],artifacts=artifacts,
        inputs={'bridge.rs': hashlib.sha256((ROOT/'reference/bridge.rs').read_bytes()).hexdigest()}),
        indent=2),encoding='utf8')
    print(json.dumps(meta))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--rustc')
    cli.add_argument('--web-only',action='store_true',help="build the original upstream multi-world computer-player CLI")
    cli.add_argument('--out',type=Path,help='build and verify in a separate output folder')
    args=cli.parse_args()
    build(args.rustc,args.web_only,args.out)
