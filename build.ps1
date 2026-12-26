$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$sources = @('native/engine.cpp','native/api.cpp')
$zig = Join-Path $root 'build/toolchain/ziglang/zig.exe'
if (Test-Path -LiteralPath $zig) {
    Push-Location $root
    try {
        $env:ZIG_GLOBAL_CACHE_DIR = Join-Path $root 'build/zig-cache'
        $null = New-Item -ItemType Directory -Force 'build/Release'
        $flags = @('c++','-target','x86_64-windows-gnu','-std=c++17','-O3','-DNDEBUG','-Inative')
        & $zig @flags -shared @sources -o build/Release/spider_native.dll
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        & $zig @flags -shared native/vision.cpp -o build/Release/spider_vision.dll
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        & $zig @flags native/engine.cpp tests/engine_test.cpp -o build/Release/engine_test.exe
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    } finally { Pop-Location }
} else {
    $gpp = Get-Command g++ -ErrorAction SilentlyContinue
    $compiler = if ($gpp) { $gpp.Source } elseif ($env:CXX -and (Test-Path -LiteralPath $env:CXX)) { $env:CXX } else { $null }
    if ($compiler) {
        $env:Path = "$(Split-Path $compiler);$env:Path"
        Push-Location $root
        try {
            $null = New-Item -ItemType Directory -Force 'build/Release'
            $flags = @('-std=c++17','-O3','-DNDEBUG','-static','-Inative')
            & $compiler @flags -shared @sources -o build/Release/spider_native.dll
            if ($LASTEXITCODE) { exit $LASTEXITCODE }
            & $compiler @flags -shared native/vision.cpp -o build/Release/spider_vision.dll
            if ($LASTEXITCODE) { exit $LASTEXITCODE }
            & $compiler @flags native/engine.cpp tests/engine_test.cpp -o build/Release/engine_test.exe
            if ($LASTEXITCODE) { exit $LASTEXITCODE }
        } finally { Pop-Location }
    } else {
        $locator = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        $install = & $locator -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if (!$install) { throw 'A Visual Studio x64 C++ or Zig C++ toolchain is required.' }
        $cmake = Join-Path $install 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (!(Test-Path -LiteralPath $cmake)) { $cmake = (Get-Command cmake).Source }
        & $cmake -S $root -B "$root/build" -A x64 "-DCMAKE_GENERATOR_INSTANCE=$install"
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        & $cmake --build "$root/build" --config Release --parallel 2
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
}

$runner = Join-Path $root 'run.ps1'
if (Test-Path -LiteralPath $runner) {
    & $runner -m experiments.build_engine
    exit $LASTEXITCODE
}
exit 0
