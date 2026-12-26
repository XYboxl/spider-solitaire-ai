$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

function Find-BasePython {
    if ($env:SPIDER_PYTHON -and (Test-Path -LiteralPath $env:SPIDER_PYTHON)) { return $env:SPIDER_PYTHON }
    $venvPy = Join-Path $root '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $venvPy) { return $venvPy }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $bundle = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    if (Test-Path -LiteralPath $bundle) { return $bundle }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) { return $pyLauncher.Source }
    throw 'Python 3.12+ is required to package the project.'
}

$basePython = Find-BasePython
Write-Host "Using Python: $basePython"

# 1. Prepare isolated packaging virtualenv (inherits base site-packages)
$packVenv = Join-Path $root 'build\pack-venv'
$packPy = Join-Path $packVenv 'Scripts\python.exe'
$packPyInstaller = Join-Path $packVenv 'Scripts\pyinstaller.exe'

if (!(Test-Path -LiteralPath $packPy)) {
    Write-Host "Creating packaging venv at $packVenv..."
    & $basePython -m venv --system-site-packages $packVenv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

if (!(Test-Path -LiteralPath $packPyInstaller)) {
    Write-Host 'Installing PyInstaller into build\pack-venv...'
    & $packPy -m pip install --no-warn-script-location pyinstaller
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

# 2. Build portable x86-64 Rust engine DLL (runtime AVX2/FMA3 detection stays active)
$portableOut = Join-Path $root 'build\package-native'
Write-Host 'Building portable x86-64 spider_engine.dll...'
& (Join-Path $root 'run.ps1') -m experiments.build_engine --target-cpu x86-64 --out $portableOut --skip-tests
if ($LASTEXITCODE) { exit $LASTEXITCODE }

# 3. Verify all required binaries and data assets
$lockPath = Join-Path $root 'benchmarks\ziegler-lock.json'
$lock = Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8 | ConvertFrom-Json
$commit = $lock.commit
if (!$commit) { throw "Missing commit in $lockPath" }

$nativeDll = Join-Path $root 'build\Release\spider_native.dll'
$visionDll = Join-Path $root 'build\Release\spider_vision.dll'
$engineDll = Join-Path $portableOut 'spider_engine.dll'
$zieglerDll = Join-Path $root 'build\Release\spider_ziegler.dll'

$profileJson = Join-Path $root 'profiles\classic.json'
$profileCorners = Join-Path $root 'profiles\classic-live-corners.npz'
$profileWin = Join-Path $root 'profiles\classic-win-dialog.png'
$phase4Json = Join-Path $root 'benchmarks\phase4-models.json'
$valueNet = Join-Path $root "build\reference\$commit\web\static\nets\value.bin"
$rankNet = Join-Path $root "build\reference\$commit\vnet\rank.bin"

foreach ($required in @(
    $nativeDll, $visionDll, $engineDll, $zieglerDll,
    $profileJson, $profileCorners, $profileWin,
    $lockPath, $phase4Json, $valueNet, $rankNet
)) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required asset not found: $required"
    }
}

# 4. Run PyInstaller
$distDir = Join-Path $root 'dist'
$workDir = Join-Path $root 'build\pyinstaller-work'
$specDir = Join-Path $root 'build\pyinstaller-spec'
$depsDir = Join-Path $root '.deps'

$pyiArgs = @(
    '--noconfirm',
    '--clean',
    '--onedir',
    '--windowed',
    '--name', 'SpiderAutoPlay',
    '--distpath', $distDir,
    '--workpath', $workDir,
    '--specpath', $specDir,
    '--paths', $root,
    '--paths', $depsDir,
    '--add-binary', "$nativeDll;build/Release",
    '--add-binary', "$visionDll;build/Release",
    '--add-binary', "$engineDll;build/Release",
    '--add-binary', "$zieglerDll;build/Release",
    '--add-data', "$profileJson;profiles",
    '--add-data', "$profileCorners;profiles",
    '--add-data', "$profileWin;profiles",
    '--add-data', "$lockPath;benchmarks",
    '--add-data', "$phase4Json;benchmarks",
    '--add-data', "$valueNet;build/reference/$commit/web/static/nets",
    '--add-data', "$rankNet;build/reference/$commit/vnet",
    '--hidden-import', 'mss',
    '--hidden-import', 'mss.windows',
    '--hidden-import', 'PIL.ImageGrab',
    '--hidden-import', 'spider.core',
    '--hidden-import', 'spider.desktop',
    '--hidden-import', 'spider.engine',
    '--hidden-import', 'spider.line_player',
    '--hidden-import', 'spider.live_classic',
    '--hidden-import', 'spider.policy',
    '--hidden-import', 'spider.timing',
    '--hidden-import', 'spider.vision_native',
    '--hidden-import', 'experiments.live_acceptance'
)

$excludes = @(
    'gymnasium', 'pandas', 'matplotlib', 'scipy', 'torch', 'cryptography',
    'lxml', 'openpyxl', 'pdfplumber', 'pdfminer', 'pypdf', 'pypdfium2',
    'pdf2image', 'reportlab', 'pydantic', 'pydantic_core', 'docx', 'pptx',
    'xlsxwriter', 'cffi', 'pycparser', 'dateutil', 'tzdata', 'pytest',
    'IPython', 'jupyter'
)
foreach ($mod in $excludes) {
    $pyiArgs += @('--exclude-module', $mod)
}
$pyiArgs += (Join-Path $root 'spider\app.py')

Write-Host 'Running PyInstaller...'
& $packPyInstaller @pyiArgs
if ($LASTEXITCODE) { exit $LASTEXITCODE }

# 5. Write end-user Chinese instructions
$distApp = Join-Path $distDir 'SpiderAutoPlay'
$guidePath = Join-Path $distApp '使用说明.txt'
$guideText = @"
============================================================
蜘蛛纸牌 AI 自动代打（Windows 64 位免环境绿色版）
============================================================

一、运行要求
- 操作系统：Windows 10 / Windows 11 (64位)
- 无需安装 Python、Rust、C++ 编译器或任何运行库
- 游戏客户端：Windows 自带「微软纸牌合集 (Microsoft Solitaire Collection)」

二、游戏内准备（非常重要）
1. 打开「微软纸牌合集」，进入「蜘蛛纸牌 (Spider)」→「新游戏」。
2. 选择 1 种花色、2 种花色 或 4 种花色（需与启动器中选定的花色一致）。
3. 牌面主题请保持「经典 (Classic)」主题，并使用普通窗口（不要最小化或被其他窗口遮挡）。
4. 等待开局十列初始牌发完后再启动代打。

三、快速使用步骤
1. 双击运行当前文件夹中的 SpiderAutoPlay.exe。
2. 在界面中选择「花色数量」（1 / 2 / 4）和「AI 策略」：
   - strong-max：主力高胜率档（默认，思考较深）
   - strong-fast：极速实战档（每步约 0.25s，出牌更快）
   - reference-ranked / reference：上游基准对比档
3. （可选）先点击「检测游戏窗口」确认游戏窗口可被识别。
4. 点击「开始新局」，在倒计时（默认 6 秒）内切换并保持游戏窗口在前台，AI 就会自动识牌与拖牌。

四、暂停与续局
- 随时暂停：直接按 Alt+Tab 切出游戏窗口，或回到软件点击「停止」，已按下的鼠标会自动安全释放。
- 继续同一局：保持游戏窗口和当前盘面不变，点击软件中的「继续上一局」，并在倒计时内切回游戏窗口即可接着打。
- 对局日志：每局操作记录和截图保存在当前目录下的 live-games\ 文件夹中。

五、常见问题排查
1. 提示「未检测到窗口 / target window unavailable」：
   请先打开微软纸牌合集并进入蜘蛛纸牌牌局页面。
2. 提示识牌失败 / 窗口尺寸不支持：
   请确认游戏使用的是「经典 (Classic)」主题，且窗口未最小化、未被遮挡、纵横比未严重拉伸。
3. 鼠标拖牌没有反应：
   部分系统若以管理员权限运行了游戏，请也右键「以管理员身份运行」SpiderAutoPlay.exe。

六、命令行高级用法（可选）
- 离线自检所有内置组件与模型：
  SpiderAutoPlay.exe --self-test --report selftest.json
- 仅检测窗口焦点：
  SpiderAutoPlay.exe --cli --preflight
- 无界面模式直接开打（例如 2 花色极速档）：
  SpiderAutoPlay.exe --cli --suits 2 --route strong-fast --focus-delay 6
- 无界面模式继续上一局：
  SpiderAutoPlay.exe --cli --resume --route strong-max
"@
[System.IO.File]::WriteAllText($guidePath, $guideText, [System.Text.UTF8Encoding]::new($true))

# 6. Package portable ZIP archive
$zipPath = Join-Path $distDir 'SpiderAutoPlay-win64.zip'
Write-Host "Creating portable zip: $zipPath..."
Compress-Archive -Path $distApp -DestinationPath $zipPath -Force

Write-Host "Done! Folder: $distApp | Zip: $zipPath"
