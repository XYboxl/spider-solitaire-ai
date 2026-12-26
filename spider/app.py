"""Standalone GUI and CLI launcher for Microsoft Spider Solitaire autoplay."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

from spider import core


def _enable_dpi_awareness():
    if sys.platform != 'win32':
        return
    user32 = ct.windll.user32
    try:
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ct.c_void_p]
        fn.restype = wintypes.BOOL
        fn(ct.c_void_p(-4))
    except AttributeError:
        user32.SetProcessDPIAware()


def _safe_print(text):
    if sys.stdout is not None:
        print(text, flush=True)


def app_dir():
    """Return writable directory next to the executable when frozen, else repo root."""
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return core.ROOT


def sessions_dir():
    """Return directory where live autoplay session logs are stored."""
    if getattr(sys, 'frozen', False):
        return app_dir() / 'live-games'
    return core.ROOT / 'results' / 'live-games'


def default_profile():
    return core.ROOT / 'profiles' / 'classic.json'


@contextmanager
def _single_instance_lock():
    if sys.platform != 'win32':
        yield
        return
    kernel32 = ct.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ct.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.CreateMutexW(None, False, 'Local\\SpiderClassicAutoplay')
    if not handle:
        raise OSError(ct.get_last_error(), '无法创建单实例互斥锁')
    if ct.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        raise RuntimeError('已有另一个自动代打实例正在运行，请先停止后再试。')
    try:
        yield
    finally:
        kernel32.CloseHandle(handle)


def run_self_test(report_path=None):
    """Verify all bundled native libraries, models, and profiles offline."""
    from spider.desktop import Reader
    from spider.live_classic import LiveClassicReader, _dialog_reference
    from spider.policy import Policy

    checks = {}

    def record_check(name, fn):
        try:
            detail = fn()
            checks[name] = {'ok': True, 'detail': detail}
        except Exception as exc:
            checks[name] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def check_native():
        board = core.initial(28, 4)
        moves = core.legal(board)
        if not moves:
            raise RuntimeError('no legal moves on initial board')
        nxt = core.apply(board, moves[0])
        return {'legal_count': len(moves), 'after_len0': int(nxt.len[0])}

    cfg = json.loads(default_profile().read_text(encoding='utf8'))
    cfg['live_corners'] = 'profiles/classic-live-corners.npz'

    def check_vision():
        reader = Reader(cfg)
        if reader.native is None:
            raise RuntimeError('spider_vision native library was not loaded')
        return {'native_loaded': True}

    def check_route(route):
        obs = core.observe(core.initial(28, 4))
        with Policy(route, 80_000) as player:
            mv = player.choose(obs)
            if mv is None or mv not in core.legal(obs):
                raise RuntimeError(f'route {route} returned invalid move: {mv}')
            return {'move': list(mv), 'backend': player.last.get('backend')}

    def check_live_reader():
        reader = LiveClassicReader(cfg)
        return {'templates_shape': list(reader.templates.shape), 'faces_shape': list(reader.faces.shape)}

    def check_dialog():
        ref = _dialog_reference()
        if ref.shape != (3, 24, 64, 3):
            raise RuntimeError(f'unexpected dialog reference shape: {ref.shape}')
        return {'shape': list(ref.shape)}

    record_check('native_dll', check_native)
    record_check('vision_dll', check_vision)
    record_check('engine_strong_fast', lambda: check_route('strong-fast'))
    record_check('engine_strong_max', lambda: check_route('strong-max'))
    record_check('ziegler_reference', lambda: check_route('reference'))
    record_check('ziegler_reference_ranked', lambda: check_route('reference-ranked'))
    record_check('live_classic_reader', check_live_reader)
    record_check('win_dialog_reference', check_dialog)

    ok = all(item['ok'] for item in checks.values())
    payload = {
        'ok': ok,
        'frozen': bool(getattr(sys, 'frozen', False)),
        'resource_root': str(core.ROOT),
        'checks': checks,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if report_path is not None:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(text, encoding='utf8')
    _safe_print(text)
    return 0 if ok else 1


def _preflight(profile_path):
    from spider.desktop import GameWindow, Unreadable

    cfg = json.loads(profile_path.read_text(encoding='utf8'))
    try:
        info = GameWindow(cfg).game_focus()
        info['window_found'] = True
        return info
    except (Unreadable, OSError) as exc:
        return {'ready': False, 'window_found': False, 'reason': str(exc)}


def _latest_resume_folder(base_dir):
    if not base_dir.is_dir():
        return None
    candidates = [
        p for p in base_dir.iterdir()
        if p.is_dir() and (p / 'events.jsonl').is_file()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.name, reverse=True)
    return candidates[0]


def _run_session(
    profile_path,
    *,
    resume=False,
    folder=None,
    suits=4,
    route='strong-max',
    budget_us=0,
    focus_delay=6,
    stop_event=None,
    on_log=None,
):
    from experiments import live_acceptance

    def log(msg):
        if on_log is not None:
            on_log(msg)
        _safe_print(msg)

    base_sessions = sessions_dir()
    if folder is not None:
        session_folder = Path(folder)
        if not session_folder.is_absolute():
            session_folder = app_dir() / session_folder
    elif resume:
        session_folder = _latest_resume_folder(base_sessions)
        if session_folder is None:
            raise FileNotFoundError('没有找到可继续的对局日志，请先开始一局新游戏。')
    else:
        base_sessions.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d-%H%M%S')
        ms = (time.time_ns() // 1_000_000) % 1000
        session_folder = base_sessions / f'{stamp}-{ms:03d}'

    if resume and not (session_folder / 'events.jsonl').is_file():
        raise FileNotFoundError(f'所选目录中不存在对局日志 events.jsonl：{session_folder}')

    with _single_instance_lock():
        if resume:
            log(f'模式: 继续上一局 | 策略: {route}')
        else:
            log(f'模式: {suits} 花色新局 | 策略: {route}')
        log(f'日志目录: {session_folder}')

        if focus_delay > 0:
            for remaining in range(focus_delay, 0, -1):
                if stop_event is not None and stop_event.is_set():
                    log('已取消启动。')
                    return False, session_folder
                log(f'请在 {remaining} 秒内切换并保持「微软纸牌合集」窗口在前台...')
                end = time.monotonic() + 1.0
                while time.monotonic() < end:
                    if stop_event is not None and stop_event.is_set():
                        log('已取消启动。')
                        return False, session_folder
                    time.sleep(0.1)

        passed = live_acceptance.play(
            session_folder,
            profile_path,
            suits=None if resume else suits,
            target_us=budget_us if budget_us and budget_us > 0 else None,
            route=route,
            stop_event=stop_event,
            on_log=on_log,
        )
        return passed, session_folder


def _launch_gui():
    import tkinter as tk
    from tkinter import messagebox, scrolledtext, ttk

    ROUTE_CHOICES = [
        ('strong-max (主力高胜率，默认)', 'strong-max'),
        ('strong-fast (极速实战)', 'strong-fast'),
        ('reference-ranked (上游基准+排序)', 'reference-ranked'),
        ('reference (上游基准)', 'reference'),
    ]

    class SpiderAutoPlayApp:
        def __init__(self, root):
            self.root = root
            self.root.title('蜘蛛纸牌 AI 自动代打')
            self.root.geometry('660x560')
            self.root.minsize(600, 500)

            self.log_queue = queue.Queue()
            self.stop_event = threading.Event()
            self.worker = None

            self.suits_var = tk.IntVar(value=4)
            self.route_label_var = tk.StringVar(value=ROUTE_CHOICES[0][0])
            self.delay_var = tk.IntVar(value=6)
            self.budget_var = tk.IntVar(value=0)
            self.status_var = tk.StringVar(value='状态：就绪')

            self._build_ui()
            self.root.protocol('WM_DELETE_WINDOW', self._on_close)
            self.root.after(100, self._poll_queue)

        def _build_ui(self):
            pad = {'padx': 10, 'pady': 6}
            main = ttk.Frame(self.root, padding=10)
            main.pack(fill=tk.BOTH, expand=True)

            guide = ttk.LabelFrame(main, text='使用步骤（微软纸牌合集 · 经典主题）', padding=8)
            guide.pack(fill=tk.X, **pad)
            guide_text = (
                '1. 打开「微软纸牌合集」，选择 蜘蛛纸牌 → 新游戏 → 1 / 2 / 4 种花色，使用「经典」牌面主题与普通窗口。\n'
                '2. 等开局十列牌发完后，在下方选择对应的花色与策略，点击「开始新局」。\n'
                '3. 在倒计时内点击或按 Alt+Tab 切回游戏窗口并保持在前台，AI 即会自动识牌与拖牌。\n'
                '4. 中途按 Alt+Tab 切出游戏窗口或点击「停止」即可安全暂停；保持牌面不变可点「继续上一局」。'
            )
            ttk.Label(guide, text=guide_text, justify=tk.LEFT).pack(anchor=tk.W)

            opts = ttk.LabelFrame(main, text='对局设置', padding=8)
            opts.pack(fill=tk.X, **pad)

            row1 = ttk.Frame(opts)
            row1.pack(fill=tk.X, pady=3)
            ttk.Label(row1, text='花色数量：').pack(side=tk.LEFT)
            for s in (1, 2, 4):
                ttk.Radiobutton(row1, text=f'{s} 花色', value=s, variable=self.suits_var).pack(side=tk.LEFT, padx=8)

            row2 = ttk.Frame(opts)
            row2.pack(fill=tk.X, pady=3)
            ttk.Label(row2, text='AI 策略：').pack(side=tk.LEFT)
            route_box = ttk.Combobox(
                row2,
                textvariable=self.route_label_var,
                values=[label for label, _ in ROUTE_CHOICES],
                state='readonly',
                width=30,
            )
            route_box.pack(side=tk.LEFT, padx=6)

            ttk.Label(row2, text='切屏倒计时(秒)：').pack(side=tk.LEFT, padx=(12, 2))
            ttk.Spinbox(row2, from_=0, to=60, textvariable=self.delay_var, width=5).pack(side=tk.LEFT)

            row3 = ttk.Frame(opts)
            row3.pack(fill=tk.X, pady=3)
            ttk.Label(row3, text='单步思考预算(微秒，0=自动)：').pack(side=tk.LEFT)
            ttk.Spinbox(
                row3,
                from_=0,
                to=10_000_000,
                increment=50_000,
                textvariable=self.budget_var,
                width=12,
            ).pack(side=tk.LEFT, padx=6)

            btns = ttk.Frame(main)
            btns.pack(fill=tk.X, **pad)
            self.btn_check = ttk.Button(btns, text='检测游戏窗口', command=self._on_check)
            self.btn_start = ttk.Button(btns, text='开始新局', command=lambda: self._on_start(resume=False))
            self.btn_resume = ttk.Button(btns, text='继续上一局', command=lambda: self._on_start(resume=True))
            self.btn_stop = ttk.Button(btns, text='停止', command=self._on_stop, state=tk.DISABLED)
            self.btn_logs = ttk.Button(btns, text='打开日志目录', command=self._on_open_logs)
            for b in (self.btn_check, self.btn_start, self.btn_resume, self.btn_stop, self.btn_logs):
                b.pack(side=tk.LEFT, padx=4)

            ttk.Label(main, textvariable=self.status_var).pack(anchor=tk.W, padx=10, pady=(2, 4))

            log_frame = ttk.LabelFrame(main, text='运行日志', padding=6)
            log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))
            self.log_box = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, height=14, state=tk.DISABLED)
            self.log_box.pack(fill=tk.BOTH, expand=True)

        def _append_log(self, msg):
            self.log_box.configure(state=tk.NORMAL)
            self.log_box.insert(tk.END, msg + '\n')
            self.log_box.see(tk.END)
            self.log_box.configure(state=tk.DISABLED)

        def _set_running(self, running):
            state_idle = tk.DISABLED if running else tk.NORMAL
            self.btn_check.configure(state=state_idle)
            self.btn_start.configure(state=state_idle)
            self.btn_resume.configure(state=state_idle)
            self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)

        def _selected_route(self):
            chosen = self.route_label_var.get()
            for label, key in ROUTE_CHOICES:
                if label == chosen:
                    return key
            return 'strong-max'

        def _on_check(self):
            info = _preflight(default_profile())
            if info.get('ready'):
                msg = f'已检测到「微软纸牌合集」窗口并拥有焦点 (PID={info.get("game_pid")})。'
            elif info.get('window_found'):
                msg = (
                    f'已找到「微软纸牌合集」窗口 (PID={info.get("game_pid")})，'
                    '当前不在前台；点击「开始新局」后切回游戏窗口即可。'
                )
            else:
                msg = f'未检测到「微软纸牌合集」窗口（{info.get("reason", "")}）。请先打开游戏并进入蜘蛛纸牌盘面。'
            self._append_log('[检测] ' + msg)

        def _on_start(self, *, resume):
            if self.worker is not None and self.worker.is_alive():
                return
            try:
                delay = max(0, min(60, int(self.delay_var.get())))
                budget = max(0, min(10_000_000, int(self.budget_var.get())))
            except (tk.TclError, ValueError):
                messagebox.showerror('参数错误', '倒计时和预算必须为整数。')
                return
            suits = int(self.suits_var.get())
            route = self._selected_route()

            self.stop_event.clear()
            self._set_running(True)
            self.status_var.set('状态：运行中（切回游戏窗口即可自动操作，Alt+Tab 可随时暂停）')

            def run_bg():
                try:
                    passed, folder = _run_session(
                        default_profile(),
                        resume=resume,
                        suits=suits,
                        route=route,
                        budget_us=budget,
                        focus_delay=delay,
                        stop_event=self.stop_event,
                        on_log=lambda m: self.log_queue.put(('log', m)),
                    )
                    self.log_queue.put(('done', (passed, str(folder))))
                except Exception as exc:
                    self.log_queue.put(('error', str(exc)))

            self.worker = threading.Thread(target=run_bg, daemon=True)
            self.worker.start()

        def _on_stop(self):
            self.stop_event.set()
            self.status_var.set('状态：正在安全停止...')
            self._append_log('[提示] 正在等待当前步骤安全结束...')

        def _on_open_logs(self):
            folder = sessions_dir()
            folder.mkdir(parents=True, exist_ok=True)
            os.startfile(str(folder))

        def _poll_queue(self):
            try:
                while True:
                    kind, payload = self.log_queue.get_nowait()
                    if kind == 'log':
                        self._append_log(payload)
                    elif kind == 'done':
                        passed, folder = payload
                        self._set_running(False)
                        if self.stop_event.is_set():
                            self.status_var.set('状态：已暂停 / 停止')
                        elif passed:
                            self.status_var.set('状态：本局已完成！')
                        else:
                            self.status_var.set('状态：已结束（未完成，可检查盘面后点「继续上一局」）')
                        self._append_log(f'[结束] 日志保存在：{folder}')
                    elif kind == 'error':
                        self._set_running(False)
                        self.status_var.set('状态：出错或中断')
                        self._append_log(f'[错误] {payload}')
            except queue.Empty:
                pass
            self.root.after(100, self._poll_queue)

        def _on_close(self):
            if self.worker is not None and self.worker.is_alive():
                self.stop_event.set()
                self.worker.join(timeout=1.5)
            self.root.destroy()

    root = tk.Tk()
    SpiderAutoPlayApp(root)
    root.mainloop()
    return 0


def main(argv=None):
    _enable_dpi_awareness()
    cli = argparse.ArgumentParser(description='微软蜘蛛纸牌 AI 自动代打')
    cli.add_argument('--self-test', action='store_true', help='离线自检所有内置引擎、模型与识牌组件')
    cli.add_argument('--report', type=Path, help='将 --self-test 结果写入指定 JSON 文件')
    cli.add_argument('--cli', action='store_true', help='以命令行模式运行（不打开图形界面）')
    cli.add_argument('--preflight', action='store_true', help='仅检测微软纸牌窗口与焦点状态')
    cli.add_argument('--resume', action='store_true', help='继续最近一局（或 --folder 指定目录）')
    cli.add_argument('--folder', type=Path, help='指定日志目录')
    cli.add_argument('--suits', type=int, choices=(1, 2, 4), default=4, help='花色数量 (1/2/4)')
    cli.add_argument(
        '--route',
        choices=('strong', 'strong-fast', 'strong-max', 'reference', 'reference-ranked'),
        default='strong-max',
        help='AI 策略档位',
    )
    cli.add_argument('--budget-us', type=int, default=0, help='单步思考预算（微秒，0 表示使用默认）')
    cli.add_argument('--focus-delay', type=int, default=6, help='启动前等待切换窗口的秒数')
    args = cli.parse_args(argv)

    if args.self_test:
        return run_self_test(args.report)

    if args.cli or args.preflight:
        profile_path = default_profile()
        if args.preflight:
            info = _preflight(profile_path)
            _safe_print(json.dumps(info, ensure_ascii=False))
            return 0 if info.get('ready') else 2
        passed, _ = _run_session(
            profile_path,
            resume=args.resume,
            folder=args.folder,
            suits=args.suits,
            route=args.route,
            budget_us=args.budget_us,
            focus_delay=args.focus_delay,
        )
        return 0 if passed else 2

    return _launch_gui()


if __name__ == '__main__':
    raise SystemExit(main())
