import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
BASE_DIR = CORE_DIR.parent
PROFILE_DIR = BASE_DIR / ".app_profile"
ICON_PATH = CORE_DIR / "app_icon.ico"
LOG_PATH = BASE_DIR / "app.log"
SHUTDOWN_FLAG = BASE_DIR / ".shutdown_requested"
PORT = int(os.environ.get("STEMTAB_PORT", "8000"))
LOCAL_URL = f"http://127.0.0.1:{PORT}"
WIN_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
APP_VERSION = "v3.12.0 Pro"


def setup_stdio_for_pythonw():
    if sys.stdout is None or sys.stderr is None:
        try:
            log_file = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
            if sys.stdout is None:
                sys.stdout = log_file
            if sys.stderr is None:
                sys.stderr = log_file
        except Exception:
            devnull = open(os.devnull, "w", encoding="utf-8")
            if sys.stdout is None:
                sys.stdout = devnull
            if sys.stderr is None:
                sys.stderr = devnull


def get_python_console_exe() -> str:
    """Restituisce python.exe (non pythonw.exe) dello stesso .venv per lanciare server.py isolato."""
    cur = Path(sys.executable)
    if cur.name.lower() == "pythonw.exe":
        cand = cur.parent / "python.exe"
        if cand.exists():
            return str(cand)
    return str(cur)


def is_server_alive() -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{LOCAL_URL}/api/health", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


def find_chromium_app_browser() -> str | None:
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return shutil.which("msedge") or shutil.which("chrome")


def open_desktop_window() -> subprocess.Popen | None:
    browser = find_chromium_app_browser()
    if browser:
        PROFILE_DIR.mkdir(exist_ok=True)
        return subprocess.Popen([
            browser,
            f"--app={LOCAL_URL}",
            f"--user-data-dir={PROFILE_DIR}",
            "--window-size=1260,900",
            "--no-first-run",
            "--no-default-browser-check",
        ])
    webbrowser.open(LOCAL_URL)
    return None


def make_icon_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (15, 17, 21, 255))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((4, 4, 60, 60), radius=14, fill=(37, 99, 235, 255))
    for box in ((16, 34, 22, 48), (25, 20, 31, 48), (34, 26, 40, 48), (43, 15, 49, 48)):
        draw.rounded_rectangle(box, radius=2, fill=(243, 244, 246, 255))
    return img


def ensure_ico_file():
    try:
        if not ICON_PATH.exists():
            make_icon_image().save(ICON_PATH, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    except Exception:
        pass


def get_lan_url() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return f"http://{s.getsockname()[0]}:{PORT}"
    except Exception:
        return LOCAL_URL


def show_error_dialog(message: str):
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Stem & Tab Studio - Errore avvio", message)
        root.destroy()
    except Exception:
        pass


def show_splash_until_ready(ready_event: threading.Event):
    try:
        import tkinter as tk

        root = tk.Tk()
        root.title(f"Stem & Tab Studio {APP_VERSION}")
        root.overrideredirect(True)
        w, h = 400, 150
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
        root.configure(bg="#141820")
        root.attributes("-topmost", True)

        frame = tk.Frame(root, bg="#141820", highlightbackground="#3b82f6", highlightthickness=2)
        frame.pack(fill="both", expand=True)

        tk.Label(
            frame, text=f"Stem & Tab Studio {APP_VERSION}", fg="#f3f4f6", bg="#141820",
            font=("Segoe UI", 16, "bold"),
        ).pack(pady=(26, 6))
        status_lbl = tk.Label(
            frame, text="Avvio server protetto e rilevamento GPU...",
            fg="#93c5fd", bg="#141820", font=("Segoe UI", 9),
        )
        status_lbl.pack(pady=(0, 14))

        dots = ["", ".", "..", "..."]
        idx = [0]

        def poll():
            if ready_event.is_set():
                root.destroy()
                return
            idx[0] = (idx[0] + 1) % len(dots)
            status_lbl.config(text=f"Avvio server protetto e rilevamento GPU{dots[idx[0]]}")
            root.after(220, poll)

        root.after(150, poll)
        root.mainloop()
    except Exception:
        ready_event.wait(timeout=30)


def kill_process_tree(pid: int):
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=WIN_NO_WINDOW,
                timeout=8,
            )
        else:
            os.kill(pid, 9)
    except Exception:
        pass


def main():
    setup_stdio_for_pythonw()
    ensure_ico_file()

    if is_server_alive():
        open_desktop_window()
        return

    if SHUTDOWN_FLAG.exists():
        try:
            SHUTDOWN_FLAG.unlink()
        except Exception:
            pass

    ready_event = threading.Event()
    shutdown_requested = threading.Event()
    proc_holder: dict[str, subprocess.Popen | None] = {"proc": None}
    tray_holder: dict = {"icon": None}
    startup_error: dict[str, str | None] = {"msg": None}

    def full_shutdown():
        shutdown_requested.set()
        proc = proc_holder.get("proc")
        if proc is not None and proc.poll() is None:
            kill_process_tree(proc.pid)
            try:
                proc.kill()
            except Exception:
                pass
        if tray_holder["icon"] is not None:
            try:
                tray_holder["icon"].stop()
            except Exception:
                pass
        os._exit(0)

    def spawn_server_process() -> subprocess.Popen:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["STEMTAB_PORT"] = str(PORT)
        with open(LOG_PATH, "a", encoding="utf-8", buffering=1) as log_f:
            return subprocess.Popen(
                [get_python_console_exe(), str(CORE_DIR / "server.py")],
                cwd=str(BASE_DIR),
                env=env,
                stdout=log_f,
                stderr=log_f,
                creationflags=WIN_NO_WINDOW,
            )

    def supervisor_loop():
        try:
            proc_holder["proc"] = spawn_server_process()
            started = False
            for _ in range(200):
                if is_server_alive():
                    started = True
                    break
                if proc_holder["proc"].poll() is not None:
                    break
                time.sleep(0.2)

            if not started:
                startup_error["msg"] = (
                    "Il server locale non si è avviato correttamente.\n"
                    f"Controlla il file di log: {LOG_PATH}"
                )
                ready_event.set()
                return

            ready_event.set()

            while not shutdown_requested.is_set():
                if SHUTDOWN_FLAG.exists():
                    try:
                        SHUTDOWN_FLAG.unlink()
                    except Exception:
                        pass
                    full_shutdown()
                    return

                proc = proc_holder.get("proc")
                if proc is None or proc.poll() is not None:
                    print("[Supervisor] server.py terminato inaspettatamente — riavvio automatico...", flush=True)
                    time.sleep(1.0)
                    if not shutdown_requested.is_set() and not SHUTDOWN_FLAG.exists():
                        proc_holder["proc"] = spawn_server_process()
                time.sleep(1.0)
        except Exception as exc:
            startup_error["msg"] = str(exc)
            ready_event.set()

    threading.Thread(target=supervisor_loop, daemon=True).start()
    show_splash_until_ready(ready_event)

    if startup_error["msg"]:
        show_error_dialog(startup_error["msg"])
        os._exit(1)

    open_desktop_window()

    try:
        import pystray

        lan_url = get_lan_url()
        menu = pystray.Menu(
            pystray.MenuItem("Apri Stem & Tab Studio", lambda icon, item: open_desktop_window(), default=True),
            pystray.MenuItem(f"Android Wi-Fi: {lan_url}", lambda icon, item: open_desktop_window()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Chiudi App e Server", lambda icon, item: full_shutdown()),
        )
        tray = pystray.Icon("StemTabStudio", make_icon_image(), f"Stem & Tab Studio ({lan_url})", menu)
        tray_holder["icon"] = tray
        tray.run()
    except Exception:
        while not shutdown_requested.is_set():
            time.sleep(1)


if __name__ == "__main__":
    main()
