import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MONITOR_DIR = ROOT / "monitor"
PID_FILE = MONITOR_DIR / "train.pid"
LOG_FILE = MONITOR_DIR / "train_stdout.log"
DEFAULT_CONDA_BIN = Path.home() / "miniconda3" / "bin" / "conda"
DEFAULT_CONDA_ENV = "rl_shared"
DEFAULT_ENV_PYTHON = Path.home() / "miniconda3" / "envs" / DEFAULT_CONDA_ENV / "bin" / "python"


def _read_pid():
    try:
        txt = PID_FILE.read_text(encoding="utf-8").strip()
        return int(txt) if txt else None
    except (FileNotFoundError, ValueError):
        return None


def _write_pid(pid):
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{int(pid)}\n", encoding="utf-8")


def _remove_pid_file():
    try:
        PID_FILE.unlink()
    except FileNotFoundError:
        pass


def _pid_alive(pid):
    if pid is None:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_proc_cmdline(pid):
    path = Path(f"/proc/{int(pid)}/cmdline")
    try:
        raw = path.read_bytes()
    except Exception:
        return []
    if not raw:
        return []
    parts = [p for p in raw.decode("utf-8", errors="ignore").split("\x00") if p]
    return parts


def _read_proc_ppid(pid):
    path = Path(f"/proc/{int(pid)}/status")
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    for line in txt.splitlines():
        if line.startswith("PPid:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except Exception:
                return None
    return None


def _discover_train_pid():
    # Prefer ps-based discovery for portability (sandboxed /proc may be unreadable).
    try:
        out = subprocess.check_output(["ps", "-ef"], text=True, encoding="utf-8", errors="ignore")
    except Exception:
        return None
    candidates = []
    ppid_map = {}
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 7)
        if len(parts) < 8:
            continue
        try:
            pid = int(parts[1])
            ppid = int(parts[2])
        except Exception:
            continue
        args = parts[7]
        if "python" not in args:
            continue
        is_train_entry = (" -u train.py" in args) or args.endswith(" train.py") or args.endswith("/train.py")
        if not is_train_entry:
            continue
        # Ignore utility wrapper invocations.
        if "run.py" in args:
            continue
        candidates.append(pid)
        ppid_map[pid] = ppid

    if not candidates:
        return None

    candidate_set = set(candidates)
    roots = []
    for pid in candidates:
        ppid = ppid_map.get(pid)
        if ppid not in candidate_set:
            roots.append(pid)

    if len(roots) == 1:
        return roots[0]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _build_train_cmd_conda(conda_bin, conda_env):
    return [
        str(conda_bin),
        "run",
        "--no-capture-output",
        "-n",
        conda_env,
        "python",
        "-u",
        "train.py",
    ]


def _build_train_cmd_native(python_bin):
    return [str(python_bin), "-u", "train.py"]


def _select_launcher(args):
    mode = str(args.launcher).lower()
    if mode in {"native", "conda"}:
        return mode
    # auto: prefer direct env python if present to avoid conda-run wrapper
    # and keep pid tracking stable.
    if Path(args.python_bin).exists():
        return "native"
    return "conda"


def _stop_pid(pid, force=False, wait_sec=12.0):
    if not _pid_alive(pid):
        return True
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(int(pid), sig)
    except ProcessLookupError:
        return True
    except Exception:
        try:
            os.kill(int(pid), sig)
        except ProcessLookupError:
            return True
    deadline = time.time() + float(wait_sec)
    while time.time() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.3)
    if force:
        return not _pid_alive(pid)
    return _stop_pid(pid, force=True, wait_sec=3.0)


def cmd_train(args):
    pid = _read_pid()
    if pid and _pid_alive(pid):
        print(f"Training is already running (pid={pid}).")
        print(f"Log: {LOG_FILE}")
        return 0
    discovered = _discover_train_pid()
    if discovered and _pid_alive(discovered):
        _write_pid(discovered)
        print(f"Detected running training process (pid={discovered}); attached pid file.")
        print(f"Log: {LOG_FILE}")
        return 0
    if pid and (not _pid_alive(pid)):
        _remove_pid_file()

    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    if args.truncate_log:
        LOG_FILE.write_text("", encoding="utf-8")

    launcher = _select_launcher(args)
    if launcher == "native":
        cmd = _build_train_cmd_native(Path(args.python_bin))
    else:
        cmd = _build_train_cmd_conda(Path(args.conda_bin), args.conda_env)
    cmd_str = " ".join(shlex.quote(x) for x in cmd)

    if args.foreground:
        print("Starting training in foreground:")
        print(cmd_str)
        return subprocess.call(cmd, cwd=str(ROOT))

    log_fp = LOG_FILE.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fp.close()

    _write_pid(proc.pid)
    print(f"Training started in background (pid={proc.pid}, launcher={launcher}).")
    print(f"Log: {LOG_FILE}")
    return 0


def cmd_stop(args):
    pid = _read_pid()
    if pid is None:
        discovered = _discover_train_pid()
        if discovered and _pid_alive(discovered):
            pid = discovered
            _write_pid(discovered)
            print(f"No train.pid found. Attached to running training process (pid={discovered}).")
        else:
            print("No train.pid found. Nothing to stop.")
            return 0
    if not _pid_alive(pid):
        _remove_pid_file()
        print(f"PID file existed but process {pid} is not running. Cleaned.")
        return 0

    ok = _stop_pid(pid, force=args.force, wait_sec=args.wait)
    if ok:
        _remove_pid_file()
        print(f"Training stopped (pid={pid}).")
        return 0
    print(f"Failed to stop training (pid={pid}).")
    return 1


def cmd_status(args):
    pid = _read_pid()
    if pid and _pid_alive(pid):
        print(f"Training status: RUNNING (pid={pid})")
    else:
        discovered = _discover_train_pid()
        if discovered and _pid_alive(discovered):
            _write_pid(discovered)
            print(f"Training status: RUNNING (pid={discovered})")
            print("Recovered missing/stale pid file by process discovery.")
        else:
            print("Training status: STOPPED")
            if pid is not None:
                print(f"Stale pid file found (pid={pid}).")
                _remove_pid_file()
                print("Stale pid file removed.")

    if args.tail > 0 and LOG_FILE.exists():
        print(f"\nLast {args.tail} log lines from {LOG_FILE}:")
        with LOG_FILE.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        for line in lines[-args.tail :]:
            print(line.rstrip("\n"))
    return 0


def cmd_eval(_args):
    return subprocess.call([sys.executable, "evaluate.py"], cwd=str(ROOT))


def cmd_full(_args):
    print("Starting training in foreground...")
    rc = subprocess.call([sys.executable, "train.py"], cwd=str(ROOT))
    if rc != 0:
        print("Training failed. Skip evaluation.")
        return rc
    print("Training finished. Running evaluation...")
    subprocess.run([sys.executable, "evaluate.py"], cwd=str(ROOT), check=False)
    print("Done.")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="Training launcher/controller")
    sub = p.add_subparsers(dest="cmd")

    p_train = sub.add_parser("train", help="Start training")
    p_train.add_argument("--foreground", action="store_true", help="Run in foreground")
    p_train.add_argument(
        "--launcher",
        choices=["auto", "native", "conda"],
        default="auto",
        help="Training launcher mode (default: auto)",
    )
    p_train.add_argument(
        "--python-bin",
        default=str(DEFAULT_ENV_PYTHON),
        help=f"Direct python path for native launcher (default: {DEFAULT_ENV_PYTHON})",
    )
    p_train.add_argument(
        "--conda-bin",
        default=str(DEFAULT_CONDA_BIN),
        help=f"Path to conda binary (default: {DEFAULT_CONDA_BIN})",
    )
    p_train.add_argument(
        "--conda-env",
        default=DEFAULT_CONDA_ENV,
        help=f"Conda env name (default: {DEFAULT_CONDA_ENV})",
    )
    p_train.add_argument(
        "--truncate-log",
        action="store_true",
        help="Clear monitor/train_stdout.log before start",
    )
    p_train.set_defaults(func=cmd_train)

    p_stop = sub.add_parser("stop", help="Stop background training")
    p_stop.add_argument("--force", action="store_true", help="Use SIGKILL directly")
    p_stop.add_argument("--wait", type=float, default=12.0, help="Wait seconds before force kill")
    p_stop.set_defaults(func=cmd_stop)

    p_status = sub.add_parser("status", help="Show training status")
    p_status.add_argument("--tail", type=int, default=20, help="Tail log lines")
    p_status.set_defaults(func=cmd_status)

    p_eval = sub.add_parser("eval", help="Run evaluate.py")
    p_eval.set_defaults(func=cmd_eval)

    p_full = sub.add_parser("full", help="Run train then evaluate in foreground")
    p_full.set_defaults(func=cmd_full)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd is None:
        return cmd_full(args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
