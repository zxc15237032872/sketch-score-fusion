"""Small, standard-library runner used by run_experiments.ipynb.

Training remains in train_two_pass.py. Notebook runs stream output synchronously;
both notebook and explicitly detached runs retain commands and results on disk.
Only the child environment receives credentials; manifests never serialize it.
"""
from __future__ import annotations

import datetime as dt
import codecs
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Mapping
import uuid

from checkpoint_selection import SELECTION_RULE, best_epoch


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _identity(pid: int) -> str | None:
    """Identify a process incarnation, rather than trusting a reusable PID."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
                return None
            return f"windows:{times[0].dwHighDateTime}:{times[0].dwLowDateTime}"
        finally:
            kernel.CloseHandle(handle)
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        if fields[0] == "Z":
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot}:{fields[19]}"
    except (OSError, IndexError):
        return None


def build_command(project_dir: Path, python: str, options: Mapping, *,
                  entrypoint: str = 'train_two_pass.py') -> list[str]:
    project_dir = Path(project_dir).resolve()
    if entrypoint not in {'train_two_pass.py', 'train_sgin_tag_warmup.py', 'train_sgin_tag_resume.py',
                          'train_qwen_defect_baseline.py', 'infer_selected_checkpoint_cases.py'}:
        raise ValueError('Unknown experiment entrypoint')
    script = project_dir / entrypoint
    if not script.is_file():
        raise FileNotFoundError(f"找不到训练入口：{script}")
    command = [str(python), "-u", str(script)]
    for key, value in options.items():
        key = str(key).replace("_", "-")
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key):
            raise ValueError(f"无效参数名：{key}")
        if value is None or value is False:
            continue
        command.append("--" + key)
        if value is not True:
            if not isinstance(value, (str, int, float, Path)):
                raise TypeError(f"参数 {key} 应是标量或路径")
            command.append(str(value))
    return command


def show_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def run_foreground(command: list[str], project_dir: Path, env: dict | None = None) -> None:
    """Stream a short check to a notebook and propagate its exit status."""
    print(show_command(command), flush=True)
    process = subprocess.Popen(command, cwd=project_dir, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
        code = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait()
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()
    if code:
        raise subprocess.CalledProcessError(code, command)


def run_status(manifest: str | Path) -> dict:
    manifest = Path(manifest).resolve()
    record = _read(manifest)
    result = manifest.parent / "result.json"
    identity = _identity(record["pid"]) if record.get("pid") else None
    live = identity is not None and identity == record.get("process_identity")
    status = {**record, "manifest": str(manifest), "running": live}
    if result.is_file():
        status.update(_read(result))
        status["running"] = False
    else:
        status["state"] = "running" if live else "exited_without_result"
    status["stop_requested"] = (manifest.parent / "stop.request").is_file()
    return status


def active_run(runs_root: str | Path) -> dict | None:
    pointer = Path(runs_root) / "active_run.json"
    if not pointer.is_file():
        return None
    return run_status(_read(pointer)["manifest"])


def start_training(project_dir: Path, python: str, options: Mapping,
                   runs_root: Path, label: str, env: dict | None = None,
                   *, require_swanlab: bool = True, in_notebook: bool = True,
                   entrypoint: str = 'train_two_pass.py') -> dict:
    """Run synchronously with visible output; detached operation is explicit."""
    if not re.fullmatch(r"[\w.-]+", label):
        raise ValueError("实验名请使用中英文、数字、下划线、点或短横线")
    if require_swanlab and any(str(key).replace('_', '-') == 'no-swanlab' and value
                              for key, value in options.items()):
        raise RuntimeError("用户要求所有训练接入 SwanLab；请先完成安装和认证，不能关闭上传。")
    project_dir, runs_root = Path(project_dir).resolve(), Path(runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    lock = runs_root / ".launch.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"另一次启动尚未结束，请稍后重试：{lock}") from None
    os.close(descriptor)
    try:
        previous = active_run(runs_root)
        if previous and previous["running"]:
            raise RuntimeError(f"已有训练在运行（PID {previous['pid']}）；请先查看或停止该任务")
        if previous and previous["state"] == "exited_without_result":
            raise RuntimeError("上次任务没有退出记录，请先检查服务器进程和日志，避免重复启动")
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        run_dir = runs_root / f"{label}_{stamp}_{uuid.uuid4().hex[:6]}"
        run_dir.mkdir()
        effective = dict(options)
        effective["output-dir"] = str(run_dir / "checkpoints")
        if not effective.get("no-swanlab", False):
            effective["swanlab-name"] = run_dir.name
        command = build_command(project_dir, python, effective, entrypoint=entrypoint)
        manifest = run_dir / "run.json"
        record = {"label": label, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                  "selection_rule": SELECTION_RULE,
                  "project_dir": str(project_dir), "run_dir": str(run_dir),
                  "log": str(run_dir / "train.log"), "python": str(python),
                  "options": {key: str(value) if isinstance(value, Path) else value
                              for key, value in effective.items()}, "command": command}
        if entrypoint == 'train_qwen_defect_baseline.py':
            record['selection_rule']='fixed epoch5; epoch0 is a zero-shot evaluation, no scoring outputs'
        elif entrypoint == 'infer_selected_checkpoint_cases.py':
            record['selection_rule']='frozen Full epoch5 qualitative inference; no checkpoint selection'
        _write(manifest, record)
        _write(runs_root / "active_run.json", {"manifest": str(manifest)})
        if in_notebook:
            return _run_in_notebook(record, manifest, lock, env)
        kwargs = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
                  if os.name == "nt" else {"start_new_session": True})
        worker = [str(python), "-u", str(Path(__file__).resolve()), "--worker", str(manifest)]
        worker_env = dict(os.environ if env is None else env)
        worker_env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        try:
            with Path(record["log"]).open("wb") as log:
                process = subprocess.Popen(worker, cwd=project_dir, env=worker_env,
                                           stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, **kwargs)
        except Exception as error:
            _write(run_dir / "result.json", {"state": "failed", "exit_code": None,
                                            "error_type": type(error).__name__})
            raise
        threading.Thread(target=process.wait, daemon=True).start()
        record.update(pid=process.pid, process_identity=_identity(process.pid))
        _write(manifest, record)
        _write(runs_root / "active_run.json", {"manifest": str(manifest)})
        return run_status(manifest)
    finally:
        lock.unlink(missing_ok=True)


def _interrupt_child(process) -> None:
    if process.poll() is None:
        if os.name == 'nt':
            process.terminate()
        else:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass


def _archive_completed_result(run_dir):
    # Keep this optional reporting step separate from the training exit status.
    try:
        from experiment_results import archive_after_run
        archive_after_run(run_dir)
    except Exception as error:
        print(f'实验总览写入失败：{type(error).__name__}: {error}；请查看原始运行目录。',
              file=sys.stderr, flush=True)


def _run_in_notebook(record, manifest, lock, env):
    """Keep the notebook cell busy and tee the child's original output to disk."""
    child_env = dict(os.environ if env is None else env)
    child_env.update(PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    process = None
    finished = threading.Event()
    stopped = threading.Event()
    watcher = None
    code = 1

    def watch_stop():
        while not finished.wait(.2):
            if (manifest.parent / 'stop.request').exists():
                stopped.set()
                _interrupt_child(process)
                return

    print('训练单元将持续运行到训练、验证和模型保存结束。', flush=True)
    print('运行目录：' + record['run_dir'], flush=True)
    print('日志：' + record['log'], flush=True)
    try:
        kwargs = ({'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt'
                  else {'start_new_session': True})
        with Path(record['log']).open('wb') as log:
            process = subprocess.Popen(record['command'], cwd=record['project_dir'], env=child_env,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, bufsize=0, **kwargs)
            record.update(pid=process.pid, process_identity=_identity(process.pid),
                          execution_mode='notebook')
            _write(manifest, record)
            lock.unlink(missing_ok=True)
            print(f"训练进程 PID：{process.pid}；中断本单元可停止。", flush=True)
            watcher = threading.Thread(target=watch_stop, daemon=True)
            watcher.start()
            decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
            while True:
                block = os.read(process.stdout.fileno(), 65536)
                if not block:
                    break
                log.write(block)
                log.flush()
                # Preserve carriage returns so tqdm updates appear in this cell.
                sys.stdout.write(decoder.decode(block))
                sys.stdout.flush()
            sys.stdout.write(decoder.decode(b'', final=True))
            code = process.wait()
    except KeyboardInterrupt:
        stopped.set()
        if process is not None:
            _interrupt_child(process)
        raise
    finally:
        finished.set()
        if watcher is not None:
            watcher.join(timeout=1)
        if process is not None:
            if process.poll() is None:
                _interrupt_child(process)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            code = process.returncode
            if process.stdout is not None:
                process.stdout.close()
        _write(manifest.parent / 'result.json', {
            'state': 'stopped' if stopped.is_set() else ('completed' if code == 0 else 'failed'),
            'exit_code': code, 'finished_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        })
        _archive_completed_result(manifest.parent)
    status = run_status(manifest)
    print('\n训练单元结束：' + status['state'], flush=True)
    if code and not stopped.is_set():
        raise subprocess.CalledProcessError(code, record['command'])
    return status


def request_stop(manifest: str | Path) -> dict:
    """Ask this runner's worker to interrupt its own training child."""
    manifest = Path(manifest).resolve()
    status = run_status(manifest)
    if status["running"]:
        (manifest.parent / "stop.request").touch()
    return run_status(manifest)


def log_tail(manifest: str | Path, lines: int = 60) -> str:
    from collections import deque

    path = Path(manifest).resolve().parent / "train.log"
    if not path.is_file():
        return "日志尚未生成。"
    with path.open(encoding="utf-8", errors="replace") as source:
        return "".join(deque(source, maxlen=lines))


def experiment_rows(runs_root: str | Path) -> list[dict]:
    rows = []
    for manifest in sorted(Path(runs_root).glob("*/run.json")):
        status = run_status(manifest)
        row = {"experiment": status["label"], "state": status["state"],
               "fold": status["options"].get("fold"), "seed": status["options"].get("seed"),
               "exit_code": status.get("exit_code"), "run_dir": status["run_dir"]}
        history = []
        for path in manifest.parent.glob("checkpoints/**/epoch_metrics.json"):
            try:
                value = _read(path)
            except (OSError, json.JSONDecodeError):
                continue  # The training process may currently be writing it.
            if isinstance(value, list):
                history.extend(value)
        selected = best_epoch(history)
        row['selection_rule'] = SELECTION_RULE
        if selected is not None:
            row.update(selected)
        rows.append(row)
    return rows


def _worker(manifest: Path) -> int:
    record = _read(manifest)
    child = None
    requested = False
    try:
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        child = subprocess.Popen(record["command"], cwd=record["project_dir"],
                                 stdin=subprocess.DEVNULL, **kwargs)
        while child.poll() is None:
            if (manifest.parent / "stop.request").exists() and not requested:
                requested = True
                if os.name == "nt":
                    child.terminate()
                else:
                    os.killpg(child.pid, signal.SIGINT)
            time.sleep(0.2)
        code = child.returncode
    except BaseException as error:
        print(f"实验启动器错误：{type(error).__name__}: {error}", flush=True)
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        code = 1
    _write(manifest.parent / "result.json", {
        "state": "stopped" if requested else ("completed" if code == 0 else "failed"),
        "exit_code": code, "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    _archive_completed_result(manifest.parent)
    return code


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("This module is used by run_experiments.ipynb.")
    raise SystemExit(_worker(Path(sys.argv[2]).resolve()))
