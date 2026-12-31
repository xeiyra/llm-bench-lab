"""What differs between Linux and Windows, in one place.

Linux keeps the calls it always had (flock, process groups, /proc); each
function here has one branch per system. The /proc readers elsewhere stay the
first choice and ask this module only when their file is missing, so an
injected ``proc_root`` works on both systems. Stopping a process never goes
through ``os.kill`` on Windows: there ``os.kill(pid, 0)`` is not a probe, it
sends Ctrl+C.

Standard library only on Linux: ``core/capability.py`` imports this and has to
run there with plain ``python3`` (scripts/compat.py).
"""

from __future__ import annotations

import errno
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

IS_WINDOWS = os.name == "nt"

if os.name == "nt":
    import msvcrt
    import winreg

    import psutil
else:
    import fcntl

LOCK_POLL_S = 0.1


def lacks_proc(proc_root: str | Path) -> bool:
    """True when the live /proc is meant and there is none (Windows). An
    injected folder is always read as it is, even when files are missing."""
    return IS_WINDOWS and Path(proc_root) == Path("/proc")


# What a Windows program needs to start at all, find its temp folder and keep
# the graphics driver's shader cache. Never part of the recorded snapshot.
WINDOWS_ENV = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "PATHEXT", "COMSPEC",
               "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMDATA")


# ----------------------------------------------------------------- file lock

def lock_file(fd: int, *, blocking: bool) -> None:
    """Exclusive lock on ``fd``; released by the system when the holder dies.
    Raises OSError when not ``blocking`` and somebody else holds it."""
    if os.name != "nt":
        fcntl.flock(fd, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    while True:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if not blocking or exc.errno not in (errno.EACCES, errno.EDEADLK):
                raise
        time.sleep(LOCK_POLL_S)


def unlock_file(fd: int) -> None:
    if os.name != "nt":
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


# ----------------------------------------------------------------- processes

def new_group_kwargs() -> dict[str, Any]:
    """Popen arguments that start a child in a process group of its own."""
    if os.name != "nt":
        return {"start_new_session": True}
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_group(pid: int, *, force: bool) -> None:
    """Ask (or with ``force`` make) a child started with
    :func:`new_group_kwargs` and everything it started stop. Windows has no
    SIGTERM: Ctrl+Break is the one request that can be sent to a single group,
    and it needs a shared console, so without one the caller's grace period
    runs out and the forced stop follows."""
    if os.name != "nt":
        try:
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
        except OSError:
            pass
        return
    if not force:
        try:
            os.kill(pid, signal.CTRL_BREAK_EVENT)
        except OSError:
            pass
        return
    try:
        root = psutil.Process(pid)
        tree = [*root.children(recursive=True), root]
    except psutil.Error:
        return
    for proc in tree:
        try:
            proc.kill()
        except psutil.Error:
            pass


def kill_supervisor() -> None:
    """End the uvicorn supervisor that keeps restarting this worker. The caller
    has checked that the parent process is one."""
    if os.name != "nt":
        os.killpg(os.getpgrp(), signal.SIGKILL)
        return
    try:
        psutil.Process(os.getppid()).kill()
    except psutil.Error:
        pass


def process_cmdline(pid: int) -> str:
    """Command line without /proc; empty when unreadable."""
    if os.name != "nt":
        return ""
    try:
        return " ".join(psutil.Process(pid).cmdline()).strip()
    except psutil.Error:
        return ""


def list_processes(names: Iterable[str]) -> list[dict[str, Any]]:
    """``[{pid, cmdline, name}]`` of the programs called one of ``names``, except
    the ones this process started. ``name`` is what tells them apart: a Windows
    path often has spaces, and another user's command line cannot be read."""
    wanted = set(names)
    own = os.getpid()
    out: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["name", "ppid"]):
        name = program_name(proc.info["name"] or "")
        if name not in wanted or proc.pid == own or proc.info["ppid"] == own:
            continue
        out.append({"pid": proc.pid, "name": name, "cmdline": process_cmdline(proc.pid) or name})
    return out


def process_rss_mb(pid: int) -> float | None:
    """Memory a process holds, without /proc; None on Linux and when gone."""
    if os.name != "nt":
        return None
    try:
        return psutil.Process(pid).memory_info().rss / (1024 * 1024)
    except psutil.Error:
        return None


# ------------------------------------------------------------------- machine

def meminfo() -> dict[str, int]:
    """The /proc/meminfo keys the app uses (kB), without /proc; empty on Linux."""
    if os.name != "nt":
        return {}
    memory, swap = psutil.virtual_memory(), psutil.swap_memory()
    return {
        "MemTotal": memory.total // 1024,
        "MemAvailable": memory.available // 1024,
        "SwapTotal": swap.total // 1024,
        "SwapFree": swap.free // 1024,
    }


def cpu_model() -> str | None:
    """Processor name without /proc/cpuinfo; None on Linux."""
    if os.name != "nt":
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip() or None
    except OSError:
        return None


# ------------------------------------------------------ programs and commands

def program_file(tool: str) -> str:
    """File name of a llama.cpp program in a build folder."""
    return f"{tool}.exe" if IS_WINDOWS else tool


def program_name(path: str) -> str:
    """``llama-server`` for any path to it, on either system."""
    name = Path(path).name
    return name[:-4] if name.lower().endswith(".exe") else name


def library_env(lib_dir: str | Path) -> dict[str, str]:
    """What lets a build find its own libraries. Windows looks next to the
    program first, which is where every build has them."""
    return {} if IS_WINDOWS else {"LD_LIBRARY_PATH": str(lib_dir)}


def quote_arg(arg: str) -> str:
    """One argument quoted for the shell people have: sh, or PowerShell.
    Windows PowerShell 5.1, the one that comes with Windows, passes on a double
    quote only behind a backslash."""
    if not IS_WINDOWS:
        return shlex.quote(arg)
    if arg and all(c.isalnum() or c in "-_./\\:=+" for c in arg):
        return arg
    return "'" + arg.replace("'", "''").replace('"', '\\"') + "'"


def split_command_line(text: str) -> list[str]:
    """Split a llama-swap command as llama-swap does: like sh, but on Windows by
    the rules Windows programs use, where a backslash is part of a path and only
    double quotes group. Raises ValueError for an unclosed quote."""
    if not IS_WINDOWS:
        return shlex.split(text)
    tokens: list[str] = []
    token: list[str] | None = None
    quoted = False
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\":
            end = i
            while end < len(text) and text[end] == "\\":
                end += 1
            count = end - i
            token = token if token is not None else []
            if text[end:end + 1] == '"':  # only here a backslash escapes
                token.append("\\" * (count // 2))
                if count % 2:
                    token.append('"')
                    end += 1
            else:
                token.append("\\" * count)
            i = end
            continue
        if char == '"':
            quoted = not quoted
            token = token if token is not None else []
        elif char.isspace() and not quoted:
            if token is not None:
                tokens.append("".join(token))
                token = None
        else:
            token = token if token is not None else []
            token.append(char)
        i += 1
    if quoted:
        raise ValueError("No closing quotation")
    if token is not None:
        tokens.append("".join(token))
    return tokens


def quote_for_command_line(token: str) -> str:
    """The reverse of :func:`split_command_line` for one token."""
    return subprocess.list2cmdline([token]) if IS_WINDOWS else shlex.quote(token)


def join_command(argv: Iterable[str]) -> str:
    """One line to paste into the shell."""
    line = " ".join(quote_arg(arg) for arg in argv)
    # PowerShell takes a quoted program for a text unless "&" runs it.
    return f"& {line}" if IS_WINDOWS and line.startswith("'") else line
