"""N01 author-side smoke: same-PID create / load IsaacLabEmpty / tick / close, 3 times.

This is not an independent verifier result. It does not start GameLauncher, does
not connect to TCP 7432, and does not open the legacy pose shm channel.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.verify_n01_host")
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
TICKS_PER_CYCLE = 45
CYCLES = 3


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _module_paths(pid: int) -> list[str]:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.EnumProcessModules.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    psapi.EnumProcessModules.restype = wintypes.BOOL
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]
    psapi.GetModuleFileNameExW.restype = wintypes.DWORD
    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        return []
    try:
        arr = (ctypes.c_void_p * 4096)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModules(handle, arr, ctypes.sizeof(arr), ctypes.byref(needed)):
            return []
        count = min(int(needed.value / ctypes.sizeof(ctypes.c_void_p)), 4096)
        paths = []
        buf = ctypes.create_unicode_buffer(32768)
        for i in range(count):
            n = psapi.GetModuleFileNameExW(handle, arr[i], buf, 32768)
            if n:
                paths.append(buf.value)
        return paths
    finally:
        kernel32.CloseHandle(handle)


def _process_list() -> list[tuple[int, str]]:
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    TH32CS_SNAPPROCESS = 0x00000002
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wintypes.HANDLE(-1).value:
        return []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if not kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            return []
        result = []
        while True:
            result.append((int(entry.th32ProcessID), entry.szExeFile))
            if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                break
        return result
    finally:
        kernel32.CloseHandle(snap)


def _pid_listens_on(port: int, pid: int) -> bool:
    # Prefer a localhost bind check plus connecting to existing listeners owned by this pid via netstat-less probe.
    # We only need to prove *this* process is not listening on 7432.
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.close()
        return False
    except OSError:
        # Port is in use: determine whether this pid owns it.
        return _port_owner_is_pid(port, pid)


def _port_owner_is_pid(port: int, pid: int) -> bool:
    try:
        import ctypes
        from ctypes import wintypes

        class MIB_TCPROW_OWNER_PID(ctypes.Structure):
            _fields_ = [
                ("dwState", wintypes.DWORD),
                ("dwLocalAddr", wintypes.DWORD),
                ("dwLocalPort", wintypes.DWORD),
                ("dwRemoteAddr", wintypes.DWORD),
                ("dwRemotePort", wintypes.DWORD),
                ("dwOwningPid", wintypes.DWORD),
            ]

        class MIB_TCPTABLE_OWNER_PID(ctypes.Structure):
            _fields_ = [("dwNumEntries", wintypes.DWORD), ("table", MIB_TCPROW_OWNER_PID * 1)]

        iphlpapi = ctypes.WinDLL("iphlpapi")
        AF_INET = 2
        TCP_TABLE_OWNER_PID_ALL = 5
        size = wintypes.DWORD(0)
        iphlpapi.GetExtendedTcpTable(None, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0)
        buf = ctypes.create_string_buffer(size.value)
        if iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0) != 0:
            return True  # conservative: port busy, owner unknown
        num = ctypes.cast(buf, ctypes.POINTER(wintypes.DWORD))[0]
        row_size = ctypes.sizeof(MIB_TCPROW_OWNER_PID)
        base = ctypes.addressof(buf) + ctypes.sizeof(wintypes.DWORD)
        def ntohs(value: int) -> int:
            return ((value & 0xFF) << 8) | ((value >> 8) & 0xFF)

        for i in range(num):
            row = ctypes.cast(base + i * row_size, ctypes.POINTER(MIB_TCPROW_OWNER_PID)).contents
            if ntohs(int(row.dwLocalPort)) == port and int(row.dwOwningPid) == pid:
                return True
        return False
    except Exception:
        return True


def run_smoke(evidence: Path = EVIDENCE) -> dict:
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "smoke.log"
    if log_path.exists():
        log_path.unlink()
    _log(log_path, "N01 smoke start")
    _log(log_path, f"python={sys.executable} version={sys.version.replace(chr(10), ' ')}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaaclab_o3de.native import (  # pylint: disable=import-outside-toplevel
        HOST_OUTPUT,
        PROFILE_BIN,
        ensure_curated_deps,
        load_native,
    )

    ensure_curated_deps()
    native = load_native()
    pyd = HOST_OUTPUT / "isaaclab_o3de_native.pyd"
    _log(log_path, f"pyd={pyd} exists={pyd.is_file()}")

    pid = os.getpid()
    cycles = []
    try:
        for cycle in range(1, CYCLES + 1):
            _log(log_path, f"cycle {cycle} create")
            native.create(
                engine_path=str(ENGINE),
                project_path=str(PROJECT),
                profile_bin_path=str(PROFILE_BIN),
                project_build_path="build/windows",
                log_path=str(evidence / "o3de_logs"),
            )
            if not native.is_open():
                raise RuntimeError(f"cycle {cycle}: host did not open")
            if native.pid() != pid:
                raise RuntimeError(f"cycle {cycle}: host pid {native.pid()} != python pid {pid}")
            if not native.level_requested():
                raise RuntimeError(f"cycle {cycle}: LoadLevel isaaclabempty was not requested")
            for _ in range(TICKS_PER_CYCLE):
                native.tick()
            handle = int(native.window_handle() or 0)
            _log(log_path, f"cycle {cycle} ticks={native.tick_count()} window={handle:#x}")
            if handle == 0:
                raise RuntimeError(f"cycle {cycle}: default window handle is null after ticks")
            mid_modules = _module_paths(pid)
            (evidence / f"modules_cycle{cycle}.txt").write_text("\n".join(mid_modules) + "\n", encoding="utf-8")
            mid_listen = _pid_listens_on(7432, pid)
            mid_procs = [item for item in _process_list() if item[1].lower() == "isaaclabo3deproject.gamelauncher.exe"]
            _log(log_path, f"cycle {cycle} midcheck modules={len(mid_modules)} listen7432={mid_listen} game_procs={mid_procs}")
            if mid_listen:
                native.close()
                raise RuntimeError(f"cycle {cycle}: this process is listening on TCP 7432")
            if mid_procs:
                native.close()
                raise RuntimeError(f"cycle {cycle}: GameLauncher process present: {mid_procs}")
            native.close()
            if native.is_open():
                raise RuntimeError(f"cycle {cycle}: host still open after close")
            _log(log_path, f"cycle {cycle} closed")
            cycles.append({"cycle": cycle, "ticks": TICKS_PER_CYCLE, "window_handle": handle})
    finally:
        try:
            native.close()
        except Exception:
            pass

    modules = _module_paths(pid)
    module_log = evidence / "modules.txt"
    module_log.write_text("\n".join(modules) + "\n", encoding="utf-8")
    pyd_loaded = any(Path(m).name.lower() == "isaaclab_o3de_native.pyd" for m in modules)
    atom_loaded = any("atom" in Path(m).name.lower() and m.lower().endswith(".dll") for m in modules)
    game_launcher_module = any(Path(m).name.lower() == "isaaclabo3deproject.gamelauncher.exe" for m in modules)
    python310 = any(Path(m).name.lower() in {"python310.dll", "python3.dll"} and "o3de" in m.lower() or Path(m).name.lower() == "python310.dll" for m in modules)
    # tighter python310 check
    python310 = any(Path(m).name.lower() == "python310.dll" for m in modules)
    engine_python3 = any(
        Path(m).name.lower() == "python3.dll" and "bin\\profile" in m.replace("/", "\\").lower()
        for m in modules
    )
    game_procs = [item for item in _process_list() if item[1].lower() == "isaaclabo3deproject.gamelauncher.exe"]
    listens_7432 = _pid_listens_on(7432, pid)
    shm_hits = list(Path(os.environ.get("TEMP", "")).glob("isaaclab_o3de_state*.bin")) if os.environ.get("TEMP") else []

    result = {
        "pid": pid,
        "cycles": cycles,
        "pyd": str(pyd),
        "pyd_loaded": pyd_loaded,
        "atom_loaded": atom_loaded,
        "game_launcher_module": game_launcher_module,
        "game_launcher_processes": game_procs,
        "python310_loaded": python310,
        "engine_profile_python3_loaded": engine_python3,
        "this_pid_listens_7432": listens_7432,
        "temp_shm_hits": [str(p) for p in shm_hits],
        "module_count": len(modules),
    }
    (evidence / "smoke_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _log(log_path, "N01 smoke result " + json.dumps(result))
    if not pyd_loaded or not atom_loaded:
        raise RuntimeError("required modules were not loaded: pyd or Atom missing")
    if game_launcher_module or game_procs:
        raise RuntimeError("GameLauncher was present during the smoke run")
    if python310 or engine_python3:
        raise RuntimeError("engine Python 3.10 DLL was loaded into the Lab 3.12 process")
    if listens_7432:
        raise RuntimeError("this process is listening on TCP 7432")
    _log(log_path, "N01 author-side smoke finished 3 cycles")
    return result


def test_native_host_three_cycles():
    run_smoke()


if __name__ == "__main__":
    run_smoke()