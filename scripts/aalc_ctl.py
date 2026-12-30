#!/usr/bin/env python3
"""AALC 本机控制 CLI（纯标准库、零依赖）。

默认连接 AALC 内置的回环控制面 http://127.0.0.1:62334（可通过 --port 或 AALC_CONTROL_PORT 覆盖）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 62334


def _default_port() -> int:
    raw = os.environ.get("AALC_CONTROL_PORT", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_PORT


def _default_exe_path() -> Path:
    env_exe = os.environ.get("AALC_EXE", "").strip()
    if env_exe:
        return Path(env_exe)
    script_dir = Path(__file__).resolve().parent
    sibling = script_dir / "AALC.exe"
    if sibling.exists():
        return sibling
    return Path(r"E:\tools\AALC\AALC.exe")


def _api_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    query: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 12.0,
) -> tuple[int, Any, dict[str, str]]:
    url = f"http://{host}:{port}{path}"
    if query:
        filtered = {k: v for k, v in query.items() if v is not None and v != ""}
        if filtered:
            url = f"{url}?{urllib.parse.urlencode(filtered)}"

    data = None
    headers = {"Accept": "application/json, image/png"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # 明确绕过系统 HTTP 代理，直连本机 127.0.0.1
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()
            resp_headers = dict(resp.headers.items())
            if "application/json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8")), resp_headers
            return resp.status, raw, resp_headers
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            parsed = {"ok": False, "error": f"http_{exc.code}", "detail": raw.decode("utf-8", errors="replace")}
        return exc.code, parsed, dict(exc.headers.items())
    except urllib.error.URLError as exc:
        return 0, {"ok": False, "error": "connection_failed", "detail": str(exc.reason)}, {}


def _print_json(data: Any) -> None:
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _parse_scalar(raw: str) -> Any:
    lower = raw.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower == "null" or lower == "none":
        return None
    try:
        return json.loads(raw)
    except Exception:
        return raw


def _launch_detached(exe_path: Path, extra_args: list[str]) -> int:
    if not exe_path.exists():
        raise FileNotFoundError(f"AALC executable not found: {exe_path}")

    cmd = [str(exe_path), *extra_args]
    cwd = str(exe_path.parent)
    if os.name == "nt":
        detached = 0x00000008  # DETACHED_PROCESS
        new_group = 0x00000200  # CREATE_NEW_PROCESS_GROUP
        breakaway = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=detached | new_group | breakaway,
                close_fds=True,
            )
        except OSError:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=detached | new_group,
                close_fds=True,
            )
        return proc.pid

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return proc.pid


def _wait_health(host: str, port: int, timeout: float) -> tuple[int, Any]:
    deadline = time.monotonic() + timeout
    last_payload: Any = {"ok": False, "error": "timeout_waiting_for_health"}
    while time.monotonic() < deadline:
        code, payload, _ = _api_request(host, port, "GET", "/health", timeout=2.0)
        if code == 200 and isinstance(payload, dict) and payload.get("ok"):
            return code, payload
        last_payload = payload
        time.sleep(0.4)
    return 0, last_payload


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(synchronize, False, int(pid))
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _wait_down(host: str, port: int, timeout: float, pid: int | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code, _, _ = _api_request(host, port, "GET", "/health", timeout=1.0)
        if code == 0 and (pid is None or not _is_pid_alive(pid)):
            return True
        time.sleep(0.25)
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aalc-ctl", description="AALC 本机控制 CLI")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"控制面地址（默认 {DEFAULT_HOST}）")
    parser.add_argument("--port", type=int, default=_default_port(), help=f"控制面端口（默认 {DEFAULT_PORT}）")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="检查 AALC 控制面存活与进程信息")

    p_status = sub.add_parser("status", help="查看当前运行状态、勾选任务与最新日志")
    p_status.add_argument("--logs", type=int, default=10, help="附带最近日志条数（默认 10）")

    p_start = sub.add_parser("start", help="启动勾选任务（支持本次临时覆盖任务开关）")
    p_start.add_argument("--mirror", action="store_true", help="勾选镜牢")
    p_start.add_argument("--no-mirror", action="store_true", help="取消镜牢")
    p_start.add_argument("--daily", action="store_true", help="勾选日常本")
    p_start.add_argument("--no-daily", action="store_true", help="取消日常本")
    p_start.add_argument("--reward", action="store_true", help="勾选领奖")
    p_start.add_argument("--no-reward", action="store_true", help="取消领奖")
    p_start.add_argument("--enkephalin", action="store_true", help="勾选买体力")
    p_start.add_argument("--no-enkephalin", action="store_true", help="取消买体力")
    p_start.add_argument("--hard", action="store_true", help="切换困难镜牢")
    p_start.add_argument("--normal", action="store_true", help="切换普通镜牢")
    p_start.add_argument("--count", type=int, default=None, help="覆盖镜牢次数（0 为无限）")

    sub.add_parser("stop", help="安全停止正在运行的任务")
    p_stop_after = sub.add_parser("stop-after-current", help="预约在当前镜牢打完结算后自动停止（支持 --cancel 撤销）")
    p_stop_after.add_argument("--cancel", action="store_true", help="撤销已预约的本把后停止")
    sub.add_parser("pause", help="暂停当前运行中的任务（幂等）")
    sub.add_parser("resume", help="恢复暂停中的任务（幂等）")

    p_logs = sub.add_parser("logs", help="查看 debugLog.log 尾行")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="行数（1..500，默认 50）")
    p_logs.add_argument("--filter", default="", help="只保留包含该子串的日志行")
    p_logs.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    p_shot = sub.add_parser("screenshot", help="获取当前游戏截图并保存为 PNG")
    p_shot.add_argument("-o", "--out", required=True, help="输出 PNG 文件路径")
    p_shot.add_argument("--fresh", action="store_true", help="强制重新截一帧而非读取缓存帧")
    p_shot.add_argument("--gray", action="store_true", help="以灰度模式截图")

    p_cfg = sub.add_parser("config", help="读写 AALC 配置项")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)
    p_cfg_get = cfg_sub.add_parser("get", help="读取指定配置项（留空返回常用摘要）")
    p_cfg_get.add_argument("keys", nargs="*", help="配置键名列表")
    p_cfg_set = cfg_sub.add_parser("set", help="设置配置项（key=value，自动解析 bool/int/json）")
    p_cfg_set.add_argument("items", nargs="+", help="键值对，例如 set_mirror_count=2 hard_mirror=false")
    p_cfg_set.add_argument("--force", action="store_true", help="允许任务运行中强制修改")

    p_launch = sub.add_parser("launch", help="后台脱离会话拉起 AALC.exe")
    p_launch.add_argument("--exe", default=str(_default_exe_path()), help="AALC.exe 路径")
    p_launch.add_argument("--admin", action="store_true", help="传 --admin 请求 UAC 提权")
    p_launch.add_argument("--no-admin", action="store_true", help="传 --no-admin 强制普通权限")
    p_launch.add_argument("--wait", action="store_true", help="等待控制面 /health 就绪")
    p_launch.add_argument("--timeout", type=float, default=30.0, help="等待就绪超时秒数（默认 30）")

    p_quit = sub.add_parser("quit", help="优雅退出 AALC")
    p_quit.add_argument("--keep-running", action="store_true", help="若任务仍在运行则拒绝退出")
    p_quit.add_argument("--wait", action="store_true", help="等待进程与控制端口彻底退出")
    p_quit.add_argument("--timeout", type=float, default=15.0, help="等待退出超时秒数（默认 15）")

    p_restart = sub.add_parser("restart", help="优雅重启 AALC（未运行时直接拉起）")
    p_restart.add_argument("--exe", default=str(_default_exe_path()), help="AALC.exe 路径")
    p_restart.add_argument("--admin", action="store_true", help="传 --admin")
    p_restart.add_argument("--no-admin", action="store_true", help="传 --no-admin")
    p_restart.add_argument("--timeout", type=float, default=30.0, help="等待就绪超时秒数（默认 30）")

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    host, port = args.host, args.port

    if args.command == "health":
        code, payload, _ = _api_request(host, port, "GET", "/health", timeout=3.0)
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command == "status":
        code, payload, _ = _api_request(host, port, "GET", "/status", query={"logs": str(args.logs)})
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command == "start":
        body: dict[str, Any] = {}
        tasks: dict[str, bool] = {}
        if args.mirror:
            tasks["mirror"] = True
        elif args.no_mirror:
            tasks["mirror"] = False
        if args.daily:
            tasks["daily_task"] = True
        elif args.no_daily:
            tasks["daily_task"] = False
        if args.reward:
            tasks["get_reward"] = True
        elif args.no_reward:
            tasks["get_reward"] = False
        if args.enkephalin:
            tasks["buy_enkephalin"] = True
        elif args.no_enkephalin:
            tasks["buy_enkephalin"] = False
        if tasks:
            body["tasks"] = tasks
        if args.hard:
            body["hard_mirror"] = True
        elif args.normal:
            body["hard_mirror"] = False
        if args.count is not None:
            body["set_mirror_count"] = args.count
        code, payload, _ = _api_request(host, port, "POST", "/start", body=body)
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command in ("stop", "pause", "resume"):
        code, payload, _ = _api_request(host, port, "POST", f"/{args.command}", body={})
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command == "stop-after-current":
        code, payload, _ = _api_request(
            host,
            port,
            "POST",
            "/stop-after-current",
            body={"cancel": bool(args.cancel)},
        )
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command == "logs":
        code, payload, _ = _api_request(
            host,
            port,
            "GET",
            "/logs",
            query={"lines": str(args.lines), "filter": args.filter},
        )
        if args.json or code != 200:
            _print_json(payload)
        else:
            for line in payload.get("lines", []):
                sys.stdout.write(line + "\n")
        return 0 if code == 200 else 1

    if args.command == "screenshot":
        out_path = str(Path(args.out).expanduser().resolve())
        code, payload, _ = _api_request(
            host,
            port,
            "GET",
            "/screenshot",
            query={
                "out": out_path,
                "fresh": "1" if args.fresh else "0",
                "gray": "1" if args.gray else "0",
            },
        )
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command == "config":
        if args.config_action == "get":
            query = {"keys": ",".join(args.keys)} if args.keys else None
            code, payload, _ = _api_request(host, port, "GET", "/config", query=query)
            _print_json(payload)
            return 0 if code == 200 else 1
        values: dict[str, Any] = {}
        for item in args.items:
            if "=" not in item:
                _print_json({"ok": False, "error": f"invalid_assignment: {item}"})
                return 2
            k, raw_v = item.split("=", 1)
            values[k.strip()] = _parse_scalar(raw_v.strip())
        code, payload, _ = _api_request(
            host,
            port,
            "POST",
            "/config",
            body={"values": values, "force": bool(args.force)},
        )
        _print_json(payload)
        return 0 if code == 200 else 1

    if args.command == "launch":
        code, health, _ = _api_request(host, port, "GET", "/health", timeout=1.5)
        if code == 200 and isinstance(health, dict) and health.get("ok"):
            _print_json({"ok": True, "already_running": True, "health": health})
            return 0
        extra: list[str] = []
        if args.admin:
            extra.append("--admin")
        if args.no_admin:
            extra.append("--no-admin")
        if port != DEFAULT_PORT:
            extra.extend(["--control-port", str(port)])
        try:
            pid = _launch_detached(Path(args.exe), extra)
        except Exception as exc:
            _print_json({"ok": False, "error": str(exc)})
            return 1
        if args.wait:
            hcode, hpayload = _wait_health(host, port, args.timeout)
            _print_json({"ok": hcode == 200, "launched_pid": pid, "health": hpayload})
            return 0 if hcode == 200 else 1
        _print_json({"ok": True, "launched_pid": pid})
        return 0

    if args.command == "quit":
        code, payload, _ = _api_request(
            host,
            port,
            "POST",
            "/quit",
            body={"stop_running": not args.keep_running},
        )
        if code != 200:
            _print_json(payload)
            return 1
        if args.wait:
            exited = _wait_down(host, port, args.timeout, pid=payload.get("pid") if isinstance(payload, dict) else None)
            payload["exited"] = exited
            _print_json(payload)
            return 0 if exited else 1
        _print_json(payload)
        return 0

    if args.command == "restart":
        code, hdata, _ = _api_request(host, port, "GET", "/health", timeout=1.5)
        if code == 200:
            qcode, qpayload, _ = _api_request(host, port, "POST", "/quit", body={"stop_running": True})
            if qcode != 200:
                _print_json(qpayload)
                return 1
            old_pid = qpayload.get("pid") if isinstance(qpayload, dict) else None
            if old_pid is None and isinstance(hdata, dict):
                old_pid = hdata.get("pid")
            if not _wait_down(host, port, 15.0, pid=old_pid):
                _print_json({"ok": False, "error": "timeout_waiting_for_previous_instance_exit"})
                return 1
            time.sleep(0.3)
        extra = []
        if args.admin:
            extra.append("--admin")
        if args.no_admin:
            extra.append("--no-admin")
        if port != DEFAULT_PORT:
            extra.extend(["--control-port", str(port)])
        try:
            pid = _launch_detached(Path(args.exe), extra)
        except Exception as exc:
            _print_json({"ok": False, "error": str(exc)})
            return 1
        hcode, hpayload = _wait_health(host, port, args.timeout)
        _print_json({"ok": hcode == 200, "restarted": True, "launched_pid": pid, "health": hpayload})
        return 0 if hcode == 200 else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
