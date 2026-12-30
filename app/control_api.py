from __future__ import annotations

import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication, QWidget

from module.automation import auto
from module.config import cfg
from module.logger import log
from tasks.base import script_task_scheme

DEFAULT_CONTROL_HOST = "127.0.0.1"
DEFAULT_CONTROL_PORT = 62334
_TASK_CHECKBOX_KEYS = ("daily_task", "get_reward", "buy_enkephalin", "mirror")
_SENSITIVE_CONFIG_KEYS = frozenset({"mirrorchyan_cdk"})
_DEFAULT_CONFIG_SUMMARY_KEYS = (
    "simulator",
    "simulator_type",
    "simulator_host",
    "simulator_port",
    "daily_task",
    "get_reward",
    "buy_enkephalin",
    "mirror",
    "hard_mirror",
    "auto_hard_mirror",
    "hard_mirror_chance",
    "set_mirror_count",
    "select_team_by_order",
    "teams_order",
    "teams_active_queue",
    "teams_be_select_num",
    "mouse_down_duration",
    "set_win_size",
)


def should_require_admin(argv: list[str], is_simulator: bool) -> bool:
    """根据启动参数与运行模式决定是否需要申请 UAC 管理员权限。

    - 显式 `--no-admin`：始终以当前普通权限运行
    - 显式 `--admin`：强制申请管理员权限
    - 默认：模拟器模式免提权，桌面模式保留原提权行为
    """
    if "--no-admin" in argv:
        return False
    if "--admin" in argv:
        return True
    return not bool(is_simulator)


def extract_control_cli_options(
    argv: list[str],
    env: dict[str, str] | None = None,
) -> tuple[list[str], int | None]:
    """剥离本机控制面/权限相关参数，返回 (透传给主窗的 argv, 控制 API 端口或 None)。

    当 `--control-port 0` 或环境变量 `AALC_CONTROL_API=0` 时返回 None 表示关闭控制 API。
    """
    environ = os.environ if env is None else env
    cleaned: list[str] = []
    port: int | None = DEFAULT_CONTROL_PORT

    enabled_flag = str(environ.get("AALC_CONTROL_API", "1")).strip().lower()
    if enabled_flag in ("0", "false", "off", "no"):
        port = None
    elif "AALC_CONTROL_PORT" in environ and str(environ["AALC_CONTROL_PORT"]).strip():
        try:
            env_port = int(str(environ["AALC_CONTROL_PORT"]).strip())
            port = None if env_port <= 0 else env_port
        except ValueError:
            port = DEFAULT_CONTROL_PORT

    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg in ("--admin", "--no-admin"):
            idx += 1
            continue
        if arg == "--no-control-api":
            port = None
            idx += 1
            continue
        if arg == "--control-port" and idx + 1 < len(argv):
            try:
                cli_port = int(argv[idx + 1])
                port = None if cli_port <= 0 else cli_port
            except ValueError:
                pass
            idx += 2
            continue
        if arg.startswith("--control-port="):
            try:
                cli_port = int(arg.split("=", 1)[1])
                port = None if cli_port <= 0 else cli_port
            except ValueError:
                pass
            idx += 1
            continue
        cleaned.append(arg)
        idx += 1

    return cleaned, port


def _tail_log_lines(log_path: Path, lines: int = 50, text_filter: str = "") -> list[str]:
    """高效读取日志末尾若干行，避免一次性加载超大日志文件。"""
    limit = max(1, min(int(lines), 500))
    if not log_path.exists():
        return []
    try:
        file_size = log_path.stat().st_size
        read_size = min(file_size, max(65536, limit * 512))
        with log_path.open("rb") as fp:
            if file_size > read_size:
                fp.seek(file_size - read_size)
            raw = fp.read()
        content = raw.decode("utf-8", errors="replace")
        all_lines = content.splitlines()
        if file_size > read_size and all_lines:
            all_lines = all_lines[1:]
        if text_filter:
            all_lines = [line for line in all_lines if text_filter in line]
        return all_lines[-limit:]
    except Exception as exc:
        log.debug(f"读取日志尾行失败: {exc}")
        return []


def _is_admin_process() -> bool:
    try:
        import pyuac

        return bool(pyuac.isUserAdmin())
    except Exception:
        return False


def _serialize_config_value(key: str, value: Any) -> Any:
    if key in _SENSITIVE_CONFIG_KEYS:
        return "***" if value else ""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_config_value("", item) for item in value]
    if isinstance(value, dict):
        return {str(k): _serialize_config_value(str(k), v) for k, v in value.items()}
    return str(value)


@dataclass
class _DispatchRequest:
    fn: Callable[[], tuple[int, Any]]
    event: threading.Event = field(default_factory=threading.Event)
    status_code: int = 200
    payload: Any = None
    error: Exception | None = None


class _QtMainThreadDispatcher(QObject):
    """通过 Qt 队列信号把后台 HTTP 请求安全派发到主线程执行。"""

    request_received = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.request_received.connect(self._execute)

    def _execute(self, req: _DispatchRequest) -> None:
        try:
            req.status_code, req.payload = req.fn()
        except Exception as exc:
            req.error = exc
        finally:
            req.event.set()

    def dispatch(self, fn: Callable[[], tuple[int, Any]], timeout: float = 10.0) -> tuple[int, Any]:
        req = _DispatchRequest(fn=fn)
        self.request_received.emit(req)
        if not req.event.wait(timeout=timeout):
            return HTTPStatus.GATEWAY_TIMEOUT, {"ok": False, "error": "main_thread_timeout"}
        if req.error is not None:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(req.error)}
        return req.status_code, req.payload


class ControlService:
    """封装 AALC 主窗与运行态控制逻辑，独立于 HTTP 传输层便于单元测试。"""

    def __init__(
        self,
        ui: Any,
        *,
        port: int = DEFAULT_CONTROL_PORT,
        log_path: Path | None = None,
        dispatch_fn: Callable[[Callable[[], tuple[int, Any]]], tuple[int, Any]] | None = None,
        quit_scheduler: Callable[[int, Callable[[], None]], None] | None = None,
    ) -> None:
        self.ui = ui
        self.port = port
        self.started_at = time.monotonic()
        self.log_path = log_path or (Path.cwd() / "logs" / "debugLog.log")
        self._dispatch = dispatch_fn or (lambda fn: fn())
        self._schedule_quit = quit_scheduler or (lambda ms, cb: QTimer.singleShot(ms, cb))

    def _farming_left(self) -> Any:
        return self.ui.farming_interface.interface_left

    def _is_running(self) -> bool:
        script = getattr(self._farming_left(), "my_script", None)
        return script is not None and bool(script.isRunning())

    def _is_paused(self) -> bool:
        try:
            return bool(auto.check_pause())
        except Exception:
            return False

    def _set_task_checkbox(self, key: str, checked: bool) -> None:
        widget = getattr(self._farming_left(), key, None)
        if widget is not None and hasattr(widget, "box"):
            if checked:
                widget.box.set_check_true()
            else:
                widget.box.set_check_false()
        else:
            cfg.set_value(key, bool(checked))

    def health(self) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, {
            "ok": True,
            "pid": os.getpid(),
            "port": self.port,
            "admin": _is_admin_process(),
            "uptime_sec": round(time.monotonic() - self.started_at, 2),
            "cwd": os.getcwd(),
        }

    def logs(self, *, lines: int = 50, text_filter: str = "") -> tuple[int, dict[str, Any]]:
        entries = _tail_log_lines(self.log_path, lines=lines, text_filter=text_filter)
        return HTTPStatus.OK, {
            "ok": True,
            "path": str(self.log_path),
            "count": len(entries),
            "lines": entries,
        }

    def status(self, *, log_lines: int = 10) -> tuple[int, dict[str, Any]]:
        def _collect() -> tuple[int, dict[str, Any]]:
            left = self._farming_left()
            running = self._is_running()
            paused = self._is_paused() if running else False
            button_text = ""
            if hasattr(left, "link_start_button") and hasattr(left.link_start_button, "get_text"):
                button_text = str(left.link_start_button.get_text())
            pending = len(getattr(self.ui, "_pending_start_commands", []) or [])
            recent = _tail_log_lines(self.log_path, lines=log_lines) if log_lines > 0 else []
            return HTTPStatus.OK, {
                "ok": True,
                "pid": os.getpid(),
                "port": self.port,
                "admin": _is_admin_process(),
                "uptime_sec": round(time.monotonic() - self.started_at, 2),
                "running": running,
                "paused": paused,
                "stop_after_current": script_task_scheme.is_stop_after_current_requested() if running else False,
                "button_text": button_text,
                "pending_commands": pending,
                "simulator": bool(cfg.get_value("simulator", False)),
                "simulator_type": cfg.get_value("simulator_type", 0),
                "simulator_host": cfg.get_value("simulator_host", ""),
                "simulator_port": cfg.get_value("simulator_port", 0),
                "tasks": {
                    "daily_task": bool(cfg.get_value("daily_task", False)),
                    "get_reward": bool(cfg.get_value("get_reward", False)),
                    "buy_enkephalin": bool(cfg.get_value("buy_enkephalin", False)),
                    "mirror": bool(cfg.get_value("mirror", False)),
                    "hard_mirror": bool(cfg.get_value("hard_mirror", False)),
                    "auto_hard_mirror": bool(cfg.get_value("auto_hard_mirror", False)),
                    "hard_mirror_chance": cfg.get_value("hard_mirror_chance", 0),
                    "set_mirror_count": cfg.get_value("set_mirror_count", 0),
                },
                "teams": {
                    "select_team_by_order": bool(cfg.get_value("select_team_by_order", False)),
                    "teams_order": _serialize_config_value("teams_order", cfg.get_value("teams_order", [])),
                    "teams_active_queue": _serialize_config_value(
                        "teams_active_queue", cfg.get_value("teams_active_queue", [])
                    ),
                    "teams_be_select_num": cfg.get_value("teams_be_select_num", 0),
                },
                "recent_logs": recent,
            }

        return self._dispatch(_collect)

    def start(self, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        payload = body or {}

        def _do_start() -> tuple[int, dict[str, Any]]:
            if self._is_running():
                return HTTPStatus.CONFLICT, {
                    "ok": False,
                    "error": "already_running",
                    "running": True,
                }
            task_overrides = payload.get("tasks")
            if isinstance(task_overrides, dict):
                for key in _TASK_CHECKBOX_KEYS:
                    if key in task_overrides:
                        self._set_task_checkbox(key, bool(task_overrides[key]))
            if "hard_mirror" in payload:
                cfg.set_value("hard_mirror", bool(payload["hard_mirror"]))
            if "set_mirror_count" in payload:
                cfg.set_value("set_mirror_count", int(payload["set_mirror_count"]))
            if task_overrides or "hard_mirror" in payload or "set_mirror_count" in payload:
                cfg.flush()

            left = self._farming_left()
            left.start_tasks_from_command()
            running = self._is_running()
            if not running:
                return HTTPStatus.BAD_REQUEST, {
                    "ok": False,
                    "error": "start_rejected_check_settings",
                    "running": False,
                }
            return HTTPStatus.OK, {"ok": True, "started": True, "running": True}

        return self._dispatch(_do_start)

    def stop(self) -> tuple[int, dict[str, Any]]:
        def _do_stop() -> tuple[int, dict[str, Any]]:
            left = self._farming_left()
            running = self._is_running()
            button_text = ""
            if hasattr(left, "link_start_button") and hasattr(left.link_start_button, "get_text"):
                button_text = str(left.link_start_button.get_text())
            if not running and button_text == "Link Start!":
                script_task_scheme.cancel_stop_after_current()
                return HTTPStatus.OK, {
                    "ok": True,
                    "stopped": False,
                    "already_stopped": True,
                    "running": False,
                }
            script_task_scheme.cancel_stop_after_current()
            left.start_and_stop_tasks()
            return HTTPStatus.OK, {
                "ok": True,
                "stopped": True,
                "already_stopped": False,
                "running": self._is_running(),
            }

        return self._dispatch(_do_stop)

    def stop_after_current(self, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        payload = body or {}
        cancel = bool(payload.get("cancel", False))

        def _do_toggle() -> tuple[int, dict[str, Any]]:
            running = self._is_running()
            if cancel:
                changed = script_task_scheme.cancel_stop_after_current()
                return HTTPStatus.OK, {
                    "ok": True,
                    "stop_after_current": False,
                    "changed": changed,
                    "running": running,
                }
            if not running:
                return HTTPStatus.CONFLICT, {
                    "ok": False,
                    "error": "not_running",
                    "stop_after_current": False,
                    "running": False,
                }
            changed = script_task_scheme.request_stop_after_current()
            return HTTPStatus.OK, {
                "ok": True,
                "stop_after_current": True,
                "changed": changed,
                "running": True,
            }

        return self._dispatch(_do_toggle)

    def pause(self) -> tuple[int, dict[str, Any]]:
        def _do_pause() -> tuple[int, dict[str, Any]]:
            if not self._is_running():
                return HTTPStatus.CONFLICT, {"ok": False, "error": "not_running", "running": False}
            if self._is_paused():
                return HTTPStatus.OK, {"ok": True, "paused": True, "changed": False}
            self._farming_left().pause_or_resume_tasks()
            return HTTPStatus.OK, {"ok": True, "paused": self._is_paused(), "changed": True}

        return self._dispatch(_do_pause)

    def resume(self) -> tuple[int, dict[str, Any]]:
        def _do_resume() -> tuple[int, dict[str, Any]]:
            if not self._is_running():
                return HTTPStatus.CONFLICT, {"ok": False, "error": "not_running", "running": False}
            if not self._is_paused():
                return HTTPStatus.OK, {"ok": True, "paused": False, "changed": False}
            self._farming_left().pause_or_resume_tasks()
            return HTTPStatus.OK, {"ok": True, "paused": self._is_paused(), "changed": True}

        return self._dispatch(_do_resume)

    def quit_app(self, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        payload = body or {}
        stop_running = bool(payload.get("stop_running", True))

        def _do_quit() -> tuple[int, dict[str, Any]]:
            if self._is_running():
                if not stop_running:
                    return HTTPStatus.CONFLICT, {
                        "ok": False,
                        "error": "task_running",
                        "running": True,
                    }
                self._farming_left().start_and_stop_tasks()

            # 清理可能挂起的附加工具，避免 closeEvent 弹出模态确认框阻塞退出
            tools_interface = getattr(self.ui, "tools_interface", None)
            tools = getattr(tools_interface, "tools", None)
            if isinstance(tools, dict) and tools:
                for tool in list(tools.values()):
                    widget_or_thread = getattr(tool, "w", None)
                    if isinstance(widget_or_thread, QWidget):
                        widget_or_thread.close()
                    elif isinstance(widget_or_thread, QThread):
                        widget_or_thread.terminate()
                tools.clear()

            cfg.flush()

            def _finish_quit() -> None:
                try:
                    if hasattr(self.ui, "isVisible") and not self.ui.isVisible() and hasattr(self.ui, "restore_window"):
                        self.ui.restore_window()
                    self.ui.close()
                finally:
                    app = QApplication.instance()
                    if app is not None:
                        app.quit()

            self._schedule_quit(150, _finish_quit)
            return HTTPStatus.OK, {"ok": True, "quitting": True, "pid": os.getpid()}

        return self._dispatch(_do_quit)

    def screenshot(
        self,
        *,
        out_path: str | None = None,
        fresh: bool = False,
        gray: bool = False,
    ) -> tuple[int, Any]:
        img = None
        if not fresh and getattr(auto, "screenshot", None) is not None:
            try:
                img = auto.screenshot.copy()
            except Exception:
                img = None
        if img is None:
            try:
                taken = auto.take_screenshot(gray=gray)
                if taken is not None:
                    img = taken.copy()
            except Exception as exc:
                return HTTPStatus.SERVICE_UNAVAILABLE, {
                    "ok": False,
                    "error": f"screenshot_failed: {exc}",
                }
        if img is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "no_screenshot_available"}

        width, height = img.size
        if out_path:
            target = Path(out_path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            img.save(target, format="PNG")
            return HTTPStatus.OK, {
                "ok": True,
                "path": str(target),
                "width": width,
                "height": height,
                "mode": img.mode,
                "fresh": bool(fresh),
            }

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return HTTPStatus.OK, ("image/png", buf.getvalue(), {"X-Image-Width": str(width), "X-Image-Height": str(height)})

    def get_config(self, keys: list[str] | None = None) -> tuple[int, dict[str, Any]]:
        selected = keys if keys else list(_DEFAULT_CONFIG_SUMMARY_KEYS)
        model_fields = getattr(cfg.config.__class__, "model_fields", {})
        data: dict[str, Any] = {}
        unknown: list[str] = []
        for key in selected:
            if model_fields and key not in model_fields:
                unknown.append(key)
                continue
            data[key] = _serialize_config_value(key, cfg.get_value(key))
        if unknown:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": "unknown_config_keys",
                "unknown": unknown,
            }
        return HTTPStatus.OK, {"ok": True, "values": data}

    def set_config(self, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        payload = body or {}
        values = payload.get("values")
        force = bool(payload.get("force", False))
        if not isinstance(values, dict) or not values:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "missing_values_dict"}

        def _do_set() -> tuple[int, dict[str, Any]]:
            if self._is_running() and not force:
                return HTTPStatus.CONFLICT, {
                    "ok": False,
                    "error": "task_running_use_force_or_stop_first",
                    "running": True,
                }
            model_fields = getattr(cfg.config.__class__, "model_fields", {})
            for key in values:
                if key in _SENSITIVE_CONFIG_KEYS:
                    return HTTPStatus.FORBIDDEN, {"ok": False, "error": f"forbidden_key: {key}"}
                if model_fields and key not in model_fields:
                    return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"unknown_config_key: {key}"}

            updated: dict[str, Any] = {}
            for key, val in values.items():
                if key in _TASK_CHECKBOX_KEYS:
                    self._set_task_checkbox(key, bool(val))
                else:
                    cfg.set_value(key, val)
                updated[key] = _serialize_config_value(key, cfg.get_value(key))
            cfg.flush()
            return HTTPStatus.OK, {"ok": True, "updated": updated}

        return self._dispatch(_do_set)


class ControlApiServer:
    """运行在后台守护线程中的 127.0.0.1 HTTP/JSON 控制服务器。"""

    def __init__(
        self,
        service: ControlService,
        *,
        host: str = DEFAULT_CONTROL_HOST,
        port: int = DEFAULT_CONTROL_PORT,
    ) -> None:
        self.service = service
        self.host = host
        self.port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        service = self.service

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                log.debug("ControlAPI " + (format % args))

            def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
                raw_len = self.headers.get("Content-Length", "0").strip()
                try:
                    length = int(raw_len) if raw_len else 0
                except ValueError:
                    return None, "invalid_content_length"
                if length <= 0:
                    return {}, None
                if length > 1024 * 1024:
                    return None, "payload_too_large"
                raw = self.rfile.read(length)
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    return None, f"invalid_json: {exc}"
                if not isinstance(parsed, dict):
                    return None, "json_body_must_be_object"
                return parsed, None

            def _send_result(self, status_code: int, payload: Any) -> None:
                if isinstance(payload, tuple) and len(payload) == 3 and isinstance(payload[1], (bytes, bytearray)):
                    content_type, raw_bytes, extra_headers = payload
                    self.send_response(int(status_code))
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(raw_bytes)))
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                    self.end_headers()
                    self.wfile.write(raw_bytes)
                    return

                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(int(status_code))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                route = parsed.path.rstrip("/") or "/"
                query = parse_qs(parsed.query)

                if route == "/health":
                    self._send_result(*service.health())
                elif route == "/status":
                    raw_logs = query.get("logs", ["10"])[0]
                    try:
                        log_lines = max(0, min(int(raw_logs), 200))
                    except ValueError:
                        log_lines = 10
                    self._send_result(*service.status(log_lines=log_lines))
                elif route == "/logs":
                    raw_lines = query.get("lines", ["50"])[0]
                    try:
                        line_count = int(raw_lines)
                    except ValueError:
                        line_count = 50
                    text_filter = query.get("filter", [""])[0]
                    self._send_result(*service.logs(lines=line_count, text_filter=text_filter))
                elif route == "/screenshot":
                    out_path = query.get("out", [None])[0]
                    fresh = query.get("fresh", ["0"])[0].lower() in ("1", "true", "yes")
                    gray = query.get("gray", ["0"])[0].lower() in ("1", "true", "yes")
                    self._send_result(*service.screenshot(out_path=out_path, fresh=fresh, gray=gray))
                elif route == "/config":
                    raw_keys = query.get("keys", [])
                    keys: list[str] = []
                    for item in raw_keys:
                        keys.extend(part.strip() for part in item.split(",") if part.strip())
                    self._send_result(*service.get_config(keys or None))
                else:
                    self._send_result(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown_route: {route}"})

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                route = parsed.path.rstrip("/") or "/"
                body, err = self._read_json_body()
                if err is not None:
                    self._send_result(HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})
                    return

                if route == "/start":
                    self._send_result(*service.start(body))
                elif route == "/stop":
                    self._send_result(*service.stop())
                elif route == "/stop-after-current":
                    self._send_result(*service.stop_after_current(body))
                elif route == "/pause":
                    self._send_result(*service.pause())
                elif route == "/resume":
                    self._send_result(*service.resume())
                elif route == "/quit":
                    self._send_result(*service.quit_app(body))
                elif route == "/config":
                    self._send_result(*service.set_config(body))
                else:
                    self._send_result(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown_route: {route}"})

        class _ReusableServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _ReusableServer((self.host, self.port), _Handler)
        actual_port = int(self._httpd.server_address[1])
        self.port = actual_port
        self.service.port = actual_port
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="AALC-ControlAPI",
            daemon=True,
        )
        self._thread.start()
        log.info(f"本机控制 API 已监听 http://{self.host}:{actual_port}")
        return actual_port

    def stop(self) -> None:
        httpd = self._httpd
        if httpd is not None:
            self._httpd = None
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception as exc:
                log.debug(f"关闭本机控制 API 异常: {exc}")


def start_control_api(ui: Any, *, port: int = DEFAULT_CONTROL_PORT) -> ControlApiServer | None:
    """在主窗初始化后挂载本机控制面；端口绑定失败时降级打日志而不影响主程序启动。"""
    try:
        dispatcher = _QtMainThreadDispatcher(parent=ui)
        ui._control_api_dispatcher = dispatcher
        service = ControlService(ui, port=port, dispatch_fn=dispatcher.dispatch)
        server = ControlApiServer(service, host=DEFAULT_CONTROL_HOST, port=port)
        server.start()
        ui._control_api_server = server
        return server
    except OSError as exc:
        log.warning(f"本机控制 API 端口 {port} 绑定失败，已降级跳过: {exc}")
        return None
    except Exception as exc:
        log.warning(f"启动本机控制 API 失败，已降级跳过: {exc}")
        return None
