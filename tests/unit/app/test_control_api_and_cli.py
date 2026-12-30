from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app import control_api
from app.control_api import (
    DEFAULT_CONTROL_PORT,
    ControlApiServer,
    ControlService,
    extract_control_cli_options,
    should_require_admin,
)


def _load_aalc_ctl():
    ctl_path = Path(__file__).resolve().parents[3] / "scripts" / "aalc_ctl.py"
    spec = importlib.util.spec_from_file_location("aalc_ctl_module", ctl_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


aalc_ctl = _load_aalc_ctl()


class _FakeCheckbox:
    def __init__(self, key: str, store: dict) -> None:
        self._key = key
        self._store = store

    def set_check_true(self) -> None:
        self._store[self._key] = True

    def set_check_false(self) -> None:
        self._store[self._key] = False


class _FakeScript:
    def __init__(self, running: bool = False) -> None:
        self._running = running

    def isRunning(self) -> bool:
        return self._running


class _FakeButton:
    def __init__(self) -> None:
        self._text = "Link Start!"

    def get_text(self) -> str:
        return self._text


class _FakeCfg:
    def __init__(self) -> None:
        self.values = {
            "simulator": True,
            "simulator_type": 0,
            "simulator_host": "127.0.0.1",
            "simulator_port": 16384,
            "daily_task": False,
            "get_reward": False,
            "buy_enkephalin": False,
            "mirror": True,
            "hard_mirror": False,
            "auto_hard_mirror": True,
            "hard_mirror_chance": 0,
            "set_mirror_count": 0,
            "select_team_by_order": True,
            "teams_order": [2, 3, 4],
            "teams_active_queue": [2, 3, 4],
            "teams_be_select_num": 3,
            "mouse_down_duration": 0.1,
            "set_win_size": 1080,
            "mirrorchyan_cdk": "SECRET-CDK-1234",
        }
        self.flushed = 0
        self.config = SimpleNamespace(__class__=SimpleNamespace(model_fields=set(self.values.keys())))

    def get_value(self, key: str, default=None):
        return self.values.get(key, default)

    def set_value(self, key: str, value) -> None:
        self.values[key] = value

    def flush(self) -> None:
        self.flushed += 1


def _make_fake_env(monkeypatch, tmp_path: Path):
    fake_cfg = _FakeCfg()
    monkeypatch.setattr(control_api, "cfg", fake_cfg)

    pause_state = {"paused": False}
    fake_auto = SimpleNamespace(
        screenshot=Image.fromarray(np.full((120, 160, 3), 180, dtype=np.uint8)),
        check_pause=lambda: pause_state["paused"],
        set_pause=lambda: pause_state.__setitem__("paused", not pause_state["paused"]),
        take_screenshot=lambda gray=True: Image.fromarray(
            np.full((120, 160), 90, dtype=np.uint8) if gray else np.full((120, 160, 3), 90, dtype=np.uint8)
        ),
    )
    monkeypatch.setattr(control_api, "auto", fake_auto)

    left = SimpleNamespace(
        my_script=None,
        link_start_button=_FakeButton(),
        daily_task=SimpleNamespace(box=_FakeCheckbox("daily_task", fake_cfg.values)),
        get_reward=SimpleNamespace(box=_FakeCheckbox("get_reward", fake_cfg.values)),
        buy_enkephalin=SimpleNamespace(box=_FakeCheckbox("buy_enkephalin", fake_cfg.values)),
        mirror=SimpleNamespace(box=_FakeCheckbox("mirror", fake_cfg.values)),
    )

    def start_tasks_from_command() -> None:
        left.my_script = _FakeScript(running=True)
        left.link_start_button._text = "S t o p !"

    def start_and_stop_tasks() -> None:
        if left.my_script and left.my_script.isRunning():
            left.my_script._running = False
            left.link_start_button._text = "Link Start!"
            pause_state["paused"] = False
        else:
            start_tasks_from_command()

    def pause_or_resume_tasks() -> None:
        pause_state["paused"] = not pause_state["paused"]

    left.start_tasks_from_command = start_tasks_from_command
    left.start_and_stop_tasks = start_and_stop_tasks
    left.pause_or_resume_tasks = pause_or_resume_tasks

    closed = {"count": 0}
    ui = SimpleNamespace(
        farming_interface=SimpleNamespace(interface_left=left),
        tools_interface=SimpleNamespace(tools={}),
        _pending_start_commands=[],
        isVisible=lambda: True,
        close=lambda: closed.__setitem__("count", closed["count"] + 1),
    )

    log_path = tmp_path / "debugLog.log"
    log_path.write_text(
        "2026-12-29 22:00:01 | INFO | 镜牢第1层开始\n"
        "2026-12-29 22:01:02 | DEBUG | 普通刷新变化检测: mean_diff=2.73\n"
        "2026-12-29 22:02:03 | INFO | 商店购买完成\n",
        encoding="utf-8",
    )

    quit_callbacks: list = []
    service = ControlService(
        ui,
        port=0,
        log_path=log_path,
        dispatch_fn=lambda fn: fn(),
        quit_scheduler=lambda _ms, cb: quit_callbacks.append(cb),
    )
    server = ControlApiServer(service, host="127.0.0.1", port=0)
    port = server.start()
    return server, port, fake_cfg, left, pause_state, quit_callbacks, closed


def test_should_require_admin_policy() -> None:
    assert should_require_admin([], is_simulator=True) is False
    assert should_require_admin([], is_simulator=False) is True
    assert should_require_admin(["--admin"], is_simulator=True) is True
    assert should_require_admin(["--no-admin"], is_simulator=False) is False
    assert should_require_admin(["--admin", "--no-admin"], is_simulator=False) is False


def test_extract_control_cli_options() -> None:
    cleaned, port = extract_control_cli_options(["start", "--exit", "5", "--no-admin", "--control-port", "63000"], env={})
    assert cleaned == ["start", "--exit", "5"]
    assert port == 63000

    cleaned2, port2 = extract_control_cli_options(["--control-port=0", "start"], env={})
    assert cleaned2 == ["start"]
    assert port2 is None

    cleaned3, port3 = extract_control_cli_options(["start"], env={"AALC_CONTROL_API": "0"})
    assert cleaned3 == ["start"]
    assert port3 is None

    cleaned4, port4 = extract_control_cli_options(["--admin"], env={"AALC_CONTROL_PORT": "62555"})
    assert cleaned4 == []
    assert port4 == 62555

    cleaned5, port5 = extract_control_cli_options([], env={})
    assert cleaned5 == []
    assert port5 == DEFAULT_CONTROL_PORT


def test_control_api_end_to_end_lifecycle_and_cli(monkeypatch, tmp_path: Path, capsys) -> None:
    server, port, fake_cfg, _left, _pause, quit_callbacks, _closed = _make_fake_env(monkeypatch, tmp_path)
    try:
        # 1. health & status
        assert aalc_ctl.main(["--port", str(port), "health"]) == 0
        health_out = json.loads(capsys.readouterr().out)
        assert health_out["ok"] is True
        assert health_out["port"] == port

        assert aalc_ctl.main(["--port", str(port), "status", "--logs", "2"]) == 0
        status_out = json.loads(capsys.readouterr().out)
        assert status_out["running"] is False
        assert status_out["paused"] is False
        assert len(status_out["recent_logs"]) == 2

        # 2. start (with overrides) & conflict when already running
        assert aalc_ctl.main(["--port", str(port), "start", "--mirror", "--no-daily", "--hard", "--count", "2"]) == 0
        start_out = json.loads(capsys.readouterr().out)
        assert start_out["started"] is True
        assert fake_cfg.values["hard_mirror"] is True
        assert fake_cfg.values["set_mirror_count"] == 2

        assert aalc_ctl.main(["--port", str(port), "start"]) == 1
        dup_out = json.loads(capsys.readouterr().out)
        assert dup_out["error"] == "already_running"

        # 3. pause & resume idempotency
        assert aalc_ctl.main(["--port", str(port), "pause"]) == 0
        assert json.loads(capsys.readouterr().out) == {"ok": True, "paused": True, "changed": True}
        assert aalc_ctl.main(["--port", str(port), "pause"]) == 0
        assert json.loads(capsys.readouterr().out) == {"ok": True, "paused": True, "changed": False}
        assert aalc_ctl.main(["--port", str(port), "resume"]) == 0
        assert json.loads(capsys.readouterr().out) == {"ok": True, "paused": False, "changed": True}

        # 3.5 stop-after-current arm / status / cancel
        assert aalc_ctl.main(["--port", str(port), "stop-after-current"]) == 0
        sac_on = json.loads(capsys.readouterr().out)
        assert sac_on["ok"] is True and sac_on["stop_after_current"] is True and sac_on["changed"] is True
        assert aalc_ctl.main(["--port", str(port), "status", "--logs", "0"]) == 0
        assert json.loads(capsys.readouterr().out)["stop_after_current"] is True
        assert aalc_ctl.main(["--port", str(port), "stop-after-current", "--cancel"]) == 0
        sac_off = json.loads(capsys.readouterr().out)
        assert sac_off["ok"] is True and sac_off["stop_after_current"] is False and sac_off["changed"] is True

        # 4. config get masks sensitive CDK; config set rejects while running unless --force
        assert aalc_ctl.main(["--port", str(port), "config", "get", "mirror", "mirrorchyan_cdk"]) == 0
        cfg_out = json.loads(capsys.readouterr().out)
        assert cfg_out["values"]["mirror"] is True
        assert cfg_out["values"]["mirrorchyan_cdk"] == "***"

        assert aalc_ctl.main(["--port", str(port), "config", "set", "set_mirror_count=5"]) == 1
        assert json.loads(capsys.readouterr().out)["error"] == "task_running_use_force_or_stop_first"

        # 5. logs & screenshot
        assert aalc_ctl.main(["--port", str(port), "logs", "-n", "10", "--filter", "刷新"]) == 0
        logs_text = capsys.readouterr().out
        assert "普通刷新变化检测" in logs_text

        shot_file = tmp_path / "shot.png"
        assert aalc_ctl.main(["--port", str(port), "screenshot", "-o", str(shot_file)]) == 0
        shot_out = json.loads(capsys.readouterr().out)
        assert shot_out["ok"] is True
        assert shot_out["width"] == 160 and shot_out["height"] == 120
        assert shot_file.exists()

        # 6. stop & idempotent stop & config set after stop
        assert aalc_ctl.main(["--port", str(port), "stop"]) == 0
        assert json.loads(capsys.readouterr().out)["stopped"] is True
        assert aalc_ctl.main(["--port", str(port), "stop"]) == 0
        assert json.loads(capsys.readouterr().out)["already_stopped"] is True

        assert aalc_ctl.main(["--port", str(port), "config", "set", "set_mirror_count=0", "hard_mirror=false"]) == 0
        updated = json.loads(capsys.readouterr().out)["updated"]
        assert updated["set_mirror_count"] == 0
        assert updated["hard_mirror"] is False

        # 7. quit schedules clean close
        assert aalc_ctl.main(["--port", str(port), "quit"]) == 0
        quit_out = json.loads(capsys.readouterr().out)
        assert quit_out["quitting"] is True
        assert len(quit_callbacks) == 1
    finally:
        server.stop()


def test_qt_main_thread_dispatcher_executes_on_gui_thread() -> None:
    """验证 HTTP 后台线程通过 _QtMainThreadDispatcher 派发的回调确实在 Qt 主线程执行。"""
    import os
    import threading

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    main_tid = threading.get_ident()
    dispatcher = control_api._QtMainThreadDispatcher()

    observed: dict = {}

    def worker() -> None:
        code, payload = dispatcher.dispatch(
            lambda: (200, {"tid": threading.get_ident(), "is_main": threading.get_ident() == main_tid}),
            timeout=5.0,
        )
        observed["code"] = code
        observed["payload"] = payload

    t = threading.Thread(target=worker)
    t.start()
    while t.is_alive():
        QCoreApplication.processEvents()
        t.join(timeout=0.02)

    assert observed["code"] == 200
    assert observed["payload"]["is_main"] is True
    assert observed["payload"]["tid"] == main_tid
    assert app is not None
