from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app import farming_interface as farming_mod
from module.automation.input_handlers.simulator import mumu_control as mumu_mod
from module.config import TeamSetting
from tasks.mirror import get_floor as get_floor_mod
from tasks.mirror import mirror as mirror_mod
from tasks.mirror import search_road as search_road_mod


def _make_mirror(monkeypatch, *, floor: int = 0) -> mirror_mod.Mirror:
    """构造最小依赖的 Mirror 实例用于单元测试。"""
    monkeypatch.setattr(mirror_mod, "Shop", lambda setting: SimpleNamespace(in_shop=lambda f: None))
    setting = TeamSetting(team_number="2", team_system=4)
    instance = mirror_mod.Mirror(setting, team_num=1)
    instance.floor = floor
    instance.observe_bbox = (0, 0, 100, 100)
    return instance


# ---------------------------------------------------------------------------
# B7: Drive 页卡片折叠死循环自愈 & 循环上限保护
# ---------------------------------------------------------------------------


def test_b7_road_to_mir_recovers_from_collapsed_drive_ui(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "back_init_menu", lambda: (_ for _ in ()).throw(AssertionError("should recover")))
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 200, 100))

    m = _make_mirror(monkeypatch)
    state = {"ui_reset": False, "in_mirror_menu": False}
    clicks = []

    def fake_find(target, **kw):
        if target == "home/drive_assets.png":
            return (1485, 918)
        return None

    def fake_click(target, **kw):
        clicks.append(target)
        if target == "home/window_assets.png":
            state["ui_reset"] = True
            return True
        if target == "home/mirror_dungeons_assets.png" and state["ui_reset"]:
            state["in_mirror_menu"] = True
            return True
        if target == "mirror/road_to_mir/resume_assets.png" and state["in_mirror_menu"]:
            return True
        if target == "home/drive_assets.png":
            return True
        return False

    fake_auto = SimpleNamespace(
        model="clam",
        take_screenshot=lambda: Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        mouse_to_blank=lambda **kw: None,
        find_element=fake_find,
        click_element=fake_click,
        find_text_element=lambda *a, **kw: True,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    m.road_to_mir()
    assert clicks.count("home/window_assets.png") == 1
    assert "home/mirror_dungeons_assets.png" in clicks
    assert clicks[-1] == "mirror/road_to_mir/resume_assets.png"


def test_b7_road_to_mir_terminates_via_back_init_menu_if_drive_never_opens(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 200, 100))

    back_calls = []
    monkeypatch.setattr(mirror_mod, "back_init_menu", lambda: back_calls.append(1))

    m = _make_mirror(monkeypatch)
    iterations = {"n": 0}

    def fake_take():
        iterations["n"] += 1
        assert iterations["n"] <= 60, "road_to_mir entered an infinite loop"
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    fake_auto = SimpleNamespace(
        model="clam",
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        find_element=lambda target, **kw: (1485, 918) if target == "home/drive_assets.png" else None,
        click_element=lambda target, **kw: target in ("home/drive_assets.png", "home/window_assets.png"),
        find_text_element=lambda *a, **kw: True,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    m.road_to_mir()
    assert back_calls == [1]
    assert iterations["n"] <= 35


# ---------------------------------------------------------------------------
# B4: 道中连续未识别快速自愈（含 ESC 探测），同时正常偶发加载帧不误触发
# ---------------------------------------------------------------------------


def test_b4_road_stall_recovers_at_consecutive_threshold_with_esc_probe(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 100, 100))

    m = _make_mirror(monkeypatch, floor=5)
    m.STALL_NORMAL_THRESHOLD = 3
    m.STALL_ESC_PROBE_AT = 4
    m.STALL_AGGRESSIVE_THRESHOLD = 5
    m.STALL_RECOVER_THRESHOLD = 6

    state = {"frames": 0, "esc_pressed": 0, "recovered": False, "to_window_once": False, "claimed": False}
    models_seen = []

    def fake_back():
        state["recovered"] = True

    monkeypatch.setattr(mirror_mod, "back_init_menu", fake_back)

    def fake_take():
        state["frames"] += 1
        assert state["frames"] < 30, "should recover quickly without burning LOOP_COUNT=250"
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    def fake_find(target, **kw):
        # 模拟 ESC 弹出暂停窗被关闭：不应重置 consecutive_unknown 导致无限 ESC
        if target == "mirror/road_in_mir/to_window_assets.png" and state["esc_pressed"] == 1 and not state["to_window_once"]:
            state["to_window_once"] = True
            return (1000, 500)
        if state["recovered"] and not state["claimed"] and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if state["claimed"] and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    def fake_click(target, **kw):
        if state["recovered"] and target == "mirror/claim_reward/use_enkephalin_assets.png":
            state["claimed"] = True
            return True
        return False

    def fake_key_press(key):
        if key == "esc":
            state["esc_pressed"] += 1

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: models_seen.append(fake_auto.model),
        mouse_click_blank=lambda **kw: None,
        mouse_click=lambda *a, **kw: None,
        key_press=fake_key_press,
        find_element=fake_find,
        click_element=fake_click,
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is True
    assert state["esc_pressed"] == 1
    assert state["recovered"] is True
    assert "normal" in models_seen
    assert "aggressive" in models_seen
    assert state["frames"] < 15


def test_b4_normal_progress_resets_consecutive_unknown_without_false_recovery(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 100, 100))

    back_calls = []
    monkeypatch.setattr(mirror_mod, "back_init_menu", lambda: back_calls.append(1))

    m = _make_mirror(monkeypatch, floor=2)
    m.STALL_NORMAL_THRESHOLD = 3
    m.STALL_ESC_PROBE_AT = 4
    m.STALL_AGGRESSIVE_THRESHOLD = 5
    m.STALL_RECOVER_THRESHOLD = 6
    m.search_road = lambda: True

    # 3 轮「2 帧加载过渡 + 1 帧正常进图」= 累计 6 帧未识别，但连续最多 2 帧 -> 不得误触发回城
    step = {"i": 0, "claimed": False}

    def fake_take():
        step["i"] += 1
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    def fake_find(target, **kw):
        i = step["i"]
        if i in (3, 6, 9) and target == "mirror/road_in_mir/legend_assets.png":
            return (1800, 120)
        if i == 10 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if i >= 11 and not step["claimed"] and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if step["claimed"] and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    def fake_click(target, **kw):
        if step["i"] >= 11 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            step["claimed"] = True
            return True
        return False

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: None,
        key_press=lambda *a, **kw: None,
        find_element=fake_find,
        click_element=fake_click,
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is True
    assert back_calls == []


# ---------------------------------------------------------------------------
# B4 + B3: 观测饰品防误触 & 分层计时不丢层/不把整把时间误标为完整第 5 层
# ---------------------------------------------------------------------------


def test_b3_b4_observe_ego_gift_guarded_and_floor_timer_preserved(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: True)
    monkeypatch.setattr(mirror_mod, "select_theme_pack", lambda *a, **kw: None)
    monkeypatch.setattr(mirror_mod, "switch_theme_pack_difficulty", lambda *a, **kw: None)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 100, 100))

    m = _make_mirror(monkeypatch, floor=2)
    m.current_floor_start_time = 1000.0
    m.current_floor_time_complete = True

    observe_calls = []
    m.select_observe_ego_gift = lambda: observe_calls.append(1)

    logged_floors = []
    monkeypatch.setattr(mirror_mod, "to_log_with_time", lambda msg, elapsed: logged_floors.append((msg, round(elapsed, 1))))

    # 帧序：
    # 1: 第 2 层道中出现 burn.png 误匹配（bleed.png 不匹配）-> 不得触发观测、不得清空第 2 层计时
    # 2: 切入第 3 层主题包 -> 应完整打印 "第2层" 耗时
    # 3: 到达奖励页 -> 结束并打印 "第3层" 耗时
    step = {"i": 0}
    clock = {"t": 1200.0}
    monkeypatch.setattr(mirror_mod.time, "time", lambda: clock["t"])
    monkeypatch.setattr(mirror_mod, "get_floor", lambda prev, *a, **kw: 3)

    def fake_take():
        step["i"] += 1
        clock["t"] += 10.0
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    def fake_find(target, **kw):
        i = step["i"]
        if i == 1:
            if target == "mirror/road_to_mir/observe_ego_gift/burn.png":
                return (700, 290)
            return None
        if i == 2 and target == "mirror/theme_pack/feature_theme_pack_assets.png":
            return (1800, 150)
        if i == 3 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if i == 4 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if i >= 5 and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: None,
        mouse_click=lambda *a, **kw: None,
        key_press=lambda *a, **kw: None,
        find_element=fake_find,
        click_element=lambda target, **kw: step["i"] == 4 and target == "mirror/claim_reward/use_enkephalin_assets.png",
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is True
    assert observe_calls == []
    floor_msgs = [msg for msg, _ in logged_floors if msg.startswith("第")]
    assert "第2层" in floor_msgs
    assert "第3层" in floor_msgs


def test_b3_fallback_floor_time_marks_incomplete_when_start_missing(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 100, 100))

    m = _make_mirror(monkeypatch, floor=5)
    m.current_floor_start_time = None
    m.current_floor_time_complete = True  # 模拟遗留标志

    logged_msgs = []
    monkeypatch.setattr(mirror_mod, "to_log_with_time", lambda msg, elapsed: logged_msgs.append(msg))

    step = {"i": 0}

    def fake_take():
        step["i"] += 1
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    def fake_find(target, **kw):
        if step["i"] == 1 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if step["i"] == 2 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if step["i"] >= 3 and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: None,
        find_element=fake_find,
        click_element=lambda target, **kw: step["i"] == 2 and target == "mirror/claim_reward/use_enkephalin_assets.png",
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is True
    assert "第5层，计时不完整" in logged_msgs


# ---------------------------------------------------------------------------
# B2 + B5: 领奖弹窗未展开不误报经验警告 + 未领奖退回主城不误判完成 + 手动停止防竞态
# ---------------------------------------------------------------------------


def test_b2_claim_rewards_waits_for_dialog_before_ocr_warning(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 10, 10))
    monkeypatch.setattr(mirror_mod.cfg.config, "no_weekly_bonuses", False)
    monkeypatch.setattr(mirror_mod.cfg.config, "hard_mirror_single_bonuses", False)
    monkeypatch.setattr(mirror_mod.cfg.config, "save_rewards", False)

    warnings = []
    monkeypatch.setattr(mirror_mod.log, "warning", lambda msg, *a, **kw: warnings.append(str(msg)))
    monkeypatch.setattr(mirror_mod.ocr, "run", lambda img: SimpleNamespace(txts=["x30"]))

    m = _make_mirror(monkeypatch, floor=5)
    state = {"phase": "enter", "claim_clicks": 0, "dialog_open": False, "claimed": False}

    def fake_find(target, **kw):
        if state["phase"] == "enter":
            if target in ("mirror/claim_reward/claim_rewards_assets.png", "mirror/claim_reward/complete_mirror_100%_assets.png"):
                return (1600, 890)
            return None
        if state["claimed"]:
            return (1485, 918) if target == "home/drive_assets.png" else None
        if target == "mirror/claim_reward/complete_mirror_100%_assets.png":
            return (350, 808)
        if target == "mirror/claim_reward/use_enkephalin_assets.png" and state["dialog_open"]:
            return (1220, 820)
        return None

    def fake_click(target, **kw):
        if target == "mirror/claim_reward/claim_rewards_assets.png":
            state["claim_clicks"] += 1
            # 第一次点击弹窗未展开，第二次才展开（还原 18/18 真实日志场景）
            state["dialog_open"] = state["claim_clicks"] >= 2
            return True
        if target == "mirror/claim_reward/use_enkephalin_assets.png" and state["dialog_open"]:
            state["claimed"] = True
            return True
        return False

    def fake_take():
        if state["phase"] == "enter":
            # 首帧进领奖分支，次帧进入领奖循环
            state["phase"] = "claim" if fake_take.calls >= 1 else "enter"
        fake_take.calls += 1
        return Image.fromarray(np.zeros((20, 20), dtype=np.uint8))

    fake_take.calls = 0

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((20, 20), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: None,
        find_element=fake_find,
        click_element=fake_click,
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is True
    assert m.pass_coins == 30
    assert not any("无法识别通行证经验数量" in w for w in warnings)


def test_b5_reward_loop_returns_false_if_returned_home_without_claiming(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 10, 10))
    monkeypatch.setattr(mirror_mod.cfg.config, "floor_3_exit", True)

    m = _make_mirror(monkeypatch, floor=4)
    step = {"i": 0}

    def fake_take():
        step["i"] += 1
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    def fake_find(target, **kw):
        # 第 2 帧已在主界面且从未领奖
        if step["i"] >= 2 and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: None,
        find_element=fake_find,
        click_element=lambda target, **kw: step["i"] == 1 and target == "mirror/road_in_mir/towindow&forfeit_confirm_assets.png",
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is False


def test_b5_manual_stop_ignores_stale_script_finished_signal(monkeypatch):
    emitted = []
    monkeypatch.setattr(farming_mod.mediator, "script_finished", SimpleNamespace(emit=lambda: emitted.append(1)))

    class FakeScript:
        def __init__(self):
            self.terminated = False

        def isRunning(self):
            return not self.terminated

        def terminate(self):
            self.terminated = True

    old_script = FakeScript()
    new_script = FakeScript()
    left = SimpleNamespace(my_script=old_script)

    # 手动停止后，旧线程延迟到达的 finished 不得触发自然结束
    farming_mod.FarmingInterfaceLeft.stop_script(left)
    assert old_script.terminated is True
    assert left.my_script is None
    farming_mod.FarmingInterfaceLeft._handle_script_thread_finished(left, old_script)
    assert emitted == []

    # 立刻启动新线程后，旧线程的 finished 也不得误杀新线程状态
    left.my_script = new_script
    farming_mod.FarmingInterfaceLeft._handle_script_thread_finished(left, old_script)
    assert left.my_script is new_script
    assert emitted == []

    # 当前活跃线程真正自然结束时，正常触发 script_finished
    farming_mod.FarmingInterfaceLeft._handle_script_thread_finished(left, new_script)
    assert left.my_script is None
    assert emitted == [1]


# ---------------------------------------------------------------------------
# B6 + B8: MuMu 触控 IPC 超时放宽与瞬态重试 + 截图超时 1.5s + 寻路 NoneType 兜底
# ---------------------------------------------------------------------------


def test_b6_mumu_ev_run_sync_retries_transient_timeout_then_succeeds():
    ctrl = object.__new__(mumu_mod.MumuControl)
    ctrl._ev = asyncio.new_event_loop()
    ctrl._ev_lock = threading.RLock()
    ctrl._IPC_CALL_TIMEOUT = 3.0
    ctrl._IPC_TIMEOUT_RETRIES = 1
    ctrl._IPC_RETRY_DELAY = 0.0

    calls = {"n": 0}
    wait_ev = threading.Event()

    def flaky_touch_down():
        calls["n"] += 1
        if calls["n"] == 1:
            wait_ev.wait(0.15)
        return 0

    try:
        # 第一次因超时 0.05s 触发瞬态 TimeoutError，重试一次后立即成功返回 0
        assert ctrl.ev_run_sync(flaky_touch_down, timeout=0.05, retries=1) == 0
        assert calls["n"] == 2

        # 持续超时在重试耗尽后仍正常抛出 TimeoutError
        def always_hang():
            wait_ev.wait(0.15)
            return 0

        raised = False
        try:
            ctrl.ev_run_sync(always_hang, timeout=0.03, retries=1)
        except TimeoutError:
            raised = True
        assert raised is True
    finally:
        ctrl._ev.close()


def test_b8_mumu_screenshot_default_timeout_and_search_road_none_bus_guard(monkeypatch):
    assert mumu_mod.MumuControl._SCREENSHOT_TIMEOUT == 1.5
    assert mumu_mod.MumuControl._IPC_CALL_TIMEOUT == 3.0

    # 验证 screenshot() 未显式传参时使用 _SCREENSHOT_TIMEOUT (1.5s)
    seen_timeouts = []

    class TrackingFuture(Future):
        def result(self, timeout=None):
            seen_timeouts.append(timeout)
            return np.zeros((4, 4, 3), dtype=np.uint8)

    ctrl = object.__new__(mumu_mod.MumuControl)
    ctrl.connect_id = 1
    ctrl.height = 1080
    ctrl._screenshot_state_lock = threading.Lock()
    ctrl._pending_screenshot = TrackingFuture()
    ctrl._screenshot_pending_since = time.monotonic()
    img = ctrl.screenshot()
    assert img.shape == (4, 4, 3)
    assert seen_timeouts == [1.5]

    # 验证 search_road_from_road_map 找不到巴士时不抛 NoneType subscriptable 异常
    fake_auto = SimpleNamespace(
        click_element=lambda *a, **kw: False,
        find_element=lambda *a, **kw: None,
    )
    monkeypatch.setattr(search_road_mod, "auto", fake_auto)
    directions, nodes = search_road_mod.search_road_from_road_map()
    assert directions == []
    assert nodes == []


# ---------------------------------------------------------------------------
# B1: get_floor 点齿轮未展开时自动重试一次 & 延迟展开不重复点关
# ---------------------------------------------------------------------------


def test_b1_get_floor_retries_once_on_eaten_click_and_handles_late_open(monkeypatch):
    monkeypatch.setattr(get_floor_mod, "sleep", lambda _: None)

    # 场景 1：第一次点齿轮被 UI 过渡吃掉，第二次重试成功识别第 3 层
    clicks = []
    to_window_checks = {"n": 0}

    def fake_find_1(target, **kw):
        if target == "mirror/theme_pack/theme_pack_setting_assets.png":
            return (1814, 68)
        if target == "mirror/road_in_mir/to_window_assets.png":
            to_window_checks["n"] += 1
            # 第 1 次点击后未展开，第 2 轮前置复检仍未展开，第 2 次点击后成功展开
            return (1000, 600) if to_window_checks["n"] >= 3 else None
        return None

    fake_auto_1 = SimpleNamespace(
        find_element=fake_find_1,
        mouse_action_with_pos=lambda pos: clicks.append(pos),
        find_regions_by_color=lambda *a, **kw: [(1, 1), (2, 2)],
        mouse_click_blank=lambda: clicks.append("blank"),
    )
    monkeypatch.setattr(get_floor_mod, "auto", fake_auto_1)
    assert get_floor_mod.get_floor(2, "mirror/theme_pack/theme_pack_setting_assets.png") == 3
    assert clicks.count((1814, 68)) == 2
    assert clicks[-1] == "blank"

    # 场景 2：第一次点齿轮后淡入稍慢，在第二轮复检时已展开 -> 不重复点齿轮，直接识别第 2 层
    clicks.clear()
    to_window_checks["n"] = 0

    def fake_find_2(target, **kw):
        if target == "mirror/road_in_mir/setting_assets.png":
            return (1814, 68)
        if target == "mirror/road_in_mir/to_window_assets.png":
            to_window_checks["n"] += 1
            return (1000, 600) if to_window_checks["n"] >= 2 else None
        return None

    fake_auto_2 = SimpleNamespace(
        find_element=fake_find_2,
        mouse_action_with_pos=lambda pos: clicks.append(pos),
        find_regions_by_color=lambda *a, **kw: [(1, 1)],
        mouse_click_blank=lambda: clicks.append("blank"),
    )
    monkeypatch.setattr(get_floor_mod, "auto", fake_auto_2)
    assert get_floor_mod.get_floor(1) == 2
    assert clicks.count((1814, 68)) == 1
    assert clicks[-1] == "blank"


# ---------------------------------------------------------------------------
# 稳定性二期优化：把间防重复换饼 & 不误点 Drive、单次 OCR 合并、过渡帧免盲点、进战首帧复用、本把结束软停
# ---------------------------------------------------------------------------


def test_enkephalin_min_interval_and_mirror_startup_no_drive_click(monkeypatch):
    from tasks.base import make_enkephalin_module as enk_mod

    monkeypatch.setattr(enk_mod, "sleep", lambda _: None)
    monkeypatch.setattr(enk_mod, "retry", lambda: True)
    monkeypatch.setattr(enk_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(enk_mod.cfg.config, "skip_enkephalin", False)

    clock = {"t": 1000.0}
    monkeypatch.setattr(enk_mod, "monotonic", lambda: clock["t"])
    enk_mod._last_enkephalin_completed_at = 0.0

    take_calls = []
    frame = Image.fromarray(np.zeros((10, 10), dtype=np.uint8))
    fake_auto = SimpleNamespace(
        screenshot=frame,
        get_restore_time=lambda: None,
        take_screenshot=lambda: take_calls.append(1) or frame,
        mouse_to_blank=lambda: None,
        find_element=lambda target, **kw: (500, 500) if target == "enkephalin/all_in_assets.png" else None,
        click_element=lambda target, **kw: target
        in ("enkephalin/all_in_assets.png", "enkephalin/enkephalin_confirm_assets.png", "enkephalin/enkephalin_cancel_assets.png"),
    )
    monkeypatch.setattr(enk_mod, "auto", fake_auto)

    # 首次执行正常换饼
    assert enk_mod.make_enkephalin_module(min_interval=30.0) is True
    assert len(take_calls) >= 1

    # 5 秒内再次以 min_interval=30s 调用应跳过（不截图、不点界面）
    take_calls.clear()
    clock["t"] += 5.0
    assert enk_mod.make_enkephalin_module(min_interval=30.0) is True
    assert take_calls == []

    # skip=False（如狂气换体）即使在 30 秒内也必须照常执行
    assert enk_mod.make_enkephalin_module(skip=False, min_interval=30.0) is True
    assert len(take_calls) >= 1

    # 超过 30 秒后恢复正常执行
    take_calls.clear()
    clock["t"] += 35.0
    assert enk_mod.make_enkephalin_module(min_interval=30.0) is True
    assert len(take_calls) >= 1

    # 验证 Mirror.run() 开局只 find_element("home/drive_assets.png") 而不 click_element 离开主页
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    enk_kwargs = []
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda **kw: enk_kwargs.append(kw) or True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 10, 10))

    m = _make_mirror(monkeypatch, floor=0)
    clicked_before_loop = []
    in_loop = {"v": False}

    def fake_take2():
        in_loop["v"] = True
        return frame

    def fake_click2(target, **kw):
        if not in_loop["v"]:
            clicked_before_loop.append(target)
        return target == "mirror/claim_reward/use_enkephalin_assets.png"

    step = {"n": 0}

    def fake_find2(target, **kw):
        if not in_loop["v"]:
            return (1485, 918) if target == "home/drive_assets.png" else None
        step["n"] += 1
        if step["n"] <= 3 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if step["n"] > 3 and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    fake_auto2 = SimpleNamespace(
        model="clam",
        screenshot=frame,
        take_screenshot=fake_take2,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: None,
        find_element=fake_find2,
        click_element=fake_click2,
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto2)
    m.run()
    assert clicked_before_loop == []
    assert enk_kwargs == [{"min_interval": 30.0}]


def test_acquire_ego_gift_merges_ocr_and_requires_full_white_gossypium(monkeypatch):
    from module.automation.automation import Automation
    from utils.path_manager import path_manager

    monkeypatch.setattr(path_manager, "current_language", "en")
    auto_stub = object.__new__(Automation)
    ocr_calls = []

    samples = [
        {"White Gossypium": [10, 10], "Owned": [20, 20]},
        {"White Feather": [10, 10], "Owned": [20, 20]},
        {"Overused Whetstone": [10, 10]},
    ]
    sample_iter = iter(samples)
    auto_stub._run_ocr_for_text = lambda my_crop=None, **kw: ocr_calls.append(my_crop) or next(sample_iter)
    monkeypatch.setattr(mirror_mod, "auto", auto_stub)

    # 1. 真白棉花 + 已持有 -> 单次 OCR 同时判出 (True, True)
    assert mirror_mod.Mirror._inspect_gift_card_ocr((0, 0, 10, 10), check_white_gossypium=True, check_owned=True) == (
        True,
        True,
    )
    # 2. 仅含 "White" 不含 "Gossypium" -> 不得误判为白棉花！
    assert mirror_mod.Mirror._inspect_gift_card_ocr((0, 0, 10, 10), check_white_gossypium=True, check_owned=True) == (
        False,
        True,
    )
    # 3. 普通未持有饰品 -> (False, False)
    assert mirror_mod.Mirror._inspect_gift_card_ocr((0, 0, 10, 10), check_white_gossypium=True, check_owned=True) == (
        False,
        False,
    )
    # 3 张卡严格只跑 3 次 OCR（原本 6 次）
    assert len(ocr_calls) == 3


def test_mirror_transition_skips_blank_click_for_first_two_unknown_frames(monkeypatch):
    monkeypatch.setattr(mirror_mod, "sleep", lambda _: None)
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    monkeypatch.setattr(mirror_mod, "close_home_event_popup", lambda **kw: False)
    monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda **kw: True)
    monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", lambda *a, **kw: np.zeros((10, 10), dtype=np.uint8))
    monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", lambda *a, **kw: (0, 0, 10, 10))

    m = _make_mirror(monkeypatch, floor=2)
    state = {"frames": 0, "blank_frames": [], "claimed": False}

    def fake_take():
        state["frames"] += 1
        return Image.fromarray(np.zeros((10, 10), dtype=np.uint8))

    def fake_find(target, **kw):
        # 前 4 帧未知过渡（第 1、2 帧不点空白，第 3、4 帧点空白），第 5 帧直接领奖退出
        if state["frames"] == 5 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if state["frames"] >= 6 and not state["claimed"] and target == "mirror/claim_reward/use_enkephalin_assets.png":
            return (1200, 800)
        if state["claimed"] and target == "home/drive_assets.png":
            return (1485, 918)
        return None

    def fake_click(target, **kw):
        if state["frames"] >= 6 and target == "mirror/claim_reward/use_enkephalin_assets.png":
            state["claimed"] = True
            return True
        return False

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=Image.fromarray(np.zeros((10, 10), dtype=np.uint8)),
        take_screenshot=fake_take,
        mouse_to_blank=lambda **kw: None,
        mouse_click_blank=lambda **kw: state["blank_frames"].append(state["frames"]),
        key_press=lambda *a, **kw: None,
        find_element=fake_find,
        click_element=fake_click,
        find_text_element=lambda *a, **kw: False,
        find_language_text=lambda *a, **kw: False,
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)

    assert m.run() is True
    assert state["blank_frames"] == [3, 4]


def test_battle_fight_reuses_fresh_entry_frame_once(monkeypatch):
    import sys

    battle_mod = sys.modules["tasks.battle.battle"]
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)

    take_calls = []
    frame = Image.fromarray(np.zeros((10, 10), dtype=np.uint8))
    now_mono = time.monotonic()

    fake_auto = SimpleNamespace(
        screenshot=frame,
        _latest_screenshot_monotonic=now_mono,
        last_interaction_monotonic=now_mono - 1.0,
        get_restore_time=lambda: None,
        take_screenshot=lambda: take_calls.append(1) or frame,
        # 立即命中 legend_assets 结束战斗循环，验证首帧未触发多余 take_screenshot
        find_element=lambda target, **kw: (1800, 120) if target == "mirror/road_in_mir/legend_assets.png" else None,
    )
    monkeypatch.setattr(battle_mod, "auto", fake_auto)

    b = battle_mod.Battle()
    assert b.fight() is False
    assert take_calls == []


def test_stop_after_current_ends_mirror_task_cleanly_after_current_run(monkeypatch):
    from tasks.base import script_task_scheme as scheme

    scheme.cancel_stop_after_current()
    rotations = []
    runs = []

    team_setting = TeamSetting(team_number="2", team_system=4)
    fake_cfg = SimpleNamespace(
        set_mirror_count=5,
        infinite_dungeons=True,
        save_rewards=False,
        hard_mirror=False,
        auto_hard_mirror=False,
        re_claim_rewards=False,
        teams_active_queue=[1, 2],
        config=SimpleNamespace(teams={"1": team_setting, "2": team_setting}),
        get_value=lambda key, default=None: [True, True] if key == "teams_be_select" else default,
        normalize_and_sync_team_state=lambda persist=False: None,
        rotate_team_queue=lambda: rotations.append(1),
    )
    monkeypatch.setattr(scheme, "cfg", fake_cfg)
    monkeypatch.setattr(
        scheme,
        "mediator",
        SimpleNamespace(
            mirror_signal=SimpleNamespace(emit=lambda *a: None),
            mirror_bar_kill_signal=SimpleNamespace(emit=lambda: None),
        ),
    )

    def fake_one_run(ts, num):
        runs.append(num)
        # 在第 1 把运行中途发出「本把结束后停止」预约
        scheme.request_stop_after_current()
        return True

    monkeypatch.setattr(scheme, "onetime_mir_process", fake_one_run)

    scheme.Mirror_task()

    assert runs == [1]
    assert rotations == [1]
    assert scheme.is_stop_after_current_requested() is False

