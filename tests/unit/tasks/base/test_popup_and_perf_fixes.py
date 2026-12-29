from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from PIL import Image

from module.automation.automation import Automation
from module.automation.input_handlers.simulator import get_foreground_package, parse_foreground_package
from module.ocr.ocr import OCR, _CachedFontOmegaConf
from tasks.base import back_init_menu as back_menu_mod
from tasks.base import make_enkephalin_module as enk_mod
from tasks.base import retry as retry_mod
from tasks.base.retry_monitor import RetryMonitor
from tasks.battle.battle import Battle
from utils.path_manager import path_manager

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_parse_and_get_foreground_package_avoids_slow_app_current():
    mumu_activities = """
      topResumedActivity=ActivityRecord{121994879 u0 com.ProjectMoon.LimbusCompany/.LimbusCompanyActivity t845}
      mCurrentFocus=Window{329e842 u0 com.ProjectMoon.LimbusCompany/com.ProjectMoon.LimbusCompany.LimbusCompanyActivity}
    """
    assert parse_foreground_package(mumu_activities) == "com.ProjectMoon.LimbusCompany"
    assert parse_foreground_package("unrelated output") == ""

    calls = []

    class FastDevice:
        def shell(self, cmd):
            calls.append(tuple(cmd))
            return mumu_activities

        def app_current(self):
            raise AssertionError("should not fall back to slow app_current when activities matched")

    assert get_foreground_package(FastDevice()) == "com.ProjectMoon.LimbusCompany"
    assert calls == [("dumpsys", "activity", "activities")]

    class FallbackDevice:
        def shell(self, cmd):
            return ""

        def app_current(self):
            return SimpleNamespace(package="com.fallback.pkg")

    assert get_foreground_package(FallbackDevice()) == "com.fallback.pkg"


def test_find_event_close_matches_scaled_and_inverted_icons(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    path_manager.initialize_paths()
    back_menu_mod._load_event_close_icon.cache_clear()
    icon = back_menu_mod._load_event_close_icon()
    assert icon is not None

    # 空白暗图不应误匹配
    blank = np.full((360, 600), 30, dtype=np.uint8)
    assert back_menu_mod._find_event_close(blank) is None

    # 放大 1.2x 且反相（暗色背景上的亮叉 / 亮色背景上的暗叉）均应准确命中
    scaled = cv2.resize(icon, (round(icon.shape[1] * 1.2), round(icon.shape[0] * 1.2)))
    h, w = scaled.shape[:2]

    light_canvas = np.full((360, 600), 25, dtype=np.uint8)
    light_canvas[90 : 90 + h, 260 : 260 + w] = scaled
    hit_light = back_menu_mod._find_event_close(light_canvas)
    assert hit_light is not None
    assert abs(hit_light[0] - (260 + w // 2)) <= 4
    assert abs(hit_light[1] - (90 + h // 2)) <= 4

    dark_canvas = np.full((360, 600), 220, dtype=np.uint8)
    dark_canvas[110 : 110 + h, 180 : 180 + w] = 255 - scaled
    hit_dark = back_menu_mod._find_event_close(dark_canvas)
    assert hit_dark is not None
    assert abs(hit_dark[0] - (180 + w // 2)) <= 4
    assert abs(hit_dark[1] - (110 + h // 2)) <= 4


def test_close_home_event_popup_three_layer_behavior(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    path_manager.initialize_paths()
    monkeypatch.setattr(back_menu_mod, "sleep", lambda _: None)
    back_menu_mod._last_popup_esc_time = 0.0

    # 1. 未被遮挡的正常亮主页：不应触发任何点击或 ESC
    bright_frame = Image.fromarray(np.full((1080, 1920), 210, dtype=np.uint8))
    actions = []

    fake_auto = SimpleNamespace(
        screenshot=bright_frame,
        find_element=lambda target, **kw: (480, 960)
        if target in ("home/enkephalin_box_assets.png", "home/drive_assets.png")
        else None,
        click_element=lambda target, **kw: actions.append(("click_elem", target)) or True,
        mouse_action_with_pos=lambda pos, **kw: actions.append(("click_pos", pos)) or True,
        key_press=lambda key: actions.append(("key", key)),
        _run_ocr_for_text=lambda **kw: {},
    )
    monkeypatch.setattr(back_menu_mod, "auto", fake_auto)
    assert back_menu_mod.close_home_event_popup() is False
    assert actions == []

    # 2. 变暗主页 + 无叉号 + 退出游戏确认弹窗文案：严禁 OCR 点击，必须走 ESC 取消
    dim_frame = Image.fromarray(np.full((1080, 1920), 40, dtype=np.uint8))
    fake_auto.screenshot = dim_frame
    fake_auto._run_ocr_for_text = lambda **kw: {"确定要退出游戏吗": [200, 100], "关闭": [220, 300]}
    assert back_menu_mod.close_home_event_popup() is True
    assert actions == [("key", "esc")]

    # 3. 变暗主页 + 无叉号 + 安全活动关闭文案：走 OCR 点击关闭，不按 ESC
    actions.clear()
    fake_auto._run_ocr_for_text = lambda **kw: {"圣诞签到活动": [200, 100], "今日不再显示": [400, 500]}
    assert back_menu_mod.close_home_event_popup() is True
    assert len(actions) == 1
    assert actions[0][0] == "click_pos"


def test_make_enkephalin_forces_popup_close_after_three_blocked_clicks(monkeypatch):
    monkeypatch.setattr(enk_mod, "sleep", lambda _: None)
    monkeypatch.setattr(enk_mod, "retry", lambda: True)

    frame = Image.fromarray(np.full((1080, 1920), 180, dtype=np.uint8))
    popup_calls = []
    panel_open = {"value": False}
    clock = {"t": 1000.0}

    def fake_close(*, force_occluded=False, **kw):
        popup_calls.append(force_occluded)
        if force_occluded:
            panel_open["value"] = True
            return True
        return False

    def fake_find(target, **kw):
        if target == "enkephalin/all_in_assets.png" and panel_open["value"]:
            return (960, 700)
        return None

    def fake_click(target, **kw):
        if target == "home/enkephalin_box_assets.png":
            clock["t"] += 1.0
            return True
        if target in (
            "enkephalin/all_in_assets.png",
            "enkephalin/enkephalin_confirm_assets.png",
            "enkephalin/enkephalin_cancel_assets.png",
        ):
            return True
        return False

    fake_auto = SimpleNamespace(
        screenshot=frame,
        get_restore_time=lambda: None,
        take_screenshot=lambda: frame,
        mouse_to_blank=lambda: None,
        mouse_click_blank=lambda: None,
        find_element=fake_find,
        click_element=fake_click,
    )
    monkeypatch.setattr(enk_mod, "auto", fake_auto)
    monkeypatch.setattr(enk_mod, "close_home_event_popup", fake_close)
    monkeypatch.setattr(time, "time", lambda: clock["t"])

    assert enk_mod.make_enkephalin_module(skip=False) is True
    assert popup_calls == [False, False, False, True]


def test_retry_reuses_fresh_frame_and_restores_roi_coordinates(monkeypatch):
    monkeypatch.setattr(retry_mod, "sleep", lambda _: None)
    monkeypatch.setattr(retry_mod, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(retry_mod, "check_times", lambda *a, **kw: False)
    monkeypatch.setattr(retry_mod.cfg.config, "simulator", True)

    frame = Image.fromarray(np.zeros((1080, 1920), dtype=np.uint8))
    take_calls = []
    find_calls = []
    clicked_positions = []

    fake_auto = SimpleNamespace(
        screenshot=frame,
        _latest_screenshot_monotonic=time.monotonic(),
        last_interaction_monotonic=0.0,
        get_restore_time=lambda: None,
        take_screenshot=lambda: take_calls.append(1) or frame,
        find_element=lambda target, **kw: find_calls.append((target, kw.get("my_crop"))) or None,
        click_element=lambda target, **kw: False,
        mouse_action_with_pos=lambda pos, **kw: clicked_positions.append(pos) or True,
        mouse_to_blank=lambda: None,
        mouse_click=lambda *a, **kw: None,
    )
    monkeypatch.setattr(retry_mod, "auto", fake_auto)

    # 刚截图且无输入 -> 首轮零等待复用，且 retry.png/retry_countdown.png 不重复匹配
    retry_mod.retry()
    assert len(take_calls) == 0
    searched_targets = [t for t, _ in find_calls]
    assert searched_targets.count("base/retry.png") == 1
    assert searched_targets.count("base/retry_countdown.png") == 1
    assert searched_targets.count("base/try_again.png") == 1

    # 截图后发生过点击 -> 必须重截新帧
    find_calls.clear()
    fake_auto.last_interaction_monotonic = time.monotonic() + 0.1
    retry_mod.retry()
    assert len(take_calls) == 1

    # 命中 retry.png 时：ROI 坐标准确还原回全屏坐标，且第二轮必须刷新截图
    take_calls.clear()
    hit_once = {"done": False}

    def fake_find(target, **kw):
        if target == "base/retry.png" and not hit_once["done"]:
            hit_once["done"] = True
            crop = kw["my_crop"]
            return (1102 - crop[0], 700 - crop[1])
        return None

    fake_auto._latest_screenshot_monotonic = time.monotonic()
    fake_auto.last_interaction_monotonic = 0.0
    fake_auto.find_element = fake_find
    retry_mod.retry()
    assert clicked_positions == [(1102, 700)]
    assert len(take_calls) == 1  # 首轮复用，第二轮刷新


def test_retry_monitor_roi_finds_real_retry_button(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    template_path = REPO_ROOT / "assets" / "images" / "default" / "en" / "base" / "retry.png"
    with Image.open(template_path) as img:
        tpl_raw = np.array(img.convert("L"))
    tpl = cv2.resize(tpl_raw, None, fx=1080 / 1440, fy=1080 / 1440, interpolation=cv2.INTER_AREA)
    th, tw = tpl.shape[:2]

    canvas = np.full((1080, 1920), 20, dtype=np.uint8)
    target_cx, target_cy = 1102, 700
    y0, x0 = target_cy - th // 2, target_cx - tw // 2
    canvas[y0 : y0 + th, x0 : x0 + tw] = tpl

    monitor = RetryMonitor()
    monitor._templates = (tpl,)
    found = monitor._find_retry_button(Image.fromarray(canvas))
    assert found is not None
    assert abs(found[0] - target_cx) <= 2
    assert abs(found[1] - target_cy) <= 2


def test_automation_same_frame_array_cache_invalidates_on_replace():
    stub = object.__new__(Automation)
    stub._screenshot_np_source = None
    stub._screenshot_np_array = None

    frame1 = Image.fromarray(np.full((64, 64), 10, dtype=np.uint8))
    frame2 = Image.fromarray(np.full((64, 64), 90, dtype=np.uint8))

    stub.screenshot = frame1
    arr1a = stub._get_screenshot_array()
    arr1b = stub._get_screenshot_array()
    assert arr1a is arr1b
    assert int(arr1a[0, 0]) == 10

    stub.screenshot = frame2
    arr2 = stub._get_screenshot_array()
    assert arr2 is not arr1a
    assert int(arr2[0, 0]) == 90


def test_battle_p_enter_takes_fresh_screenshot_before_pause_check(monkeypatch):
    battle_mod = sys.modules["tasks.battle.battle"]
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)
    seen_take_screenshot = []

    fake_auto = SimpleNamespace(
        mouse_click_blank=lambda: True,
        key_press=lambda k: None,
        find_element=lambda target, **kw: seen_take_screenshot.append((target, kw.get("take_screenshot")))
        or ((1768, 62) if target == "battle/pause_assets.png" and kw.get("take_screenshot") else None),
    )
    monkeypatch.setattr(battle_mod, "auto", fake_auto)

    b = Battle()
    b._battle_operation(
        first_turn=True,
        defense_first_round=False,
        avoid_skill_3=False,
        prioritize_skill_3=False,
    )
    assert ("battle/pause_assets.png", True) in seen_take_screenshot
    assert b.mouse_click_rate is False


def test_ocr_config_and_listconfig_leak_fix(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    cfg_data = yaml.safe_load((REPO_ROOT / "assets" / "config" / "default_rapidocr.yaml").read_text(encoding="utf-8"))
    assert cfg_data["Global"]["use_cls"] is False
    assert cfg_data["Global"]["min_side_len"] == 96
    assert cfg_data["Det"]["limit_type"] == "max"

    from rapidocr.utils import vis_res as vis_res_mod

    ocr_instance = OCR(logging.getLogger("test_ocr"))
    assert isinstance(vis_res_mod.OmegaConf, _CachedFontOmegaConf)
    text_det = getattr(ocr_instance.engine, "text_det", None)
    assert text_det is not None
    assert isinstance(text_det.mean, list)
    assert isinstance(text_det.std, list)
