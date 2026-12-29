from functools import lru_cache
from time import monotonic, sleep

import cv2
import numpy as np

from module.automation import auto
from module.decorator.decorator import begin_and_finish_time_log
from module.logger import log
from tasks.base import update_model_for_retry
from tasks.base.retry import click_title_screen_safely, ensure_simulator_game_started, get_task_stall_timeout, retry
from tasks.mirror.reward_card import get_reward_card
from utils.image_utils import ImageUtils

LOOP_COUNT = 30
# 2560×1440 基准，限定在活动弹窗右上方关闭区
EVENT_CLOSE_ROI = (1880, 140, 2480, 500)
_EVENT_CLOSE_SCALES = (1.0, 0.8, 1.2, 0.7, 1.35)
_EVENT_CLOSE_THRESHOLD = 0.82
_POPUP_ESC_COOLDOWN = 1.2
_EXIT_DIALOG_KEYWORDS = ("退出游戏", "结束游戏", "exit game", "quit game")
_SAFE_POPUP_CLOSE_KEYWORDS = ("今日不再", "不再显示", "don't show", "do not show", "关闭", "close")
_last_popup_esc_time = 0.0


@lru_cache(maxsize=1)
def _load_event_close_icon() -> np.ndarray | None:
    """加载并缓存周年活动关闭叉号原始模板（2560×1440 基准）。"""
    template = ImageUtils.load_image("home/close_anniversary_event_assets.png", resize=False)
    if template is None:
        return None
    x, y, w, h = cv2.boundingRect(template)
    icon = template[y : y + h, x : x + w]
    if not icon.size or icon.min() == icon.max():
        return None
    return icon


def _find_event_close(region: np.ndarray) -> tuple[int, int, float] | None:
    """在已还原到基准分辨率的右上区域中定位活动关闭键，返回局部中心和相似度。"""
    icon = _load_event_close_icon()
    if icon is None:
        return None
    h, w = icon.shape[:2]

    # 复用周年活动叉号。不同活动的按钮尺寸和明暗可能不同，平滑纹理后同时匹配正、负相关。
    blurred = cv2.GaussianBlur(region, (7, 7), 0)
    best = None
    for ratio in _EVENT_CLOSE_SCALES:
        tw, th = round(w * ratio), round(h * ratio)
        if tw <= 0 or th <= 0 or tw > region.shape[1] or th > region.shape[0]:
            continue
        target = cv2.GaussianBlur(cv2.resize(icon, (tw, th)), (7, 7), 0)
        scores = cv2.matchTemplate(blurred, target, cv2.TM_CCOEFF_NORMED)
        _, score, _, (cx, cy) = cv2.minMaxLoc(np.abs(scores))
        if score < _EVENT_CLOSE_THRESHOLD or region[cy : cy + th, cx : cx + tw].max() <= 100:
            continue
        if best is None or score > best[2]:
            best = (cx + tw // 2, cy + th // 2, score)
    return best


def _is_home_occluded() -> bool:
    """检测当前帧是否处于主页被半透明弹窗遮罩覆盖的状态。"""
    frame = auto.screenshot
    if frame is None:
        return False
    # 归一化模板匹配在暗遮罩下仍能高分命中体力入口，额外检查图标峰值亮度是否变暗。
    box = auto.find_element("home/enkephalin_box_assets.png", threshold=0.75, model="normal")
    if not box:
        return False
    scale = frame.height / 1440
    x, y = int(round(box[0])), int(round(box[1]))
    radius = max(1, round(25 * scale))
    left = max(0, x - radius)
    top = max(0, y - radius)
    right = min(frame.width, x + radius)
    bottom = min(frame.height, y + radius)
    if right <= left or bottom <= top:
        return False
    icon_arr = np.asarray(frame.crop((left, top, right, bottom)))
    if not icon_arr.size or int(icon_arr.max()) > 100:
        return False
    return bool(auto.find_element("home/drive_assets.png", model="normal"))


def _try_click_event_close_icon(frame) -> bool:
    """尝试在右上限定区匹配通用活动关闭叉号并点击。"""
    scale = frame.height / 1440
    left, top, right, bottom = EVENT_CLOSE_ROI
    crop = (
        max(0, round(left * scale)),
        max(0, round(top * scale)),
        min(frame.width, round(right * scale)),
        min(frame.height, round(bottom * scale)),
    )
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        return False
    cropped = frame.crop(crop)
    if cropped.mode != "L":
        cropped = cropped.convert("L")
    region = np.asarray(cropped.resize((right - left, bottom - top)))
    match = _find_event_close(region)
    if match is None:
        return False
    cx, cy, score = match
    position = (round((left + cx) * scale), round((top + cy) * scale))
    log.info(f"检测到主页活动弹窗，点击关闭键 {position}，相似度 {score:.2f}")
    auto.mouse_action_with_pos(position, offset=False)
    sleep(0.4)
    return True


def _try_ocr_close_popup(frame) -> bool:
    """兜底识别无右上叉号的活动弹窗关闭文案，严格避开退出游戏确认弹窗。"""
    crop = (
        round(frame.width * 0.15),
        round(frame.height * 0.15),
        round(frame.width * 0.85),
        round(frame.height * 0.92),
    )
    ocr_dict = auto._run_ocr_for_text(my_crop=crop)
    if not isinstance(ocr_dict, dict) or not ocr_dict:
        return False
    all_text_lower = " ".join(str(t).lower() for t in ocr_dict.keys())
    if any(kw in all_text_lower for kw in _EXIT_DIALOG_KEYWORDS):
        log.debug("遮罩弹窗疑似退出确认框，跳过 OCR 点击，交由 ESC 取消")
        return False
    for keyword in _SAFE_POPUP_CLOSE_KEYWORDS:
        for text, pos in ocr_dict.items():
            if keyword in str(text).lower():
                target_pos = (round(crop[0] + pos[0]), round(crop[1] + pos[1]))
                log.info(f"检测到无叉号活动弹窗，点击关闭文案 '{text}' {target_pos}")
                auto.mouse_action_with_pos(target_pos, offset=False)
                sleep(0.4)
                return True
    return False


def close_home_event_popup(
    *,
    allow_esc_fallback: bool = True,
    force_occluded: bool = False,
    require_home_markers: bool = True,
) -> bool:
    """关闭遮挡主页的跨日/公告/活动弹窗。点击或按键后调用方应重截核验。"""
    global _last_popup_esc_time
    frame = auto.screenshot
    if frame is None:
        return False

    if require_home_markers:
        if auto.find_element("base/update_close_assets.png", model="clam") and auto.find_element(
            "home/drive_assets.png", model="normal"
        ):
            log.info("检测到主页公告关闭按钮，自动关闭")
            auto.click_element("base/update_close_assets.png")
            sleep(0.4)
            return True
        if auto.find_element("base/renew_confirm_assets.png", model="clam") and auto.find_element(
            "home/drive_assets.png", model="normal"
        ):
            log.info("检测到跨日/数据更新确认弹窗，自动确认")
            auto.click_element("base/renew_confirm_assets.png")
            sleep(0.5)
            return True
        if not (force_occluded or _is_home_occluded()):
            return False

    if _try_click_event_close_icon(frame):
        return True

    if not require_home_markers:
        return False

    if _try_ocr_close_popup(frame):
        return True

    if allow_esc_fallback:
        now = monotonic()
        if now - _last_popup_esc_time >= _POPUP_ESC_COOLDOWN:
            _last_popup_esc_time = now
            log.info("检测到主页被未知活动弹窗遮挡且未找到关闭叉号，发送 ESC 兜底关闭")
            auto.key_press("esc")
            sleep(0.5)
            return True
    return False


@begin_and_finish_time_log(task_name="返回主界面")
def back_init_menu(*, allow_restart: bool = True):
    loop_count = LOOP_COUNT
    recovery_started_at = monotonic()
    recovery_timeout = get_task_stall_timeout()
    auto.model = "clam"
    while True:
        # 次数只用于升级识别模式，重启由实际等待时间决定。
        loop_count = max(0, loop_count - 1)
        update_model_for_retry(loop_count, normal_at=20, aggressive_at=10)
        if monotonic() - recovery_started_at >= recovery_timeout:
            if not allow_restart:
                log.warning("无法返回主界面，本次调用禁用内部重启，返回失败")
                return False
            from tasks.base.retry import kill_game, restart_game

            log.error(f"返回主界面等待超过{recovery_timeout}秒，尝试重启游戏")
            kill_game()
            restart_game()
            recovery_started_at = monotonic()
            loop_count = LOOP_COUNT
            auto.model = "clam"
            sleep(1)
            continue
        if ensure_simulator_game_started():
            recovery_started_at = monotonic()
            continue
        if retry() is False:
            return False

        if close_home_event_popup():
            continue
        if auto.click_element("home/window_assets.png"):
            # 切回玻璃窗时签到/活动弹窗可能刚弹出，必须重截核验而非用点击前的旧帧判定成功。
            if auto.take_screenshot() is None or close_home_event_popup():
                continue
            if auto.find_element("home/mail_assets.png", model="normal"):
                return True

        if auto.find_element("base/notification_close_assets.png"):
            from datetime import datetime
            from zoneinfo import ZoneInfo

            from tasks.base.retry import kill_game, restart_game
            from utils.utils import get_day_of_week

            kill_game()
            if get_day_of_week() == 4:
                seoul_tz = ZoneInfo("Asia/Seoul")
                now_time = datetime.now(seoul_tz)
                today_10am = now_time.replace(hour=10, minute=0, second=0, microsecond=0)
                today_12pm = now_time.replace(hour=12, minute=0, second=0, microsecond=0)

                if today_10am <= now_time <= today_12pm:
                    time_remaining = today_12pm - now_time
                    total_seconds = int(time_remaining.total_seconds())
                    msg = f"当前时间为Limbus周常维护时间，距离正常维护时间结束还有{total_seconds}秒，脚本程序将暂停同样时间"
                    log.info(msg)
                    sleep(total_seconds)
            if not allow_restart:
                log.warning("检测到维护提示且本次调用禁用内部重启，返回失败")
                return False
            restart_game()
            recovery_started_at = monotonic()
            loop_count = LOOP_COUNT
            continue

        if auto.click_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png"):
            continue
        if auto.click_element("mirror/road_in_mir/to_window_assets.png", threshold=0.75):
            continue
        if auto.find_element("mirror/road_in_mir/legend_assets.png"):
            auto.click_element("mirror/road_in_mir/setting_assets.png")
            continue

        if auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png"):
            get_reward_card()

        # 在剧情中
        if auto.click_element("scenes/story_skip_confirm_assets.png"):
            continue
        if auto.click_element("scenes/story_skip_assets.png"):
            continue
        if auto.click_element("scenes/story_meun_assets.png"):
            continue

        # 等待加载情况
        if auto.find_element("base/waiting_assets.png") or auto.find_element("base/waiting_2_assets.png"):
            continue

        # 左上角有后退键
        if auto.click_element("home/back_assets.png") or auto.click_element("home/back2_assets.png"):
            continue

        # 在战斗中
        if auto.click_element("battle/setting_assets.png"):
            sleep(1)
            auto.click_element("battle/give_up_assets.png", take_screenshot=True)
            auto.click_element("battle/normal_give_up_assets.png")
            continue

        # 在刚进入游戏界面时（先于无主页锚点的通用叉号兜底，避免在标题页误点）
        if auto.find_element("base/clear_all_caches_assets.png", model="clam"):
            if auto.click_element("base/update_confirm_assets.png"):
                continue
            click_title_screen_safely()
            loop_count = LOOP_COUNT
            continue

        # 周年/全屏活动弹出的窗口（即使底部主页图标被完全挡住也尝试右上通用叉号）
        if auto.click_element("home/close_anniversary_event_assets.png") or close_home_event_popup(
            require_home_markers=False,
            allow_esc_fallback=False,
        ):
            continue

        if auto.click_element("base/only_option_assets.png", model="clam"):
            continue

        auto.mouse_click_blank()
        auto.key_press("esc")
