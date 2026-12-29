import os
import platform
import time
from time import sleep

import psutil
import win32process

from module.automation import auto
from module.config import cfg
from module.game_and_screen import screen
from module.logger import log
from utils.utils import check_game_running

_last_title_screen_tap_time = 0.0
_last_simulator_alive_check_time = 0.0
_SIMULATOR_ALIVE_CHECK_INTERVAL = 10.0
_FRESH_SCREENSHOT_REUSE_SECONDS = 0.35
_RETRY_BUTTON_ROI_RATIO = (0.35, 0.45, 0.78, 0.85)
_TRY_AGAIN_ROI_RATIO = (0.15, 0.18, 0.85, 0.88)
DEFAULT_TASK_STALL_TIMEOUT = 90
MIN_TASK_STALL_TIMEOUT = 30


def _find_in_roi(target: str, roi_ratio: tuple[float, float, float, float], threshold: float = 0.8):
    """在按屏幕比例限定的 ROI 内查找无 assets 后缀的弹窗模板，并还原全屏坐标。"""
    frame = auto.screenshot
    if frame is None:
        return None
    width, height = frame.width, frame.height
    if width < 300 or height < 200:
        return auto.find_element(target, threshold=threshold)
    x1 = round(width * roi_ratio[0])
    y1 = round(height * roi_ratio[1])
    x2 = round(width * roi_ratio[2])
    y2 = round(height * roi_ratio[3])
    pos = auto.find_element(target, threshold=threshold, my_crop=(x1, y1, x2, y2))
    if not pos:
        return None
    return (pos[0] + x1, pos[1] + y1)


def _can_reuse_fresh_screenshot() -> bool:
    """判断当前帧是否刚刚截取且之后未发生输入操作，允许 retry 首轮零等待复用。"""
    if auto.screenshot is None:
        return False
    shot_ts = getattr(auto, "_latest_screenshot_monotonic", 0.0)
    if shot_ts <= 0.0:
        return False
    last_input_ts = getattr(auto, "last_interaction_monotonic", 0.0)
    if last_input_ts > shot_ts:
        return False
    return (time.monotonic() - shot_ts) < _FRESH_SCREENSHOT_REUSE_SECONDS


def ensure_simulator_game_started() -> bool:
    """模拟器模式下确认游戏仍在前台，不在时尝试拉起游戏。"""
    global _last_simulator_alive_check_time
    if not cfg.simulator:
        return False

    now = time.time()
    if now - _last_simulator_alive_check_time < _SIMULATOR_ALIVE_CHECK_INTERVAL:
        return False
    _last_simulator_alive_check_time = now

    if cfg.simulator_type == 0:
        from module.automation.input_handlers.simulator.mumu_control import (
            MumuControl,
        )

        connection_device = MumuControl.connection_device
    else:
        from module.automation.input_handlers.simulator.simulator_control import (
            SimulatorControl,
        )

        connection_device = SimulatorControl.connection_device

    if connection_device is None:
        return False

    if connection_device.check_game_alive():
        return False

    log.info("检测到游戏未运行或不在前台，尝试自动启动游戏")
    connection_device.start_game()
    sleep(3)
    return True


def click_title_screen_safely() -> None:
    """标题页点击入口，避开账号、清缓存和中间弹窗区域。"""
    global _last_title_screen_tap_time
    if not cfg.simulator:
        auto.mouse_click_blank()
        return

    now = time.time()
    if now - _last_title_screen_tap_time < 15:
        return
    _last_title_screen_tap_time = now

    height = int(cfg.set_win_size or 1080)
    width = int(height * 16 / 9)
    tap_points = ((0.86, 0.80), (0.74, 0.83), (0.91, 0.58))
    index = int(now // 10) % len(tap_points)
    x_ratio, y_ratio = tap_points[index]
    auto.mouse_click(int(width * x_ratio), int(height * y_ratio))


def kill_game():
    """关闭游戏"""
    if cfg.simulator:
        if cfg.simulator_type == 0:
            from module.automation.input_handlers.simulator.mumu_control import (
                MumuControl,
            )

            connection_device = MumuControl.connection_device
        else:
            from module.automation.input_handlers.simulator.simulator_control import (
                SimulatorControl,
            )

            connection_device = SimulatorControl.connection_device
        if connection_device is None:
            log.warning("模拟器连接当前不可用，跳过关闭游戏；后续初始化将重建连接")
            return
        connection_device.close_current_app()
        return
    if platform.system() == "Windows":
        from module.game_and_screen import screen

        _, pid = win32process.GetWindowThreadProcessId(screen.handle.hwnd)
        os.system(f"taskkill /F /PID {pid}")
    sleep(10)
    wait_start = time.time()
    while True:
        game_running = False
        for proc in psutil.process_iter(["name"]):
            try:
                # 获取进程的可执行文件名（如 "notepad.exe"）
                proc_name = proc.info["name"]
                # 仅当遍历后找不到任何游戏进程时，才认为游戏已退出
                if proc_name and cfg.game_process_name.lower() in proc_name.lower():
                    game_running = True
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                # 忽略已终止、无权限或僵尸进程
                continue
        if not game_running:
            break
        if time.time() - wait_start > 30:
            log.warning("等待游戏进程退出超时(30s)，继续后续流程")
            break
        sleep(1)


def get_task_stall_timeout() -> int:
    """读取页面卡死等待时间，并为异常配置提供安全下限。"""
    try:
        configured_timeout = int(cfg.get_value("task_stall_timeout", DEFAULT_TASK_STALL_TIMEOUT))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_TASK_STALL_TIMEOUT
    return max(MIN_TASK_STALL_TIMEOUT, configured_timeout)


def check_times(start_time, timeout=None, logs=True):
    """检查是否卡死超时，若是则尝试关闭重启游戏"""
    if timeout is None:
        timeout = get_task_stall_timeout()
    now_time = time.time()
    if logs and int(now_time - start_time) > 9 and int(now_time - start_time) % 10 == 0:
        log.info(
            f"初始时间为{time.strftime('%H:%M:%S', time.localtime(start_time))}，"
            f"此刻时间为{time.strftime('%H:%M:%S', time.localtime(now_time))}，"
            f"已卡死{int(now_time - start_time)}秒"
        )
        sleep(1)
    if now_time - start_time > timeout:
        log.info(f"已卡死超过{timeout}秒，尝试关闭重启游戏")
        kill_game()
        restart_game()
        return True
    else:
        return False


def retry():
    """重试连接。

    首轮在刚截取过新帧且未发生输入时直接复用，避免无意义叠加 screenshot_interval 等待；
    一旦进入异常处理/重试后续循环，则始终刷新截图。
    """
    start_time = time.time()
    is_windows = not cfg.config.simulator
    if is_windows:
        saved_hwnd = screen.handle.hwnd
    first_iter = True
    while True:
        if ensure_simulator_game_started():
            start_time = time.time()
            first_iter = False
            continue
        if is_windows and screen.handle.hwnd != saved_hwnd:
            # 句柄发生变化则重置初始时间, 以免误判卡死
            saved_hwnd = screen.handle.hwnd
            start_time = time.time()
        if auto.get_restore_time() is not None:
            start_time = max(start_time, auto.get_restore_time())
        if check_times(start_time):
            return False
        reuse_frame = first_iter and _can_reuse_fresh_screenshot()
        first_iter = False
        if not reuse_frame and auto.take_screenshot() is None:
            continue
        if auto.find_element("base/connecting_assets.png"):
            continue
        if position := _find_in_roi("base/retry_countdown.png", _RETRY_BUTTON_ROI_RATIO):
            sleep(5)
            auto.mouse_click(position[0], position[1], times=3)
            continue
        if retry_pos := _find_in_roi("base/retry.png", _RETRY_BUTTON_ROI_RATIO, threshold=0.9):
            auto.mouse_action_with_pos(retry_pos)
            auto.mouse_to_blank()
            continue
        if _find_in_roi("base/try_again.png", _TRY_AGAIN_ROI_RATIO):
            if retry_pos := _find_in_roi("base/retry.png", _RETRY_BUTTON_ROI_RATIO, threshold=0.8):
                auto.mouse_action_with_pos(retry_pos)
            continue
        if auto.find_element("base/clear_all_caches_assets.png", model="clam"):
            if auto.click_element("base/update_confirm_assets.png"):
                continue
            click_title_screen_safely()
            continue
        if auto.click_element("base/only_option_assets.png", model="clam"):
            sleep(5)
            if not check_game_running():
                log.debug("检测到游戏未运行，调用 init_game() 重新初始化")
                from tasks.base.script_task_scheme import init_game

                init_game()
            continue
        break


def restart_game():
    """重启游戏"""
    from tasks.base.back_init_menu import back_init_menu
    from tasks.base.script_task_scheme import init_game

    init_game()
    sleep(3)
    back_init_menu()
