#!/usr/bin/env python3
"""本地自维护分支一键构建与部署脚本（保留目标目录 config.yaml 与原版备份）。"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET_DIR = Path(r"E:\tools\AALC")

REDUNDANT_INTERNAL_PATHS = (
    "PySide6/translations",
    "PySide6/Qt6Qml.dll",
    "PySide6/Qt6Quick.dll",
    "PySide6/Qt6QmlModels.dll",
    "PySide6/Qt6QmlWorkerScript.dll",
    "PySide6/Qt6QmlMeta.dll",
    "PySide6/Qt6OpenGL.dll",
    "PySide6/opengl32sw.dll",
    "PySide6/Qt6Pdf.dll",
    "PySide6/Qt6Network.dll",
    "PySide6/QtNetwork.pyd",
    "rapidocr/models/ch_PP-OCRv5_rec_mobile_infer.onnx",
    "rapidocr/models/ch_PP-OCRv5_mobile_det.onnx",
    "cv2/opencv_videoio_ffmpeg4110_64.dll",
)

CMD_SHIM_CONTENT = '@echo off\r\npython "%~dp0aalc_ctl.py" %*\r\n'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_no_uac_manifest(exe_path: Path) -> None:
    raw = exe_path.read_bytes()
    if b"requireAdministrator" in raw:
        raise RuntimeError(f"打包产物 {exe_path} 仍包含 requireAdministrator manifest，请检查 main.spec")


def _venv_bin(name: str) -> Path:
    candidate = REPO_ROOT / ".venv" / "Scripts" / name
    if candidate.exists():
        return candidate
    return Path(name)


def build_dist(*, skip_tests: bool = False) -> Path:
    if not skip_tests:
        subprocess.run([str(_venv_bin("pytest.exe")), "-ra"], cwd=REPO_ROOT, check=True)

    dist_dir = REPO_ROOT / "dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    subprocess.run(
        [str(_venv_bin("pyinstaller.exe")), "main.spec", "--noconfirm"],
        cwd=REPO_ROOT,
        check=True,
    )

    built_dir = dist_dir / "AALC"
    internal_dir = built_dir / "_internal"
    for rel in REDUNDANT_INTERNAL_PATHS:
        target = internal_dir / rel
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            target.unlink(missing_ok=True)

    _verify_no_uac_manifest(built_dir / "AALC.exe")
    return built_dir


def _terminate_locked_internal_processes(internal_dir: Path) -> None:
    """仅终止可执行路径位于目标 _internal 目录内的残留子进程（如 adbutils 自带 adb.exe），绝不动 MuMu 的 adb。"""
    prefix = str(internal_dir.resolve()).lower().rstrip("\\") + "\\"
    victims: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name", "exe"]):
        try:
            exe = proc.info.get("exe")
            if exe and str(Path(exe).resolve()).lower().startswith(prefix):
                proc.terminate()
                victims.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    if victims:
        _, alive = psutil.wait_procs(victims, timeout=5)
        for proc in alive:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                continue


def deploy_to(built_dir: Path, target_dir: Path, *, launch: bool = False, stop_first: bool = True) -> None:
    ctl_script = REPO_ROOT / "scripts" / "aalc_ctl.py"
    if stop_first:
        # 若已有新版控制面在线，先优雅退出并等待进程锁释放
        health = subprocess.run(
            [sys.executable, str(ctl_script), "health"],
            capture_output=True,
            text=True,
            check=False,
        )
        if health.returncode == 0:
            subprocess.run(
                [sys.executable, str(ctl_script), "quit", "--wait", "--timeout", "20"],
                check=True,
            )

    if not target_dir.exists():
        raise FileNotFoundError(f"目标部署目录不存在: {target_dir}")

    src_exe = built_dir / "AALC.exe"
    dst_exe = target_dir / "AALC.exe"
    src_internal = built_dir / "_internal"
    dst_internal = target_dir / "_internal"

    shutil.copy2(src_exe, dst_exe)
    if dst_internal.exists():
        _terminate_locked_internal_processes(dst_internal)
        shutil.rmtree(dst_internal)
    shutil.copytree(src_internal, dst_internal)

    shutil.copy2(ctl_script, target_dir / "aalc_ctl.py")
    (target_dir / "aalc-ctl.cmd").write_text(CMD_SHIM_CONTENT, encoding="ascii")

    # 同步静态 RapidOCR 性能与防 OOM 配置文件（绝不触碰用户 config.yaml）
    src_ocr_cfg = REPO_ROOT / "assets" / "config" / "default_rapidocr.yaml"
    dst_ocr_cfg = target_dir / "assets" / "config" / "default_rapidocr.yaml"
    if src_ocr_cfg.is_file() and dst_ocr_cfg.parent.is_dir():
        shutil.copy2(src_ocr_cfg, dst_ocr_cfg)

    if _sha256(src_exe) != _sha256(dst_exe):
        raise RuntimeError("AALC.exe 校验和不匹配")

    sys.stdout.write(f"已部署 {dst_exe} (SHA256={_sha256(dst_exe)[:12]})\n")

    if launch:
        subprocess.run(
            [sys.executable, str(target_dir / "aalc_ctl.py"), "launch", "--wait", "--timeout", "30"],
            check=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建并部署 AALC 自维护分支")
    parser.add_argument("--target", default=str(DEFAULT_TARGET_DIR), help="部署目标目录")
    parser.add_argument("--build-only", action="store_true", help="仅构建 dist/AALC，不替换目标目录")
    parser.add_argument("--deploy-only", action="store_true", help="跳过重新打包，直接部署现有 dist/AALC")
    parser.add_argument("--skip-tests", action="store_true", help="跳过构建前 pytest")
    parser.add_argument("--launch", action="store_true", help="部署完成后自动脱离会话拉起并等待控制面就绪")
    args = parser.parse_args(argv)

    built_dir = REPO_ROOT / "dist" / "AALC"
    if not args.deploy_only:
        built_dir = build_dist(skip_tests=args.skip_tests)
        sys.stdout.write(f"构建完成: {built_dir}\n")

    if not args.build_only:
        deploy_to(built_dir, Path(args.target), launch=args.launch)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
