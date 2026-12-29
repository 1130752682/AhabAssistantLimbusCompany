import logging
import threading
from pathlib import Path

import cv2
import numpy as np
from cv2 import createCLAHE
from PIL import Image
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.utils.output import RapidOCROutput

from utils.singletonmeta import SingletonMeta

OCR_CONFIG_PATH = Path("assets/config/default_rapidocr.yaml")
_VISRES_CACHE_LOCK = threading.Lock()


class _CachedFontOmegaConf:
    """为 rapidocr.utils.vis_res 缓存 FONT_YAML_PATH 的 OmegaConf.load 结果，其余调用透传。"""

    def __init__(self, real_omegaconf, font_yaml_path: Path, cached_cfg):
        self._real = real_omegaconf
        self._font_yaml_path = font_yaml_path
        self._cached_cfg = cached_cfg

    def load(self, file_, *args, **kwargs):
        if not args and not kwargs and (file_ is self._font_yaml_path or file_ == self._font_yaml_path):
            return self._cached_cfg
        return self._real.load(file_, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def _install_visres_font_cache(logger: logging.Logger) -> None:
    """缓存 rapidocr 3.4.1 每次检出文本时重复解析 default_models.yaml 的开销（~65ms/次）。"""
    with _VISRES_CACHE_LOCK:
        try:
            from rapidocr.utils import vis_res as vis_res_mod
        except Exception as e:
            logger.warning(f"无法导入 rapidocr.utils.vis_res，跳过字体配置缓存: {e}")
            return

        real_omegaconf = getattr(vis_res_mod, "OmegaConf", None)
        font_yaml_path = getattr(vis_res_mod, "FONT_YAML_PATH", None)
        if isinstance(real_omegaconf, _CachedFontOmegaConf):
            return
        if real_omegaconf is None or font_yaml_path is None or not callable(getattr(real_omegaconf, "load", None)):
            logger.warning("rapidocr.utils.vis_res 结构已变化，跳过字体配置缓存")
            return

        try:
            cached_cfg = real_omegaconf.load(font_yaml_path)
            if callable(getattr(real_omegaconf, "set_readonly", None)):
                real_omegaconf.set_readonly(cached_cfg, True)
        except Exception as e:
            logger.warning(f"预加载 rapidocr 字体配置失败，跳过字体配置缓存: {e}")
            return

        vis_res_mod.OmegaConf = _CachedFontOmegaConf(real_omegaconf, font_yaml_path, cached_cfg)


class OCR(metaclass=SingletonMeta):
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        _install_visres_font_cache(logger)
        config_path = str(OCR_CONFIG_PATH) if OCR_CONFIG_PATH.is_file() else None
        if config_path is None:
            logger.warning(f"未找到 OCR 配置 {OCR_CONFIG_PATH}，改用 rapidocr 默认配置")
        self.engine = RapidOCR(
            params={
                "Global.use_cls": False,
                "Global.min_side_len": 96,
                "Det.limit_type": "max",
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MOBILE,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec.CH,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV4,
            },
            config_path=config_path,
        )
        # rapidocr 3.4.1 的 TextDetector 保留 OmegaConf ListConfig 作为 mean/std，每次推理
        # np.array(ListConfig) 会触发 6 次 ConfigAttributeError，形成引用环滞留整帧截图。
        text_det = getattr(self.engine, "text_det", None)
        if text_det is not None:
            for attr in ("mean", "std"):
                val = getattr(text_det, attr, None)
                if val is not None and not isinstance(val, (list, tuple, np.ndarray)):
                    setattr(text_det, attr, list(val))

    def run(self, image: Image.Image | np.ndarray | str) -> RapidOCROutput:
        """执行OCR识别，支持Image对象、文件路径和np.ndarray对象"""
        try:
            if isinstance(image, str):
                with Image.open(image) as image_file:
                    image_array = np.array(image_file)
            elif isinstance(image, Image.Image):
                image_array = np.array(image)
            elif isinstance(image, np.ndarray):
                image_array = image
            else:
                image_array = np.array(image)

            if image_array.ndim == 2:
                img_cv_gray = image_array
            elif image_array.ndim == 3:
                channel_count = image_array.shape[2]
                if channel_count == 1:
                    img_cv_gray = image_array[:, :, 0]
                elif channel_count == 3:
                    img_cv_gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
                elif channel_count == 4:
                    img_cv_gray = cv2.cvtColor(image_array, cv2.COLOR_RGBA2GRAY)
                else:
                    raise ValueError(f"不支持的图像通道数: {channel_count}")
            else:
                raise ValueError(f"不支持的图像维度: {image_array.ndim}")

            # 自适应均衡化(均值化后更亮)
            clahe = createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            processed_image = clahe.apply(img_cv_gray)
            results = self.engine(processed_image)
            self.log_results(results)
            return results
        except Exception as e:
            self.logger.error(e)
            return RapidOCROutput()

    def log_results(self, ocr_results: RapidOCROutput) -> None:
        """记录OCR识别记录"""
        self.logger.debug(f"OCR识别结果：{ocr_results.txts}")
