"""
音频分离器 (AudioExtractor, I-005 Module)
=========================================
对应本体术语：
  - I-005 Module : 平台内部功能单元
  - D-006 对白 / 音频特征 的前置数据源

职责：
  1. 从视频文件分离/提取音频轨道
  2. 按时间区间裁剪音频片段
  3. 计算音频基本特征（RMS 能量、过零率等）

实现策略：
  - 优先用 librosa 直接读取视频音频（依赖 ffmpeg 后端）
  - 回退到 ffmpeg subprocess 提取 wav 再用 librosa 加载
  - 均不可用时给出明确错误

用法：
    ext = AudioExtractor()
    y, sr = ext.extract("film.mp4", start=0, end=10, sr=48000)
    seg = ext.get_segment(y, sr, 2.0, 5.0)
"""

from __future__ import annotations
import os
import subprocess
import tempfile
from typing import Any, Optional

from src.infrastructure.plugin import Module

import numpy as np

try:
    import librosa
    _LIBROSA_OK = True
except Exception:
    _LIBROSA_OK = False


def _ffmpeg_available() -> bool:
    """检查系统是否安装了 ffmpeg"""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


class AudioExtractor(Module):
    """
    音频分离与裁剪模块 (I-005)

    run(input_data) 接口：
        input_data = {
            "video_path": str,
            "start": float (可选),
            "end": float (可选),
            "sr": int (可选, 默认 48000),
        }
        返回: {"audio": np.ndarray, "sample_rate": int, "duration": float}
    """

    ONTOLOGY_ID = "I-005"

    def __init__(
        self,
        module_id: str = "audio_extractor",
        name: str = "音频分离器",
        default_sr: int = 48000,
    ):
        super().__init__(module_id=module_id, name=name)
        self.default_sr = default_sr

    # ---------- 公共 API ----------

    def extract(
        self,
        video_path: str,
        start: Optional[float] = None,
        end: Optional[float] = None,
        sr: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        """
        从视频提取音频

        Args:
            video_path: 视频文件路径
            start: 起始时间（秒），None 表示从头
            end: 结束时间（秒），None 表示到结尾
            sr: 采样率，None 用默认值

        Returns:
            (audio, sample_rate): 音频数组 与 采样率
        """
        if not _LIBROSA_OK:
            raise RuntimeError("librosa 未安装，无法提取音频")
        sr = sr or self.default_sr

        # 策略1: librosa 直接读取（内部走 ffmpeg）
        try:
            offset = start if start is not None else 0.0
            duration = None
            if start is not None and end is not None:
                duration = max(0.0, end - start)
            audio, out_sr = librosa.load(
                video_path, sr=sr, offset=offset, duration=duration, mono=True
            )
            return audio, out_sr
        except Exception as e:
            # 策略2: ffmpeg 先抽 wav 再读
            if not _ffmpeg_available():
                raise RuntimeError(
                    f"librosa 读取失败且 ffmpeg 不可用: {e}"
                ) from e
            wav_path = self._ffmpeg_extract_wav(video_path, sr=sr)
            try:
                audio, out_sr = librosa.load(wav_path, sr=sr, mono=True)
                # 按时间裁剪
                if start is not None or end is not None:
                    audio = self._trim_array(audio, out_sr, start, end)
                return audio, out_sr
            finally:
                if os.path.isfile(wav_path):
                    os.remove(wav_path)

    def get_segment(
        self,
        audio: np.ndarray,
        sr: int,
        start: float,
        end: float,
    ) -> np.ndarray:
        """从已加载的音频数组中截取时间片段"""
        s = max(0, int(start * sr))
        e = min(len(audio), int(end * sr))
        if e <= s:
            return np.array([], dtype=audio.dtype)
        return audio[s:e]

    def compute_features(self, audio: np.ndarray, sr: int) -> dict:
        """计算音频基本特征（RMS 能量、过零率、频谱质心）"""
        if len(audio) == 0:
            return {"rms": 0.0, "zcr": 0.0, "spectral_centroid": 0.0}
        rms = float(np.mean(librosa.feature.rms(y=audio)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
        return {
            "rms": rms,
            "zcr": zcr,
            "spectral_centroid": centroid,
            "duration": len(audio) / sr if sr > 0 else 0.0,
        }

    # ---------- run 接口 ----------

    def run(self, input_data: Any = None) -> Any:
        if input_data is None:
            return None
        video_path = input_data.get("video_path")
        if not video_path:
            raise ValueError("input_data 缺少 video_path")
        start = input_data.get("start")
        end = input_data.get("end")
        sr = input_data.get("sr", self.default_sr)
        audio, out_sr = self.extract(video_path, start=start, end=end, sr=sr)
        return {
            "audio": audio,
            "sample_rate": out_sr,
            "duration": len(audio) / out_sr if out_sr > 0 else 0.0,
        }

    # ---------- 内部：ffmpeg 提取 wav ----------

    @staticmethod
    def _ffmpeg_extract_wav(video_path: str, sr: int = 48000) -> str:
        """用 ffmpeg 从视频提取单声道 wav"""
        tmp = tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False, dir=tempfile.gettempdir()
        )
        tmp.close()
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",                 # 不要视频
            "-acodec", "pcm_s16le",
            "-ar", str(sr),
            "-ac", "1",            # 单声道
            tmp.name,
        ]
        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True
        )
        return tmp.name

    @staticmethod
    def _trim_array(
        audio: np.ndarray, sr: int,
        start: Optional[float], end: Optional[float],
    ) -> np.ndarray:
        """对已加载音频做时间裁剪"""
        s = int(start * sr) if start is not None else 0
        e = int(end * sr) if end is not None else len(audio)
        s = max(0, s)
        e = min(len(audio), e)
        if e <= s:
            return np.array([], dtype=audio.dtype)
        return audio[s:e]
