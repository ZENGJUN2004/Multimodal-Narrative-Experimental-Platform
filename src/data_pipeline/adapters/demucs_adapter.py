"""
Demucs 音轨分离适配层
=====================
将 Meta Demucs 音乐源分离模型的输出（人声/伴奏/鼓/贝斯）
转换为 OpenFilmDH 可消费的结构，供后续 Whisper 转录和 CPI 分析使用。

Demucs 常用模型:
  - htdemucs (htdemucs_ft / htdemucs_6s) : 6 轨分离 (人声/鼓/贝斯/其他/钢琴/吉他)
  - mdx_extra_q                   : 4 轨分离 (人声/伴奏/鼓/贝斯)
  - hdemucs_mmi / hdemucs         : 高质量 4 轨分离

真实用法:
    pip install demucs
    adapter = DemucsAdapter(model="htdemucs_ft", two_stems="vocals")
    result = adapter.process("film.mp4")
    separated = adapter.convert_to_domain(result)
    # 然后 separated["vocals"].path 传给 Whisper 得到更好的转录
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import time
import os
from pathlib import Path

from .base import (
    BaseAdapter,
    AdapterInfo,
    AdapterResult,
    AdapterStatus,
    check_availability,
)
from src.domain.models import Dialogue


# ================================================================
# 内部数据结构
# ================================================================

@dataclass
class AudioTrack:
    """单条分离出的音轨"""
    track_name: str                      # vocals / drums / bass / other / piano / guitar
    sample_rate: int                     # 采样率
    channels: int                        # 声道数 (1=mono, 2=stereo)
    duration: float                      # 秒
    file_path: str = ""                  # 保存路径
    # 可选：numpy 数组（如果未保存到文件）
    audio_data: Any = None               # Optional[np.ndarray]
    features: dict[str, Any] = field(default_factory=dict)  # RMS/能量等特征


@dataclass
class SeparatedAudio:
    """分离后的所有音轨"""
    source_file: str
    model: str
    tracks: dict[str, AudioTrack] = field(default_factory=dict)  # track_name -> AudioTrack
    sample_rate: int = 44100
    total_duration: float = 0.0

    @property
    def vocals(self) -> Optional[AudioTrack]:
        """获取人声轨，若无则回退 drums 之外的 'other' 或第一轨"""
        for name in ("vocals", "vocals.wav"):
            if name in self.tracks:
                return self.tracks[name]
        # 回退
        if self.tracks:
            return list(self.tracks.values())[0]
        return None

    @property
    def instrumental(self) -> Optional[AudioTrack]:
        """获取伴奏轨"""
        for name in ("no_vocals", "accompaniment", "other"):
            if name in self.tracks:
                return self.tracks[name]
        return None


# ================================================================
# Adapter 主类
# ================================================================

class DemucsAdapter(BaseAdapter):
    """
    音轨分离适配器 (Meta Demucs)

    config 参数:
      - model: str = "htdemucs_ft"   # 模型名
      - two_stems: Optional[str] = None  # "vocals" 或 "drums" 时直接两轨输出更高效
      - output_dir: str = "output/separated"
      - device: str = "auto"           # auto / cpu / cuda
      - shifts: int = 1                # 推理时 window shift（越大越慢但越准）
      - overlap: float = 0.25
      - save_files: bool = True        # 是否保存分离后的音频文件
    """

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            adapter_name="DemucsAdapter",
            library_name="demucs",
            min_version="4.0.0",
            install_command="demucs",
            ontology_id="I-005",
            description=(
                "基于 Meta Demucs 的多音轨分离（人声/鼓/贝斯/其他/钢琴/吉他）。"
                "分离出的人声音轨可直接喂给 Whisper 做更干净的语音识别，"
                "伴奏轨用于 CPI 音画对位分析。"
            ),
        )

    def is_available(self) -> tuple[bool, str]:
        # demucs 和 torchaudio 都要有
        ok_d, ver_d = check_availability("demucs")
        ok_t, ver_t = check_availability("torchaudio")
        if ok_d and ok_t:
            return True, f"demucs {ver_d}, torchaudio {ver_t}"
        return False, (
            f"demucs: {ver_d if not ok_d else 'OK'}, "
            f"torchaudio: {ver_t if not ok_t else 'OK'}"
        )

    # ================================================================
    # 核心方法
    # ================================================================

    def process(
        self,
        audio_or_video_path: str,
        **kwargs,
    ) -> AdapterResult:
        t0 = time.time()
        available, detail = self.is_available()

        if not os.path.exists(audio_or_video_path) and not self.config.get("allow_mock", True):
            r = self._error_result(f"输入文件不存在: {audio_or_video_path}")
            r.execution_time = time.time() - t0
            return r

        if not available:
            r = self._fallback_result(f"依赖检测: {detail}")
            r.execution_time = time.time() - t0
            return r

        model = self.config.get("model", kwargs.get("model", "htdemucs_ft"))
        two_stems = self.config.get("two_stems", kwargs.get("two_stems", None))
        output_dir = self.config.get(
            "output_dir", kwargs.get("output_dir", "output/separated")
        )
        device = self.config.get("device", kwargs.get("device", "auto"))
        shifts = self.config.get("shifts", kwargs.get("shifts", 1))
        overlap = self.config.get("overlap", kwargs.get("overlap", 0.25))
        save_files = self.config.get(
            "save_files", kwargs.get("save_files", True)
        )

        try:
            import torch
            from demucs.api import Separator

            separator = Separator(
                model=model,
                device=device,
                shifts=shifts,
                overlap=overlap,
            )
            # two_stems 模式（人声/伴奏两轨）
            if two_stems:
                separator.two_stems = two_stems

            origin, separated = separator.separate_audio_file(audio_or_video_path)

            # 采样率
            sr = separator.samplerate
            tracks: dict[str, AudioTrack] = {}
            total_dur = 0.0

            Path(output_dir).mkdir(parents=True, exist_ok=True)

            for name, wav in separated.items():
                # wav: (channels, samples)
                duration = wav.shape[-1] / sr if sr > 0 else 0.0
                total_dur = max(total_dur, duration)
                # 保存文件
                file_path = ""
                if save_files:
                    import torchaudio
                    fname = f"{Path(audio_or_video_path).stem}_{model}_{name}.wav"
                    file_path = str(Path(output_dir) / fname)
                    try:
                        torchaudio.save(
                            file_path,
                            torch.as_tensor(wav).cpu(),
                            sr,
                            encoding="PCM_S",
                            bits_per_sample=16,
                        )
                    except Exception:
                        try:
                            torchaudio.save(file_path, torch.as_tensor(wav).cpu(), sr)
                        except Exception:
                            file_path = ""

                # 计算 RMS 能量特征
                features = {}
                try:
                    import numpy as np
                    wav_np = wav if hasattr(wav, "shape") else np.array(wav)
                    rms = float(np.sqrt(np.mean(np.square(wav_np.astype(np.float64)))))
                    features = {"rms": rms, "max_amplitude": float(np.max(np.abs(wav_np)))}
                except Exception:
                    pass

                tracks[name] = AudioTrack(
                    track_name=name,
                    sample_rate=sr,
                    channels=wav.shape[0] if len(wav.shape) > 1 else 1,
                    duration=duration,
                    file_path=file_path,
                    features=features,
                )

            separated_audio = SeparatedAudio(
                source_file=audio_or_video_path,
                model=model,
                tracks=tracks,
                sample_rate=sr,
                total_duration=total_dur,
            )

            message = (
                f"Demucs 音轨分离完成：{len(tracks)} 轨，"
                f"模型={model}，总时长={total_dur:.1f}s，"
                f"用时 {time.time() - t0:.1f}s。"
            )

            return AdapterResult(
                status=AdapterStatus.OK,
                message=message,
                data={
                    "separated": separated_audio,
                    "model": model,
                    "source_file": audio_or_video_path,
                },
                execution_time=time.time() - t0,
            )

        except Exception as e:
            r = self._fallback_result(f"Demucs 分离过程异常: {e}")
            r.execution_time = time.time() - t0
            return r

    # ================================================================
    # 领域转换
    # ================================================================

    def convert_to_domain(self, result: AdapterResult) -> SeparatedAudio:
        data = result.data.get("separated")
        if data:
            return data
        # Fallback
        return self._mock_separated()

    # ================================================================
    # Fallback
    # ================================================================

    def _mock_fallback_data(self) -> dict[str, Any]:
        sep = self._mock_separated()
        return {
            "separated": sep,
            "model": "fallback-model",
            "source_file": "<mock>",
        }

    def _mock_separated(self) -> SeparatedAudio:
        tracks: dict[str, AudioTrack] = {}
        for name in ("vocals", "drums", "bass", "other"):
            tracks[name] = AudioTrack(
                track_name=name,
                sample_rate=44100,
                channels=2,
                duration=15.0,
                file_path="",
                features={"rms": 0.01 + abs(hash(name)) % 100 / 1000},
            )
        return SeparatedAudio(
            source_file="<mock>",
            model="fallback-model",
            tracks=tracks,
            sample_rate=44100,
            total_duration=15.0,
        )
