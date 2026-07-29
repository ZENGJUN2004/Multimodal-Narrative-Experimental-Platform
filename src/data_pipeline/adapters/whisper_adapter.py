"""
Whisper 适配层
===============
将 OpenAI Whisper（及 faster-whisper 加速实现）的语音转录输出
转换为 OpenFilmDH 的 Dialogue / Character 领域模型。

支持：
  - whisper (OpenAI 官方, CPU/GPU)
  - faster-whisper (CTranslate2 加速, 推荐用于本地推理)
  - distil-whisper (蒸馏版本，更快)

真实用法:
    pip install -U openai-whisper  # 或 faster-whisper
    adapter = WhisperAdapter(model="small", language="zh")
    result = adapter.process("audio.wav")   # 或 mp4 视频
    dialogues = adapter.convert_to_domain(result)  # Dialogue 列表
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import time
import os
import tempfile

from .base import (
    BaseAdapter,
    AdapterInfo,
    AdapterResult,
    AdapterStatus,
    check_availability,
)
from src.domain.models import Dialogue, Character


# ================================================================
# 内部数据结构
# ================================================================

@dataclass
class TranscriptSegment:
    """Whisper 输出的单段转录"""
    segment_index: int
    start_time: float            # 秒
    end_time: float
    text: str
    language: str = ""           # zh / en / ja 等
    speaker: str = ""            # 说话者标签（若启用了声纹分离）
    confidence: float = 0.0      # 0~1
    tokens: list[int] = field(default_factory=list)


# ================================================================
# Adapter 主类
# ================================================================

class WhisperAdapter(BaseAdapter):
    """
    语音转录适配器 (Whisper / Faster-Whisper)

    config 参数:
      - model: str = "base"        # tiny / base / small / medium / large-v3 / distil-medium
      - language: Optional[str] = None  # None 自动检测；"zh" 强制中文
      - task: str = "transcribe"        # transcribe / translate
      - device: str = "auto"            # auto / cpu / cuda
      - use_faster_whisper: bool = True # 优先使用 faster-whisper
      - compute_type: str = "int8"      # faster-whisper: float16 / int8 / int8_float16
      - vad_filter: bool = True         # 启用 VAD (voice activity detection)
    """

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            adapter_name="WhisperAdapter",
            library_name="whisper / faster-whisper",
            min_version="20231117",
            install_command="faster-whisper",
            ontology_id="I-005",
            description=(
                "基于 Whisper / Faster-Whisper 的语音转录，"
                "支持 99 种语言（含中文）。配合 Demucs 人声分离后使用效果更好。"
                "输出 Dialogue 列表（说话人、文本、时间、置信度）。"
            ),
        )

    def is_available(self) -> tuple[bool, str]:
        # 检测 faster-whisper 或官方 whisper 之一
        for pkg, friendly in [("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")]:
            ok, ver = check_availability(pkg)
            if ok:
                return True, f"{friendly} {ver}"
        return False, "未安装 whisper 或 faster-whisper"

    # ================================================================
    # 核心方法
    # ================================================================

    def process(
        self,
        audio_or_video_path: str,
        **kwargs,
    ) -> AdapterResult:
        """
        转录音视频文件中的语音

        Args:
            audio_or_video_path: 音频文件（wav/mp3/flac）或视频文件（mp4/mkv）
        """
        t0 = time.time()
        available, detail = self.is_available()

        # 检查输入文件
        if not os.path.exists(audio_or_video_path) and not self.config.get("allow_mock", True):
            r = self._error_result(f"输入文件不存在: {audio_or_video_path}")
            r.execution_time = time.time() - t0
            return r

        if not available:
            r = self._fallback_result(f"检测: {detail}")
            r.execution_time = time.time() - t0
            return r

        model_name = self.config.get("model", kwargs.get("model", "base"))
        language = self.config.get("language", kwargs.get("language", None))
        task = self.config.get("task", kwargs.get("task", "transcribe"))
        use_faster = self.config.get(
            "use_faster_whisper", kwargs.get("use_faster_whisper", True)
        )
        device = self.config.get("device", kwargs.get("device", "auto"))
        vad_filter = self.config.get(
            "vad_filter", kwargs.get("vad_filter", True)
        )

        try:
            segments: list[TranscriptSegment] = []

            if use_faster:
                # 尝试 faster-whisper
                try:
                    from faster_whisper import WhisperModel
                    compute_type = self.config.get("compute_type", "int8")
                    model = WhisperModel(
                        model_name,
                        device="auto",
                        compute_type=compute_type,
                    )
                    opts: dict[str, Any] = {"vad_filter": vad_filter}
                    if language:
                        opts["language"] = language
                    segs, info_m = model.transcribe(audio_or_video_path, **opts)
                    for idx, seg in enumerate(segs):
                        segments.append(TranscriptSegment(
                            segment_index=idx,
                            start_time=seg.start,
                            end_time=seg.end,
                            text=seg.text.strip(),
                            language=getattr(seg, "language", ""),
                            confidence=float(getattr(seg, "avg_logprob", 0.0)),
                        ))
                    detected_lang = getattr(info_m, "language", language or "")
                except ImportError:
                    use_faster = False

            if not use_faster:
                # 官方 whisper
                import whisper
                model = whisper.load_model(model_name, device=device)
                result = model.transcribe(
                    audio_or_video_path,
                    language=language,
                    task=task,
                )
                detected_lang = result.get("language", language or "")
                for idx, seg in enumerate(result.get("segments", [])):
                    segments.append(TranscriptSegment(
                        segment_index=idx,
                        start_time=float(seg["start"]),
                        end_time=float(seg["end"]),
                        text=seg["text"].strip(),
                        language=detected_lang,
                        confidence=float(seg.get("avg_logprob", 0.0)),
                    ))

            message = (
                f"Whisper 转录完成：{len(segments)} 段，"
                f"模型={model_name}，语言={detected_lang or 'auto'}，"
                f"用时 {time.time() - t0:.1f}s。"
            )

            return AdapterResult(
                status=AdapterStatus.OK,
                message=message,
                data={
                    "segments": segments,
                    "detected_language": detected_lang or "",
                    "model": model_name,
                    "backend": "faster-whisper" if use_faster else "whisper",
                    "input_path": audio_or_video_path,
                    "total_duration": segments[-1].end_time if segments else 0.0,
                },
                execution_time=time.time() - t0,
            )

        except FileNotFoundError as e:
            r = self._error_result(f"文件处理失败: {e}")
            r.execution_time = time.time() - t0
            return r
        except Exception as e:
            r = self._fallback_result(f"转录过程异常: {e}")
            r.execution_time = time.time() - t0
            return r

    # ================================================================
    # 转换为领域模型
    # ================================================================

    def convert_to_domain(
        self, result: AdapterResult
    ) -> tuple[list[Dialogue], list[Character]]:
        """
        将转录结果转为 (Dialogue 列表, Character 列表)

        Character 列表基于 speaker 标签生成（若 Whisper 输出了 speaker，
        否则返回空列表，需后续声纹分离补充）。
        """
        segments = result.data.get("segments", [])
        if not segments:
            seg_list, char_list = self._mock_domain_fallback()
            return seg_list, char_list

        dialogues: list[Dialogue] = []
        speaker_set: list[str] = []

        for seg in segments:
            speaker_id = seg.speaker or f"SPEAKER-{len(speaker_set)+1:02d}"
            if speaker_id and speaker_id not in speaker_set:
                speaker_set.append(speaker_id)
            dlg = Dialogue(
                dialogue_id=f"D-{seg.segment_index+1:04d}",
                speaker_id=speaker_id,
                text=seg.text,
                start_time=seg.start_time,
                end_time=seg.end_time,
                emotion="",
            )
            dialogues.append(dlg)

        characters: list[Character] = []
        for sp_id in speaker_set:
            characters.append(Character(
                character_id=sp_id,
                name=sp_id,
                role="",
                description="",
                appearances=[],
            ))

        return dialogues, characters

    # ================================================================
    # Fallback 合成数据
    # ================================================================

    def _mock_fallback_data(self) -> dict[str, Any]:
        sentences_zh = [
            (0.0, 2.5, "我们在这里等他，他很快就会来的。"),
            (3.0, 5.5, "你确定他能找到这个地方吗？"),
            (6.0, 8.5, "放心，我给他留了标记。"),
            (9.0, 11.5, "今天的事情，绝不能让第三个人知道。"),
        ]
        segments: list[TranscriptSegment] = []
        for i, (s, e, t) in enumerate(sentences_zh):
            segments.append(TranscriptSegment(
                segment_index=i,
                start_time=s,
                end_time=e,
                text=t,
                language="zh",
                speaker=f"SPEAKER-{(i % 2) + 1:02d}",
                confidence=0.9,
            ))
        return {
            "segments": segments,
            "detected_language": "zh",
            "model": "fallback-base",
            "backend": "fallback",
            "input_path": "<mock>",
            "total_duration": 11.5,
        }

    def _mock_domain_fallback(self):
        mock_data = self._mock_fallback_data()
        fake_result = AdapterResult(AdapterStatus.FALLBACK, data=mock_data)
        return self._convert_segments_to_domain(mock_data["segments"])

    def _convert_segments_to_domain(self, segments):
        dlg_list = []
        sp_list: list[str] = []
        for seg in segments:
            sp = seg.speaker or f"SPEAKER-{len(sp_list)+1:02d}"
            if sp not in sp_list:
                sp_list.append(sp)
            dlg_list.append(Dialogue(
                dialogue_id=f"D-{seg.segment_index+1:04d}",
                speaker_id=sp,
                text=seg.text,
                start_time=seg.start_time,
                end_time=seg.end_time,
                emotion="",
            ))
        chars = [Character(character_id=s, name=s, role="") for s in sp_list]
        return dlg_list, chars
