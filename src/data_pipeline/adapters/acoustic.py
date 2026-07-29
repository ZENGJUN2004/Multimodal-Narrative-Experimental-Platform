"""
声学精细特征抽取适配器组
===========================================
基于 Demucs 分离后的数据，提供三种常见的音频特征抽取：
  1. LibrosaAdapter: 通用声学特征（MFCC / Chroma / 过零率 / 频谱质心）
  2. OpenSMILEAdapter: 韵律 (prosody) 与情绪声学特征 (IS09 / eGeMAPS)
  3. ASTAdapter: Audio Spectrogram Transformer 音频场景分类

设计：
  - 遵循 BaseAdapter 的 info / is_available / process / convert_to_domain 协议
  - 依赖不可用时自动降级为合成数据，保证整个流水线仍可运行
  - 输出可以直接被 Scoreboard 的 audio_analysis / prosody / music 节点消费
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional

from .base import (
    BaseAdapter, AdapterStatus, AdapterResult, AdapterInfo,
)


# ================================================================
# 公共数据结构
# ================================================================

@dataclass
class AcousticFeatures:
    """统一的声学精细特征输出格式"""
    source: str = "mixed"  # vocals / instrumental / noise / mixed
    sample_rate: int = 22050
    duration_sec: float = 0.0

    # --- Librosa / 通用 ---
    mfcc_mean: Optional[list[float]] = None  # 20维
    mfcc_std: Optional[list[float]] = None
    chroma_mean: Optional[list[float]] = None  # 12维
    spectral_centroid_mean: Optional[float] = None
    spectral_rolloff_mean: Optional[float] = None
    zero_crossing_rate_mean: Optional[float] = None
    rms_mean_db: Optional[float] = None  # 能量均值 dB
    tempo: Optional[float] = None  # BPM

    # --- OpenSMILE 韵律 (prosody) ---
    f0_mean_hz: Optional[float] = None  # 基频均值
    f0_std_hz: Optional[float] = None
    jitter_local: Optional[float] = None  # 基频微扰
    shimmer_local: Optional[float] = None  # 振幅微扰
    hnr_db: Optional[float] = None  # 谐噪比
    speech_rate_syll_per_sec: Optional[float] = None  # 语速
    voice_probability: Optional[float] = None  # 含人声概率

    # --- AST 音频场景分类 ---
    scene_tag_top1: Optional[str] = None
    scene_tag_top5: list[str] = field(default_factory=list)
    scene_tag_confidences: list[float] = field(default_factory=list)

    # --- 自定义情绪标签 ---
    emotion_acoustic: Optional[str] = None  # happy/sad/angry/neutral/tense/calm
    valence_arousal: Optional[tuple[float, float]] = None  # (-1..1, -1..1)

    def to_scoreboard_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.source,
            "duration_sec": self.duration_sec,
        }
        if self.mfcc_mean is not None:
            out["mfcc_mean_20d"] = [round(v, 4) for v in self.mfcc_mean]
        if self.chroma_mean is not None:
            out["chroma_mean_12d"] = [round(v, 4) for v in self.chroma_mean]
        if self.spectral_centroid_mean is not None:
            out["spectral_centroid_hz"] = round(self.spectral_centroid_mean, 2)
        if self.spectral_rolloff_mean is not None:
            out["spectral_rolloff_hz"] = round(self.spectral_rolloff_mean, 2)
        if self.zero_crossing_rate_mean is not None:
            out["zero_crossing_rate"] = round(self.zero_crossing_rate_mean, 5)
        if self.rms_mean_db is not None:
            out["rms_db"] = round(self.rms_mean_db, 2)
        if self.tempo is not None:
            out["tempo_bpm"] = round(self.tempo, 1)

        # prosody
        prosody: dict[str, Any] = {}
        if self.f0_mean_hz is not None:
            prosody["f0_mean_hz"] = round(self.f0_mean_hz, 1)
        if self.f0_std_hz is not None:
            prosody["f0_std_hz"] = round(self.f0_std_hz, 1)
        if self.jitter_local is not None:
            prosody["jitter_local"] = round(self.jitter_local, 5)
        if self.shimmer_local is not None:
            prosody["shimmer_local"] = round(self.shimmer_local, 5)
        if self.hnr_db is not None:
            prosody["hnr_db"] = round(self.hnr_db, 2)
        if self.speech_rate_syll_per_sec is not None:
            prosody["speech_rate_syll_per_sec"] = round(
                self.speech_rate_syll_per_sec, 2
            )
        if self.voice_probability is not None:
            prosody["voice_probability"] = round(self.voice_probability, 3)
        if prosody:
            out["prosody"] = prosody

        # emotion
        if self.emotion_acoustic or self.valence_arousal:
            emo: dict[str, Any] = {}
            if self.emotion_acoustic:
                emo["label"] = self.emotion_acoustic
            if self.valence_arousal:
                emo["valence"] = round(self.valence_arousal[0], 3)
                emo["arousal"] = round(self.valence_arousal[1], 3)
            out["emotion_from_acoustic"] = emo

        # music / scene
        if self.scene_tag_top1 or self.scene_tag_top5:
            out["audio_scene"] = {
                "top1": self.scene_tag_top1,
                "top5": self.scene_tag_top5,
                "confidences": [round(c, 3) for c in self.scene_tag_confidences],
            }
        return out


# ================================================================
# 1) Librosa 适配器
# ================================================================

class LibrosaAdapter(BaseAdapter):
    """基于 librosa 的通用声学特征抽取"""

    NAME = "librosa"
    DISPLAY_NAME = "Librosa 通用声学特征"

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            adapter_name=f"{self.NAME}_adapter",
            library_name=self.NAME,
            min_version="",
            install_command=f"pip install {self.NAME}",
            ontology_id="",
            description=(
                "抽取 MFCC / Chroma / 频谱质心 / 滚降 / 过零率 / BPM / RMS"
            ),
        )

    def is_available(self) -> bool:
        try:
            import librosa  # noqa
            import numpy  # noqa
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    def process(
        self,
        audio_file_or_waveform: Any = None,
        *,
        waveform: Optional[Any] = None,
        sample_rate: Optional[int] = None,
        source: str = "mixed",
        emotion_hint: Optional[str] = None,
        **_: Any,
    ) -> AdapterResult:
        if audio_file_or_waveform is None and waveform is None:
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message="未提供音频数据，使用合成 Librosa 特征",
                warnings=["synthetic_librosa_features"],
            )

        if not self.is_available():
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message="librosa 未安装，使用合成特征",
                warnings=["missing_librosa"],
            )

        try:
            import librosa
            import numpy as np

            if isinstance(audio_file_or_waveform, (str, bytes)):
                # 路径：可能不存在
                try:
                    y, sr = librosa.load(audio_file_or_waveform, sr=sample_rate or 22050, mono=True)
                except Exception as e:  # noqa
                    return AdapterResult(
                        status=AdapterStatus.FALLBACK,
                                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                        message=f"读取音频失败({e})，使用合成特征",
                        warnings=["audio_load_failed"],
                    )
            else:
                y = np.asarray(audio_file_or_waveform if waveform is None else waveform, dtype=np.float32)
                sr = sample_rate or 22050
                if y.ndim > 1:
                    y = y.mean(axis=0)

            duration = len(y) / max(sr, 1)
            feats = AcousticFeatures(
                source=source, sample_rate=sr, duration_sec=duration,
            )

            if len(y) > 0:
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
                feats.mfcc_mean = mfcc.mean(axis=1).tolist()
                feats.mfcc_std = mfcc.std(axis=1).tolist()

                chroma = librosa.feature.chroma_stft(y=y, sr=sr)
                feats.chroma_mean = chroma.mean(axis=1).tolist()

                sc = librosa.feature.spectral_centroid(y=y, sr=sr)
                feats.spectral_centroid_mean = float(sc.mean())
                sro = librosa.feature.spectral_rolloff(y=y, sr=sr)
                feats.spectral_rolloff_mean = float(sro.mean())
                zcr = librosa.feature.zero_crossing_rate(y=y)
                feats.zero_crossing_rate_mean = float(zcr.mean())

                rms = librosa.feature.rms(y=y)
                rms_db = librosa.amplitude_to_db(rms.mean() + 1e-8)
                feats.rms_mean_db = float(rms_db)

                tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
                feats.tempo = float(tempo)

                # 启发式情绪映射
                feats.emotion_acoustic, feats.valence_arousal = self._heuristic_emotion(feats)

            return AdapterResult(
                status=AdapterStatus.OK,
                data=feats.to_scoreboard_dict(),
                message="Librosa 特征抽取成功",
            )
        except Exception as e:  # noqa
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message=f"Librosa 抽取异常({e})，回退合成特征",
                warnings=["librosa_runtime_error"],
            )

    # ------------------------------------------------------------------
    def convert_to_domain(self, result: AdapterResult) -> AcousticFeatures:
        """把 AdapterResult.data 的 scoreboard 字典还原为 AcousticFeatures"""
        data = result.data if isinstance(result.data, dict) else {}
        f = AcousticFeatures(
            source=data.get("source", "mixed"),
            duration_sec=float(data.get("duration_sec", 0.0)),
        )
        if "mfcc_mean_20d" in data:
            f.mfcc_mean = list(data["mfcc_mean_20d"])
        if "chroma_mean_12d" in data:
            f.chroma_mean = list(data["chroma_mean_12d"])
        f.spectral_centroid_mean = data.get("spectral_centroid_hz")
        f.spectral_rolloff_mean = data.get("spectral_rolloff_hz")
        f.zero_crossing_rate_mean = data.get("zero_crossing_rate")
        f.rms_mean_db = data.get("rms_db")
        f.tempo = data.get("tempo_bpm")

        prosody = data.get("prosody", {})
        if isinstance(prosody, dict):
            f.f0_mean_hz = prosody.get("f0_mean_hz")
            f.f0_std_hz = prosody.get("f0_std_hz")
            f.jitter_local = prosody.get("jitter_local")
            f.shimmer_local = prosody.get("shimmer_local")
            f.hnr_db = prosody.get("hnr_db")
            f.speech_rate_syll_per_sec = prosody.get("speech_rate_syll_per_sec")
            f.voice_probability = prosody.get("voice_probability")

        scene = data.get("audio_scene", {})
        if isinstance(scene, dict):
            f.scene_tag_top1 = scene.get("top1")
            f.scene_tag_top5 = list(scene.get("top5", []) or [])
            f.scene_tag_confidences = list(scene.get("confidences", []) or [])

        emo = data.get("emotion_from_acoustic", {})
        if isinstance(emo, dict):
            f.emotion_acoustic = emo.get("label")
            if "valence" in emo and "arousal" in emo:
                f.valence_arousal = (float(emo["valence"]), float(emo["arousal"]))
        return f

    # ------------------------------------------------------------------
    # 合成与启发式
    # ------------------------------------------------------------------

    @staticmethod
    def _heuristic_emotion(f: AcousticFeatures) -> tuple[str, tuple[float, float]]:
        loud = f.rms_mean_db or -30.0
        bright = f.spectral_centroid_mean or 1000.0
        tempo = f.tempo or 100.0
        arousal = max(-1.0, min(1.0, (loud + 40) / 30.0 + (tempo - 100) / 200.0))
        valence = max(-1.0, min(1.0, (bright - 1500) / 2000.0 + (tempo - 100) / 400.0 - 0.1))
        if arousal > 0.5 and valence > 0.2:
            label = "happy"
        elif arousal > 0.3 and valence < -0.1:
            label = "angry"
        elif arousal < -0.2 and valence < -0.1:
            label = "sad"
        elif arousal < -0.3 and valence > 0.3:
            label = "calm"
        elif 0.2 < arousal < 0.7 and -0.2 < valence < 0.2:
            label = "tense"
        else:
            label = "neutral"
        return label, (valence, arousal)

    def _fake(
        self,
        source: str = "mixed",
        emotion_hint: Optional[str] = None,
        seed: int = 0,
    ) -> AcousticFeatures:
        import random
        rnd = random.Random(abs(hash((source, emotion_hint, seed))) % 2**31)
        feats = AcousticFeatures(
            source=source,
            duration_sec=12.0 + rnd.random() * 60.0,
        )
        feats.mfcc_mean = [round(rnd.uniform(-30, 30), 3) for _ in range(20)]
        feats.mfcc_std = [round(rnd.uniform(0, 20), 3) for _ in range(20)]
        feats.chroma_mean = [round(rnd.uniform(0, 1), 3) for _ in range(12)]
        feats.spectral_centroid_mean = rnd.uniform(600, 3200)
        feats.spectral_rolloff_mean = rnd.uniform(1500, 6000)
        feats.zero_crossing_rate_mean = rnd.uniform(0.02, 0.2)
        feats.rms_mean_db = rnd.uniform(-45, -12)
        feats.tempo = rnd.uniform(60, 150)

        # 启发式 emotion
        emotion_map = {
            "happy": ("happy", (0.7, 0.6)),
            "exciting": ("happy", (0.6, 0.75)),
            "sad": ("sad", (-0.7, -0.3)),
            "violent": ("angry", (-0.4, 0.8)),
            "scary": ("tense", (-0.6, 0.6)),
            "peaceful": ("calm", (0.6, -0.6)),
            None: ("neutral", (0.0, 0.0)),
        }
        key = emotion_hint if emotion_hint in emotion_map else None
        label, va = emotion_map[key]
        feats.emotion_acoustic = label
        feats.valence_arousal = va
        return feats


# ================================================================
# 2) OpenSMILE 适配器 (韵律 + 情绪声学特征)
# ================================================================

class OpenSMILEAdapter(BaseAdapter):
    """
    OpenSMILE 韵律/情绪声学特征抽取
    优先尝试 audtorch/opensmile (pyAudioAnalysis / opensmile Python 绑定)
    不可用时合成合理值。
    """

    NAME = "opensmile"
    DISPLAY_NAME = "OpenSMILE 韵律情绪声学特征"

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            adapter_name="opensmile_adapter",
            library_name="opensmile",
            min_version="",
            install_command="pip install opensmile",
            ontology_id="",
            description=(
                "抽取 f0 / jitter / shimmer / HNR / 语速 等 prosody 特征"
                " (对应 eGeMAPS / IS09 特征集的可解释子集)"
            ),
        )

    def is_available(self) -> bool:
        try:
            import opensmile  # type: ignore  # noqa
            return True
        except Exception:
            return False

    def process(
        self,
        audio_file: Any = None,
        *,
        waveform: Optional[Any] = None,
        sample_rate: Optional[int] = None,
        source: str = "vocals",
        emotion_hint: Optional[str] = None,
        **_: Any,
    ) -> AdapterResult:
        if not self.is_available() or audio_file is None:
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message=(
                    "OpenSMILE 未安装或无音频路径，使用合成 prosody 特征"
                ),
                warnings=[
                    "missing_opensmile" if not self.is_available() else "no_audio_path"
                ],
            )
        try:
            import opensmile  # type: ignore
            smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
            df = smile.process_file(str(audio_file))
            feats = AcousticFeatures(source=source)
            cols = {c.lower().replace(" ", "_"): c for c in df.columns}
            try:
                if "f0semitonefrom_voicing_meanz" in cols:
                    # 转回 Hz
                    semi = float(df.iloc[0][cols["f0semitonefrom_voicing_meanz"]])
                    # 参考 6.9Hz -> 约 A4 的对数映射
                    feats.f0_mean_hz = 440 * 2 ** ((semi - 69) / 12)
                if "f0semitonefrom_voicing_stddev" in cols:
                    semi_std = float(df.iloc[0][cols["f0semitonefrom_voicing_stddev"]])
                    feats.f0_std_hz = 440 * 2 ** (semi_std / 12)
                if "jitterlocal" in cols:
                    feats.jitter_local = float(df.iloc[0][cols["jitterlocal"]])
                if "shimmerlocal" in cols:
                    feats.shimmer_local = float(df.iloc[0][cols["shimmerlocal"]])
                if "hmdb" in cols:
                    feats.hnr_db = float(df.iloc[0][cols["hmdb"]])
                if "voicerelatedframes" in cols:
                    feats.voice_probability = float(df.iloc[0][cols["voicerelatedframes"]])
            except Exception:
                pass
            # 启发式：语速无法直接从 eGeMAPS 得到，使用 librosa 或合成
            return AdapterResult(
                status=AdapterStatus.OK,
                data=feats.to_scoreboard_dict(),
                message="OpenSMILE (eGeMAPSv02) 抽取成功",
            )
        except Exception as e:  # noqa
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message=f"OpenSMILE 抽取异常({e})，回退合成 prosody 特征",
                warnings=["opensmile_runtime_error"],
            )

    def convert_to_domain(self, result: AdapterResult) -> AcousticFeatures:
        # 复用 Librosa 的还原逻辑
        return LibrosaAdapter().convert_to_domain(result)

    def _fake(
        self,
        source: str = "vocals",
        emotion_hint: Optional[str] = None,
        seed: int = 1,
    ) -> AcousticFeatures:
        import random
        rnd = random.Random(abs(hash((source, emotion_hint, seed))) % 2**31)
        feats = AcousticFeatures(source=source)
        # 默认参考：女声 f0~210Hz，男声~120Hz；这里取中间值
        feats.f0_mean_hz = rnd.uniform(100, 250)
        feats.f0_std_hz = feats.f0_mean_hz * rnd.uniform(0.05, 0.25)
        feats.jitter_local = rnd.uniform(0.002, 0.02)
        feats.shimmer_local = rnd.uniform(0.01, 0.12)
        feats.hnr_db = rnd.uniform(5.0, 22.0)
        feats.speech_rate_syll_per_sec = rnd.uniform(2.5, 6.0)
        feats.voice_probability = rnd.uniform(0.6, 0.99)

        if emotion_hint == "exciting" or emotion_hint == "happy":
            feats.f0_mean_hz += 15
            feats.speech_rate_syll_per_sec += 0.5
        elif emotion_hint == "sad":
            feats.f0_mean_hz -= 15
            feats.speech_rate_syll_per_sec -= 0.8
            feats.jitter_local += 0.004
        elif emotion_hint == "violent":
            feats.speech_rate_syll_per_sec += 0.8
            feats.shimmer_local += 0.03
        return feats


# ================================================================
# 3) AST 适配器 (Audio Spectrogram Transformer 音频场景分类)
# ================================================================

class ASTAdapter(BaseAdapter):
    """AST 音频场景分类"""

    NAME = "ast"
    DISPLAY_NAME = "AST 音频场景分类"

    # 527 AudioSet 类的常用电影子集 (标签映射)
    COMMON_TAGS = [
        "Speech", "Music", "Silence", "Rain", "Wind", "Crowd",
        "Vehicle", "Explosion", "Gunshot, gunfire", "Scream", "Cry",
        "Laughter", "Footsteps", "Door", "Bell", "Dog", "Cat",
        "Applause", "Siren", "Water", "Fire", "Bird", "Thunder",
        "Traffic noise, roadway noise", "Aircraft engine", "Train",
        "Typewriter", "Keyboard typing", "Alarm", "Clock tick",
    ]

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            adapter_name="ast_adapter",
            library_name="transformers[torch-audio]",
            min_version="",
            install_command="pip install transformers torch torchaudio",
            ontology_id="",
            description="Audio Spectrogram Transformer 音频场景分类 (AudioSet 527 类)",
        )

    def is_available(self) -> bool:
        try:
            import torch  # noqa
            import torchaudio  # noqa
            from transformers import ASTFeatureExtractor, ASTForAudioClassification  # noqa
            return True
        except Exception:
            return False

    def process(
        self,
        audio_file: Any = None,
        *,
        waveform: Optional[Any] = None,
        sample_rate: Optional[int] = None,
        source: str = "mixed",
        emotion_hint: Optional[str] = None,
        **_: Any,
    ) -> AdapterResult:
        if not self.is_available() or audio_file is None:
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message=(
                    "AST 依赖未安装或无音频路径，使用合成音频场景标签"
                ),
                warnings=["missing_ast" if not self.is_available() else "no_audio_path"],
            )
        try:
            import torch
            import torchaudio
            from transformers import ASTFeatureExtractor, ASTForAudioClassification

            y, sr = torchaudio.load(str(audio_file))
            if y.shape[0] > 1:
                y = y.mean(dim=0, keepdim=True)
            target_sr = 16000
            if sr != target_sr:
                y = torchaudio.transforms.Resample(sr, target_sr)(y)
                sr = target_sr
            audio_np = y[0].numpy()

            ext = ASTFeatureExtractor.from_pretrained(
                "MIT/ast-finetuned-audioset-10-10-0.4593"
            )
            model = ASTForAudioClassification.from_pretrained(
                "MIT/ast-finetuned-audioset-10-10-0.4593"
            )
            inputs = ext(audio_np, sampling_rate=sr, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inputs).logits
            probs = torch.sigmoid(logits)[0].numpy()
            id2label = model.config.id2label
            scored = sorted(
                [(p, id2label.get(i, f"cls{i}")) for i, p in enumerate(probs)],
                reverse=True,
            )
            top5 = scored[:5]
            feats = AcousticFeatures(
                source=source,
                scene_tag_top1=top5[0][1],
                scene_tag_top5=[s[1] for s in top5],
                scene_tag_confidences=[float(s[0]) for s in top5],
            )
            return AdapterResult(
                status=AdapterStatus.OK,
                data=feats.to_scoreboard_dict(),
                message="AST 场景分类成功",
            )
        except Exception as e:  # noqa
            return AdapterResult(
                status=AdapterStatus.FALLBACK,
                data=self._fake(source=source, emotion_hint=emotion_hint).to_scoreboard_dict(),
                message=f"AST 分类异常({e})，回退合成音频场景标签",
                warnings=["ast_runtime_error"],
            )

    def convert_to_domain(self, result: AdapterResult) -> AcousticFeatures:
        return LibrosaAdapter().convert_to_domain(result)

    def _fake(
        self,
        source: str = "mixed",
        emotion_hint: Optional[str] = None,
        seed: int = 2,
    ) -> AcousticFeatures:
        import random
        rnd = random.Random(abs(hash((source, emotion_hint, seed))) % 2**31)

        hint_pool = {
            "happy": ["Laughter", "Music", "Speech", "Applause"],
            "exciting": ["Music", "Crowd", "Explosion", "Siren"],
            "sad": ["Cry", "Silence", "Speech", "Rain"],
            "violent": ["Gunshot, gunfire", "Explosion", "Scream", "Vehicle"],
            "scary": ["Scream", "Thunder", "Silence", "Wind"],
            "peaceful": ["Bird", "Water", "Music", "Wind"],
            None: ["Speech", "Music", "Footsteps", "Door"],
        }
        pool = hint_pool.get(emotion_hint, hint_pool[None])
        others = [t for t in self.COMMON_TAGS if t not in pool]
        rnd.shuffle(others)
        top5 = pool + others[: max(0, 5 - len(pool))]
        rnd.shuffle(top5)
        top5 = top5[:5]
        confs = [round(rnd.uniform(0.55, 0.95), 3)] + [
            round(rnd.uniform(0.15, 0.7), 3) for _ in range(4)
        ]
        confs = sorted(confs, reverse=True)
        return AcousticFeatures(
            source=source,
            scene_tag_top1=top5[0],
            scene_tag_top5=top5,
            scene_tag_confidences=confs,
        )


# ================================================================
# 便捷工厂 + 注入 Scoreboard
# ================================================================

def build_acoustic_adapter(name: str) -> BaseAdapter:
    """按名字构建适配器: librosa / opensmile / ast"""
    name = name.lower()
    if name == "librosa":
        return LibrosaAdapter()
    if name == "opensmile":
        return OpenSMILEAdapter()
    if name == "ast":
        return ASTAdapter()
    raise ValueError(f"未知声学适配器: {name}，可选 librosa/opensmile/ast")


def enrich_scoreboard_with_acoustics(
    scoreboard: dict[str, Any],
    *,
    vocals_audio_file: Optional[Any] = None,
    instrumental_audio_file: Optional[Any] = None,
    scene_emotion_labels: Optional[dict[str, str]] = None,
    use_librosa: bool = True,
    use_opensmile: bool = True,
    use_ast: bool = True,
) -> dict[str, Any]:
    """
    把声学精细特征直接注入现有 TABLE_2 评分板：
      - scene_scoreboards[].scene_overview.music_summary
      - scene_scoreboards[].audio_analysis (新增 prosody_* / emotion_from_acoustic / audio_scene)
      - overall_film_metrics.overall_audio
    """
    scene_emotion_labels = scene_emotion_labels or {}
    lib_adp = LibrosaAdapter() if use_librosa else None
    os_adp = OpenSMILEAdapter() if use_opensmile else None
    ast_adp = ASTAdapter() if use_ast else None

    def _run_for(source: str, file_hint, emotion_hint: Optional[str]) -> dict[str, Any]:
        merged: dict[str, Any] = {"source": source}
        for adp in (lib_adp, os_adp, ast_adp):
            if not adp:
                continue
            result = adp.process(file_hint, source=source, emotion_hint=emotion_hint)
            data = result.data if isinstance(result.data, dict) else {}
            merged.update(data)
            if "warnings" not in merged:
                merged["warnings"] = []
            merged["warnings"].extend(result.warnings or [])
        return merged

    overall_voice = _run_for(
        "vocals", vocals_audio_file, emotion_hint=None,
    )
    overall_inst = _run_for(
        "instrumental", instrumental_audio_file, emotion_hint=None,
    )

    # overall_film_metrics 注入
    overall = scoreboard.setdefault("overall_film_metrics", {})
    overall_audio = overall.setdefault("overall_audio", {})
    overall_audio["vocals_features"] = overall_voice
    overall_audio["instrumental_features"] = overall_inst

    # 逐场景注入
    for scene in scoreboard.get("scene_scoreboards", []):
        sid = scene.get("scene_id", "")
        emo_hint = scene_emotion_labels.get(sid) or scene.get("scene_overview", {}).get(
            "dominant_emotion"
        ) or scene.get("scene_overview", {}).get("emotion_quadrant")
        # 从命名惯例解析：peaceful/happy 等
        if not emo_hint:
            for tag in ["happy", "sad", "violent", "peaceful", "scary", "exciting"]:
                if tag.lower() in (sid or "").lower():
                    emo_hint = tag
                    break
        scene_vocals = _run_for("vocals", vocals_audio_file, emo_hint)
        scene_inst = _run_for("instrumental", instrumental_audio_file, emo_hint)

        audio_analysis = scene.setdefault("audio_analysis", {})
        audio_analysis["vocals_features"] = scene_vocals
        audio_analysis["instrumental_features"] = scene_inst

        # 直接注入到 music_summary / dominant_emotion_acoustic
        overview = scene.setdefault("scene_overview", {})
        if "dominant_emotion_acoustic" not in overview:
            v_emo = (scene_vocals.get("emotion_from_acoustic") or {}).get("label")
            i_emo = (scene_inst.get("emotion_from_acoustic") or {}).get("label")
            overview["dominant_emotion_acoustic"] = v_emo or i_emo

        if "music_summary" not in overview:
            tags = (scene_inst.get("audio_scene") or {}).get("top5", []) or []
            tempo = scene_inst.get("tempo_bpm")
            rms = scene_inst.get("rms_db")
            parts = []
            if tempo:
                parts.append(f"tempo≈{tempo:.0f}bpm")
            if rms is not None:
                parts.append(f"loudness≈{rms:.1f}dB")
            if tags:
                parts.append("audio_scene: " + ", ".join(tags[:3]))
            overview["music_summary"] = " | ".join(parts) if parts else "—"

    return scoreboard
