"""
CPI 管道运行器 (CPIPipelineRunner)
===================================
Phase 2 核心：将 Phase 1 数据底座与 CPI 算法、G-010 叙事计算引擎无缝串联。

流水线：
  原始视频（或半真实合成帧）
    │
    ▼  DataPipeline (Phase 1)
  FilmObject (含 Shot 列表) + 抽帧 + 音频
    │
    ▼  CPIPipelineRunner._extract_per_shot_features
  逐镜头：
    - 代表帧 CLIP 视觉嵌入
    - 音频段 CLAP 音频嵌入
    - 代表帧锚点空间 VA 坐标
    - 相邻帧光流 motion_score
    - 音频段 RMS 能量（统计归一化+sigmoid）
    │
    ▼  AudioVisualCounterpointAnalyzer
  逐镜头 CPI 结果字典（CPI, S_emo, S_sem, S_rhy, relation, 锚点 TOP-1）
    │
    ▼  CPIBridge → NarrativeComputingEngine.analyze_counterpoint
  逐镜头 NKO (G-008) + 理论映射 (G-009) + 知识图谱 (A-003)
    │
    ▼
  引擎状态更新，支持后续 RAG / 推理 / 报告

两种数据源：
  - Real mode   : 接收真实视频路径（依赖 decord/opencv + librosa/ffmpeg）
  - SemiReal mode : 用 SemiRealGenerator 生成语义性合成帧序列 +
                    合成音频数组，完整跑通公式和流程（不依赖大模型权重）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import os

from src.infrastructure.plugin import Module
from src.data_pipeline import DataPipeline, PipelineResult
from src.domain.models import FilmObject, Shot
from src.core.anchor_texts import ALL_ANCHOR_TEXTS
from src.integration.cpi_bridge import CPIBridge
from src.narrative_computing import (
    NarrativeComputingEngine, NarrativeKnowledgeObject,
)
from PIL import Image
import numpy as np
import torch


# ============================================================
# 逐镜头CPI特征与结果结构
# ============================================================

@dataclass
class ShotCPIInput:
    """单个镜头喂给 CPI 分析器所需的全部特征"""
    shot_id: str
    visual_feat: Any               # torch.Tensor [D_v] — CLIP 视觉嵌入
    audio_feat: Any                # torch.Tensor [D_a] — CLAP 音频嵌入
    v_va: list[float]              # 视觉的 VA 坐标 [valence, arousal]
    a_va: list[float]              # 音频的 VA 坐标 [valence, arousal]
    motion_score: float            # [0,1] — 光流/差异计算的视觉运动分数
    audio_energy_score: float      # [0,1] — 统计归一化的音频能量分数
    representative_frame: Optional[Image.Image] = None
    frames: list[Image.Image] = field(default_factory=list)


@dataclass
class ShotCPIResult:
    """单个镜头的 CPI 结果 + 对应 NKO"""
    shot_id: str
    cpi_result: dict
    input_snapshot: Optional[ShotCPIInput] = None
    nko: Optional[NarrativeKnowledgeObject] = None

    def to_dict(self) -> dict:
        snap = None
        if self.input_snapshot is not None:
            snap = {
                "shot_id": self.input_snapshot.shot_id,
                "v_va": list(self.input_snapshot.v_va),
                "a_va": list(self.input_snapshot.a_va),
                "motion_score": float(self.input_snapshot.motion_score),
                "audio_energy_score": float(self.input_snapshot.audio_energy_score),
            }
        return {
            "shot_id": self.shot_id,
            "cpi_result": self.cpi_result,
            "input_snapshot": snap,
            "nko": self.nko.to_dict() if self.nko else None,
        }


# ============================================================
# 特征抽取适配层（DataPipeline 产出 → ShotCPIInput 列表）
# ============================================================

class ShotFeatureAdapter:
    """
    将 DataPipeline 产出的 FilmObject+frames+audio 适配为逐镜头 CPI 特征。

    双模式：
      - real      : 使用真实 CLIP/CLAP 模型提取特征
      - simulated : 用场景文本+随机种子构造可复现的"伪嵌入"，
                    保证 CPI 公式完整运行但不依赖大模型权重
    """

    def __init__(self, mode: str = "simulated", seed: int = 42,
                 sim_cluster_centers: Optional[dict[str, np.ndarray]] = None):
        if mode not in ("real", "simulated"):
            raise ValueError(f"未知 mode: {mode}")
        self.mode = mode
        self.seed = seed
        self._extractor = None     # MultimodalFeatureExtractor（real mode 懒加载）
        # simulated 模式下由外部注入 analyzer 的锚点簇中心，保证 _hint_offset 与
        # analyzer 锚点簇对齐，从而让 JS(S_sem) 产生可观测的区分度
        self.sim_cluster_centers = sim_cluster_centers or {}

    # ----- 公共 API -----

    def adapt(
        self,
        pipeline_result: PipelineResult,
        frames: list[Image.Image],
        timestamps: list[float],
        audio: Optional[np.ndarray] = None,
        sr: int = 48000,
        scene_hints: Optional[dict[str, str]] = None,
    ) -> list[ShotCPIInput]:
        """
        Args:
            pipeline_result: DataPipeline.process*() 的返回
            frames: 抽帧列表（start_frame/end_frame 是此列表的下标）
            timestamps: 每帧时间码
            audio: 音频数组；None 时用合成音频
            sr: 音频采样率
            scene_hints: {shot_id: scene_emotion_hint}，simulated 模式下
                         用来构造不同分布的伪嵌入
        """
        scene_hints = scene_hints or {}
        shots = pipeline_result.film.shots
        frame_index_mapping = self._build_frame_index_mapping(pipeline_result, frames, timestamps)

        if self.mode == "real":
            return self._adapt_real(shots, frames, frame_index_mapping,
                                    audio, sr, scene_hints)
        return self._adapt_simulated(shots, frames, frame_index_mapping,
                                     audio, sr, scene_hints)

    # ----- simulated 模式（保证公式完整运行，不依赖大模型）-----

    def _adapt_simulated(
        self,
        shots: list[Shot],
        frames: list[Image.Image],
        frame_idx_map: dict[str, tuple[int, int]],
        audio: Optional[np.ndarray], sr: int,
        scene_hints: dict[str, str],
    ) -> list[ShotCPIInput]:
        rng = np.random.default_rng(self.seed)
        anchor_count = len(ALL_ANCHOR_TEXTS)
        results: list[ShotCPIInput] = []
        # 锚点文本 -> 情感指数（simulated VA 构造用）
        anchor_emo_index = self._anchor_emo_index_synthetic()

        for shot in shots:
            start_f, end_f = frame_idx_map.get(shot.shot_id, (0, max(1, len(frames))))
            shot_frames = frames[start_f:end_f] if start_f < len(frames) else []

            # ---- 伪嵌入（基于场景hint偏移，保证跨镜头有区分度）----
            hint = scene_hints.get(shot.shot_id, "neutral")
            # 把 str hash 转为非负整数：用 Python int 取模保证可复现且非负
            shot_seed = (self.seed + abs(hash(shot.shot_id)) % (10**9)) % (2**31 - 1)
            shot_rng = np.random.default_rng(shot_seed)
            v_vec = shot_rng.normal(0, 1, 512).astype(np.float32)
            a_vec = shot_rng.normal(0, 1, 512).astype(np.float32)
            # 基于 hint 叠加偏移，使不同场景匹配 TOP-1 锚点有区分度
            # simulated 模式使用实例方法 _hint_offset_for（复用 analyzer 注入的簇中心）
            v_vec += self._hint_offset_for(hint, 512)
            audio_hint = ShotFeatureAdapter._audio_cp_hint(hint)
            a_vec += self._hint_offset_for(audio_hint, 512)
            v_vec /= np.linalg.norm(v_vec) + 1e-8
            a_vec /= np.linalg.norm(a_vec) + 1e-8
            v_feat = torch.from_numpy(v_vec)
            a_feat = torch.from_numpy(a_vec)

            # ---- VA 坐标 ----
            v_va = self._synthetic_va_from_hint(hint, "v", shot_rng)
            a_va = self._synthetic_va_from_hint(self._audio_cp_hint(hint), "a", shot_rng)

            # ---- motion_score：真实计算帧间像素差异 ----
            motion_score = self._compute_motion_score_simulated(shot_frames)

            # ---- audio_energy_score：用 audio 真实计算或合成 ----
            # ---- audio_energy_score：对位场景强制用合成值，其余用真实音频计算 ----
            audio_hint = ShotFeatureAdapter._audio_cp_hint(hint)
            is_counterpoint = audio_hint != hint
            if is_counterpoint:
                # 对位场景：强制用 synthetic 低能量值，与高 motion 产生 S_rhy 失配
                energy = self._synthetic_audio_energy(audio_hint, shot_rng)
                # 对位场景：motion 拉到高值，与低 energy 形成强 S_rhy 失配
                motion_score = max(motion_score, 0.82)
            elif audio is not None and len(audio) > 0:
                audio_seg = self._slice_audio(audio, sr, shot.start_time, shot.end_time)
                energy = self._real_audio_energy(audio_seg)
            else:
                energy = self._synthetic_audio_energy(hint, shot_rng)

            results.append(ShotCPIInput(
                shot_id=shot.shot_id,
                visual_feat=v_feat,
                audio_feat=a_feat,
                v_va=v_va,
                a_va=a_va,
                motion_score=motion_score,
                audio_energy_score=energy,
                representative_frame=shot_frames[len(shot_frames)//2] if shot_frames else None,
                frames=shot_frames,
            ))
        return results

    # ----- real 模式（需要 CLIP/CLAP 权重，按需懒加载）-----

    def _adapt_real(
        self,
        shots: list[Shot],
        frames: list[Image.Image],
        frame_idx_map: dict[str, tuple[int, int]],
        audio: Optional[np.ndarray], sr: int,
        scene_hints: dict[str, str],
    ) -> list[ShotCPIInput]:
        self._ensure_real_extractor()
        assert self._extractor is not None
        results: list[ShotCPIInput] = []

        for shot in shots:
            start_f, end_f = frame_idx_map.get(shot.shot_id, (0, max(1, len(frames))))
            shot_frames = frames[start_f:end_f] if start_f < len(frames) else []
            if not shot_frames:
                continue
            mid_frame = shot_frames[len(shot_frames) // 2]

            # CLIP 视觉特征
            with torch.no_grad():
                v_feat = self._extractor.extract_visual_features_from_frames([mid_frame])[0]
            # VA 坐标：用 TOP-1 锚点文本嵌入投影
            v_top_anchor_embed = self._anchor_embed_for_frame_real(mid_frame, "clip")
            v_va = self._extractor.compute_va_coordinates(
                v_top_anchor_embed.unsqueeze(0), model_type="clip"
            )[0]

            # CLAP 音频特征
            if audio is not None and len(audio) > 0:
                audio_seg = self._slice_audio(audio, sr, shot.start_time, shot.end_time)
                if len(audio_seg) < int(sr * 0.1):
                    audio_seg = np.zeros(int(sr * 0.1), dtype=np.float32)
                a_feat = self._extractor.extract_audio_feature_from_array(audio_seg, sr)
                a_top_anchor_embed = self._anchor_embed_for_audio_real(a_feat, "clap")
                a_va = self._extractor.compute_va_coordinates(
                    a_top_anchor_embed.unsqueeze(0), model_type="clap"
                )[0]
                energy = self._real_audio_energy(audio_seg)
            else:
                a_feat = torch.zeros(512, dtype=torch.float32)
                a_va = [0.0, 0.0]
                energy = 0.5

            motion_score = self._compute_motion_score_real(shot_frames)

            results.append(ShotCPIInput(
                shot_id=shot.shot_id,
                visual_feat=v_feat,
                audio_feat=a_feat,
                v_va=list(v_va),
                a_va=list(a_va),
                motion_score=motion_score,
                audio_energy_score=energy,
                representative_frame=mid_frame,
                frames=shot_frames,
            ))
        return results

    def _ensure_real_extractor(self) -> None:
        if self._extractor is None:
            from src.features.multimodal_extractor import MultimodalFeatureExtractor
            self._extractor = MultimodalFeatureExtractor()

    # ----- 各种辅助方法 -----

    @staticmethod
    def _build_frame_index_mapping(
        pr: PipelineResult,
        frames: list[Image.Image],
        timestamps: list[float],
    ) -> dict[str, tuple[int, int]]:
        """
        把 DataPipeline 的 shot.start_time / end_time 映射到 frames 列表的下标。
        """
        result: dict[str, tuple[int, int]] = {}
        for shot in pr.film.shots:
            # 找最近帧下标
            start_idx = np.searchsorted(timestamps, shot.start_time, side="left") if timestamps else 0
            end_idx = np.searchsorted(timestamps, shot.end_time, side="right") if timestamps else len(frames)
            start_idx = int(min(max(start_idx, 0), len(frames)))
            end_idx = int(min(max(end_idx, start_idx + 1), len(frames)))
            result[shot.shot_id] = (start_idx, end_idx)
        return result

    @staticmethod
    def _slice_audio(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
        s = max(0, int(start * sr))
        e = min(len(audio), int(end * sr))
        if e <= s:
            return np.array([], dtype=audio.dtype)
        return audio[s:e]

    @staticmethod
    def _real_audio_energy(audio_seg: np.ndarray) -> float:
        """使用与 multimodal_extractor 一致的统计归一化 + sigmoid 映射"""
        if len(audio_seg) < 100:
            return 0.2
        try:
            import librosa
            rms = librosa.feature.rms(y=audio_seg.astype(np.float32))
        except Exception:
            rms = np.array([[np.sqrt(np.mean(audio_seg.astype(np.float32) ** 2) + 1e-8)]])
        rms_mean = float(np.mean(rms))
        rms_max = float(np.max(rms)) + 1e-8
        normalized = rms_mean / rms_max
        normalized = 1.0 / (1.0 + np.exp(-10.0 * (normalized - 0.5)))
        return float(min(max(normalized, 0.0), 1.0))

    @staticmethod
    def _compute_motion_score_simulated(frames: list[Image.Image]) -> float:
        """相邻帧像素绝对差均值（不依赖 cv2，保证无 opencv 时也能跑通）"""
        if len(frames) < 2:
            return 0.2
        diffs = []
        for i in range(len(frames) - 1):
            a = np.array(frames[i].convert("L"), dtype=np.float32)
            b = np.array(frames[i + 1].convert("L"), dtype=np.float32)
            diffs.append(float(np.mean(np.abs(a - b))))
        raw = float(np.mean(diffs))
        # 把 [0, ~80] 像素差映射到 [0, 1]：分母调小让运动分数更有区分度
        # fast/jitter 运动约 30-50 像素差 → 0.6-1.0；static 约 5 像素 → 0.08
        return float(min(max(raw / 45.0, 0.0), 1.0))

    @staticmethod
    def _compute_motion_score_real(frames: list[Image.Image]) -> float:
        """真实模式：用 OpenCV 光流（已验证有效）"""
        if len(frames) < 2:
            return 0.2
        try:
            import cv2
            scores = []
            for i in range(len(frames) - 1):
                gray1 = cv2.cvtColor(np.array(frames[i]), cv2.COLOR_RGB2GRAY)
                gray2 = cv2.cvtColor(np.array(frames[i + 1]), cv2.COLOR_RGB2GRAY)
                flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None,
                                                    0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                scores.append(np.mean(mag))
            raw = float(np.mean(scores))
            return float(min(max(raw / 10.0, 0.0), 1.0))
        except Exception:
            return ShotFeatureAdapter._compute_motion_score_simulated(frames)

    # ----- simulated 模式下的伪嵌入 & VA & 能量辅助 -----

    def _hint_offset(hint: str, anchor_count: int, dim: int, tag: str, rng) -> np.ndarray:
        """保留此签名兼容 real mode；simulated 模式优先走实例方法版本（带 cluster 注入）。"""
        # 稳定的种子：用簇名逐字节求和+简单哈希，避免 Python str hash 随机化
        target = hint or "neutral"
        seed = sum((i + 1) * ord(c) for i, c in enumerate(target)) % (2**31 - 1)
        c_rng = np.random.default_rng(seed)
        center = c_rng.normal(0, 1, dim).astype(np.float32)
        return center * 2.0

    def _hint_offset_for(self, hint: str, dim: int) -> np.ndarray:
        """实例方法：若外部已注入 sim_cluster_centers，则直接复用（保证 JS 散度有区分度）。"""
        basic = {
            "happy": "happy", "sad": "sad", "violent": "violent",
            "peaceful": "peaceful", "scary": "scary", "exciting": "exciting",
            "neutral": "neutral",
            "a_cp_happy_to_sad": "sad",
            "a_cp_sad_to_happy": "happy",
            "a_cp_violent_to_calm": "peaceful",
            "a_cp_peaceful_to_viol": "violent",
            "a_cp_happy_mismatch": "scary",
        }
        target = basic.get(hint, "neutral")
        if self.sim_cluster_centers and target in self.sim_cluster_centers:
            # 放大 4.0 倍：让向量强力靠向簇中心，最大化 JS 散度
            return np.asarray(self.sim_cluster_centers[target], dtype=np.float32) * 4.0
        return ShotFeatureAdapter._hint_offset(target, 0, dim, "v", None)

    @staticmethod
    def _synthetic_va_from_hint(hint: str, tag: str, rng) -> list[float]:
        """根据场景hint构造合理VA坐标（[-1,1]）"""
        base = {
            # 视觉场景：VA 推到接近极端，给对位音频的反向冲突留足空间
            "happy":     [0.95, 0.92],
            "sad":       [-0.92, -0.88],
            "violent":   [-0.85, 0.95],
            "peaceful":  [0.90, -0.88],
            "scary":     [-0.95, 0.90],
            "exciting":  [0.88, 0.95],
            "neutral":   [0.0, 0.0],
            # 音频对位场景：完全反向 VA 保证 S_emo ≥ 0.95
            "a_cp_happy_to_sad":     [-0.95, -0.93],   # happy 的反极性
            "a_cp_sad_to_happy":     [0.95, 0.94],     # sad 的反极性
            "a_cp_violent_to_calm":  [0.95, -0.92],    # violent: V=[-0.85,0.95] → A=[0.95,-0.92]，两轴完全反向
            "a_cp_peaceful_to_viol": [-0.95, 0.92],    # peaceful: V=[0.9,-0.88] → A=[-0.95,0.92]
            "a_cp_happy_mismatch":   [-0.95, 0.95],    # 极反向
        }
        v = base.get(hint, [0.0, 0.0])
        # 加小噪声
        v0 = v[0] + float(rng.normal(0, 0.05))
        v1 = v[1] + float(rng.normal(0, 0.05))
        return [max(min(v0, 1.0), -1.0), max(min(v1, 1.0), -1.0)]

    @staticmethod
    def _audio_cp_hint(hint: str) -> str:
        """
        simulated 模式：为不同场景 hint 选取音频对位 hint，
        让 CPI 结果覆盖 Parallelism/Complementarity/Counterpoint 三种关系。
        """
        # 场景索引 -> 对位映射：保证三种关系都能产出
        order = ["happy", "sad", "violent", "peaceful", "scary", "exciting"]
        if hint not in order:
            return "neutral"
        i = order.index(hint)
        # i%3==0 → 平行（音画一致）；i%3==1 → 互补（轻微偏差）；i%3==2 → 对位（大偏差）
        if i % 3 == 0:
            return hint
        if i % 3 == 1:
            return {
                "happy": "exciting", "sad": "peaceful", "violent": "scary",
                "peaceful": "sad", "scary": "violent", "exciting": "happy",
            }.get(hint, "neutral")
        return {
            "happy": "a_cp_happy_to_sad",
            "sad": "a_cp_sad_to_happy",
            "violent": "a_cp_violent_to_calm",
            "peaceful": "a_cp_peaceful_to_viol",
            "scary": "a_cp_happy_mismatch",
            "exciting": "a_cp_violent_to_calm",
        }.get(hint, "neutral")

    @staticmethod
    def _synthetic_audio_energy(hint: str, rng) -> float:
        """simulated 模式：根据 hint 给出区分度的音频能量分数"""
        base = {
            "happy": 0.55, "sad": 0.25, "violent": 0.85, "peaceful": 0.18,
            "scary": 0.5, "exciting": 0.75, "neutral": 0.45,
        }
        # 对位 hint 反向
        cp_map = {
            "a_cp_happy_to_sad": 0.10, "a_cp_sad_to_happy": 0.90,
            "a_cp_violent_to_calm": 0.08, "a_cp_peaceful_to_viol": 0.92,
            "a_cp_happy_mismatch": 0.90,
        }
        if hint in cp_map:
            base_val = cp_map[hint]
        else:
            base_val = base.get(hint, 0.5)
        v = base_val + float(rng.normal(0, 0.04))
        return float(min(max(v, 0.0), 1.0))

    @staticmethod
    def _anchor_emo_index_synthetic() -> list[int]:
        """保留接口，用于未来扩展"""
        return []

    # real 模式下选取 TOP-1 锚点文本嵌入（用于 VA 投影）
    def _anchor_embed_for_frame_real(self, frame: Image.Image, which: str) -> torch.Tensor:
        assert self._extractor is not None
        # 一次性编码所有锚点（真实模式下会缓存，此处取 TOP-1）
        cache = getattr(self, "_clip_anchor_cache", None)
        if cache is None:
            cache = {}
            cache["clip"] = self._extractor.encode_text_clip(list(ALL_ANCHOR_TEXTS))
            cache["clap"] = self._extractor.encode_text_clap(list(ALL_ANCHOR_TEXTS))
            setattr(self, "_clip_anchor_cache", cache)
        frame_feat = self._extractor.extract_visual_features_from_frames([frame])[0]
        embeds = cache[which]
        sims = frame_feat @ embeds.T
        top_idx = int(torch.argmax(sims))
        return embeds[top_idx]

    def _anchor_embed_for_audio_real(self, a_feat: torch.Tensor, which: str) -> torch.Tensor:
        assert self._extractor is not None
        cache = getattr(self, "_clip_anchor_cache", None)
        if cache is None:
            cache = {}
            cache["clip"] = self._extractor.encode_text_clip(list(ALL_ANCHOR_TEXTS))
            cache["clap"] = self._extractor.encode_text_clap(list(ALL_ANCHOR_TEXTS))
            setattr(self, "_clip_anchor_cache", cache)
        embeds = cache[which]
        sims = a_feat @ embeds.T
        top_idx = int(torch.argmax(sims))
        return embeds[top_idx]


# ============================================================
# CPI Pipeline Runner 主类（I-004 / I-005）
# ============================================================

class CPIPipelineRunner(Module):
    """
    Phase 2 一体化运行器（继承自 L4 Module，可放入 Workflow）

    串联：
        DataPipeline → ShotFeatureAdapter →
        AudioVisualCounterpointAnalyzer → CPIBridge → G-010 引擎
    """

    ONTOLOGY_ID = "I-004"

    def __init__(
        self,
        mode: str = "simulated",
        sampling_fps: float = 2.0,
        shot_threshold: float = 0.5,
        scene_threshold: float = 0.3,
    ):
        super().__init__(module_id="cpi_pipeline_runner", name="CPI 管道集成器")
        self.mode = mode
        self.pipeline = DataPipeline(
            sampling_fps=sampling_fps,
            shot_threshold=shot_threshold,
            scene_threshold=scene_threshold,
        )
        self.adapter = ShotFeatureAdapter(mode=mode)
        self.engine = NarrativeComputingEngine()
        self.bridge = CPIBridge(self.engine)
        self._analyzer = None      # 懒加载

    # ============================================================
    # 主入口：从半真实合成帧跑通
    # ============================================================

    def run_semi_real(
        self,
        scenes: Optional[list[str]] = None,
        frames_per_scene: int = 5,
    ) -> dict:
        """
        用 SemiRealGenerator 生成的帧序列跑完整链路。
        返回集成报告（PipelineResult + 逐镜头 CPI + NKO + 引擎状态）。
        """
        from src.utils.semi_real_generator import SemiRealGenerator
        from src.utils.test_data_generator import TestDataGenerator

        scenes = scenes or ["happy", "sad", "violent", "peaceful", "scary", "exciting"]

        # 1) 生成半真实帧序列 + 时间码
        gen = SemiRealGenerator()
        frames, timestamps, _ = gen.generate_film_frames(
            scenes=scenes, frames_per_scene=frames_per_scene, resolution=(224, 224), fps=self.pipeline.sampling_fps,
        )

        # 2) DataPipeline 镜头/场景分割（用真实的直方图差异检测）
        pr = self._run_pipeline_on_given_frames(frames, timestamps, title="半真实合成测试电影")

        # 3) 构造场景 hint：shot_id 对应生成场景
        scene_hints = self._assign_scene_hints(pr, scenes, frames_per_scene, timestamps)

        # 4) 合成音频数组（sin 叠加 + 不同hint幅度变化）
        audio, sr = self._synthesize_audio(pr, scene_hints)

        # 5) 逐镜头特征适配 → CPI → NKO
        cpi_results = self._run_cpi_and_inject(pr, frames, timestamps, audio, sr, scene_hints)

        return self._build_report(pr, cpi_results, frames, mode="semi_real")

    # ============================================================
    # 主入口：真实视频
    # ============================================================

    def run_real_video(
        self,
        video_path: str,
        film_id: Optional[str] = None,
        title: str = "",
    ) -> dict:
        """用真实视频跑完整链路（需要 decord/opencv + CLIP/CLAP 权重）"""
        pr = self.pipeline.process(
            video_path, film_id=film_id, title=title,
        )
        # 抽帧用于特征：重新抽
        frames, timestamps = self.pipeline.video_loader.extract_frames(
            video_path, sampling_fps=self.pipeline.sampling_fps
        )
        # 音频数组
        audio, sr = self.pipeline.audio_extractor.extract(video_path)
        # 逐镜头 CPI
        cpi_results = self._run_cpi_and_inject(
            pr, frames, timestamps, audio, sr, scene_hints={}
        )
        return self._build_report(pr, cpi_results, frames, mode="real")

    # ============================================================
    # Module 接口（Workflow 调用）
    # ============================================================

    def run(self, input_data: Any = None) -> Any:
        if input_data is None:
            return self.run_semi_real()
        if isinstance(input_data, dict):
            if input_data.get("mode") == "real" and input_data.get("video_path"):
                return self.run_real_video(
                    video_path=input_data["video_path"],
                    film_id=input_data.get("film_id"),
                    title=input_data.get("title", ""),
                )
        return self.run_semi_real()

    # ============================================================
    # 内部：管道、CPI、注入引擎、报告
    # ============================================================

    def _run_pipeline_on_given_frames(
        self, frames, timestamps, title: str,
    ) -> PipelineResult:
        """调用 ShotDetector/SceneSegmenter 对现成帧序列跑流程，产出 PipelineResult"""
        # 镜头检测
        boundary = self.pipeline.shot_detector.detect(
            frames, timestamps=timestamps,
            threshold=self.pipeline.shot_threshold,
            min_shot_duration=0.8,
        )
        shot_infos = self.pipeline.shot_detector.to_shots(
            boundary, timestamps, len(frames)
        )
        # 场景聚类
        scene_infos = self.pipeline.scene_segmenter.segment(
            shot_infos, frames, similarity_threshold=self.pipeline.scene_threshold,
        )
        # 构造 FilmObject
        film = self.pipeline._build_film_object(
            film_id="FILM-PHASE2",
            title=title,
            director="CPIPipelineRunner",
            year=2026,
            genre=["测试"],
            duration=timestamps[-1] if timestamps else 0.0,
            shot_infos=shot_infos,
            scene_infos=scene_infos,
            frames=frames,
        )
        return PipelineResult(
            film=film, video_info=None,
            frame_count=len(frames), shot_count=len(shot_infos),
            scene_count=len(scene_infos),
            audio_duration=timestamps[-1] if timestamps else 0.0,
            audio_features={"note": "synthesized in next step"},
            steps=["frames_in", "shot_detection", "scene_segmentation", "build_film_object"],
            mode="semi_real",
        )

    def _assign_scene_hints(
        self, pr: PipelineResult,
        scenes: list[str], frames_per_scene: int,
        timestamps: list[float],
    ) -> dict[str, str]:
        """把每帧属于哪个生成场景 → 按 shot 中心帧分配 hint"""
        scene_of_frame: list[str] = []
        for i, sc in enumerate(scenes):
            scene_of_frame.extend([sc] * frames_per_scene)
        hints: dict[str, str] = {}
        for shot in pr.film.shots:
            # 找 shot 中心帧对应场景
            start_t = shot.start_time
            end_t = shot.end_time
            mid_t = (start_t + end_t) / 2
            idx = np.searchsorted(timestamps, mid_t, side="left")
            idx = int(min(max(idx, 0), len(scene_of_frame) - 1))
            hints[shot.shot_id] = scene_of_frame[idx]
        return hints

    @staticmethod
    def _synthesize_audio(
        pr: PipelineResult, scene_hints: dict[str, str], sr: int = 48000,
    ) -> tuple[np.ndarray, int]:
        """合成音频数组：每个镜头按场景 hint 生成不同频率/幅度的 sin"""
        duration = max(pr.audio_duration, pr.film.duration, 1.0)
        n = max(1, int(duration * sr))
        audio = np.zeros(n, dtype=np.float32)
        t = np.arange(n, dtype=np.float32) / sr
        base_freqs = {
            "happy": 523.25,  # C5
            "sad": 261.63,    # C4
            "violent": 80.0,  # 低频脉冲
            "peaceful": 392.0,
            "scary": 180.0,
            "exciting": 659.25,
            "neutral": 440.0,
            "a_cp_happy_to_sad": 196.0,
            "a_cp_sad_to_happy": 698.46,
            "a_cp_violent_to_calm": 330.0,
            "a_cp_peaceful_to_viol": 110.0,
            "a_cp_happy_mismatch": 988.0,
        }
        amps = {
            "happy": 0.35, "sad": 0.15, "violent": 0.8, "peaceful": 0.1,
            "scary": 0.45, "exciting": 0.6, "neutral": 0.25,
            "a_cp_happy_to_sad": 0.12, "a_cp_sad_to_happy": 0.55,
            "a_cp_violent_to_calm": 0.08, "a_cp_peaceful_to_viol": 0.85,
            "a_cp_happy_mismatch": 0.9,
        }
        for shot in pr.film.shots:
            hint = scene_hints.get(shot.shot_id, "neutral")
            audio_hint = ShotFeatureAdapter._audio_cp_hint(hint)
            f0 = base_freqs.get(hint, 440.0)
            f1 = base_freqs.get(audio_hint, 440.0)
            amp = amps.get(audio_hint, 0.3)
            s = max(0, int(shot.start_time * sr))
            e = min(n, int(shot.end_time * sr))
            if e <= s:
                continue
            tt = t[s:e]
            # 对位音频的特殊波形：若 amp 非常低（≤ 0.12）说明是"视觉剧烈但音频安静"
            # 的对位场景 → 40% 时间填静音，让 RMS_mean/RMS_max 极低，S_rhy 失配
            if amp <= 0.12 and len(tt) > 4000:
                silence_len = int(len(tt) * 0.45)
                seg = np.zeros(len(tt), dtype=np.float32)
                # 非静音部分仅后半段才有小幅波形
                seg[silence_len:] = (amp * (
                    0.7 * np.sin(2 * np.pi * f0 * tt[silence_len:]) +
                    0.3 * np.sin(2 * np.pi * f1 * tt[silence_len:])
                )).astype(np.float32)
                audio[s:e] += seg
            else:
                audio[s:e] += amp * (0.7 * np.sin(2 * np.pi * f0 * tt) +
                                     0.3 * np.sin(2 * np.pi * f1 * tt))
        # 不做整体归一化：保留各镜头幅度差异 → 音频能量更区分
        # 为避免数值过大只做上限裁剪
        audio = np.clip(audio, -1.0, 1.0)
        return audio.astype(np.float32), sr

    # ============================================================
    # CPI 运行 → NKO 注入
    # ============================================================

    def _ensure_analyzer(self) -> None:
        if self._analyzer is not None:
            return
        from src.core.counterpoint_analyzer import AudioVisualCounterpointAnalyzer
        self._analyzer = AudioVisualCounterpointAnalyzer(
            list(ALL_ANCHOR_TEXTS),
            alpha=0.45, beta=0.40, gamma=0.15,
        )
        # 构造锚点嵌入（真实模式走真实编码，simulated 模式构造多簇嵌入以保证可区分的 JS 散度）
        K = len(ALL_ANCHOR_TEXTS)
        if self.mode == "real":
            from src.features.multimodal_extractor import MultimodalFeatureExtractor
            ext = MultimodalFeatureExtractor()
            clip = ext.encode_text_clip(list(ALL_ANCHOR_TEXTS))
            clap = ext.encode_text_clap(list(ALL_ANCHOR_TEXTS))
        else:
            # simulated: 使用 10 个簇级锚点（K=10），让 softmax 分布尖锐化
            # 每个簇一个锚点，避免同簇多锚点稀释 JS 散度
            cluster_names = ["happy", "sad", "violent", "peaceful", "scary",
                             "exciting", "neutral", "a_cp1", "a_cp2", "a_cp3"]
            dim = 512
            cluster_centers = {}
            for c in cluster_names:
                seed = sum((i + 7) * ord(ch) for i, ch in enumerate(c)) % (2**31 - 1)
                c_rng = np.random.default_rng(seed)
                v = c_rng.normal(0, 1, dim).astype(np.float32)
                v = v / (np.linalg.norm(v) + 1e-8) * 8.0
                cluster_centers[c] = v

            K = len(cluster_names)
            anchors_rng = np.random.default_rng(2026)
            clip_arr = np.zeros((K, dim), dtype=np.float32)
            clap_arr = np.zeros((K, dim), dtype=np.float32)
            for i, cname in enumerate(cluster_names):
                center = cluster_centers[cname]
                clip_arr[i] = center + anchors_rng.normal(0, 0.3, dim)
                clap_arr[i] = center + anchors_rng.normal(0, 0.3, dim)
            clip = torch.nn.functional.normalize(torch.from_numpy(clip_arr), dim=-1)
            clap = torch.nn.functional.normalize(torch.from_numpy(clap_arr), dim=-1)

            # 重写 analyzer 的 anchor_texts 为 10 个簇名
            self._analyzer.anchor_texts = list(cluster_names)
            # 记录簇中心供 ShotFeatureAdapter 注入
            setattr(self._analyzer, "_sim_anchor_clusters", cluster_centers)
        self._analyzer.set_anchor_embeddings(clip, clap)

    def _run_cpi_and_inject(
        self,
        pr: PipelineResult,
        frames: list[Image.Image],
        timestamps: list[float],
        audio: Optional[np.ndarray],
        sr: int,
        scene_hints: dict[str, str],
    ) -> list[ShotCPIResult]:
        # 1) 先 ensure analyzer，得到 simulated 锚点簇 → 注入 adapter
        self._ensure_analyzer()
        if self.mode == "simulated" and self._analyzer is not None:
            clusters = getattr(self._analyzer, "_sim_anchor_clusters", None)
            if clusters and not self.adapter.sim_cluster_centers:
                self.adapter.sim_cluster_centers = dict(clusters)

        # 2) 先调用引擎对 FilmObject 做一次常规分析（产出 scene_NKO 等，完成 KPL）
        self.engine.analyze_film(pr.film)

        # 3) 逐镜头适配 CPI 输入
        adapter = self.adapter
        shot_inputs = adapter.adapt(pr, frames, timestamps, audio, sr, scene_hints)

        # 3) 运行 CPI
        self._ensure_analyzer()
        assert self._analyzer is not None
        results: list[ShotCPIResult] = []
        for inp in shot_inputs:
            cpi_res = self._analyzer.analyze_frame_audio_pair(
                inp.visual_feat, inp.audio_feat,
                inp.v_va, inp.a_va,
                motion_score=inp.motion_score,
                audio_energy_score=inp.audio_energy_score,
            )
            # 4) 注入引擎，产出 CPI-NKO
            nko = self.engine.analyze_counterpoint(
                film_id=pr.film.film_id,
                shot_id=inp.shot_id,
                cpi_result=cpi_res,
                v_anchor=cpi_res.get("visual_top_anchor", ""),
                a_anchor=cpi_res.get("audio_top_anchor", ""),
            )
            results.append(ShotCPIResult(
                shot_id=inp.shot_id,
                cpi_result=cpi_res,
                input_snapshot=inp,
                nko=nko,
            ))
        return results

    # ============================================================
    # 报告构建
    # ============================================================

    def _build_report(
        self,
        pr: PipelineResult,
        cpi_results: list[ShotCPIResult],
        frames: list[Image.Image],
        mode: str,
    ) -> dict:
        # CPI 统计
        cpis = [r.cpi_result["CPI"] for r in cpi_results]
        rel_count = {"Parallelism": 0, "Complementarity": 0, "Counterpoint / Irony": 0}
        for r in cpi_results:
            rel = r.cpi_result["relation"]
            for k in rel_count:
                if k in rel:
                    rel_count[k] += 1
                    break
        total = max(1, len(cpi_results))

        # 重新构建知识图谱（把新的 CPI-NKO 也含进去）
        self.engine.build_knowledge_graph()
        engine_status = self.engine.get_status()

        return {
            "mode": mode,
            "pr": pr,
            "cpi_results": cpi_results,
            "pipeline": {
                "shots": pr.shot_count,
                "scenes": pr.scene_count,
                "frames": pr.frame_count,
                "film_title": pr.film.title,
                "film_id": pr.film.film_id,
                "steps": pr.steps,
            },
            "cpi_summary": {
                "n_shots": len(cpi_results),
                "CPI_mean": float(np.mean(cpis)) if cpis else 0.0,
                "CPI_std": float(np.std(cpis)) if cpis else 0.0,
                "CPI_min": float(np.min(cpis)) if cpis else 0.0,
                "CPI_max": float(np.max(cpis)) if cpis else 0.0,
                "relation_counts": rel_count,
                "relation_ratios": {k: v / total for k, v in rel_count.items()},
            },
            "per_shot": [r.to_dict() for r in cpi_results],
            "engine": engine_status,
            "nko_total": len(self.engine.nkos),
            "knowledge_graph": {
                "nodes": engine_status.get("kg_nodes", 0),
                "edges": engine_status.get("kg_edges", 0),
            },
        }
