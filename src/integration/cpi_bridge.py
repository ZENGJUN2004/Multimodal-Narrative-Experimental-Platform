"""
CPI 集成桥接模块
================================================
将现有的 AudioVisualCounterpointAnalyzer (CPI 算法)
接入 OpenFilmDH 四层架构。

桥接策略：
  1. CPIAnalysisModule — 将 CPI 分析器封装为 L4 基础设施 Module (I-005)
  2. CPIBridge — 连接 CPI 结果与 NarrativeComputingEngine，自动产出 NKO
  3. create_simulated_cpi_result — 生成模拟 CPI 结果（无需加载 CLIP/CLAP）

这样，CPI 算法成为 OpenFilmDH 工作流中的一个可插拔模块，
其分析结果通过 Theory Mapping 映射到叙事理论概念，
并最终产出可引用的 NKO 知识对象。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.infrastructure.plugin import Module
from src.narrative_computing.engine import NarrativeComputingEngine
from src.narrative_computing.nko import NarrativeKnowledgeObject


def create_simulated_cpi_result(
    relation_type: str = "Parallelism",
    cpi: Optional[float] = None,
) -> dict:
    """
    生成模拟 CPI 分析结果（无需加载 CLIP/CLAP 模型）

    Args:
        relation_type: 关系类型 "Parallelism" | "Complementarity" | "Counterpoint"
        cpi: 可选手动指定CPI值，否则自动生成

    Returns:
        dict: 与 AudioVisualCounterpointAnalyzer.analyze_frame_audio_pair 输出格式一致
    """
    if relation_type == "Parallelism":
        cpi = cpi if cpi is not None else 0.15
        s_emo, s_sem, s_rhy = 0.05, 0.01, 0.05
        relation = "Parallelism (音画同步)"
        v_anchor, a_anchor = "peaceful and serene scene", "minimalist piano melody"
    elif relation_type == "Complementarity":
        cpi = cpi if cpi is not None else 0.42
        s_emo, s_sem, s_rhy = 0.25, 0.15, 0.12
        relation = "Complementarity (音画互补)"
        v_anchor, a_anchor = "calm contemplation", "tension-building drone"
    elif relation_type == "Counterpoint":
        cpi = cpi if cpi is not None else 0.78
        s_emo, s_sem, s_rhy = 0.65, 0.35, 0.30
        relation = "Counterpoint / Irony (音画对位/反讽)"
        v_anchor, a_anchor = "happy celebration", "dissonant atonal music"
    else:
        cpi = 0.5
        s_emo, s_sem, s_rhy = 0.3, 0.2, 0.2
        relation = "Unknown"
        v_anchor, a_anchor = "unknown", "unknown"

    # CPI = α·S_emo + β·S_sem + γ·S_rhy (α=0.45, β=0.40, γ=0.15)
    # 重新计算以确保一致性
    alpha, beta, gamma = 0.45, 0.40, 0.15
    computed_cpi = alpha * s_emo + beta * s_sem + gamma * s_rhy
    # 使用传入的cpi或计算值
    final_cpi = cpi if cpi is not None else computed_cpi

    return {
        "CPI": round(final_cpi, 4),
        "S_emo": round(s_emo, 4),
        "S_sem": round(s_sem, 4),
        "S_rhy": round(s_rhy, 4),
        "relation": relation,
        "visual_top_anchor": v_anchor,
        "audio_top_anchor": a_anchor,
        "weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
    }


class CPIAnalysisModule(Module):
    """
    CPI 分析模块 (L4 Module, I-005)

    将 AudioVisualCounterpointAnalyzer 封装为可插拔的基础设施模块。
    可在 Workflow 中作为一步被调用。

    支持两种模式：
    - real: 加载真实 CLIP/CLAP 模型进行特征提取和CPI计算
    - simulated: 使用模拟数据生成CPI结果（用于演示和测试）
    """

    ONTOLOGY_ID = "I-005"

    def __init__(self, mode: str = "simulated"):
        super().__init__(
            module_id="cpi_analysis",
            name="CPI 音画对位分析模块",
        )
        self.mode = mode
        self._analyzer = None
        self._extractor = None

    def run(self, input_data: dict) -> dict:
        """
        执行 CPI 分析

        Args (input_data):
            mode: "real" | "simulated"
            relation_type: 模拟模式下的关系类型
            image_path: 真实模式下的图像路径
            audio_path: 真实模式下的音频路径
            shot_id: 镜头ID

        Returns:
            CPI 分析结果字典
        """
        mode = input_data.get("mode", self.mode)
        shot_id = input_data.get("shot_id", "unknown_shot")

        if mode == "simulated":
            relation_type = input_data.get("relation_type", "Parallelism")
            result = create_simulated_cpi_result(relation_type)
            result["shot_id"] = shot_id
            return result

        elif mode == "real":
            return self._run_real_analysis(input_data)

        else:
            raise ValueError(f"未知模式: {mode}")

    def _run_real_analysis(self, input_data: dict) -> dict:
        """真实模式：加载模型并执行CPI分析"""
        # 延迟导入以避免在演示时加载大模型
        from src.core.anchor_texts import ALL_ANCHOR_TEXTS
        from src.core.counterpoint_analyzer import AudioVisualCounterpointAnalyzer
        from src.features.multimodal_extractor import MultimodalFeatureExtractor
        import numpy as np

        if self._extractor is None:
            self._extractor = MultimodalFeatureExtractor()

        if self._analyzer is None:
            self._analyzer = AudioVisualCounterpointAnalyzer(ALL_ANCHOR_TEXTS)
            clip_embeds = self._extractor.encode_text_clip(ALL_ANCHOR_TEXTS)
            clap_embeds = self._extractor.encode_text_clap(ALL_ANCHOR_TEXTS)
            self._analyzer.set_anchor_embeddings(clip_embeds, clap_embeds)

        image_path = input_data["image_path"]
        audio_path = input_data["audio_path"]
        shot_id = input_data.get("shot_id", "unknown_shot")

        # 提取特征
        visual_feat = self._extractor.extract_visual_feature(image_path)
        audio_feat = self._extractor.extract_audio_feature(audio_path)

        # 匹配锚点
        clip_anchor_embeds = self._analyzer.clip_text_embeds.cpu()
        clap_anchor_embeds = self._analyzer.clap_text_embeds.cpu()
        v_sim = (visual_feat @ clip_anchor_embeds.T).numpy()
        v_top_idx = int(np.argmax(v_sim))
        v_top_anchor = ALL_ANCHOR_TEXTS[v_top_idx]

        a_sim = (audio_feat @ clap_anchor_embeds.T).numpy()
        a_top_idx = int(np.argmax(a_sim))
        a_top_anchor = ALL_ANCHOR_TEXTS[a_top_idx]

        # VA 坐标
        v_va = self._extractor.compute_va_coordinates(
            self._extractor.encode_text_clip([v_top_anchor]), model_type="clip"
        )[0]
        a_va = self._extractor.compute_va_coordinates(
            self._extractor.encode_text_clap([a_top_anchor]), model_type="clap"
        )[0]

        # 音频能量
        audio_energy = self._extractor.compute_audio_energy_score(audio_path)

        # CPI 分析
        result = self._analyzer.analyze_frame_audio_pair(
            visual_feat, audio_feat,
            v_va, a_va,
            motion_score=input_data.get("motion_score", 0.5),
            audio_energy_score=audio_energy,
        )
        result["shot_id"] = shot_id
        return result


class CPIBridge:
    """
    CPI 桥接器

    连接 CPI 分析结果与 NarrativeComputingEngine，
    自动将 CPI 结果转换为 NKO（叙事知识对象）。

    工作流：
      CPI 分析结果 → CPIBridge → NarrativeComputingEngine.analyze_counterpoint()
                                         ↓
                                    NKO (G-008)
                                         ↓
                              理论映射 (G-009) → 知识图谱 (A-003)
    """

    ONTOLOGY_ID = "G-009"  # Theory Mapping 是桥接的核心

    def __init__(self, engine: NarrativeComputingEngine):
        self.engine = engine
        self.cpi_module = CPIAnalysisModule(mode="simulated")

    def analyze_and_produce_nko(
        self,
        film_id: str,
        shot_id: str,
        relation_type: str = "Parallelism",
        mode: str = "simulated",
        **kwargs,
    ) -> NarrativeKnowledgeObject:
        """
        执行 CPI 分析并产出 NKO

        Args:
            film_id: 电影ID
            shot_id: 镜头ID
            relation_type: 模拟模式下的关系类型
            mode: "simulated" | "real"
            **kwargs: 真实模式下的额外参数（image_path, audio_path 等）

        Returns:
            NarrativeKnowledgeObject
        """
        # 1. 运行 CPI 分析
        cpi_input = {
            "mode": mode,
            "shot_id": shot_id,
            "relation_type": relation_type,
            **kwargs,
        }
        cpi_result = self.cpi_module.run(cpi_input)

        # 2. 通过引擎将结果转为 NKO
        nko = self.engine.analyze_counterpoint(
            film_id=film_id,
            shot_id=shot_id,
            cpi_result=cpi_result,
            v_anchor=cpi_result.get("visual_top_anchor", ""),
            a_anchor=cpi_result.get("audio_top_anchor", ""),
        )

        return nko

    def batch_analyze(
        self,
        film_id: str,
        shots: list[dict],
    ) -> list[NarrativeKnowledgeObject]:
        """
        批量分析多个镜头

        Args:
            film_id: 电影ID
            shots: 镜头列表，每个元素包含 shot_id 和 relation_type

        Returns:
            NKO 列表
        """
        nkos = []
        for shot in shots:
            nko = self.analyze_and_produce_nko(
                film_id=film_id,
                shot_id=shot["shot_id"],
                relation_type=shot.get("relation_type", "Parallelism"),
                mode=shot.get("mode", "simulated"),
            )
            nkos.append(nko)
        return nkos
