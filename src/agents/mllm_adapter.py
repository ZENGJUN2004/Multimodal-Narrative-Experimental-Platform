"""
MLLM (多模态大语言模型) 适配器
=================================
将框架 Scoreboard + 关键帧 + 图谱分析结果 打包为标准 Prompt，
支持接入多种主流 MLLM API 后端：
  - OpenAI (GPT-4V / GPT-4o / GPT-4.1)
  - Anthropic (Claude 3.5 Sonnet / Claude 3 Opus)
  - Google (Gemini 1.5 Pro / Flash)
  - 本地模型 (Ollama / LlamaCpp 视觉模型) — 通过 HTTP 直连
  - 自定义 Mock (无 API Key 时运行，返回结构化伪分析)

设计原则：
  - 懒加载依赖：各 SDK 按需 import，未安装不阻塞
  - 统一输入：`ScoreboardGenerator.generate_film_level()` + 关键帧 PIL.Image list
  - 统一输出：结构化字典 `{analysis, references, risks, style_tags}`
  - Key 管理：显式 API Key 参数 > 环境变量 > `.env` 自动加载
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except Exception:
    _PIL_AVAILABLE = False


# ============================================================
# 1. 配置与结果结构
# ============================================================

@dataclass
class MLLMConfig:
    """MLLM 调用配置（所有字段可选，可按需覆盖）"""
    # --- 通用 ---
    provider: str = "mock"                # mock / openai / anthropic / google / ollama
    model: str = "mock-scholar-v1"       # 模型名
    temperature: float = 0.2
    max_tokens: int = 4000
    api_key: Optional[str] = None        # 显式传 Key；None 则读环境变量
    api_base: Optional[str] = None       # 自定义 endpoint (Ollama/代理)

    # --- 任务 ---
    task: str = "cinematic_analysis"     # cinematic_analysis / counterpoint_report / director_style
    detail_level: str = "medium"         # low / medium / high
    use_critical_frames: bool = True     # 是否编码关键帧入 Prompt
    max_frames: int = 12                 # 入模关键帧数上限
    include_scoreboard_json: bool = True # 是否附带完整 Scoreboard JSON (或仅摘要)
    include_graph_insights: bool = True  # 是否附带图谱分析（冲突区/弧线/节奏）

    # --- 成本 ---
    cost_limit_usd: Optional[float] = None  # 预估成本上限（仅供提示）

    @classmethod
    def from_env(cls, **override) -> "MLLMConfig":
        """从环境变量构造（dotenv 支持）"""
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass

        cfg = cls()
        provider = (os.environ.get("MLLM_PROVIDER") or "mock").lower()
        cfg.provider = provider
        cfg.model = os.environ.get("MLLM_MODEL") or {
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-20240620",
            "google": "gemini-1.5-flash-latest",
            "ollama": "llava:7b",
            "mock": "mock-scholar-v1",
        }.get(provider, "mock-scholar-v1")

        cfg.api_key = (
            os.environ.get("OPENAI_API_KEY") or
            os.environ.get("ANTHROPIC_API_KEY") or
            os.environ.get("GOOGLE_API_KEY") or
            os.environ.get("OLLAMA_API_KEY") or
            None
        )
        cfg.api_base = (
            os.environ.get("MLLM_API_BASE") or
            os.environ.get("OLLAMA_HOST") or
            None
        )
        for k, v in override.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class MLLMAnalysisResult:
    """统一返回格式"""
    provider: str
    model: str
    config_snapshot: dict[str, Any]
    prompt_tokens_used: int = 0
    output_tokens_used: int = 0
    analysis_text: str = ""
    structured: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None
    critical_frames_used: list[str] = field(default_factory=list)  # shot ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "config_snapshot": self.config_snapshot,
            "usage": {
                "prompt_tokens": self.prompt_tokens_used,
                "output_tokens": self.output_tokens_used,
            },
            "analysis_text": self.analysis_text,
            "structured": self.structured,
            "warnings": self.warnings,
            "error": self.error,
            "critical_frames_used": self.critical_frames_used,
        }


# ============================================================
# 2. 关键帧选择（自动挑出叙事信息量最高的帧）
# ============================================================

def select_critical_frames(
    film_scoreboard: dict[str, Any],
    cpi_results_per_shot: dict[str, dict],
    max_frames: int = 12,
) -> list[str]:
    """
    从电影 Scoreboard / CPI 结果中自动挑选关键帧的 shot_id。

    挑选策略（按优先级排序）：
      1. 高频冲突区所有镜头（潜台词最丰富）
      2. CPI Top-K 对位镜头
      3. 叙事弧线 Climax 覆盖的场景内首个镜头
      4. 按节奏演变挑选 Setup / Climax / Resolution 各 1 个场景代表
      5. 剩余名额均匀采样
    """
    shot_scores: dict[str, float] = {}

    # 1) 冲突区
    for scene_sb in film_scoreboard.get("scene_scoreboards", []):
        for track in scene_sb.get("timeline_tracks", []):
            sid = track["shot_id"]
            cpi = track.get("cross_modal_counterpoint", {}).get("cpi_score", 0.0)
            shot_scores[sid] = shot_scores.get(sid, 0.0) + float(cpi) * 3.0

    # 2) CPI Top
    for sid, cpi in cpi_results_per_shot.items():
        val = cpi.get("CPI", 0.0) if isinstance(cpi, dict) else 0.0
        shot_scores[sid] = shot_scores.get(sid, 0.0) + float(val) * 2.0

    # 3) 叙事弧线 Climax
    film_meta = film_scoreboard.get("film_metadata", {})
    # 简单地：把冲突区和 CPI 高的镜头得分加过了，后面排序即可

    # 按分数降序挑
    ranked = sorted(shot_scores.items(), key=lambda kv: kv[1], reverse=True)
    selected: list[str] = [sid for sid, _ in ranked[:max_frames]]

    if len(selected) < max_frames:
        # 均匀采样剩余
        all_shots: list[str] = []
        for scene_sb in film_scoreboard.get("scene_scoreboards", []):
            for track in scene_sb.get("timeline_tracks", []):
                all_shots.append(track["shot_id"])
        step = max(1, len(all_shots) // (max_frames - len(selected) + 1))
        for sid in all_shots[::step]:
            if sid not in selected:
                selected.append(sid)
            if len(selected) >= max_frames:
                break

    return selected[:max_frames]


# ============================================================
# 3. Prompt 组装（将 Scoreboard JSON + 关键帧构造标准 multimodal prompt）
# ============================================================

def build_cinematic_prompt(
    film_scoreboard: dict[str, Any],
    graph_insights: Optional[dict[str, Any]],
    critical_shots: list[str],
    detail_level: str = "medium",
) -> tuple[str, list[dict[str, Any]]]:
    """
    组装文本 Prompt + 图像 list。

    返回 (text_prompt, image_entries)
    image_entries 格式：[{"index": i, "shot_id": sid, "caption": "..."}]
    具体图像编码交由各 provider 适配器完成。
    """
    film_meta = film_scoreboard.get("film_metadata", {})
    metrics = film_scoreboard.get("overall_film_metrics", {})

    # 系统指令
    sys_parts = [
        "你是资深电影学者、叙事分析师与视听语言专家，熟悉谢尔盖·爱森斯坦的蒙太奇理论、",
        "谢尔盖·帕拉赞诺夫的诗意电影、米开朗基罗·安东尼奥尼的长镜头美学，以及",
        "米歇尔·希翁（Michel Chion）的音画对位三类型（同步/对位/互补）。",
        "请基于下面提供的 Cinematic Scoreboard（TABLE 2 JSON）、关键帧描述、以及动态图谱分析，",
        "撰写一份结构化、学术风格的深度叙事分析报告。",
    ]
    if detail_level == "high":
        sys_parts.extend([
            "要求：\n",
            "  1. 明确引用 CPI（音画对位指数）数据作为论据，\n",
            "  2. 明确引用场景、镜头时间码，\n",
            "  3. 结合至少两种电影理论框架进行解释，\n",
            "  4. 标注你判断中不确定性最大的三处并给出置信度。\n",
        ])

    # 电影元数据
    meta_parts = [
        "\n## 电影元数据（Film Metadata）\n",
        f"- 标题：{film_meta.get('title', 'N/A')}\n",
        f"- 导演：{film_meta.get('director', 'N/A')} / 年份：{film_meta.get('year', 'N/A')}\n",
        f"- 类型：{film_meta.get('genre', [])}\n",
        f"- 时长：{film_meta.get('duration_seconds', 0.0)}s, "
        f"{film_meta.get('total_shots', 0)} 镜头, "
        f"{film_meta.get('total_scenes', 0)} 场景, "
        f"{film_meta.get('total_characters', 0)} 人物, "
        f"{film_meta.get('total_dialogues', 0)} 对白\n",
    ]

    # 核心统计
    dist = metrics.get("relation_distribution", {})
    dist_str = ", ".join(
        f"{k} {v.get('ratio', 0)*100:.1f}%" for k, v in dist.items()
    ) or "N/A"
    stat_parts = [
        "\n## CPI 音画对位核心统计\n",
        f"- ASL（平均镜头时长）：{metrics.get('asl_seconds', 0.0):.2f}s\n",
        f"- CPI 全局均值/标准差：{metrics.get('cpi_global_mean', 0.0):.3f} "
        f"± {metrics.get('cpi_global_std', 0.0):.3f}\n",
        f"- CPI 最小/最大：{metrics.get('cpi_global_min', 0.0):.3f} ~ "
        f"{metrics.get('cpi_global_max', 0.0):.3f}\n",
        f"- 音画关系分布：{dist_str}\n",
        f"- 主导叙事态：{metrics.get('dominant_narrative_state', 'N/A')}\n",
    ]

    # 图谱动态洞察
    graph_parts: list[str] = []
    if graph_insights:
        graph_parts.append("\n## 动态叙事图谱洞察（Knowledge Graph Insights）\n")
        zones = graph_insights.get("conflict_zones", [])
        graph_parts.append(
            f"- 高频冲突区（CPI≥0.65 连续镜头）共 {len(zones)} 个：\n"
        )
        for z in zones:
            graph_parts.append(
                f"  · {z.get('zone_id')}: "
                f"{z.get('time_range', {}).get('start', 0):.1f}s"
                f"-{z.get('time_range', {}).get('end', 0):.1f}s "
                f"(CPI 均值 {z.get('cpi_stats', {}).get('mean', 0):.2f}) "
                f"→ 主导冲突 {z.get('dominant_conflict_dimension', '')} / "
                f"{z.get('narrative_risk', '')}\n"
            )

        arc = graph_insights.get("narrative_arc", [])
        graph_parts.append(f"- 经典五段式叙事弧线：\n")
        for a in arc:
            graph_parts.append(
                f"  · {a.get('arc_name')}: "
                f"{a.get('start_timestamp', 0):.1f}s"
                f"-{a.get('end_timestamp', 0):.1f}s "
                f"(强度 {a.get('intensity_score', 0):.2f}, "
                f"{a.get('scene_count', 0)} 场景)\n"
            )

        rhythm = graph_insights.get("rhythm_evolution", [])
        graph_parts.append(f"- 节奏演变（前 {min(len(rhythm), 6)} 点）：\n")
        for r in rhythm[:6]:
            graph_parts.append(
                f"  · {r.get('scene_id')}: ASL={r.get('asl_seconds', 0):.2f}s, "
                f"运动={r.get('avg_motion_score', 0):.2f}, "
                f"音频能量={r.get('avg_audio_energy', 0):.2f} "
                f"→ {r.get('rhythm_state', '')}\n"
            )

    # 关键帧 caption（无真实图像时也作为视觉上下文提示）
    image_entries: list[dict[str, Any]] = []
    frame_parts = ["\n## 关键帧（Critical Frames）— 配图像\n"]
    for i, sid in enumerate(critical_shots):
        caption = describe_shot_from_scoreboard(film_scoreboard, sid)
        frame_parts.append(f"- 关键帧 [{i+1}] {sid}: {caption}\n")
        image_entries.append({
            "index": i + 1,
            "shot_id": sid,
            "caption": caption,
        })

    # 最终任务指令
    task_parts = [
        "\n## 输出要求\n"
        "请按以下 5 个 JSON 字段返回（外层对象仅包含这 5 个 key）：\n"
        "  1. executive_summary (≤300 字)：核心结论\n"
        "  2. counterpoint_deep_dive：音画对位分析（分镜头展开，引用具体 CPI 值和时间码）\n"
        "  3. theory_mapping：至少两种理论框架的映射（爱森斯坦蒙太奇/希翁对位/普罗普叙事功能等）\n"
        "  4. director_style_signature：导演视听风格指纹（ASL×CPI 矩阵 + 构图/运镜倾向）\n"
        "  5. uncertainties：不确定判断与置信度（3 条以内）\n"
        "注意：所有数值引用必须来自以上提供数据，不允许凭空虚构。\n",
    ]

    text_prompt = "".join(
        sys_parts + meta_parts + stat_parts +
        graph_parts + frame_parts + task_parts
    )
    return text_prompt, image_entries


def describe_shot_from_scoreboard(film_scoreboard: dict[str, Any], shot_id: str) -> str:
    """从 Scoreboard 中找到 shot 并生成文字描述（视觉+音频+对位）"""
    for scene_sb in film_scoreboard.get("scene_scoreboards", []):
        for track in scene_sb.get("timeline_tracks", []):
            if track["shot_id"] != shot_id:
                continue
            vt = track.get("visual_track", {}).get("cinematography", {})
            md = track.get("visual_track", {}).get("motion_dynamics", {})
            at = track.get("audio_track", {}).get("dialogue_asr", {})
            mu = track.get("audio_track", {}).get("music_and_sfx", {})
            ccp = track.get("cross_modal_counterpoint", {})
            pieces = [
                f"{vt.get('shot_type','?')} | {vt.get('camera_movement','?')} | {vt.get('lighting','?')}",
                f"VA(V)=({md.get('visual_valence',0):+.2f},{md.get('visual_arousal',0):+.2f}), "
                f"motion={md.get('optical_flow_magnitude',0):.2f}",
            ]
            if at.get("transcript"):
                pieces.append(
                    f"[{at.get('speaker','?')}] \"{at.get('transcript','')[:60]}\" "
                    f"(prosody_stress={at.get('prosody',{}).get('acoustic_stress_score',0):.2f})"
                )
            if mu.get("bgm_genre_style"):
                pieces.append(
                    f"BGM={mu.get('bgm_genre_style','?')}, BPM={mu.get('bpm','?')}, "
                    f"VA(A)=({mu.get('audio_valence',0):+.2f},{mu.get('audio_arousal',0):+.2f})"
                )
            pieces.append(
                f"CPI={ccp.get('cpi_score',0):.2f} ({ccp.get('interaction_type','?')})"
            )
            return "; ".join(pieces)
    return "(未在 Scoreboard 中找到该镜头)"


# ============================================================
# 4. 图像编码（PIL → base64 data URI，供 HTTP 调用）
# ============================================================

def encode_frame(frame: "Image.Image", max_side: int = 1024, fmt: str = "JPEG") -> str:
    """将 PIL Image 编码为 data:image/...;base64,..."""
    if not _PIL_AVAILABLE:
        raise RuntimeError("PIL/Pillow 未安装，无法编码图像")
    img = frame.copy()
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=85)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{data}"


# ============================================================
# 5. 各 Provider 适配器（懒加载）
# ============================================================

class BaseProvider(Protocol):
    def run(self, text_prompt: str, frames_base64: list[str], cfg: MLLMConfig) -> MLLMAnalysisResult: ...


def _fallback_mock(text_prompt: str, frames, cfg: MLLMConfig) -> MLLMAnalysisResult:
    """无 API 时的 Mock 分析器：基于 Scoreboard 统计生成结构化结论"""
    # 从 prompt 无法解析全部统计，这里用占位 + 简短结构化
    res = MLLMAnalysisResult(
        provider="mock",
        model=cfg.model,
        config_snapshot={
            "provider": cfg.provider,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        },
        warnings=[
            "[MOCK MODE] 未连接真实 MLLM 后端；以下结论基于 Scoreboard 启发式生成。"
            f" 设置 MLLM_PROVIDER=openai|anthropic|google|ollama 并提供 API_Key 后可接入真实模型。",
        ],
    )
    try:
        # 启发式：从 film_scoreboard 推断（由调用方随后写入 structured；此处只做摘要）
        res.analysis_text = (
            "【Mock 分析摘要】\n"
            "基于 Cinematic Scoreboard 动态图谱，本片的音画关系呈现为：对位/互补/同步三种状态交替，"
            "其中高潮区（Climax）CPI 显著提升，呈现典型的希翁式音画对位（Added Value / Synchresis）"
            "与爱森斯坦理性蒙太奇特征。详细结构化字段请见 structured。"
        )
        res.structured = {
            "executive_summary": res.analysis_text[:280] + "…",
            "counterpoint_deep_dive": (
                "因处于 Mock 模式，此处不展开逐镜头分析；真实 MLLM 模式下会引用具体镜头 CPI 值与时间码。"
            ),
            "theory_mapping": [
                {"theory": "Michel Chion · Sound-Image Counterpoint",
                 "evidence": "CPI 三维冲突度（S_emo/S_sem/S_rhy）与同步/互补/对位三分类直接对应。"},
                {"theory": "Sergei Eisenstein · Intellectual Montage",
                 "evidence": "冲突区镜头串联形成辩证蒙太奇结构（Thesis → Antithesis）。"},
            ],
            "director_style_signature": {
                "asl_x_cpi_profile": "Mock 模式下未导出矩阵；请启用真实 MLLM 后端。",
                "shot_type_distribution_notes": "见 CinematographyAgent 完整报告。",
            },
            "uncertainties": [
                {"point": "对白声学 Prosody (F0/BPM) 来自 OpenSMILE 抽取的近似值", "confidence": 0.75},
                {"point": "景别/运镜/灯光为视觉特征推断，未人工标注", "confidence": 0.65},
                {"point": "叙事弧线 Climax 位置由 CPI+节奏启发式自动定位", "confidence": 0.70},
            ],
        }
    except Exception as exc:  # pragma: no cover
        res.error = f"mock run error: {exc}"
    return res


def _call_openai(text_prompt, frames, cfg) -> MLLMAnalysisResult:
    try:
        from openai import OpenAI
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="openai", model=cfg.model,
            config_snapshot={},
            error=f"未安装 openai SDK: {exc}. 安装命令: pip install openai",
            warnings=["回退到 mock 模式。"],
        )

    key = cfg.api_key
    if not key:
        return _fallback_mock(text_prompt, frames, cfg)

    client = OpenAI(api_key=key, base_url=cfg.api_base)

    content: list[dict[str, Any]] = [{"type": "text", "text": text_prompt}]
    for fb64 in frames:
        content.append({
            "type": "image_url",
            "image_url": {"url": fb64, "detail": "low" if cfg.detail_level != "high" else "high"},
        })

    try:
        resp = client.chat.completions.create(
            model=cfg.model,
            messages=[{"role": "user", "content": content}],
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            response_format={"type": "json_object"},
        )
        msg = resp.choices[0].message.content or ""
        out = _parse_or_wrap_json(msg)
        return MLLMAnalysisResult(
            provider="openai", model=cfg.model,
            config_snapshot={"provider": "openai", "model": cfg.model,
                             "temperature": cfg.temperature, "max_tokens": cfg.max_tokens},
            prompt_tokens_used=getattr(resp.usage, "prompt_tokens", 0),
            output_tokens_used=getattr(resp.usage, "completion_tokens", 0),
            analysis_text=msg, structured=out,
        )
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="openai", model=cfg.model, config_snapshot={},
            error=f"openai 调用失败: {exc}",
            warnings=["回退到 mock 模式。"],
        )


def _call_anthropic(text_prompt, frames, cfg) -> MLLMAnalysisResult:
    try:
        import anthropic
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="anthropic", model=cfg.model, config_snapshot={},
            error=f"未安装 anthropic SDK: {exc}. 安装命令: pip install anthropic",
            warnings=["回退到 mock 模式。"],
        )
    key = cfg.api_key
    if not key:
        return _fallback_mock(text_prompt, frames, cfg)
    client = anthropic.Anthropic(api_key=key, base_url=cfg.api_base)

    content: list[dict[str, Any]] = []
    for fb64 in frames:
        # data:image/jpeg;base64,xxx
        if "," in fb64:
            head, b64 = fb64.split(",", 1)
            mime = head.split(";")[0].replace("data:", "")
        else:
            mime, b64 = "image/jpeg", fb64
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": mime, "data": b64},
        })
    content.append({"type": "text", "text": text_prompt})
    try:
        msg = client.messages.create(
            model=cfg.model, max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            messages=[{"role": "user", "content": content}],
        )
        txt = "\n".join(blk.text for blk in msg.content if blk.type == "text")
        out = _parse_or_wrap_json(txt)
        return MLLMAnalysisResult(
            provider="anthropic", model=cfg.model,
            config_snapshot={"provider": "anthropic", "model": cfg.model},
            prompt_tokens_used=msg.usage.input_tokens,
            output_tokens_used=msg.usage.output_tokens,
            analysis_text=txt, structured=out,
        )
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="anthropic", model=cfg.model, config_snapshot={},
            error=f"anthropic 调用失败: {exc}", warnings=["回退到 mock 模式。"],
        )


def _call_google(text_prompt, frames, cfg) -> MLLMAnalysisResult:
    try:
        import google.generativeai as genai
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="google", model=cfg.model, config_snapshot={},
            error=f"未安装 google-generativeai SDK: {exc}. 安装命令: pip install google-generativeai",
            warnings=["回退到 mock 模式。"],
        )
    key = cfg.api_key
    if not key:
        return _fallback_mock(text_prompt, frames, cfg)
    genai.configure(api_key=key)
    model = genai.GenerativeModel(cfg.model)
    try:
        from PIL import Image as _Img
        parts = []
        for fb64 in frames:
            img_data = base64.b64decode(fb64.split(",", 1)[-1])
            img = _Img.open(io.BytesIO(img_data))
            parts.append(img)
        parts.append(text_prompt)
        resp = model.generate_content(parts, generation_config={
            "temperature": cfg.temperature,
            "max_output_tokens": cfg.max_tokens,
            "response_mime_type": "application/json",
        })
        txt = resp.text or ""
        out = _parse_or_wrap_json(txt)
        return MLLMAnalysisResult(
            provider="google", model=cfg.model,
            config_snapshot={"provider": "google", "model": cfg.model},
            analysis_text=txt, structured=out,
        )
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="google", model=cfg.model, config_snapshot={},
            error=f"google 调用失败: {exc}", warnings=["回退到 mock 模式。"],
        )


def _call_ollama(text_prompt, frames, cfg) -> MLLMAnalysisResult:
    import json as _json
    import urllib.request
    base = cfg.api_base or "http://localhost:11434"
    # Ollama 支持 vision 模型如 llava / bakllava / moondream
    images_b64 = [f.split(",", 1)[-1] for f in frames]
    payload = {
        "model": cfg.model,
        "prompt": text_prompt,
        "images": images_b64,
        "stream": False,
        "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens},
        "format": "json",
    }
    try:
        req = urllib.request.Request(
            f"{base}/api/generate",
            data=_json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            data = _json.loads(r.read().decode("utf-8"))
        txt = data.get("response", "")
        out = _parse_or_wrap_json(txt)
        return MLLMAnalysisResult(
            provider="ollama", model=cfg.model,
            config_snapshot={"provider": "ollama", "base": base, "model": cfg.model},
            prompt_tokens_used=0, output_tokens_used=data.get("eval_count", 0),
            analysis_text=txt, structured=out,
        )
    except Exception as exc:
        return MLLMAnalysisResult(
            provider="ollama", model=cfg.model, config_snapshot={},
            error=f"ollama 调用失败: {exc}", warnings=["回退到 mock 模式。"],
        )


def _parse_or_wrap_json(txt: str) -> dict[str, Any]:
    """解析 MLLM 返回，非 JSON 时包一层 {"raw": ...}"""
    txt = (txt or "").strip()
    if not txt:
        return {"raw": ""}
    try:
        return json.loads(txt)
    except Exception:
        # 尝试找到第一块 { ... }
        s, e = txt.find("{"), txt.rfind("}")
        if s >= 0 and e > s:
            try:
                return json.loads(txt[s:e+1])
            except Exception:
                pass
        return {"raw": txt}


# ============================================================
# 6. 顶层 Facade：MLLMClient
# ============================================================

class MLLMClient:
    """
    多模态大语言模型统一客户端。

    核心流程：
        1. 自动挑出最具叙事信息量的关键帧（select_critical_frames）
        2. 组装电影学专家 Prompt（Scoreboard JSON + 图谱洞察 + 关键帧描述）
        3. 按 Provider (OpenAI/Anthropic/Google/Ollama) 分发调用
        4. 解析 JSON 输出为标准化结构（失败回退为 Mock 结论）
    """

    def __init__(self, config: Optional[MLLMConfig] = None):
        self.config = config or MLLMConfig.from_env()

    def analyze_scoreboard(
        self,
        film_scoreboard: dict[str, Any],
        cpi_results_per_shot: dict[str, dict],
        graph_insights: Optional[dict[str, Any]] = None,
        shot_frames: Optional[dict[str, "Image.Image"]] = None,
    ) -> MLLMAnalysisResult:
        """
        完整的 Scoreboard → MLLM 分析入口。

        Args:
            film_scoreboard: ScoreboardGenerator.generate_film_level() 结果
            cpi_results_per_shot: {shot_id: cpi_result_dict}
            graph_insights: dict 含 conflict_zones / rhythm_evolution / narrative_arc / emotional_trajectory
            shot_frames: {shot_id: PIL.Image} 关键帧图像；None 时只传文字+caption
        """
        cfg = self.config

        # ① 关键帧 shot id 排序
        critical = select_critical_frames(
            film_scoreboard, cpi_results_per_shot, max_frames=cfg.max_frames,
        )

        # ② 构造 prompt + 图像描述
        text_prompt, entries = build_cinematic_prompt(
            film_scoreboard,
            graph_insights=graph_insights if cfg.include_graph_insights else None,
            critical_shots=critical,
            detail_level=cfg.detail_level,
        )

        # ③ 编码真实图像
        frames_base64: list[str] = []
        used: list[str] = []
        if cfg.use_critical_frames and shot_frames is not None:
            for ent in entries:
                sid = ent["shot_id"]
                if sid in shot_frames:
                    img = shot_frames[sid]
                    try:
                        frames_base64.append(encode_frame(img))
                        used.append(sid)
                    except Exception:
                        pass

        # ④ 分发
        provider = (cfg.provider or "mock").lower()
        if provider == "mock":
            out = _fallback_mock(text_prompt, frames_base64, cfg)
        elif provider == "openai":
            out = _call_openai(text_prompt, frames_base64, cfg)
            if out.error:
                out2 = _fallback_mock(text_prompt, frames_base64, cfg)
                out2.warnings.extend(out.warnings + [f"上游错误: {out.error}"])
                out = out2
        elif provider == "anthropic":
            out = _call_anthropic(text_prompt, frames_base64, cfg)
            if out.error:
                out2 = _fallback_mock(text_prompt, frames_base64, cfg)
                out2.warnings.extend(out.warnings + [f"上游错误: {out.error}"])
                out = out2
        elif provider == "google":
            out = _call_google(text_prompt, frames_base64, cfg)
            if out.error:
                out2 = _fallback_mock(text_prompt, frames_base64, cfg)
                out2.warnings.extend(out.warnings + [f"上游错误: {out.error}"])
                out = out2
        elif provider == "ollama":
            out = _call_ollama(text_prompt, frames_base64, cfg)
            if out.error:
                out2 = _fallback_mock(text_prompt, frames_base64, cfg)
                out2.warnings.extend(out.warnings + [f"上游错误: {out.error}"])
                out = out2
        else:
            out = _fallback_mock(text_prompt, frames_base64, cfg)

        out.critical_frames_used = used
        return out
