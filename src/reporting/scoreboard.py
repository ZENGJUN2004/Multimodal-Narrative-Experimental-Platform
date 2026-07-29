"""
Cinematic Scoreboard JSON Generator (TABLE 2 规范)
===================================================
按照《Multimodal_Narrative_Analysis_Framework》第三章定义的
"影视音画总谱（Cinematic Scoreboard）" JSON 规范，将多模态分析结果
汇总为统一的 Scene/Shot 级评分板输出。

用途：
  1. 为 Phase 3 图谱构建提供标准化输入
  2. 为 Phase 4 Multi-Agent 叙事学解释提供结构化数据
  3. 可独立导出供大模型（MLLM）直接消费

对应框架位置：
  - 3.1 单场景（Scene）多模态 JSON 规范示例
  - 第五章 阶段二：符号总谱抽取与 CPI 计算
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Optional

import numpy as np

from src.domain.models import FilmObject, Shot, Scene, Character, Dialogue


# ============================================================
# 时间码格式化工具
# ============================================================

def format_timecode(seconds: float) -> str:
    """将秒数格式化为 HH:MM:SS.mmm 时间码字符串"""
    if seconds < 0:
        seconds = 0.0
    td = timedelta(seconds=seconds)
    total = int(td.total_seconds())
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def timecode_to_seconds(tc: str) -> float:
    """HH:MM:SS.mmm → float 秒数（仅用于反向解析）"""
    h, m, rest = tc.split(":")
    s, ms = rest.split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


# ============================================================
# 辅助推断：从已有数据推导 TABLE 2 字段
# ============================================================

# 景别推断（基于镜头时长 + 帧内运动）
def _infer_shot_type(shot: Shot, motion_score: float = 0.5) -> str:
    """
    根据镜头特征推断景别类型。
    TABLE 2 示例值：Extreme Close-Up / Close-Up / Medium Shot / Long Shot / Wide Shot
    """
    dur = shot.duration if shot.duration > 0 else 1.0
    vf = shot.visual_features or {}

    # 如果已有显式标注，直接使用
    if vf.get("shot_type"):
        return vf["shot_type"]

    # 短镜头 + 低运动 → 特写；长镜头 → 全景/远景
    if dur < 1.5 and motion_score < 0.4:
        return "Extreme Close-Up"
    elif dur < 3.0 and motion_score < 0.5:
        return "Close-Up"
    elif dur < 6.0:
        return "Medium Shot"
    elif dur < 12.0:
        return "Long Shot"
    else:
        return "Wide Shot"


def _infer_camera_movement(shot: Shot, motion_score: float = 0.5) -> str:
    """
    推断运镜方式。
    TABLE 2 示例值：Slow Push-in / Static / Handheld / Tracking / Whip Pan
    """
    vf = shot.visual_features or {}
    if vf.get("camera_movement"):
        return vf["camera_movement"]

    if motion_score < 0.15:
        return "Static"
    elif motion_score < 0.35:
        return "Slow Push-in"
    elif motion_score < 0.55:
        return "Tracking"
    elif motion_score < 0.75:
        return "Handheld"
    else:
        return "Whip Pan"


def _infer_lighting(shot: Shot, visual_valence: float = 0.0) -> str:
    """
    推断灯光类型。
    TABLE 2 示例值：Chiaroscuro / High Key / Low Key / Natural / Neon
    """
    vf = shot.visual_features or {}
    if vf.get("lighting"):
        return vf["lighting"]

    if visual_valence < -0.4:
        return "Low Key"
    elif visual_valence > 0.4:
        return "High Key"
    elif abs(visual_valence) < 0.2:
        return "Chiaroscuro"
    else:
        return "Natural"


def _infer_narrative_state(cpi_mean: float, relation_counts: dict) -> str:
    """
    根据 CPI 统计推断场景叙事状态。
    TABLE 2 示例值：High Subtext / Emotional Contradiction
    """
    cp = relation_counts.get("Counterpoint / Irony", 0)
    comp = relation_counts.get("Complementarity", 0)
    par = relation_counts.get("Parallelism", 0)
    total = max(1, cp + comp + par)

    if cp / total > 0.4:
        return "High Subtext / Emotional Contradiction"
    elif comp / total > 0.5:
        return "Emotional Reinforcement / Narrative Clarity"
    elif par / total > 0.6:
        return "Synchronous Audio-Visual / Explicit Narration"
    else:
        return "Mixed Audio-Visual Dynamics"


def _infer_interaction_type(cpi_relation: str) -> str:
    """将内部 relation 标签映射为 TABLE 2 的 interaction_type"""
    if "Counterpoint" in cpi_relation or "Irony" in cpi_relation:
        return "Sound-Image Counterpoint / Subtext Irony"
    elif "Complementarity" in cpi_relation:
        return "Sound-Image Complementarity / Emotional Reinforcement"
    else:
        return "Sound-Image Parallelism / Synchronous Narration"


def _infer_narrative_interpretation(
    shot: Shot,
    cpi_result: dict,
    dialogue: Optional[Dialogue] = None,
) -> str:
    """
    生成单镜头叙事解释文本。
    TABLE 2 示例："Text conveys calm assurance, while visual sweat and dissonant
    cello reveal extreme suppressed panic."
    """
    cpi = cpi_result.get("CPI", 0.0)
    rel = cpi_result.get("relation", "")
    v_anchor = cpi_result.get("visual_top_anchor", "")
    a_anchor = cpi_result.get("audio_top_anchor", "")

    parts = []

    # 对白文本
    if dialogue:
        emotion_map = {
            "happy": "joyful", "sad": "somber", "angry": "furious",
            "fearful": "terrified", "neutral": "matter-of-fact",
            "positive": "positive", "negative": "negative",
        }
        emo = emotion_map.get(dialogue.emotion.lower().strip(), dialogue.emotion or "neutral")
        parts.append(f"Dialogue ({dialogue.speaker_id}) conveys {emo} tone: \"{dialogue.text[:80]}\"")

    # 音画关系
    if cpi >= 0.65:
        parts.append(
            f"High counterpoint (CPI={cpi:.2f}): visual [{v_anchor}] contrasts with "
            f"audio [{a_anchor}], suggesting subtextual tension or dramatic irony."
        )
    elif cpi >= 0.25:
        parts.append(
            f"Complementary (CPI={cpi:.2f}): visual [{v_anchor}] reinforces "
            f"audio [{a_anchor}] for emotional coherence."
        )
    else:
        parts.append(
            f"Parallel (CPI={cpi:.2f}): visual [{v_anchor}] aligns with "
            f"audio [{a_anchor}], creating synchronous narration."
        )

    return ". ".join(parts) + "."


# ============================================================
# 核心：Cinematic Scoreboard 生成器
# ============================================================

@dataclass
class ScoreboardGenerator:
    """
    影视音画总谱生成器 (TABLE 2 规范)

    将 FilmObject + CPI 分析结果 + 多智能体报告 汇总为
    Scene/Shot 级的 JSON 评分板。

    使用方式：
      gen = ScoreboardGenerator(film)
      scoreboard = gen.generate_per_scene(cpi_results_by_shot, dialogues_by_time)
      json.dump(scoreboard, open("scoreboard.json", "w"), indent=2, ensure_ascii=False)
    """

    film: FilmObject
    # 可选：CPI 逐镜头结果 {shot_id: cpi_result_dict}
    cpi_results: dict[str, dict] = field(default_factory=dict)
    # 可选：对白列表（将按时间匹配到镜头）
    dialogues: list[Dialogue] = field(default_factory=list)
    # 可选：逐镜头 VA 坐标 {shot_id: {"v_va": [v,a], "a_va": [v,a]}}
    shot_va_coords: dict[str, dict] = field(default_factory=dict)
    # 可选：逐镜头运动分数 {shot_id: float}
    shot_motion_scores: dict[str, float] = field(default_factory=dict)
    # 可选：逐镜头音频能量分数 {shot_id: float}
    shot_audio_energy: dict[str, float] = field(default_factory=dict)
    # 可选：多智能体叙事解释 {shot_id: interpretation_text}
    shot_interpretations: dict[str, str] = field(default_factory=dict)
    # 可选：场景级叙事功能 {scene_id: dramatic_function}
    scene_functions: dict[str, str] = field(default_factory=dict)
    # 可选：场景级主导色板 {scene_id: [hex_color, ...]}
    scene_color_palettes: dict[str, list[str]] = field(default_factory=dict)
    # 可选：场景级音频元数据 {scene_id: {bgm_style, bpm, events, ...}}
    scene_audio_meta: dict[str, dict] = field(default_factory=dict)

    # ================================================================
    # 主入口：逐场景生成 TABLE 2 JSON
    # ================================================================

    def generate(self) -> list[dict[str, Any]]:
        """
        为电影的每个 Scene 生成一份 TABLE 2 合规的 Scoreboard JSON。
        返回 list[dict]，每个 dict 对应一个 Scene。
        """
        scoreboards: list[dict[str, Any]] = []

        for scene in self.film.scenes:
            sb = self._build_scene_scoreboard(scene)
            scoreboards.append(sb)

        # 若没有显式 Scene，则将所有 Shot 聚合为一个场景
        if not self.film.scenes and self.film.shots:
            pseudo_scene = Scene(
                scene_id="SC_001",
                shots=list(self.film.shots),
                location="Unknown",
                time_of_day="",
            )
            sb = self._build_scene_scoreboard(pseudo_scene)
            scoreboards.append(sb)

        return scoreboards

    def generate_single_scene(self, scene_id: str) -> Optional[dict[str, Any]]:
        """仅生成指定 scene_id 的 Scoreboard"""
        for scene in self.film.scenes:
            if scene.scene_id == scene_id:
                return self._build_scene_scoreboard(scene)
        return None

    def generate_film_level(self) -> dict[str, Any]:
        """
        生成电影级聚合 Scoreboard（包含所有 Scene 的总览）。
        用于 Phase 4 大模型的全局叙事分析。
        """
        scenes = self.generate()

        # 全局指标
        all_cpis: list[float] = []
        all_shots_count = 0
        relation_counts: dict[str, int] = {
            "Parallelism": 0, "Complementarity": 0, "Counterpoint / Irony": 0,
        }

        for shot in self.film.shots:
            cpi_res = self.cpi_results.get(shot.shot_id, {})
            cpi = cpi_res.get("CPI", 0.0)
            all_cpis.append(cpi)
            rel = cpi_res.get("relation", "")
            for k in relation_counts:
                if k in rel:
                    relation_counts[k] += 1
                    break
            all_shots_count += 1

        total = max(1, all_shots_count)
        asl = self._compute_asl()

        return {
            "schema_version": "TABLE_2_v1",
            "generated_by": "CinematicScoreboardGenerator",
            "film_metadata": {
                "film_id": self.film.film_id,
                "title": self.film.title,
                "director": self.film.director,
                "year": self.film.year,
                "genre": self.film.genre,
                "duration_seconds": self.film.duration,
                "total_shots": all_shots_count,
                "total_scenes": len(self.film.scenes) or 1,
                "total_characters": len(self.film.characters),
                "total_dialogues": len(self.dialogues) or len(self.film.dialogues),
            },
            "overall_film_metrics": {
                "asl_seconds": round(asl, 4),
                "cpi_global_mean": round(float(np.mean(all_cpis)), 4) if all_cpis else 0.0,
                "cpi_global_std": round(float(np.std(all_cpis)), 4) if all_cpis else 0.0,
                "cpi_global_min": round(float(np.min(all_cpis)), 4) if all_cpis else 0.0,
                "cpi_global_max": round(float(np.max(all_cpis)), 4) if all_cpis else 0.0,
                "relation_distribution": {
                    k: {
                        "count": v,
                        "ratio": round(v / total, 4),
                    }
                    for k, v in relation_counts.items()
                },
                "dominant_narrative_state": _infer_narrative_state(
                    float(np.mean(all_cpis)) if all_cpis else 0.0,
                    relation_counts,
                ),
            },
            "scene_scoreboards": scenes,
        }

    # ================================================================
    # 内部：单场景 Scoreboard 构建
    # ================================================================

    def _build_scene_scoreboard(self, scene: Scene) -> dict[str, Any]:
        """构建单个 Scene 的 TABLE 2 合规 JSON"""
        shots = scene.shots or self._shots_for_scene(scene)

        # ① scene_metadata
        time_range = self._compute_scene_time_range(scene, shots)
        scene_func = self.scene_functions.get(
            scene.scene_id,
            _infer_scene_dramatic_function(scene, self.cpi_results),
        )

        scene_metadata = {
            "scene_id": scene.scene_id,
            "movie_title": self.film.title,
            "time_range": time_range,
            "location": scene.location or "Unknown",
            "dramatic_function": scene_func,
        }

        # ② overall_scene_metrics
        overall_metrics = self._compute_scene_metrics(scene, shots)

        # ③ timeline_tracks
        timeline_tracks = [self._build_shot_track(shot) for shot in shots]

        return {
            "schema_version": "TABLE_2_v1",
            "scene_metadata": scene_metadata,
            "overall_scene_metrics": overall_metrics,
            "timeline_tracks": timeline_tracks,
        }

    # ================================================================
    # 内部：Shot → timeline_track 条目
    # ================================================================

    def _build_shot_track(self, shot: Shot) -> dict[str, Any]:
        """为单个 Shot 构建 TABLE 2 timeline_track 条目"""
        shot_id = shot.shot_id
        cpi_res = self.cpi_results.get(shot_id, {})
        va = self.shot_va_coords.get(shot_id, {})
        motion = self.shot_motion_scores.get(shot_id, 0.5)

        # 视觉 VA 坐标
        v_va = va.get("v_va", [0.0, 0.0])
        a_va = va.get("a_va", [0.0, 0.0])

        # 匹配对白
        dialogue = self._find_dialogue_for_shot(shot)

        # --- visual_track ---
        shot_type = _infer_shot_type(shot, motion)
        camera_movement = _infer_camera_movement(shot, motion)
        lighting = _infer_lighting(shot, v_va[0] if len(v_va) > 0 else 0.0)

        visual_track = {
            "cinematography": {
                "shot_type": shot_type,
                "camera_movement": camera_movement,
                "lighting": lighting,
            },
            "motion_dynamics": {
                "optical_flow_magnitude": round(float(motion), 4),
                "visual_arousal": round(float(v_va[1]) if len(v_va) > 1 else 0.0, 4),
                "visual_valence": round(float(v_va[0]) if len(v_va) > 0 else 0.0, 4),
            },
        }

        # --- audio_track ---
        audio_track = self._build_audio_track(shot, dialogue, a_va)

        # --- cross_modal_counterpoint ---
        cpi_score = cpi_res.get("CPI", 0.0)
        s_emo = cpi_res.get("S_emo", 0.0)
        s_sem = cpi_res.get("S_sem", 0.0)
        s_rhy = cpi_res.get("S_rhy", 0.0)
        relation = cpi_res.get("relation", "Parallelism (音画同步)")

        # 使用注入的 interpretation 或自动生成
        interpretation = self.shot_interpretations.get(
            shot_id,
            _infer_narrative_interpretation(shot, cpi_res, dialogue),
        )

        cross_modal = {
            "cpi_score": round(float(cpi_score), 4),
            "conflict_dimensions": {
                "S_emo_divergence": round(float(s_emo), 4),
                "S_sem_divergence": round(float(s_sem), 4),
                "S_rhy_mismatch": round(float(s_rhy), 4),
            },
            "interaction_type": _infer_interaction_type(relation),
            "narrative_interpretation": interpretation,
        }

        # --- time_range ---
        time_range = {
            "start": format_timecode(shot.start_time),
            "end": format_timecode(shot.end_time),
        }
        duration = shot.end_time - shot.start_time
        if duration > 0:
            time_range["duration_seconds"] = round(duration, 4)

        return {
            "shot_id": shot_id,
            "time_range": time_range,
            "visual_track": visual_track,
            "audio_track": audio_track,
            "cross_modal_counterpoint": cross_modal,
        }

    # ================================================================
    # 内部：Audio Track 构建
    # ================================================================

    def _build_audio_track(
        self,
        shot: Shot,
        dialogue: Optional[Dialogue],
        a_va: list[float],
    ) -> dict[str, Any]:
        """构建单镜头的 audio_track"""
        shot_id = shot.shot_id
        energy = self.shot_audio_energy.get(shot_id, 0.5)

        # --- dialogue_asr ---
        dialogue_asr = None
        if dialogue:
            polarity = dialogue.emotion or "neutral"
            dialogue_asr = {
                "speaker": dialogue.speaker_id,
                "transcript": dialogue.text,
                "prosody": {
                    "pitch_f0_std": round(float(abs(a_va[1]) * 8.0) if len(a_va) > 1 else 0.0, 4),
                    "speech_rate_wpm": 120,  # 默认值，需 ASR+VAD 实测
                    "acoustic_stress_score": round(float(energy), 4),
                },
                "text_sentiment": {
                    "valence": round(float(a_va[0]) if len(a_va) > 0 else 0.0, 4),
                    "arousal": round(float(a_va[1]) if len(a_va) > 1 else 0.0, 4),
                    "semantic_polarity": polarity,
                },
            }
        else:
            dialogue_asr = {
                "speaker": "",
                "transcript": "",
                "prosody": {
                    "pitch_f0_std": 0.0,
                    "speech_rate_wpm": 0,
                    "acoustic_stress_score": round(float(energy), 4),
                },
                "text_sentiment": {
                    "valence": round(float(a_va[0]) if len(a_va) > 0 else 0.0, 4),
                    "arousal": round(float(a_va[1]) if len(a_va) > 1 else 0.0, 4),
                    "semantic_polarity": "neutral",
                },
            }

        # --- music_and_sfx ---
        scene_audio = self.scene_audio_meta.get(
            self._find_scene_id_for_shot(shot.shot_id), {}
        )
        music_and_sfx = {
            "bgm_genre_style": scene_audio.get("bgm_genre_style", "Undetected"),
            "bpm": scene_audio.get("bpm", 120),
            "audio_event_detection": scene_audio.get("audio_event_detection", []),
            "audio_valence": round(float(a_va[0]) if len(a_va) > 0 else 0.0, 4),
            "audio_arousal": round(float(a_va[1]) if len(a_va) > 1 else 0.0, 4),
        }

        return {
            "dialogue_asr": dialogue_asr,
            "music_and_sfx": music_and_sfx,
        }

    # ================================================================
    # 内部：辅助方法
    # ================================================================

    def _compute_scene_time_range(
        self, scene: Scene, shots: list[Shot]
    ) -> dict[str, Any]:
        """计算场景的时间范围"""
        if not shots:
            return {"start": format_timecode(0), "end": format_timecode(0)}

        start = min(s.start_time for s in shots)
        end = max(s.end_time for s in shots)
        duration = end - start

        return {
            "start": format_timecode(start),
            "end": format_timecode(end),
            "duration_seconds": round(duration, 4),
        }

    def _compute_scene_metrics(
        self, scene: Scene, shots: list[Shot]
    ) -> dict[str, Any]:
        """计算场景级聚合指标"""
        if not shots:
            return {
                "asl_seconds": 0.0,
                "dominant_color_palette": [],
                "counterpoint_index_mean": 0.0,
                "narrative_state": "No Data",
            }

        # ASL
        total_duration = sum(s.duration for s in shots)
        asl = total_duration / len(shots)

        # CPI 均值
        cpis = [
            self.cpi_results.get(s.shot_id, {}).get("CPI", 0.0)
            for s in shots
        ]
        cpi_mean = float(np.mean(cpis)) if cpis else 0.0

        # relation counts
        rel_count = {"Parallelism": 0, "Complementarity": 0, "Counterpoint / Irony": 0}
        for s in shots:
            rel = self.cpi_results.get(s.shot_id, {}).get("relation", "")
            for k in rel_count:
                if k in rel:
                    rel_count[k] += 1
                    break

        # 色板
        palette = self.scene_color_palettes.get(scene.scene_id, [])

        return {
            "asl_seconds": round(asl, 4),
            "dominant_color_palette": palette,
            "counterpoint_index_mean": round(cpi_mean, 4),
            "narrative_state": _infer_narrative_state(cpi_mean, rel_count),
        }

    def _compute_asl(self) -> float:
        """全片平均镜头时长"""
        if not self.film.shots:
            return 0.0
        total = sum(s.duration for s in self.film.shots)
        return total / len(self.film.shots)

    def _shots_for_scene(self, scene: Scene) -> list[Shot]:
        """从 film.shots 中找出属于该场景的镜头（通过时间重叠推断）"""
        if not self.film.shots:
            return []
        # 如果 scene 已显式包含 shots，直接返回
        if scene.shots:
            return scene.shots
        # 否则用场景边界过滤
        scene_start = min(s.start_time for s in self.film.shots)
        scene_end = max(s.end_time for s in self.film.shots)
        # 默认返回全部（当没有显式场景划分时）
        return list(self.film.shots)

    def _find_dialogue_for_shot(self, shot: Shot) -> Optional[Dialogue]:
        """在对白列表中查找与镜头时间重叠的对白"""
        dialogues = self.dialogues or self.film.dialogues
        for d in dialogues:
            # 对白时间与镜头时间重叠
            if d.start_time < shot.end_time and d.end_time > shot.start_time:
                return d
        return None

    def _find_scene_id_for_shot(self, shot_id: str) -> str:
        """找到包含指定 shot 的 scene_id"""
        for scene in self.film.scenes:
            for s in (scene.shots or []):
                if s.shot_id == shot_id:
                    return scene.scene_id
        # 回退：返回第一个场景
        if self.film.scenes:
            return self.film.scenes[0].scene_id
        return "SC_000"

    # ================================================================
    # 导出 / 验证
    # ================================================================

    def to_json(self, indent: int = 2) -> str:
        """导出电影级 Scoreboard JSON 字符串"""
        data = self.generate_film_level()
        return json.dumps(data, indent=indent, ensure_ascii=False, default=str)

    def save(self, output_path: str) -> str:
        """保存为 JSON 文件，返回保存路径"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        data = self.generate_film_level()
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        return output_path

    @staticmethod
    def validate(scoreboard: dict[str, Any]) -> dict[str, Any]:
        """
        验证 Scoreboard JSON 是否符合 TABLE 2 规范。
        返回 {"valid": bool, "errors": [...], "warnings": [...]}
        """
        errors: list[str] = []
        warnings: list[str] = []

        # 检查是否为电影级或场景级
        if "scene_scoreboards" in scoreboard:
            # 电影级
            for sb in scoreboard.get("scene_scoreboards", []):
                ScoreboardGenerator._validate_scene(sb, errors, warnings)
        elif "scene_metadata" in scoreboard:
            # 场景级
            ScoreboardGenerator._validate_scene(scoreboard, errors, warnings)
        else:
            errors.append("顶层缺少 scene_scoreboards 或 scene_metadata 字段")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    @staticmethod
    def _validate_scene(
        sb: dict[str, Any],
        errors: list[str],
        warnings: list[str],
    ) -> None:
        """验证单个 Scene Scoreboard"""
        # 必需字段
        for key in ("scene_metadata", "overall_scene_metrics", "timeline_tracks"):
            if key not in sb:
                errors.append(f"缺少必需字段: {key}")

        meta = sb.get("scene_metadata", {})
        for key in ("scene_id", "time_range"):
            if key not in meta:
                errors.append(f"scene_metadata 缺少: {key}")

        metrics = sb.get("overall_scene_metrics", {})
        for key in ("asl_seconds", "counterpoint_index_mean"):
            if key not in metrics:
                warnings.append(f"overall_scene_metrics 缺少: {key}")

        for track in sb.get("timeline_tracks", []):
            for key in ("shot_id", "time_range", "visual_track", "audio_track", "cross_modal_counterpoint"):
                if key not in track:
                    errors.append(f"timeline_track[{track.get('shot_id', '?')}] 缺少: {key}")

            ccp = track.get("cross_modal_counterpoint", {})
            for key in ("cpi_score", "conflict_dimensions", "interaction_type", "narrative_interpretation"):
                if key not in ccp:
                    warnings.append(f"cross_modal_counterpoint 缺少: {key}")

            cdim = ccp.get("conflict_dimensions", {})
            for key in ("S_emo_divergence", "S_sem_divergence", "S_rhy_mismatch"):
                if key not in cdim:
                    warnings.append(f"conflict_dimensions 缺少: {key}")


# ============================================================
# 辅助：推断场景叙事功能
# ============================================================

def _infer_scene_dramatic_function(
    scene: Scene,
    cpi_results: dict[str, dict],
) -> str:
    """根据场景内镜头 CPI 分布推断叙事功能"""
    shots = scene.shots or []
    if not shots:
        return "Undetermined"

    cps = [cpi_results.get(s.shot_id, {}).get("CPI", 0.0) for s in shots]
    mean_cpi = float(np.mean(cps)) if cps else 0.0

    if mean_cpi >= 0.65:
        return "Rising Tension / Unmasking Subtext"
    elif mean_cpi >= 0.4:
        return "Dramatic Reinforcement / Emotional Build-up"
    elif mean_cpi >= 0.25:
        return "Narrative Development / Exposition"
    elif mean_cpi >= 0.1:
        return "Synchronous Narration / Establishing Shot"
    else:
        return "Transition / Neutral"
