"""
Cinematic Scoreboard JSON 生成演示
===================================
按照 TABLE 2 规范生成影视音画总谱 (Cinematic Scoreboard)。

流程：
  1. 运行 Phase 2 CPI 管道（半真实合成模式）
  2. 提取逐镜头 CPI 结果、VA 坐标、运动分数
  3. 构建 ScoreboardGenerator 并注入所有数据源
  4. 生成电影级 + 场景级 Scoreboard JSON
  5. 验证输出是否符合 TABLE 2 规范
  6. 保存到 output/scoreboard/ 目录
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np


def main():
    output_dir = Path("output/scoreboard")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  Cinematic Scoreboard JSON (TABLE 2 规范) 生成演示")
    print("=" * 70)

    # ================================================================
    # Step 1: 运行 Phase 2 CPI 管道
    # ================================================================
    print("\n[Step 1] 运行 Phase 2 CPI 管道 (半真实合成模式)...")
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner

    scenes = ["peaceful", "exciting", "violent", "sad", "happy"]
    runner = CPIPipelineRunner(mode="simulated")
    result = runner.run_semi_real(scenes=scenes, frames_per_scene=5)

    pr = result["pr"]
    film = pr.film
    cpi_results = result["cpi_results"]

    print(f"  · 电影: {film.title}")
    print(f"  · 镜头数: {len(film.shots)}")
    print(f"  · 场景数: {len(film.scenes)}")
    print(f"  · CPI 结果: {len(cpi_results)} 条")

    # ================================================================
    # Step 2: 逐镜头数据汇总
    # ================================================================
    print("\n[Step 2] 汇总逐镜头 CPI/VA/运动 数据...")

    # Shot CPI 结果字典
    cpi_dict: dict[str, dict] = {}
    # Shot VA 坐标字典
    va_dict: dict[str, dict] = {}
    # Shot 运动分数字典
    motion_dict: dict[str, float] = {}
    # Shot 音频能量字典
    energy_dict: dict[str, float] = {}

    for shot_cpi in cpi_results:
        sid = shot_cpi.shot_id
        cpi_dict[sid] = shot_cpi.cpi_result

        snap = shot_cpi.input_snapshot
        if snap:
            va_dict[sid] = {
                "v_va": [float(snap.v_va[0]), float(snap.v_va[1])],
                "a_va": [float(snap.a_va[0]), float(snap.a_va[1])],
            }
            motion_dict[sid] = float(snap.motion_score)
            energy_dict[sid] = float(snap.audio_energy_score)

    print(f"  · CPI 数据: {len(cpi_dict)} 镜头")
    print(f"  · VA 坐标: {len(va_dict)} 镜头")
    print(f"  · 运动分数: {len(motion_dict)} 镜头")
    print(f"  · 音频能量: {len(energy_dict)} 镜头")

    # ================================================================
    # Step 3: 准备对白数据（模拟注入）
    # ================================================================
    print("\n[Step 3] 准备对白与场景元数据...")

    # 为每个镜头创建模拟对白（映射到对应场景情感）
    from src.domain.models import Dialogue

    dialogues: list[Dialogue] = []
    scene_emotion_map = {
        "peaceful": ("narrator", "The morning light gently fills the quiet room, signaling a new beginning."),
        "exciting": ("heroine", "We have to move NOW! There's no time to lose!"),
        "violent": ("antagonist", "You should have stayed out of this... *heavy breathing*"),
        "sad": ("protagonist", "I... I never thought it would end like this. *voice cracking*"),
        "happy": ("friend", "This is amazing! I'm so happy for you!"),
    }

    for shot in film.shots:
        # 根据镜头所在位置推断情感
        scene_idx = min(
            range(len(scenes)),
            key=lambda i: abs(shot.start_time - (i * 5.0)),
        ) if film.shots else 0

        scene_name = scenes[scene_idx] if scene_idx < len(scenes) else "neutral"
        speaker, text = scene_emotion_map.get(
            scene_name, ("unknown", "...")
        )

        dialogues.append(Dialogue(
            dialogue_id=f"DIA_{shot.shot_id}",
            speaker_id=speaker,
            text=text,
            start_time=shot.start_time + 0.1,
            end_time=min(shot.end_time - 0.1, shot.start_time + 1.5),
            emotion=scene_name,
        ))

    # 场景级叙事功能与色板
    scene_functions: dict[str, str] = {}
    scene_palettes: dict[str, list[str]] = {}
    scene_audio_meta: dict[str, dict] = {}

    for i, scene in enumerate(film.scenes):
        scene_functions[scene.scene_id] = {
            "peaceful": "Establishing Shot / Calm Exposition",
            "exciting": "Rising Action / Build-up",
            "violent": "Climax / High Tension",
            "sad": "Falling Action / Emotional Resolution",
            "happy": "Dénouement / Positive Resolution",
        }.get(scenes[i] if i < len(scenes) else "", "Narrative Development")

        scene_palettes[scene.scene_id] = {
            "peaceful": ["#87CEEB", "#98D8C8", "#F7DC6F"],
            "exciting": ["#FF6B35", "#F7931E", "#FFD23F"],
            "violent": ["#8B0000", "#1A1A1A", "#DC143C"],
            "sad": ["#2C3E50", "#34495E", "#7F8C8D"],
            "happy": ["#FFD700", "#FF69B4", "#00CED1"],
        }.get(scenes[i] if i < len(scenes) else "", ["#333333"])

        scene_audio_meta[scene.scene_id] = {
            "bgm_genre_style": {
                "peaceful": "Ambient Piano",
                "exciting": "Orchestral Build-up",
                "violent": "Heavy Metal / Distorted",
                "sad": "Solo Cello / Minor Key",
                "happy": "Uplifting Strings",
            }.get(scenes[i] if i < len(scenes) else "", "Undetected"),
            "bpm": {
                "peaceful": 72, "exciting": 142, "violent": 180,
                "sad": 54, "happy": 120,
            }.get(scenes[i] if i < len(scenes) else "", 120),
            "audio_event_detection": {
                "peaceful": ["Bird chirps", "Soft wind"],
                "exciting": ["Rising percussion", "Sweeping strings"],
                "violent": ["Explosion", "Distorted cello heartbeat"],
                "sad": ["Distant rain", "Sigh"],
                "happy": ["Bird song", "Bright chime"],
            }.get(scenes[i] if i < len(scenes) else "", []),
        }

    print(f"  · 模拟对白: {len(dialogues)} 条")
    print(f"  · 场景功能: {len(scene_functions)} 个场景")
    print(f"  · 场景色板: {len(scene_palettes)} 个场景")

    # ================================================================
    # Step 4: 注入多智能体叙事解释（模拟）
    # ================================================================
    print("\n[Step 4] 注入镜头级叙事解释...")

    shot_interpretations: dict[str, str] = {}
    for sid, cpi_res in cpi_dict.items():
        cpi = cpi_res.get("CPI", 0.0)
        v_anchor = cpi_res.get("visual_top_anchor", "")
        a_anchor = cpi_res.get("audio_top_anchor", "")

        if cpi >= 0.65:
            shot_interpretations[sid] = (
                f"Strong counterpoint (CPI={cpi:.2f}): visual \"{v_anchor}\" sharply "
                f"contrasts with audio \"{a_anchor}\", revealing hidden tension "
                f"and creating dramatic subtext."
            )
        elif cpi >= 0.25:
            shot_interpretations[sid] = (
                f"Complementary (CPI={cpi:.2f}): visual \"{v_anchor}\" and audio "
                f"\"{a_anchor}\" reinforce each other for emotional coherence."
            )
        else:
            shot_interpretations[sid] = (
                f"Parallel (CPI={cpi:.2f}): visual \"{v_anchor}\" aligns with "
                f"audio \"{a_anchor}\", creating synchronous and transparent narration."
            )

    # ================================================================
    # Step 5: 生成 Scoreboard
    # ================================================================
    print("\n[Step 5] 构建 Cinematic Scoreboard (TABLE 2)...")
    from src.reporting import ScoreboardGenerator

    generator = ScoreboardGenerator(
        film=film,
        cpi_results=cpi_dict,
        dialogues=dialogues,
        shot_va_coords=va_dict,
        shot_motion_scores=motion_dict,
        shot_audio_energy=energy_dict,
        shot_interpretations=shot_interpretations,
        scene_functions=scene_functions,
        scene_color_palettes=scene_palettes,
        scene_audio_meta=scene_audio_meta,
    )

    # 生成电影级 Scoreboard
    film_scoreboard = generator.generate_film_level()

    # 生成逐场景 Scoreboard
    scene_scoreboards = generator.generate()

    print(f"  · 电影级 Scoreboard 生成完成")
    print(f"  · 场景级 Scoreboard: {len(scene_scoreboards)} 份")

    # ================================================================
    # Step 6: 验证输出
    # ================================================================
    print("\n[Step 6] 验证 Scoreboard JSON 合规性...")
    validation = ScoreboardGenerator.validate(film_scoreboard)
    print(f"  · 验证结果: {'✅ 通过' if validation['valid'] else '❌ 失败'}")
    if validation["errors"]:
        for err in validation["errors"]:
            print(f"    ❌ {err}")
    if validation["warnings"]:
        for warn in validation["warnings"]:
            print(f"    ⚠  {warn}")

    # ================================================================
    # Step 7: 保存输出
    # ================================================================
    print("\n[Step 7] 保存 Scoreboard JSON 文件...")

    # 电影级
    film_sb_path = output_dir / "film_scoreboard.json"
    with open(film_sb_path, "w", encoding="utf-8") as f:
        json.dump(film_scoreboard, f, indent=2, ensure_ascii=False, default=str)
    print(f"  · 电影级: {film_sb_path}")

    # 逐场景
    for sb in scene_scoreboards:
        sid = sb.get("scene_metadata", {}).get("scene_id", "unknown")
        path = output_dir / f"scene_{sid}_scoreboard.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sb, f, indent=2, ensure_ascii=False, default=str)
        print(f"  · 场景 {sid}: {path}")

    # 文本摘要报告
    summary_path = output_dir / "scoreboard_summary.json"
    summary = build_summary(film_scoreboard, validation)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  · 摘要报告: {summary_path}")

    # ================================================================
    # Step 8: 打印预览
    # ================================================================
    print("\n" + "=" * 70)
    print("  Scoreboard 预览（首场景首镜头）")
    print("=" * 70)
    if scene_scoreboards:
        first_scene = scene_scoreboards[0]
        if first_scene.get("timeline_tracks"):
            first_shot = first_scene["timeline_tracks"][0]
            print(f"\n  场景: {first_scene['scene_metadata']['scene_id']}")
            print(f"  镜头: {first_shot['shot_id']}")
            tr = first_shot["time_range"]
            print(f"  时间: {tr['start']} → {tr['end']} ({tr.get('duration_seconds', '?')}s)")
            print(f"  景别: {first_shot['visual_track']['cinematography']['shot_type']}")
            print(f"  运镜: {first_shot['visual_track']['cinematography']['camera_movement']}")
            print(f"  灯光: {first_shot['visual_track']['cinematography']['lighting']}")
            ccp = first_shot["cross_modal_counterpoint"]
            print(f"  CPI: {ccp['cpi_score']} ({ccp['interaction_type']})")
            cd = ccp["conflict_dimensions"]
            print(f"    S_emo={cd['S_emo_divergence']}  S_sem={cd['S_sem_divergence']}  S_rhy={cd['S_rhy_mismatch']}")
            print(f"  叙事解释: {ccp['narrative_interpretation']}")

    # 电影级指标
    fm = film_scoreboard.get("overall_film_metrics", {})
    print(f"\n  --- 电影级指标 ---")
    print(f"  ASL: {fm.get('asl_seconds', '?')}s")
    print(f"  CPI 均值: {fm.get('cpi_global_mean', '?')}")
    print(f"  CPI 分布: {json.dumps(fm.get('relation_distribution', {}), ensure_ascii=False)}")
    print(f"  主导叙事态: {fm.get('dominant_narrative_state', '?')}")

    print("\n" + "=" * 70)
    print(f"  完成！所有文件保存在 {output_dir.absolute()}")
    print("=" * 70)


def build_summary(film_scoreboard: dict, validation: dict) -> dict:
    """构建摘要报告"""
    fm = film_scoreboard.get("overall_film_metrics", {})
    meta = film_scoreboard.get("film_metadata", {})

    # 找出最高分镜头
    best_cpi = 0.0
    best_shot = None
    for sb in film_scoreboard.get("scene_scoreboards", []):
        for track in sb.get("timeline_tracks", []):
            cpi = track.get("cross_modal_counterpoint", {}).get("cpi_score", 0)
            if cpi > best_cpi:
                best_cpi = cpi
                best_shot = {
                    "shot_id": track["shot_id"],
                    "cpi_score": cpi,
                    "interaction_type": track["cross_modal_counterpoint"]["interaction_type"],
                    "interpretation": track["cross_modal_counterpoint"]["narrative_interpretation"],
                }

    return {
        "schema": "TABLE_2_v1",
        "validation": {
            "valid": validation["valid"],
            "error_count": len(validation["errors"]),
            "warning_count": len(validation["warnings"]),
        },
        "film": {
            "title": meta.get("title", ""),
            "director": meta.get("director", ""),
            "year": meta.get("year"),
            "genre": meta.get("genre", []),
            "total_shots": meta.get("total_shots", 0),
            "total_scenes": meta.get("total_scenes", 0),
            "duration_seconds": meta.get("duration_seconds", 0),
        },
        "metrics": {
            "asl_seconds": fm.get("asl_seconds", 0),
            "cpi_global_mean": fm.get("cpi_global_mean", 0),
            "cpi_global_std": fm.get("cpi_global_std", 0),
            "cpi_global_max": fm.get("cpi_global_max", 0),
            "relation_distribution": fm.get("relation_distribution", {}),
            "dominant_narrative_state": fm.get("dominant_narrative_state", ""),
        },
        "highlight_shot": best_shot,
    }


if __name__ == "__main__":
    main()
