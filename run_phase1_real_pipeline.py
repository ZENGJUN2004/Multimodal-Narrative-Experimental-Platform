"""
Phase 1 增强 — 真实数据流水线适配层 集成验证
============================================
演示 PySceneDetect/Whisper/Demucs/YOLO 四大真实库适配层的完整能力：
  1. 依赖诊断报告（含缺失库一键安装命令）
  2. 单个适配器独立测试（每个 process + convert_to_domain）
  3. RealPipelineComposer 四步编排（全流水线）
  4. ExtendedDataPipeline 无缝接入现有 DataPipeline 接口

设计要点：
  - 所有适配器在未安装真实库时优雅 Fallback，保证脚本能跑完
  - 每个 Fallback 均给出明确的 pip install 命令提示
  - FilmObject / Shot / Scene / Dialogue / Character 均按 L2 领域模型产出
"""

from __future__ import annotations
import json
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def separator(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)
    print()


def main(output_dir: str = "output"):
    # ---------------------------------------------------------------
    # 0. 依赖诊断
    # ---------------------------------------------------------------
    separator("① 真实数据流水线 依赖诊断")

    from src.data_pipeline.adapters import (
        PySceneDetectAdapter,
        WhisperAdapter,
        DemucsAdapter,
        YOLOAdapter,
        ExtendedDataPipeline,
    )

    for name, cls in [
        ("PySceneDetect", PySceneDetectAdapter),
        ("Whisper", WhisperAdapter),
        ("Demucs", DemucsAdapter),
        ("YOLOv8", YOLOAdapter),
    ]:
        inst = cls()
        ok, detail = inst.is_available()
        info = inst.info()
        mark = "✅" if ok else "❌"
        print(f"  {mark} {name:18s} 适配器: {info.adapter_name}")
        print(f"       库: {info.library_name}")
        if ok:
            print(f"       版本: {detail}")
        else:
            print(f"       安装命令: pip install {info.install_command or info.library_name}")
        print(f"       说明: {info.description}")

    # ExtendedDataPipeline 诊断报告
    print()
    pipe = ExtendedDataPipeline(prefer_real=True)
    print(pipe.format_diagnostic_report())

    # ---------------------------------------------------------------
    # 1. PySceneDetectAdapter 测试
    # ---------------------------------------------------------------
    separator("② PySceneDetectAdapter 独立测试")

    from src.data_pipeline.adapters import PySceneDetectAdapter
    psd = PySceneDetectAdapter(config={"detector": "content", "threshold": 27.0})

    # 以空 video_path 触发 fallback（无真实视频）
    psd_result = psd.process("<mock>")
    print(f"  状态: {psd_result.status.value}  |  消息: {psd_result.message[:120]}")
    print(f"  执行时间: {psd_result.execution_time:.2f}s")

    shots, scenes = psd.convert_to_domain(psd_result)
    print(f"  → 转换为 Shot 数: {len(shots)}, Scene 数: {len(scenes)}")
    for s in shots[:4]:
        print(
            f"     Shot {s.shot_id} "
            f"[{s.start_time:.2f}s - {s.end_time:.2f}s, "
            f"{s.frame_count} frames]"
        )

    # ---------------------------------------------------------------
    # 2. DemucsAdapter 测试
    # ---------------------------------------------------------------
    separator("③ DemucsAdapter 独立测试")

    from src.data_pipeline.adapters import DemucsAdapter
    dmc = DemucsAdapter(config={"two_stems": "vocals"})

    dm_result = dmc.process("<mock>")
    print(f"  状态: {dm_result.status.value}  |  消息: {dm_result.message[:120]}")
    sep = dmc.convert_to_domain(dm_result)
    print(f"  → 音轨数: {len(sep.tracks)}, 总时长: {sep.total_duration:.1f}s")
    for tname, track in sep.tracks.items():
        print(
            f"     [{tname}] sr={track.sample_rate}Hz, "
            f"ch={track.channels}, dur={track.duration:.1f}s, "
            f"rms={track.features.get('rms', 'N/A')}"
        )

    # ---------------------------------------------------------------
    # 3. WhisperAdapter 测试
    # ---------------------------------------------------------------
    separator("④ WhisperAdapter 独立测试")

    from src.data_pipeline.adapters import WhisperAdapter
    wsp = WhisperAdapter(config={"model": "small", "language": "zh"})

    ws_result = wsp.process("<mock>")
    print(f"  状态: {ws_result.status.value}  |  消息: {ws_result.message[:120]}")
    segs = ws_result.data.get("segments", [])
    dialogues, characters = wsp.convert_to_domain(ws_result)
    print(f"  → 转录段数: {len(segs)}, Dialogue: {len(dialogues)}, Character: {len(characters)}")
    for dlg in dialogues:
        print(
            f"     [{dlg.start_time:.1f}-{dlg.end_time:.1f}] "
            f"{dlg.speaker_id}: {dlg.text}"
        )

    # ---------------------------------------------------------------
    # 4. YOLOAdapter 测试
    # ---------------------------------------------------------------
    separator("⑤ YOLOAdapter 独立测试")

    from src.data_pipeline.adapters import YOLOAdapter
    ylo = YOLOAdapter(config={"classes": ["person", "car"]})

    # 用合成帧列表触发
    frames_mock = [None] * 6
    ylo_result = ylo.process(frames_mock, timestamps=[i * 2.5 for i in range(6)])
    print(f"  状态: {ylo_result.status.value}  |  消息: {ylo_result.message[:120]}")
    print(f"  类别统计: {json.dumps(ylo_result.data.get('per_class_total', {}), ensure_ascii=False)}")

    chars, new_shots = ylo.convert_to_domain(ylo_result, existing_shots=shots, existing_characters=characters)
    print(f"  → 注入后 Character: {len(chars)}, Shot 中有视觉特征: {sum(1 for s in new_shots if s.visual_features)}")

    # ---------------------------------------------------------------
    # 5. RealPipelineComposer 四步编排
    # ---------------------------------------------------------------
    separator("⑥ RealPipelineComposer 四步编排（端到端）")

    from src.data_pipeline.adapters import RealPipelineComposer
    composer = RealPipelineComposer()

    composed = composer.run_pipeline(
        video_path="<mock>",
        film_id="FILM-REAL-PIPE",
        title="多模态叙事分析实验 · 真实流水线测试电影",
        director="匿名",
        year=2026,
        genre=["剧情", "实验片"],
    )

    print(f"  总执行时间: {composed.execution_time:.2f}s")
    print(f"  各步耗时 (秒): {json.dumps(composed.per_step_time, indent=2, ensure_ascii=False)}")
    print(f"  适配器执行状态: {json.dumps(composed.status_summary, ensure_ascii=False)}")
    print()
    print(f"  产物:")
    print(f"    Shots     : {len(composed.shots)}")
    print(f"    Scenes    : {len(composed.scenes)}")
    print(f"    Dialogues : {len(composed.dialogues)}")
    print(f"    Characters: {len(composed.characters)}")
    if composed.film:
        print(f"    FilmObject: {composed.film.film_id} '{composed.film.title}' "
              f"时长={composed.film.duration:.1f}s 类型={composed.film.genre}")

    # ---------------------------------------------------------------
    # 6. 依赖缺失警告
    # ---------------------------------------------------------------
    if composed.missing_libraries:
        print()
        print("  ⚠️  以下库未安装，使用了模拟数据回退：")
        for m in composed.missing_libraries:
            print(f"     • {m['library']:20s} → pip install {m['install']}")
            print(f"       原因: {m['reason']}")

    if composed.warnings:
        print()
        print(f"  警告日志 (共 {len(composed.warnings)} 条):")
        for w in composed.warnings[:5]:
            print(f"     ! {w[:150]}")

    # ---------------------------------------------------------------
    # 7. 保存输出
    # ---------------------------------------------------------------
    out = Path(output_dir) / "phase1_real_pipeline"
    out.mkdir(parents=True, exist_ok=True)

    # ComposedPipelineResult JSON
    with open(out / "composed_result.json", "w", encoding="utf-8") as f:
        json.dump(composed.to_dict(), f, indent=2, ensure_ascii=False)

    # 可用状态 JSON
    with open(out / "adapter_availability.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                name: cls().describe()
                for name, cls in [
                    ("PySceneDetect", PySceneDetectAdapter),
                    ("Whisper", WhisperAdapter),
                    ("Demucs", DemucsAdapter),
                    ("YOLOv8", YOLOAdapter),
                ]
            },
            f, indent=2, ensure_ascii=False,
        )

    print()
    print(f"  结果已保存至: {out}")
    print(f"    · composed_result.json        → 综合产物 (FilmObject/Shot/Scene 等)")
    print(f"    · adapter_availability.json  → 适配器可用性详情")

    separator("Phase 1 真实数据流水线验证完成 ✅")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 真实数据流水线集成验证")
    parser.add_argument("--output", default="output", help="输出目录")
    args = parser.parse_args()
    main(output_dir=args.output)
