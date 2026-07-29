"""
Phase 1 数据底座 — 管道验证演示
================================================
验证 DataPipeline 将原始数据转为 L2 FilmObject 的完整流程，
并展示数据底座如何接入 G-010 叙事计算引擎。

两种模式：
  1. 合成回退（默认）：无需真实视频，用 TestDataGenerator 生成帧序列
  2. 真实视频：传入视频文件路径

运行方式：
  python run_pipeline_demo.py                   # 合成模式
  python run_pipeline_demo.py --video film.mp4  # 真实视频
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_pipeline import (
    DataPipeline, VideoLoader, AudioExtractor,
    ShotDetector, SceneSegmenter,
)
from src.ontology import get_concept_by_id


def print_header(title: str, char="=", width=70):
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_section(title: str):
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")


# ============================================================
# 1. 模块能力展示
# ============================================================

def demo_modules():
    print_header("Phase 1 数据底座 — 模块能力展示")

    print("\n  I-005 子模块清单（均继承 Module 基类）：")
    modules = [
        ("VideoLoader", VideoLoader(), "视频加载与抽帧", "decord/opencv 双后端"),
        ("AudioExtractor", AudioExtractor(), "音频分离与裁剪", "librosa + ffmpeg 回退"),
        ("ShotDetector", ShotDetector(), "镜头边界检测", "HSV 直方图差异法"),
        ("SceneSegmenter", SceneSegmenter(), "场景聚类", "代表帧相似度断点法"),
    ]
    for name, mod, desc, impl in modules:
        print(f"    [{name}] {desc}")
        print(f"      ONTOLOGY_ID={mod.ONTOLOGY_ID}  实现: {impl}")

    print(f"\n  I-004 工作流编排器：DataPipeline")
    pipe = DataPipeline()
    print(f"    ONTOLOGY_ID={pipe.ONTOLOGY_ID}")
    print(f"    串联步骤: {' → '.join(['视频加载', '抽帧', '镜头检测', '场景分割', '音频分离', '构建FilmObject'])}")


# ============================================================
# 2. 合成模式端到端验证
# ============================================================

def demo_synthetic_pipeline():
    print_header("合成模式端到端验证（无需真实视频）")

    pipe = DataPipeline(
        sampling_fps=2.0,
        shot_threshold=0.5,
        scene_threshold=0.3,
    )

    print("\n  生成 4 个情感段落的合成帧序列（模拟镜头切换）...")
    result = pipe.process_synthetic(
        emotions=["happy", "sad", "violent", "peaceful"],
        num_frames_per_segment=5,
    )

    print(f"\n  执行步骤: {' → '.join(result.steps)}")
    print(f"  模式: {result.mode}")
    print(f"  总帧数: {result.frame_count}")
    print(f"  检测镜头数: {result.shot_count}")
    print(f"  聚类场景数: {result.scene_count}")
    print(f"  音频时长: {result.audio_duration:.1f}s")
    print(f"  音频特征: rms={result.audio_features.get('rms', 0):.3f}, "
          f"zcr={result.audio_features.get('zcr', 0):.3f}")

    # 展示产出的 FilmObject
    print_section("产出的 L2 FilmObject (D-001)")
    film = result.film
    print(f"  film_id: {film.film_id}")
    print(f"  title: {film.title}")
    print(f"  duration: {film.duration:.1f}s")
    print(f"  本体追溯: ONTOLOGY_ID={film.ONTOLOGY_ID} → {film.term_name}")

    print_section("镜头列表 (D-002 Shot)")
    for shot in film.shots:
        vf = shot.visual_features
        brightness = vf.get("brightness", 0) if vf else 0
        print(f"    {shot.shot_id}  [{shot.start_time:.1f}s-{shot.end_time:.1f}s] "
              f"frames={shot.frame_count}  brightness={brightness:.0f}")

    print_section("场景列表 (D-003 Scene)")
    for scene in film.scenes:
        start_t = scene.shots[0].start_time if scene.shots else 0.0
        end_t = scene.shots[-1].end_time if scene.shots else 0.0
        print(f"    {scene.scene_id}  [{start_t:.1f}s-{end_t:.1f}s] "
              f"shots={scene.shot_count}  location={scene.location}  时段={scene.time_of_day}")

    return result


# ============================================================
# 3. 真实视频模式（若提供视频路径）
# ============================================================

def demo_real_pipeline(video_path: str):
    print_header(f"真实视频模式: {os.path.basename(video_path)}")

    if not os.path.isfile(video_path):
        print(f"  ⚠ 文件不存在: {video_path}，跳过真实模式")
        return None

    pipe = DataPipeline()
    try:
        result = pipe.process(
            video_path,
            film_id="FILM-REAL",
            title=os.path.basename(video_path),
        )
    except Exception as e:
        print(f"  ⚠ 真实视频处理失败: {e}")
        print(f"    提示：确保已安装 decord/opencv 且 ffmpeg 可用")
        return None

    print(f"\n  执行步骤: {' → '.join(result.steps)}")
    print(f"  视频信息: {result.video_info.resolution}, "
          f"{result.video_info.fps:.1f}fps, "
          f"{result.video_info.duration:.1f}s "
          f"(backend={result.video_info.backend})")
    print(f"  抽帧数: {result.frame_count}")
    print(f"  镜头数: {result.shot_count}")
    print(f"  场景数: {result.scene_count}")
    print(f"  音频时长: {result.audio_duration:.1f}s")

    if "error" in result.audio_features:
        print(f"  ⚠ 音频提取失败: {result.audio_features['error']}")

    return result


# ============================================================
# 4. 衔接叙事计算引擎（数据底座 → G-010）
# ============================================================

def demo_engine_integration(result):
    print_header("数据底座 → G-010 叙事计算引擎衔接")

    from src.narrative_computing import NarrativeComputingEngine

    engine = NarrativeComputingEngine()
    film = result.film

    print(f"\n  将管道产出的 FilmObject 喂入引擎分析...")
    print(f"  输入: {film.title} (shots={len(film.shots)}, scenes={len(film.scenes)})")

    nkos = engine.analyze_film(film)

    print_section("引擎产出 NKO (G-008)")
    print(f"  NKO 数量: {len(nkos)}")
    for i, nko in enumerate(nkos[:3]):
        print(f"    NKO #{i+1}: {nko.title}")
        print(f"      类型: {nko.analysis_type}, 置信度: {nko.confidence:.2f}")

    status = engine.get_status()
    print_section("引擎状态")
    print(f"  知识图谱节点: {status['kg_nodes']}, 边: {status['kg_edges']}")
    print(f"  KPL 进度: {status['kpl_progress']['progress_pct']}%")

    return engine


# ============================================================
# 5. 导出
# ============================================================

def demo_export(result, engine=None):
    print_header("数据导出")

    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)

    # 导出管道结果
    pipe_path = os.path.join(output_dir, "pipeline_result.json")
    with open(pipe_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  ✓ 管道结果已导出: {pipe_path}")
    print(f"    文件大小: {os.path.getsize(pipe_path)} bytes")

    # 导出引擎数据（若有）
    if engine is not None:
        engine_path = os.path.join(output_dir, "pipeline_engine_output.json")
        with open(engine_path, "w", encoding="utf-8") as f:
            json.dump(engine.export_all(), f, ensure_ascii=False, indent=2, default=str)
        print(f"  ✓ 引擎数据已导出: {engine_path}")
        print(f"    文件大小: {os.path.getsize(engine_path)} bytes")


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Phase 1 数据底座管道演示")
    parser.add_argument("--video", type=str, default=None,
                        help="真实视频文件路径（不提供则用合成模式）")
    args = parser.parse_args()

    print_header("OpenFilmDH Phase 1 — 数据底座管道", "=", 70)
    print("""
  数据底座将原始视频转化为 L2 领域模型 (FilmObject)：
    视频文件 → 抽帧 → 镜头检测 → 场景聚类 → 音频分离 → FilmObject

  本体映射：
    I-004 Workflow  : DataPipeline 编排器
    I-005 Module    : VideoLoader / AudioExtractor / ShotDetector / SceneSegmenter
    D-001 FilmObject: 管道最终产出
    D-002 Shot / D-003 Scene : 中间结构化产物
    """)

    # 1. 模块展示
    demo_modules()

    # 2. 合成模式端到端
    result = demo_synthetic_pipeline()

    # 3. 真实视频模式（可选）
    if args.video:
        real_result = demo_real_pipeline(args.video)
        if real_result is not None:
            result = real_result

    # 4. 衔接叙事计算引擎
    engine = demo_engine_integration(result)

    # 5. 导出
    demo_export(result, engine)

    print_header("Phase 1 数据底座演示完成！", "=", 70)
    print("""
  总结：
    ✓ I-005 VideoLoader      : decord/opencv 双后端抽帧
    ✓ I-005 AudioExtractor   : librosa + ffmpeg 音频分离
    ✓ I-005 ShotDetector     : HSV 直方图镜头边界检测
    ✓ I-005 SceneSegmenter   : 代表帧相似度场景聚类
    ✓ I-004 DataPipeline     : 端到端编排，视频 → FilmObject
    ✓ D-001 FilmObject       : 可序列化、本体可追溯的领域模型
    ✓ 衔接 G-010 引擎        : 数据底座产出的 FilmObject 直接喂入叙事计算
    """)


if __name__ == "__main__":
    main()
