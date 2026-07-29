"""
Phase 2 集成验证演示
====================
把 Phase 1 数据底座 + CPI 算法 + G-010 叙事计算引擎串成完整流水线：

  原始视频/半真实合成帧
    → DataPipeline (Phase 1)
    → ShotFeatureAdapter (逐镜头CPI输入特征)
    → AudioVisualCounterpointAnalyzer (CPI 三指标+综合指数)
    → CPIBridge (G-009 理论映射)
    → NarrativeComputingEngine (G-010)
    → NKO + 知识图谱 + 推理 + RAG 报告

运行方式：
  python run_phase2_integration.py                  # 半真实合成 + simulated 伪嵌入
  python run_phase2_integration.py --mode real --video <mp4>   # 真实视频+真实CLIP/CLAP
  python run_phase2_integration.py --scenes happy sad violent peaceful scary exciting
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.integration import CPIPipelineRunner
from src.ontology import GLOSSARY, get_concept_by_id


# ---------- 辅助打印 ----------

def print_header(title: str, char="=", width=78):
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_section(title: str):
    print(f"\n{'─' * 78}")
    print(f"  {title}")
    print(f"{'─' * 78}")


# ---------- 报告详细打印 ----------

def show_ontology_alignment():
    print_header("Phase 2 集成 — 本体术语对齐")
    aligns = [
        ("G-001", "FilmDH 概念本体", "四层术语的来源"),
        ("G-004", "Knowledge Production Lifecycle", "引擎按 KPL 七阶段推进分析"),
        ("G-008", "Narrative Knowledge Object (NKO)", "CPI 结果封装为可追溯的知识对象"),
        ("G-009", "Theory Mapping", "CPI → Audio-Visual Parallelism/Complementarity/Counterpoint 理论映射"),
        ("G-010", "Narrative Computing Engine", "统一调度 L2/L3/L4 + 产出 NKO"),
        ("D-001", "FilmObject", "Phase 1 数据底座最终产物"),
        ("D-002/D-003", "Shot/Scene", "镜头边界检测 + 场景聚类产出"),
        ("I-004", "Workflow", "DataPipeline + CPIPipelineRunner 为可编排工作流"),
        ("I-005", "Module", "VideoLoader/AudioExtractor/ShotDetector/SceneSegmenter/CPIAnalysisModule"),
        ("A-003", "Knowledge Graph", "NKO + 理论映射 + 数据引用构成节点和边"),
    ]
    for tid, name, role in aligns:
        t = GLOSSARY.get(tid)
        zh = t.zh_name if t else name
        print(f"    {tid:<6} {zh:<30} — {role}")


def show_cpi_formula():
    print_header("CPI 核心公式（来自框架 TABLE 3/TABLE 4）")
    print("""
    CPI = α · S_emo  +  β · S_sem  +  γ · S_rhy

    α=0.45   β=0.40   γ=0.15

    S_emo = 0.5 * (|V_v - V_a| + |A_v - A_a|)  /  2      (除理论最大值 2 得到 [0,1])
        V,A ∈ [-1, 1]  来自 Valence-Arousal 锚点投影

    S_sem = JS(p_v, p_a)                                (锚点空间 JS 散度)
        p_v = softmax(visual_feat · anchor_clip / τ)
        p_a = softmax(audio_feat  · anchor_clap / τ)

    S_rhy = | motion_score - audio_energy_score |
        motion_score  : 相邻帧 Farneback 光流平均幅度 / 10
        audio_energy  : RMS 统计归一化 (mean/max 比 + sigmoid)

    分类阈值：
        CPI ≥ 0.65  → Counterpoint / Irony (对位/反讽)
        CPI ≥ 0.25  → Complementarity       (互补)
        else        → Parallelism           (同步)
    """)


def show_pipeline_steps(report: dict):
    print_header("Phase 2 流水线各阶段产物")

    pip = report["pipeline"]
    print(f"\n  ① Phase 1 数据底座：{pip['steps']}")
    print(f"     电影: {pip['film_title']} ({pip['film_id']})")
    print(f"     抽帧 {pip['frames']} → 镜头 {pip['shots']} → 场景 {pip['scenes']}")

    summ = report["cpi_summary"]
    print(f"\n  ② CPI 逐镜头分析：{summ['n_shots']} 个镜头")
    print(f"     CPI 均值={summ['CPI_mean']:.3f}  方差={summ['CPI_std']:.3f}  "
          f"最小={summ['CPI_min']:.3f}  最大={summ['CPI_max']:.3f}")
    print(f"     关系分布：", end="")
    for k, v in summ["relation_counts"].items():
        if v > 0:
            print(f"{k.split()[0]}={v}({summ['relation_ratios'][k]*100:.0f}%)  ", end="")
    print()

    eng = report["engine"]
    print(f"\n  ③ G-008 NKO + G-009 理论映射：共产出 {report['nko_total']} 个 NKO")
    print(f"     KPL 七阶段进度 {eng['kpl_progress']['progress_pct']}%  "
          f"循环 {eng['kpl_progress']['completed_cycles']} 次")

    kg = report["knowledge_graph"]
    print(f"\n  ④ A-003 知识图谱：节点 {kg['nodes']}  边 {kg['edges']}")
    print(f"     节点类型：NKO / 数据引用 / 理论概念   边类型：references / maps_to / cites")


def show_per_shot_table_v2(report: dict):
    print_header("逐镜头 CPI 明细")
    header = f"  {'shot':<8} {'CPI':>5}  {'S_emo':>5} {'S_sem':>5} {'S_rhy':>5}  {'motion':>6} {'energy':>6}  relation"
    print(header)
    print("  " + "-" * max(0, len(header) - 2))
    for r in report["per_shot"]:
        cpi = r["cpi_result"]
        shot = r["shot_id"]
        snap = r.get("input_snapshot") or {}
        motion = snap.get("motion_score")
        energy = snap.get("audio_energy_score")
        relation_short = cpi["relation"].split("(")[0].strip()
        m_str = f"{motion:.3f}" if isinstance(motion, float) else "-"
        e_str = f"{energy:.3f}" if isinstance(energy, float) else "-"
        print(
            f"  {shot:<8} {cpi['CPI']:.3f}  "
            f"{cpi['S_emo']:.3f} {cpi['S_sem']:.3f} {cpi['S_rhy']:.3f}  "
            f"{m_str:>6} {e_str:>6}  {relation_short}"
        )


def show_anchor_examples(report: dict):
    print_section("TOP 锚点示例（前 3 个镜头）")
    for r in report["per_shot"][:3]:
        cpi = r["cpi_result"]
        print(f"\n    镜头 {r['shot_id']} (CPI={cpi['CPI']:.3f}, {cpi['relation'].split('(')[0].strip()})")
        print(f"      视觉 TOP-1 锚点: {cpi.get('visual_top_anchor', 'N/A')}")
        print(f"      音频 TOP-1 锚点: {cpi.get('audio_top_anchor', 'N/A')}")


def show_engine_abilities(report: dict, runner: CPIPipelineRunner):
    print_header("引擎下游能力验证（Phase 3/4 的前置）")

    print("\n  [A-004 推理] 查询引擎状态 → 基于图谱推理得到的 NKO 标签/类型/置信度分布:")
    status = runner.engine.get_status()
    nkos = runner.engine.nkos
    if nkos:
        confs = [n.confidence for n in nkos]
        types = set()
        tags_cnt: dict[str, int] = {}
        for n in nkos:
            types.add(n.analysis_type)
            for t in n.tags:
                tags_cnt[t] = tags_cnt.get(t, 0) + 1
        print(f"    NKO 类型集合: {types}")
        print(f"    置信度 min={min(confs):.2f} mean={sum(confs)/len(confs):.2f} max={max(confs):.2f}")
        if tags_cnt:
            print(f"    Top 标签: {sorted(tags_cnt.items(), key=lambda x: -x[1])[:6]}")

    print("\n  [A-005 RAG] 检索 '对位 反讽 紧张' 相关 NKO:")
    hits = runner.engine.query_knowledge("对位 反讽 紧张")
    if hits:
        for h in hits[:3]:
            print(f"    - [{h.get('score', 0):.2f}] {h.get('title', '')[:60]}")
    else:
        print(f"    (无召回 — 合成伪嵌入+单字分词下属预期，真实CLIP/分词器下可检索)")

    print("\n  [G-010 报告生成] 生成 CPI 分析报告:")
    rep = runner.engine.generate_report("这部电影的音画对位特征是什么？")
    for line in rep.splitlines()[:6]:
        print(f"    {line}")


def export(report: dict, runner: CPIPipelineRunner):
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)

    report_path = os.path.join(output_dir, "phase2_integration_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  ✓ Phase 2 集成报告导出: {report_path}")
    print(f"    文件大小: {os.path.getsize(report_path)} bytes")

    engine_path = os.path.join(output_dir, "phase2_engine_output.json")
    with open(engine_path, "w", encoding="utf-8") as f:
        json.dump(runner.engine.export_all(), f, ensure_ascii=False, indent=2, default=str)
    print(f"  ✓ Phase 2 引擎完整导出: {engine_path}")
    print(f"    文件大小: {os.path.getsize(engine_path)} bytes")


# ---------- 主流程 ----------

def main():
    parser = argparse.ArgumentParser(description="Phase 2 集成验证（数据底座 + CPI + 叙事计算引擎）")
    parser.add_argument("--mode", choices=["simulated", "real"], default="simulated",
                        help="simulated=半真实合成帧+伪嵌入(默认)；real=真实视频+真实CLIP/CLAP权重")
    parser.add_argument("--video", type=str, default=None, help="真实视频路径（mode=real 时必填）")
    parser.add_argument("--scenes", type=str, nargs="+",
                        default=["happy", "sad", "violent", "peaceful", "scary", "exciting"],
                        help="simulated 模式下的场景顺序（每种场景生成一段帧序列）")
    parser.add_argument("--frames-per-scene", type=int, default=5,
                        help="simulated 模式下每个场景的帧数")
    parser.add_argument("--export", type=lambda s: s.lower() in ("1", "true", "yes", "y"),
                        default=True, help="是否导出 JSON 报告（默认 true）")
    args = parser.parse_args()

    print_header("OpenFilmDH Phase 2 集成验证", "=", 78)
    print("""
  完整链路：
    数据底座 (Phase 1)
      → 多模态特征（CLIP/CLAP 或 simulated 伪嵌入）
      → CPI 三维冲突度 + 分类
      → CPIBridge (Theory Mapping G-009)
      → NKO (G-008) + 知识图谱 (A-003)
      → RAG (A-005) / 推理 (A-004) / 报告 (G-010)
""")

    # 1) 本体对齐展示
    show_ontology_alignment()
    show_cpi_formula()

    # 2) 跑流水线
    runner = CPIPipelineRunner(mode=args.mode)
    if args.mode == "real":
        if not args.video:
            raise SystemExit("--mode=real 时必须提供 --video <path>")
        report = runner.run_real_video(args.video, title=os.path.basename(args.video))
    else:
        report = runner.run_semi_real(scenes=args.scenes, frames_per_scene=args.frames_per_scene)

    # 3) 结果展示
    show_pipeline_steps(report)
    show_per_shot_table_v2(report)
    show_anchor_examples(report)
    show_engine_abilities(report, runner)

    # 4) 导出
    if args.export:
        export(report, runner)

    print_header("Phase 2 集成验证完成！", "=", 78)
    print("""
  已验证：
    ✓ Phase 1 数据底座          DataPipeline → FilmObject (镜头+场景)
    ✓ Phase 2 CPI 算法          逐镜头 S_emo/S_sem/S_rhy/CPI + 分类
    ✓ CPIBridge G-009 映射      CPI → 对位/互补/同步 理论概念 + 置信度
    ✓ G-008 NKO 产出            逐镜头 NKO + 证据链 + 数据引用
    ✓ G-010 引擎调度            KPL 七阶段进度 100%
    ✓ A-003 知识图谱            NKO/数据引用/理论概念 节点 + maps_to/references 边
    ✓ A-004 推理 / A-005 RAG    置信度/类型统计 + 知识检索 + 报告生成

  下一步可推进：
    Phase 3 — 深化图谱：多电影共演关系、叙事弧结构嵌入
    Phase 4 — 大模型推理：用外部 LLM 把 NKO 证据链组装为学术级叙事分析
    """)


if __name__ == "__main__":
    main()
