"""
Phase 4b — 多智能体协同叙事分析 集成验证
==========================================
演示 Multi-Agent 架构：
  1. 镜头语言 Agent (CinematographyAgent)
  2. 音画关系 Agent (AudioVisualAgent)
  3. 戏剧隐喻 Agent (DramaticMetaphorAgent)
  4. 编排器 (MultiAgentOrchestrator)

完整链路：
  Phase 1 数据底座
    → Phase 2 CPI 分析
    → Phase 3 图谱构建
    → Phase 4a RAG + 推理引擎
    → Phase 4b 多智能体协同分析
"""

from __future__ import annotations
import json
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


# ================================================================
# Helper: 运行前置阶段（Phase 2 + Phase 3）以构建图谱
# ================================================================

def build_knowledge_graph(scenes, frames_per_scene=5):
    """运行 Phase 2 和 Phase 3，构建知识图谱"""
    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph import NarrativeGraphBuilder
    from src.ai.knowledge_graph import KnowledgeGraph

    runner = CPIPipelineRunner(mode="simulated")
    result = runner.run_semi_real(scenes=scenes, frames_per_scene=frames_per_scene)

    pr = result["pr"]
    film = pr.film
    cpi_results = result["cpi_results"]

    builder = NarrativeGraphBuilder()
    kg = builder.build_from_pipeline(
        film=film,
        pipeline_result=pr,
        cpi_results=cpi_results,
    )

    # 将图谱挂载到全局便于后续引用
    kg._film = film
    kg._pr = pr
    kg._cpi_results = cpi_results

    return kg


def build_rag_engine(kg):
    """基于图谱构建 RAG 引擎"""
    from src.ai.rag import RAGEngine, KnowledgeDoc
    from src.graph.schema import GraphNodeType

    rag = RAGEngine()

    # 将图谱中的节点转为 RAG 文档
    film_node = kg.query(node_type=GraphNodeType.FILM.value)
    if film_node:
        film = film_node[0]
        film_doc = KnowledgeDoc(
            doc_id=film.id,
            title=film.label,
            content=(
                f"电影《{film.label}》的叙事分析。"
                f"类型：{film.properties.get('genre', '未知')}。"
                f"导演：{film.properties.get('director', '未知')}。"
            ),
            source="graph",
            tags=[film.properties.get("genre", "")],
            metadata={"type": "film", "genre": film.properties.get("genre", "")},
        )
        rag.add_document(film_doc)

    # 添加 NKO 节点作为 RAG 知识源
    nkos = kg.query(node_type=GraphNodeType.NKO.value)
    for nko in nkos:
        nko_doc = KnowledgeDoc(
            doc_id=nko.id,
            title=nko.properties.get("title", nko.label),
            content=nko.properties.get(
                "description",
                f"叙事知识对象：{nko.label}",
            ),
            source="graph",
            tags=[nko.properties.get("nko_type", "")],
            metadata={"type": "nko"},
        )
        rag.add_document(nko_doc)

    # 添加理论概念作为知识源
    theories = kg.query(node_type=GraphNodeType.THEORY_CONCEPT.value)
    for th in theories:
        th_doc = KnowledgeDoc(
            doc_id=th.id,
            title=th.label,
            content=th.properties.get("description", f"理论概念：{th.label}"),
            source="graph",
            tags=["theory", th.properties.get("ontology_id", "")],
            metadata={"type": "theory_concept"},
        )
        rag.add_document(th_doc)

    return rag


# ================================================================
# Main: 多智能体协同分析
# ================================================================

def run_phase4b(
    scenes: list[str],
    frames_per_scene: int = 5,
    output_dir: str = "output",
):
    print("=" * 70)
    print("  OpenFilmDH Phase 4b — 多智能体协同叙事分析")
    print("=" * 70)
    print()
    print("  完整链路：")
    print("    Phase 1 数据底座")
    print("      → Phase 2 CPI 分析")
    print("      → Phase 3 图谱构建")
    print("      → Phase 4a RAG + 推理引擎")
    print("      → Phase 4b 多智能体协同分析 ← 当前")
    print()

    # ================================================================
    # Step 1: 构建图谱
    # ================================================================
    print("-" * 70)
    print("  ① 构建知识图谱（Phase 2 + 3）")
    print("-" * 70)
    kg = build_knowledge_graph(scenes, frames_per_scene)
    from src.graph.query import NarrativeGraphQuery
    query = NarrativeGraphQuery(kg)
    stats = query.get_statistics()
    print(f"  图谱统计: {json.dumps(stats, indent=4, ensure_ascii=False)}")
    print()

    # ================================================================
    # Step 2: 构建 RAG 引擎
    # ================================================================
    print("-" * 70)
    print("  ② 构建 RAG 检索引擎")
    print("-" * 70)
    rag = build_rag_engine(kg)
    rag_stats = rag.describe()
    print(f"  RAG 文档数: {rag_stats.get('doc_count', 0)}")
    print()

    # ================================================================
    # Step 3: 初始化多智能体编排器
    # ================================================================
    print("-" * 70)
    print("  ③ 初始化多智能体编排器 (MultiAgentOrchestrator)")
    print("-" * 70)
    from src.agents import (
        MultiAgentOrchestrator,
        CinematographyAgent,
        AudioVisualAgent,
        DramaticMetaphorAgent,
    )

    orchestrator = MultiAgentOrchestrator(
        knowledge_graph=kg,
        rag_engine=rag,
    )

    orchestrator_desc = orchestrator.describe()
    print(f"  编排器元信息:")
    print(f"    智能体列表: {list(orchestrator_desc['agents'].keys())}")
    for role, agent_desc in orchestrator_desc["agents"].items():
        print(f"    [{role}] {agent_desc['name']}")
        print(f"      能力: {agent_desc['capabilities'][:5]}")
    print()

    # ================================================================
    # Step 4: 单 Agent 分析测试
    # ================================================================
    print("-" * 70)
    print("  ④ 单 Agent 分析测试")
    print("-" * 70)

    # 4a: 镜头语言 Agent
    print("\n  [CinematographyAgent] 镜头语言分析：")
    cinem_agent = CinematographyAgent(knowledge_graph=kg, rag_engine=rag)
    cinem_report = cinem_agent.run(
        observation={"focus": "cinematography"},
        instruction="分析这部电影的镜头语言特色",
    )
    print(f"  摘要: {cinem_report.summary}")
    print(f"  关键发现数: {len(cinem_report.findings)}")
    print(f"  置信度: {cinem_report.confidence:.0%}")
    print()

    # 4b: 音画关系 Agent
    print("  [AudioVisualAgent] 音画关系分析：")
    av_agent = AudioVisualAgent(knowledge_graph=kg, rag_engine=rag)
    av_report = av_agent.run(
        observation={"focus": "audio_visual"},
        instruction="分析这部电影的音画对位手法",
    )
    print(f"  摘要: {av_report.summary}")
    print(f"  关键发现数: {len(av_report.findings)}")
    print(f"  置信度: {av_report.confidence:.0%}")
    print()

    # 4c: 戏剧隐喻 Agent
    print("  [DramaticMetaphorAgent] 戏剧隐喻分析：")
    drama_agent = DramaticMetaphorAgent(knowledge_graph=kg, rag_engine=rag)
    drama_report = drama_agent.run(
        observation={"focus": "dramatic_metaphor"},
        instruction="分析这部电影的戏剧隐喻和叙事结构",
    )
    print(f"  摘要: {drama_report.summary}")
    print(f"  关键发现数: {len(drama_report.findings)}")
    print(f"  置信度: {drama_report.confidence:.0%}")
    print()

    # ================================================================
    # Step 5: 编排器协同分析（comprehensive 模式）
    # ================================================================
    print("-" * 70)
    print("  ⑤ 编排器协同分析（comprehensive 模式）")
    print("-" * 70)

    questions = [
        "这部电影的镜头语言和剪辑节奏有何特色？",
        "音画对位手法在影片中的叙事功能是什么？",
        "从戏剧隐喻角度分析影片的主题表达",
        "综合分析：这部电影的叙事结构和艺术特色",
    ]

    for question in questions:
        print(f"\n  === 问题：{question} ===")
        rep = orchestrator.analyze(question, mode="comprehensive")

        # 输出文本报告
        text_report = rep.format_text()
        # 只输出关键部分
        lines = text_report.split("\n")
        for line in lines[:30]:
            print(f"  {line}")
        print(f"  ... (完整报告已保存)")

        # 保存完整报告
        output_path = Path(output_dir) / "phase4b"
        output_path.mkdir(parents=True, exist_ok=True)
        report_file = output_path / "phase4b_multi_agent_report.json"

        # 追加保存（每次覆盖）
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(rep.to_dict(), f, indent=2, ensure_ascii=False)

        text_file = output_path / "phase4b_multi_agent_report.txt"
        with open(text_file, "w", encoding="utf-8") as f:
            f.write(text_report)

        print(f"  报告已保存:")
        print(f"    JSON: {report_file}")
        print(f"    TXT:  {text_file}")
        print()

    # ================================================================
    # Step 6: 各模式路由测试
    # ================================================================
    print("-" * 70)
    print("  ⑥ 路由与多模式测试")
    print("-" * 70)

    test_questions = [
        ("cinematography", "请分析镜头运动和景别变化"),
        ("audio_visual", "音画关系如何处理对位场景"),
        ("dramatic_metaphor", "这部电影的核心隐喻是什么"),
        ("parallel", "全面分析影片的艺术特色"),
    ]

    for mode, q in test_questions:
        print(f"\n  [{mode}模式] {q}")
        try:
            r = orchestrator.analyze(q, mode=mode)
            print(f"  → 路由到: {r.mode} 模式")
            print(f"  → 参与 Agent: {[a.agent_role for a in r.agent_reports]}")
            print(f"  → 摘要: {r.final_summary[:200]}")
        except Exception as e:
            print(f"  → 错误: {e}")

    print()
    print("=" * 70)
    print("  Phase 4b 多智能体协同分析验证完成 ✅")
    print("=" * 70)
    print()

    return True


# ================================================================
# CLI 入口
# ================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 4b — 多智能体协同叙事分析验证"
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[
            "咖啡馆·相遇",
            "街头·追逐",
            "广场·对峙",
            "天台·和解",
        ],
        help="场景名称列表",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=5,
        help="每场景模拟帧数",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="输出目录",
    )
    args = parser.parse_args()

    run_phase4b(
        scenes=args.scenes,
        frames_per_scene=args.frames,
        output_dir=args.output,
    )
