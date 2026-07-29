"""
Phase 4 — 叙事推理与问答 集成验证
====================================
演示完整的推理能力：
  1. 图谱 + RAG 融合问答
  2. 多跳推理（隐含关联发现）
  3. 叙事模式识别（对位链、理论映射、节奏模式）
  4. 因果链追踪
  5. 理论概念映射
  6. 综合推理
"""

from __future__ import annotations
import json
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def run_phase4(
    scenes: list[str],
    frames_per_scene: int = 5,
    output_dir: str = "output",
):
    print("=" * 70)
    print("  OpenFilmDH Phase 4 — 叙事推理与问答")
    print("=" * 70)
    print()
    print("  完整链路：")
    print("    Phase 1 数据底座 → Phase 2 CPI 分析 → Phase 3 图谱构建")
    print("      → Phase 4 叙事推理与问答")
    print("          ├─ 图谱+RAG 融合问答")
    print("          ├─ 多跳推理")
    print("          ├─ 叙事模式识别")
    print("          ├─ 因果链追踪")
    print("          └─ 理论概念映射")
    print()

    # ================================================================
    # Step 1: 准备工作 — 运行 Phase 2+3 得到图谱
    # ================================================================
    print("-" * 70)
    print("  ① 准备：运行 Phase 2 数据管道 + Phase 3 图谱构建")
    print("-" * 70)

    from src.integration.cpi_pipeline_runner import CPIPipelineRunner
    from src.graph import NarrativeGraphBuilder, NarrativeGraphQuery
    from src.reasoning import NarrativeQA, NarrativeInferenceEngine
    from src.ai.rag import RAGEngine, KnowledgeDoc

    runner = CPIPipelineRunner(mode="simulated")
    result = runner.run_semi_real(scenes=scenes, frames_per_scene=frames_per_scene)

    pr = result["pr"]
    film = pr.film
    cpi_results = result["cpi_results"]

    # 构建图谱
    builder = NarrativeGraphBuilder()
    kg = builder.build_from_pipeline(
        film=film, pipeline_result=pr, cpi_results=cpi_results
    )
    graph_query = NarrativeGraphQuery(kg)

    # 构建 RAG 引擎（从图谱生成知识文档）
    rag = RAGEngine()
    docs = _build_rag_documents(kg, film, cpi_results)
    rag.index(docs)

    print(f"  图谱规模: {kg.node_count} 节点 + {kg.edge_count} 边")
    print(f"  RAG 文档: {len(docs)} 篇")
    print(f"  RAG 词汇量: {rag.describe()['vocab_size']}")
    print()

    # ================================================================
    # Step 2: 图谱+RAG 融合问答
    # ================================================================
    print("-" * 70)
    print("  ② 图谱+RAG 融合问答 (NarrativeQA)")
    print("-" * 70)

    qa_system = NarrativeQA(kg_query=graph_query, rag_engine=rag)

    test_questions = [
        "电影中有哪些对位镜头？",
        "镜头 S-001 的基本信息是什么？",
        "镜头 S-003 和 S-005 之间有什么关系？",
        "音画对位如何影响叙事？",
        "对比不同镜头的音画关系",
    ]

    for question in test_questions:
        print(f"\n  问题: {question}")
        print(f"  {'─' * 50}")
        answer = qa_system.ask(question)
        print(f"  类型: {answer.qa_type} | 置信度: {answer.confidence:.2f}")
        print(f"  回答:")
        for line in answer.answer.split("\n"):
            print(f"    {line}")
        if answer.suggested_questions:
            print(f"  建议追问:")
            for sq in answer.suggested_questions:
                print(f"    → {sq}")
        print()

    # ================================================================
    # Step 3: 多跳推理
    # ================================================================
    print("-" * 70)
    print("  ③ 多跳推理 (Multi-Hop Reasoning)")
    print("-" * 70)

    inference = NarrativeInferenceEngine(graph_query, rag)

    multi_hop_result = inference.multi_hop_reasoning(
        "音画对位对叙事结构的影响", max_hops=3
    )
    print(f"\n  查询: 音画对位对叙事结构的影响")
    print(f"  推理类型: {multi_hop_result.inference_type}")
    print(f"  置信度: {multi_hop_result.confidence:.2f}")
    print(f"  发现数: {len(multi_hop_result.findings)}")
    print(f"  结论:")
    for c in multi_hop_result.conclusions:
        print(f"    • {c}")
    print()

    # ================================================================
    # Step 4: 叙事模式识别
    # ================================================================
    print("-" * 70)
    print("  ④ 叙事模式识别 (Narrative Pattern)")
    print("-" * 70)

    pattern_result = inference.infer_narrative_patterns()
    print(f"\n  识别到的叙事模式:")
    print(f"  置信度: {pattern_result.confidence:.2f}")
    for c in pattern_result.conclusions:
        print(f"    • {c}")
    print()

    # ================================================================
    # Step 5: 因果链追踪
    # ================================================================
    print("-" * 70)
    print("  ⑤ 因果链追踪 (Causal Chain)")
    print("-" * 70)

    # 从中间镜头追踪因果链
    shot_nodes = graph_query.get_node_list_by_type(
        __import__("src.graph.schema", fromlist=["GraphNodeType"]).GraphNodeType.SHOT
    )
    if len(shot_nodes) >= 3:
        mid_shot = shot_nodes[len(shot_nodes) // 2]
        causal_result = inference.trace_causal_chain(mid_shot.id, max_depth=4)
        print(f"\n  起点: {mid_shot.label} ({mid_shot.id})")
        print(f"  置信度: {causal_result.confidence:.2f}")
        print(f"  结论:")
        for c in causal_result.conclusions:
            print(f"    • {c}")
    print()

    # ================================================================
    # Step 6: 理论概念映射
    # ================================================================
    print("-" * 70)
    print("  ⑥ 理论概念映射 (Theory Mapping)")
    print("-" * 70)

    theory_result = inference.map_to_theory("这部电影的叙事结构分析")
    print(f"\n  查询: 这部电影的叙事结构分析")
    print(f"  置信度: {theory_result.confidence:.2f}")
    print(f"  结论:")
    for c in theory_result.conclusions:
        print(f"    • {c}")
    print()

    # ================================================================
    # Step 7: 综合推理
    # ================================================================
    print("-" * 70)
    print("  ⑦ 综合推理 (Comprehensive Analysis)")
    print("-" * 70)

    comprehensive = inference.comprehensive_analysis(
        "全面分析这部电影的叙事结构、音画关系和理论意义"
    )
    print(f"\n  置信度: {comprehensive.confidence:.2f}")
    print(f"  发现数: {len(comprehensive.findings)}")
    print(f"  图谱路径: {len(comprehensive.graph_paths)}")
    print(f"\n  综合结论:")
    for c in comprehensive.conclusions:
        print(f"    • {c}")
    print()

    # ================================================================
    # 导出结果
    # ================================================================
    os.makedirs(output_dir, exist_ok=True)

    export_data = {
        "qa_results": [a.to_dict() for a in [
            qa_system.ask(q) for q in test_questions
        ]],
        "multi_hop": multi_hop_result.to_dict(),
        "patterns": pattern_result.to_dict(),
        "theory": theory_result.to_dict(),
        "comprehensive": comprehensive.to_dict(),
    }

    json_path = os.path.join(output_dir, "phase4_reasoning_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 推理结果导出: {json_path}")

    # ================================================================
    # 总结
    # ================================================================
    print("-" * 70)
    print("  Phase 4 集成验证总结")
    print("-" * 70)
    print(f"""
  ✓ 图谱+RAG 融合问答    支持 5 种问答类型（事实/关系/因果/主题/比较）
  ✓ 多跳推理            最多 3 跳遍历，发现隐含关联
  ✓ 叙事模式识别        对位链/理论映射/镜头节奏/中心性枢纽
  ✓ 因果链追踪          时间链/对位-理论链/显式因果链
  ✓ 理论概念映射        叙事弧线/音画对位/理论映射/RAG 支持
  ✓ 综合推理            4 类推理联合执行
  ✓ 结果导出           JSON 结构化输出
""")

    return export_data


def _build_rag_documents(kg, film, cpi_results):
    """从图谱和 CPI 结果构建 RAG 知识库文档"""
    from src.ai.rag import KnowledgeDoc
    from src.graph.schema import GraphNodeType

    docs = []

    # 电影概述文档
    docs.append(KnowledgeDoc(
        doc_id="film_overview",
        title=f"电影概述：{film.title}",
        content=(
            f"《{film.title}》是一部时长 {film.duration:.1f} 秒的影片，"
            f"共包含 {len(film.shots)} 个镜头和 {len(film.scenes)} 个场景。"
            f"导演：{film.director}。"
            f"影片通过 {len(cpi_results)} 个镜头的音画对位分析，"
            f"呈现出丰富的叙事层次和情感变化。"
        ),
        source=film.title,
        tags=["电影概述", film.title, film.director],
        metadata={"film_id": film.film_id},
    ))

    # 镜头/场景详情文档
    for shot in film.shots:
        shot_nodes = kg.query(
            node_type=GraphNodeType.SHOT.value,
            properties={"shot_id": shot.shot_id}
        )
        if shot_nodes:
            sn = shot_nodes[0]
            docs.append(KnowledgeDoc(
                doc_id=f"shot_{shot.shot_id}",
                title=f"镜头 {shot.shot_id}",
                content=(
                    f"镜头 {shot.shot_id}：时长 {shot.duration:.1f} 秒，"
                    f"起始时间 {shot.start_time:.1f}s，结束时间 {shot.end_time:.1f}s。"
                    f"属性：{json.dumps(sn.properties, ensure_ascii=False)}"
                ),
                source=film.title,
                tags=[shot.shot_id, "镜头"],
                metadata={"shot_id": shot.shot_id},
            ))

    # CPI 分析文档
    for cr in cpi_results:
        cpi = cr.cpi_result
        shot_id = cr.shot_id
        docs.append(KnowledgeDoc(
            doc_id=f"cpi_{shot_id}",
            title=f"音画分析：镜头 {shot_id}",
            content=(
                f"镜头 {shot_id} 的音画对位分析："
                f"CPI={cpi.get('CPI', 0):.3f}，"
                f"关系类型为「{cpi.get('relation', 'Unknown')}」。"
                f"情感极性反转 S_emo={cpi.get('S_emo', 0):.3f}，"
                f"语义分歧 S_sem={cpi.get('S_sem', 0):.3f}，"
                f"节奏不匹配 S_rhy={cpi.get('S_rhy', 0):.3f}。"
                f"视觉锚点：{cpi.get('visual_top_anchor', 'N/A')}，"
                f"音频锚点：{cpi.get('audio_top_anchor', 'N/A')}。"
            ),
            source=film.title,
            tags=[shot_id, "音画分析", cpi.get("relation", "")],
            metadata={"shot_id": shot_id, "CPI": cpi.get("CPI", 0)},
        ))

    # NKO 文档
    nko_nodes = kg.query(node_type=GraphNodeType.NKO.value)
    for nko in nko_nodes:
        docs.append(KnowledgeDoc(
            doc_id=f"nko_{nko.id}",
            title=nko.label,
            content=(
                f"叙事知识对象（NKO）：{nko.label}。"
                f"分析类型：{nko.properties.get('analysis_type', '')}。"
                f"置信度：{nko.properties.get('confidence', 0):.2f}。"
                f"结论：{nko.properties.get('conclusion', '')}。"
            ),
            source=film.title,
            tags=["NKO", nko.properties.get("analysis_type", "")],
            metadata={"nko_id": nko.id},
        ))

    # 理论概念文档
    theory_nodes = kg.query(node_type=GraphNodeType.THEORY_CONCEPT.value)
    for tn in theory_nodes:
        docs.append(KnowledgeDoc(
            doc_id=f"theory_{tn.id}",
            title=f"理论概念：{tn.label}",
            content=(
                f"叙事理论概念「{tn.label}」，"
                f"在影片的叙事分析中被引用。"
                f"该概念与其他 NKO 共同构成影片的理论分析框架。"
            ),
            source="叙事理论",
            tags=["理论概念", tn.label],
            metadata={"concept": tn.label},
        ))

    return docs


def main():
    parser = argparse.ArgumentParser(description="Phase 4 — 叙事推理与问答")
    parser.add_argument(
        "--scenes", nargs="+",
        default=["happy", "sad", "violent", "peaceful", "scary", "exciting"],
        help="场景列表"
    )
    parser.add_argument("--frames-per-scene", type=int, default=5, help="每场景帧数")
    parser.add_argument("--output", default="output", help="输出目录")
    args = parser.parse_args()

    run_phase4(
        scenes=args.scenes,
        frames_per_scene=args.frames_per_scene,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
