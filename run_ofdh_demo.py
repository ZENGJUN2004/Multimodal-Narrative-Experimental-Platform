"""
OpenFilmDH 概念本体架构 — 完整演示脚本
================================================
演示四层架构 + 三大原创概念的完整运行流程：

  L1 概念本体  →  L2 数据概念  →  L3 AI概念  →  L4 基础设施
       ↓                                           ↓
            Narrative Computing Engine (G-010)
                     ↓        ↓        ↓
               NKO(G-008)  KPL(G-004)  Theory Mapping(G-009)

运行方式：
  python run_ofdh_demo.py
"""

import os
import sys
import json

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ontology import GLOSSARY, CONCEPT_GRAPH, ConceptLayer, get_concept_by_id, get_related_concepts
from src.domain.models import FilmObject, Shot, Scene, Character, Dialogue, Event
from src.narrative_computing import NarrativeComputingEngine
from src.integration.cpi_bridge import CPIBridge, create_simulated_cpi_result


def print_header(title: str, char="=", width=70):
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_section(title: str):
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")


# ============================================================
# 1. L1 概念本体展示
# ============================================================

def demo_l1_ontology():
    print_header("L1 概念本体 (Conceptual Ontology) — Single Source of Truth")

    summary = GLOSSARY.summary()
    print(f"\n  术语总数: {summary['total']}")
    print(f"  按层级分布:")
    for layer, count in summary["by_layer"].items():
        layer_name = {
            "L1": "核心理论概念", "L2": "数据概念",
            "L3": "AI概念", "L4": "基础设施概念",
        }.get(layer, layer)
        print(f"    {layer} {layer_name}: {count} 个")
    print(f"  按状态分布: {summary['by_status']}")

    # 展示三大原创术语
    print_section("三大原创术语 (Original Concepts)")
    for term_id in ["G-008", "G-009", "G-010"]:
        term = get_concept_by_id(term_id)
        if term:
            print(f"\n  [{term.term_id}] {term.en_name} ({term.zh_name})")
            if term.abbreviation:
                print(f"  缩写: {term.abbreviation}")
            print(f"  定义: {term.definition[:80]}...")
            print(f"  状态: {term.status.value}")

    # 展示概念关系图
    print_section("概念关系图 (Concept Graph)")
    relations = get_related_concepts("G-010")
    print(f"\n  [{relations['term']['id']}] {relations['term']['name']} 的关联:")
    for rel in relations["outgoing"]:
        print(f"    → {rel['relation']:12s} → {rel['target_name']}")

    # 验证一致性
    issues = CONCEPT_GRAPH.validate_consistency()
    if issues:
        print(f"\n  ⚠ 一致性问题: {issues}")
    else:
        print(f"\n  ✓ 概念图一致性验证通过（无悬空引用）")


# ============================================================
# 2. L2 数据概念展示 — 创建电影对象
# ============================================================

def create_sample_film() -> FilmObject:
    """创建示例电影对象"""
    film = FilmObject(
        film_id="FILM-001",
        title="示例电影：光影之间",
        director="张三",
        year=2024,
        duration=3600.0,
        genre=["剧情", "悬疑"],
    )

    # 创建镜头
    shot1 = Shot(shot_id="S-001", start_time=0.0, end_time=5.5, frame_count=132)
    shot2 = Shot(shot_id="S-002", start_time=5.5, end_time=12.0, frame_count=156)
    shot3 = Shot(shot_id="S-003", start_time=12.0, end_time=18.0, frame_count=144)

    # 创建场景
    scene1 = Scene(
        scene_id="SC-001",
        shots=[shot1, shot2],
        location="室内·客厅",
        time_of_day="夜景",
        characters=["C-001", "C-002"],
    )
    scene2 = Scene(
        scene_id="SC-002",
        shots=[shot3],
        location="室外·街道",
        time_of_day="夜景",
        characters=["C-001"],
    )

    # 创建人物
    char1 = Character(
        character_id="C-001",
        name="李明",
        role="主角",
        description="一位陷入困境的侦探",
        appearances=["SC-001", "SC-002"],
    )
    char2 = Character(
        character_id="C-002",
        name="王芳",
        role="配角",
        description="神秘的邻居",
        appearances=["SC-001"],
    )

    # 创建对白
    dial1 = Dialogue(
        dialogue_id="D-001",
        speaker_id="C-001",
        text="这件事不像表面那么简单。",
        start_time=2.0,
        end_time=4.5,
        emotion="suspicious",
    )
    dial2 = Dialogue(
        dialogue_id="D-002",
        speaker_id="C-002",
        text="你什么意思？",
        start_time=7.0,
        end_time=8.0,
        emotion="nervous",
    )

    # 添加到电影
    film.shots = [shot1, shot2, shot3]
    film.scenes = [scene1, scene2]
    film.characters = [char1, char2]
    film.dialogues = [dial1, dial2]

    return film


def demo_l2_domain(film: FilmObject):
    print_header("L2 数据概念 (Domain Models) — 电影对象构建")

    print(f"\n  电影: {film.title}")
    print(f"  导演: {film.director} ({film.year})")
    print(f"  时长: {film.duration}s")
    print(f"  镜头数: {len(film.shots)}")
    print(f"  场景数: {len(film.scenes)}")
    print(f"  人物数: {len(film.characters)}")
    print(f"  对白数: {len(film.dialogues)}")

    print_section("本体追溯验证")
    for model_name, model in [
        ("FilmObject", film),
        ("Shot", film.shots[0]),
        ("Scene", film.scenes[0]),
        ("Character", film.characters[0]),
        ("Dialogue", film.dialogues[0]),
    ]:
        term = model.term
        print(f"  {model_name:15s} → ONTOLOGY_ID={model.ONTOLOGY_ID} → {model.term_name}")

    # 序列化测试
    print_section("序列化/反序列化测试")
    film_dict = film.to_dict()
    film_restored = FilmObject.from_dict(film_dict)
    assert film_restored.title == film.title
    assert len(film_restored.shots) == len(film.shots)
    print(f"  ✓ 往返序列化成功 (title={film_restored.title}, shots={len(film_restored.shots)})")


# ============================================================
# 3. Narrative Computing Engine — 完整分析流程
# ============================================================

def demo_narrative_computing(film: FilmObject):
    print_header("G-010 Narrative Computing Engine — 叙事计算引擎")

    engine = NarrativeComputingEngine()
    print(f"\n  引擎概念: {get_concept_by_id('G-010').zh_name}")
    print(f"  引擎定义: {get_concept_by_id('G-010').definition[:60]}...")

    # 运行完整分析
    nkos = engine.analyze_film(film)

    print_section("G-008 NKO 产出 (Narrative Knowledge Objects)")
    for i, nko in enumerate(nkos):
        print(f"\n  NKO #{i+1}: {nko.nko_id}")
        print(f"    标题: {nko.title}")
        print(f"    类型: {nko.analysis_type}")
        print(f"    结论: {nko.conclusion[:60]}...")
        print(f"    证据数: {len(nko.evidence_chain)}")
        print(f"    理论映射数: {len(nko.theory_mappings)}")
        print(f"    置信度: {nko.confidence:.2f}")
        print(f"    标签: {nko.tags}")

    return engine, nkos


# ============================================================
# 4. CPI 集成 — 音画对位分析
# ============================================================

def demo_cpi_integration(engine: NarrativeComputingEngine, film: FilmObject):
    print_header("CPI 集成 — 音画对位分析 → NKO")

    bridge = CPIBridge(engine)

    # 模拟三个镜头的CPI分析
    shots_analysis = [
        {"shot_id": "S-001", "relation_type": "Parallelism"},
        {"shot_id": "S-002", "relation_type": "Complementarity"},
        {"shot_id": "S-003", "relation_type": "Counterpoint"},
    ]

    cpi_nkos = []
    for shot in shots_analysis:
        print(f"\n  分析镜头 {shot['shot_id']} (预期: {shot['relation_type']})...")
        nko = bridge.analyze_and_produce_nko(
            film_id=film.film_id,
            shot_id=shot["shot_id"],
            relation_type=shot["relation_type"],
        )
        cpi_nkos.append(nko)
        print(f"    NKO: {nko.nko_id}")
        print(f"    CPI结论: {nko.conclusion[:70]}...")
        print(f"    证据数: {len(nko.evidence_chain)}")
        print(f"    理论映射数: {len(nko.theory_mappings)}")
        print(f"    置信度: {nko.confidence:.2f}")

    return cpi_nkos


# ============================================================
# 5. 知识图谱构建与查询
# ============================================================

def demo_knowledge_graph(engine: NarrativeComputingEngine):
    print_header("A-003 Knowledge Graph — 知识图谱构建")

    kg = engine.build_knowledge_graph()
    print(f"\n  节点数: {kg.node_count}")
    print(f"  边数: {kg.edge_count}")

    # 展示节点类型分布
    nodes = kg.to_dict().get("nodes", [])
    type_counts = {}
    for node in nodes:
        nt = node.get("node_type", "unknown")
        type_counts[nt] = type_counts.get(nt, 0) + 1
    print(f"  节点类型分布: {type_counts}")

    # RAG 查询
    print_section("A-006 RAG 查询演示")
    query = "音画对位反讽"
    results = engine.query_knowledge(query)
    print(f"  查询: '{query}'")
    print(f"  检索到 {len(results)} 条相关知识:")
    for r in results[:3]:
        print(f"    - [{r.get('id', '')[:12]}] {r.get('content', '')[:50]}... (score={r.get('score', 0):.3f})")


# ============================================================
# 6. KPL 生命周期展示
# ============================================================

def demo_kpl(engine: NarrativeComputingEngine):
    print_header("G-004 KPL — 知识生产生命周期")

    progress = engine.kpl.get_progress()
    print(f"\n  生命周期ID: {progress['lifecycle_id']}")
    print(f"  当前阶段: {progress['current_stage_name'] or '已完成'}")
    print(f"  进度: {progress['progress_pct']}%")
    print(f"  完成循环数: {progress['completed_cycles']}")

    print_section("七阶段执行状态")
    for stage_id, stage_info in progress["stage_details"].items():
        status_icon = {
            "completed": "✓",
            "running": "→",
            "pending": "○",
            "failed": "✗",
        }.get(stage_info["status"], "?")
        print(f"  {status_icon} {stage_info['name']:12s} [{stage_info['status']}]")


# ============================================================
# 7. 报告生成
# ============================================================

def demo_report_generation(engine: NarrativeComputingEngine):
    print_header("报告生成 (RAG + Knowledge Graph)")

    query = "这部电影的音画关系特征是什么？"
    print(f"\n  查询: {query}")
    report = engine.generate_report(query)
    print(f"\n  生成报告:")
    print(f"  {'─' * 60}")
    for line in report.split("\n")[:15]:
        print(f"  {line}")
    print(f"  {'─' * 60}")


# ============================================================
# 8. 引擎状态与导出
# ============================================================

def demo_export(engine: NarrativeComputingEngine):
    print_header("引擎状态与数据导出")

    status = engine.get_status()
    print(f"\n  引擎状态:")
    print(f"    概念: {status['concept_name']}")
    print(f"    分析次数: {status['analysis_count']}")
    print(f"    NKO总数: {status['nko_count']}")
    print(f"    知识图谱节点: {status['kg_nodes']}")
    print(f"    知识图谱边: {status['kg_edges']}")
    print(f"    KPL进度: {status['kpl_progress']['progress_pct']}%")

    # 导出全部数据
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "ofdh_demo_output.json")

    export_data = engine.export_all()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    print(f"\n  ✓ 全部数据已导出到: {output_path}")
    print(f"    文件大小: {os.path.getsize(output_path)} bytes")


# ============================================================
# 主流程
# ============================================================

def main():
    print_header("OpenFilmDH 概念本体架构 — 完整演示", "=", 70)
    print("""
  四层架构：
    L1 核心理论概念  →  L2 数据概念  →  L3 AI概念  →  L4 基础设施

  三大原创概念：
    G-008  NKO (Narrative Knowledge Object)  — 叙事知识对象
    G-009  Theory Mapping                     — 理论映射
    G-010  Narrative Computing                — 叙事计算

  建模方法：DDD + Ontology + Knowledge Graph 三位一体
    """)

    # 1. L1 概念本体
    demo_l1_ontology()

    # 2. L2 数据概念
    film = create_sample_film()
    demo_l2_domain(film)

    # 3. Narrative Computing Engine
    engine, nkos = demo_narrative_computing(film)

    # 4. CPI 集成
    demo_cpi_integration(engine, film)

    # 5. 知识图谱
    demo_knowledge_graph(engine)

    # 6. KPL 生命周期
    demo_kpl(engine)

    # 7. 报告生成
    demo_report_generation(engine)

    # 8. 导出
    demo_export(engine)

    print_header("演示完成！", "=", 70)
    print("""
  总结：
    ✓ L1 概念本体: 38 个术语，4 层架构，3 大原创概念
    ✓ L2 数据概念: 10 个领域模型，可序列化/反序列化，本体可追溯
    ✓ L3 AI概念: Agent, KnowledgeGraph, TheoryMapper, RAG, Reasoning
    ✓ L4 基础设施: Plugin, Workflow, Service, Repository, Dataset
    ✓ G-010 Narrative Computing Engine: 完整 KPL 七阶段运行
    ✓ G-008 NKO: 可引用、可计算、可共享的知识对象
    ✓ G-009 Theory Mapping: 数据→理论自动映射
    ✓ CPI 集成: 现有音画对位算法已接入架构
    """)


if __name__ == "__main__":
    main()
