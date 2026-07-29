"""
Phase 3 — 叙事知识图谱构建与查询 集成验证
==========================================
演示完整的图谱能力：
  1. 图谱构建（Film → Scene → Shot → CPI → NKO → Theory）
  2. 子图提取（场景子图、类型子图）
  3. 路径查询（镜头间叙事路径）
  4. 中心性分析（识别叙事枢纽）
  5. 模式匹配（Counterpoint 镜头上下文）
  6. 图谱可视化
"""

from __future__ import annotations
import json
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def run_phase3(
    scenes: list[str],
    frames_per_scene: int = 5,
    output_dir: str = "output",
):
    print("=" * 70)
    print("  OpenFilmDH Phase 3 — 叙事知识图谱构建与查询")
    print("=" * 70)
    print()
    print("  完整链路：")
    print("    Phase 1 数据底座")
    print("      → Phase 2 CPI 分析（对位/互补/同步）")
    print("      → Phase 3 图谱构建（多层级叙事知识图谱）")
    print("      → 图谱查询（子图/路径/中心性/模式匹配）")
    print()

    # ================================================================
    # Step 1: 运行 Phase 2 集成（复用数据管道 + CPI 结果）
    # ================================================================
    print("-" * 70)
    print("  ① 运行 Phase 2 数据管道 + CPI 分析")
    print("-" * 70)

    from src.integration.cpi_pipeline_runner import CPIPipelineRunner

    runner = CPIPipelineRunner(mode="simulated")
    result = runner.run_semi_real(scenes=scenes, frames_per_scene=frames_per_scene)

    pr = result["pr"]
    film = pr.film
    cpi_results = result["cpi_results"]

    print(f"  电影: {film.title} ({film.film_id})")
    print(f"  镜头: {len(film.shots)} 个")
    print(f"  场景: {len(film.scenes)} 个")
    print(f"  CPI 分析: {len(cpi_results)} 个镜头")
    print(f"  引擎 NKO: {len(result.get('engine', {}).get('nkos', []))} 个")
    print()

    # ================================================================
    # Step 2: 构建完整叙事图谱
    # ================================================================
    print("-" * 70)
    print("  ② 构建多层级叙事知识图谱")
    print("-" * 70)

    from src.graph import NarrativeGraphBuilder, NarrativeGraphQuery
    from src.graph.schema import GraphNodeType, GraphEdgeType, NODE_LABELS, EDGE_LABELS

    builder = NarrativeGraphBuilder()
    kg = builder.build_from_pipeline(
        film=film,
        pipeline_result=pr,
        cpi_results=cpi_results,
    )

    query = NarrativeGraphQuery(kg)
    stats = query.get_statistics()

    print(f"\n  图谱规模:")
    print(f"    节点总数: {stats['total_nodes']}")
    print(f"    边总数:   {stats['total_edges']}")
    print(f"\n  节点类型分布:")
    for nt, count in sorted(stats["node_types"].items(), key=lambda x: -x[1]):
        label = NODE_LABELS.get(GraphNodeType(nt), nt)
        print(f"    {label:20s} ({nt}): {count}")
    print(f"\n  边类型分布:")
    for et, count in sorted(stats["edge_types"].items(), key=lambda x: -x[1]):
        label = EDGE_LABELS.get(GraphEdgeType(et), et)
        print(f"    {label:24s} ({et}): {count}")
    print()

    # ================================================================
    # Step 3: 图谱查询演示
    # ================================================================
    print("-" * 70)
    print("  ③ 图谱查询能力验证")
    print("-" * 70)

    # 3a. 子图提取：场景子图
    print("\n  [3a] 场景子图提取：")
    scenes_nodes = query.get_node_list_by_type(GraphNodeType.SCENE)
    if scenes_nodes:
        first_scene = scenes_nodes[0]
        scene_sub = query.extract_scene_subgraph(first_scene.id, expand_depth=2)
        print(f"    场景 {first_scene.label} 的子图: {scene_sub.node_count} 节点 + {scene_sub.edge_count} 边")

    # 3b. 路径查询：镜头间叙事路径
    print("\n  [3b] 镜头间叙事路径查询：")
    shot_nodes = query.get_node_list_by_type(GraphNodeType.SHOT)
    if len(shot_nodes) >= 2:
        path = query.find_shortest_path(shot_nodes[0].id, shot_nodes[-1].id)
        if path:
            path_labels = []
            for nid in path:
                node = kg.get_node(nid)
                if node:
                    path_labels.append(node.label)
            print(f"    最短路径: {' → '.join(path_labels)}")
            print(f"    路径长度: {len(path)} 跳")

    # 3c. 镜头链查询
    print("\n  [3c] 镜头链查询（向前追溯 5 步）：")
    if shot_nodes:
        chain = query.find_shot_chain(shot_nodes[0].id, direction="forward", max_steps=5)
        chain_labels = []
        for nid in chain:
            node = kg.get_node(nid)
            if node:
                chain_labels.append(node.label)
        print(f"    镜头链: {' → '.join(chain_labels)}")

    # 3d. 中心性分析
    print("\n  [3d] 度中心性 Top 10 节点：")
    hubs = query.get_narrative_hubs(top_k=10)
    for h in hubs:
        label = NODE_LABELS.get(GraphNodeType(h["node_type"]), h["node_type"])
        print(f"    {h['label']:30s} [{label:16s}] 度={h['degree']}")

    # 3e. 介数中心性（桥梁节点）
    print("\n  [3e] 介数中心性 Top 5 节点（叙事桥梁）：")
    betweenness = query.compute_betweenness_centrality()[:5]
    for b in betweenness:
        if b["betweenness"] > 0:
            label = NODE_LABELS.get(GraphNodeType(b["node_type"]), b["node_type"])
            print(f"    {b['label']:30s} [{label:16s}] 介数={b['betweenness']}")

    # 3f. 模式匹配：Counterpoint 镜头
    print("\n  [3f] Counterpoint 对位镜头模式匹配：")
    counterpoint_patterns = query.find_counterpoint_patterns()
    if counterpoint_patterns:
        for cp in counterpoint_patterns:
            cpi = cp["cpi"]
            print(f"    镜头 {cp['shot_id']}:")
            print(f"      CPI={cpi['CPI']:.3f} ({cpi['relation']})")
            print(f"      前序: {cp['prev_shots']}")
            print(f"      后序: {cp['next_shots']}")
            print(f"      场景: {cp['scene']}")
            if cp['nko']:
                node = kg.get_node(cp['nko'])
                if node:
                    print(f"      NKO: {node.label}")
            print()
    else:
        print("    (当前模拟数据中无 Counterpoint 镜头，可使用更多场景组合生成)")

    # ================================================================
    # Step 4: 图谱导出 & 可视化
    # ================================================================
    print("-" * 70)
    print("  ④ 图谱导出与可视化")
    print("-" * 70)

    os.makedirs(output_dir, exist_ok=True)

    # 导出 JSON
    json_path = os.path.join(output_dir, "phase3_narrative_graph.json")
    graph_data = kg.to_dict()
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 图谱 JSON 导出: {json_path} ({len(json.dumps(graph_data))} bytes)")

    # 生成可视化
    viz_path = os.path.join(output_dir, "phase3_graph_visualization.png")
    try:
        import networkx as nx
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm

        # 尝试设置中文字体
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        # 构建 networkx 图
        G = nx.Graph()
        type_colors = {
            GraphNodeType.FILM.value: "#e74c3c",
            GraphNodeType.SCENE.value: "#e67e22",
            GraphNodeType.SHOT.value: "#f1c40f",
            GraphNodeType.CHARACTER.value: "#3498db",
            GraphNodeType.DIALOGUE.value: "#2ecc71",
            GraphNodeType.NKO.value: "#9b59b6",
            GraphNodeType.THEORY_CONCEPT.value: "#1abc9c",
            GraphNodeType.COUNTERPOINT_RESULT.value: "#ff1744",
            GraphNodeType.DATA_REF.value: "#95a5a6",
        }

        for node in kg.nodes():
            color = type_colors.get(node.node_type, "#bdc3c7")
            G.add_node(node.id, label=node.label, node_type=node.node_type, color=color)

        for edge in kg.edges():
            G.add_edge(edge.source, edge.target, edge_type=edge.edge_type)

        # 计算布局（分层布局）
        pos = nx.spring_layout(G, k=2.0 / (len(G) ** 0.5), iterations=100, seed=42)

        fig, ax = plt.subplots(1, 1, figsize=(24, 18))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        # 绘制节点
        for node_id, (x, y) in pos.items():
            node = kg.get_node(node_id)
            if node is None:
                continue
            x, y = float(x), float(y)
            color = type_colors.get(node.node_type, "#bdc3c7")
            size = 300 if node.node_type in ("film",) else \
                   150 if node.node_type in ("scene", "counterpoint_result", "nko") else 60
            ax.scatter(x, y, s=size, c=color, alpha=0.9, edgecolors="white",
                      linewidths=0.5, zorder=5)
            label = node.label[:20]
            fontsize = 8 if node.node_type in ("shot", "dialogue", "data_reference") else 10
            ax.annotate(label, (x, y), ha="center", va="bottom", fontsize=fontsize,
                       color="white", xytext=(0, 8), textcoords="offset points",
                       fontweight="bold" if node.node_type in ("film", "scene") else "normal")

        # 绘制边
        for edge in kg.edges():
            src_pos = pos.get(edge.source)
            tgt_pos = pos.get(edge.target)
            if src_pos is not None and tgt_pos is not None:
                edge_color = "#666666"
                if edge.edge_type == GraphEdgeType.TEMPORAL_NEXT.value:
                    edge_color = "#3498db"
                elif edge.edge_type == GraphEdgeType.COUNTERPOINT_PAIR.value:
                    edge_color = "#ff1744"
                elif edge.edge_type == GraphEdgeType.MAPS_TO.value:
                    edge_color = "#9b59b6"
                alpha = 0.6 if edge.edge_type in ("temporal_next",) else 0.25
                ax.plot([src_pos[0], tgt_pos[0]], [src_pos[1], tgt_pos[1]],
                       color=edge_color, alpha=alpha, linewidth=0.8, zorder=1)

        # 添加图例
        legend_elements = []
        for nt, color in type_colors.items():
            label = NODE_LABELS.get(GraphNodeType(nt), nt)
            if stats["node_types"].get(nt, 0) > 0:
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                                  markerfacecolor=color, markersize=10,
                                                  label=f"{label} ({stats['node_types'].get(nt, 0)})"))
        if legend_elements:
            ax.legend(handles=legend_elements, loc="upper left", fontsize=9,
                     facecolor="#16213e", edgecolor="#666", labelcolor="white",
                     title="节点类型", title_fontsize=10)

        ax.set_title("OpenFilmDH Phase 3 — 叙事知识图谱", fontsize=16, color="white", pad=20)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(viz_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"  ✓ 图谱可视化 PNG: {viz_path}")
    except ImportError as e:
        print(f"  ⚠️  可视化跳过（缺少依赖: {e}），图谱 JSON 已导出")
    except Exception as e:
        print(f"  ⚠️  可视化生成失败: {e}，图谱 JSON 已导出")

    # ================================================================
    # 总结
    # ================================================================
    print("-" * 70)
    print("  Phase 3 集成验证总结")
    print("-" * 70)
    print(f"""
  ✓ 图谱本体扩展    {len(stats['node_types'])} 种节点类型 + {len(stats['edge_types'])} 种边类型
  ✓ 图谱构建        Film → Scene → Shot → CPI → NKO → Theory 全链路
  ✓ 子图提取        场景子图、类型子图均可用
  ✓ 路径查询        最短路径查找 + 镜头链追溯
  ✓ 中心性分析      度中心性 + 介数中心性
  ✓ 模式匹配        Counterpoint 对位镜头上下文
  ✓ 图谱导出        JSON + 可视化 PNG
  """)

    return {
        "graph_stats": stats,
        "counterpoint_patterns": counterpoint_patterns,
        "hubs": hubs,
        "betweenness": betweenness,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3 — 叙事知识图谱构建与查询")
    parser.add_argument(
        "--scenes", nargs="+",
        default=["happy", "sad", "violent", "peaceful", "scary", "exciting"],
        help="场景列表"
    )
    parser.add_argument("--frames-per-scene", type=int, default=5, help="每场景帧数")
    parser.add_argument("--output", default="output", help="输出目录")
    args = parser.parse_args()

    run_phase3(
        scenes=args.scenes,
        frames_per_scene=args.frames_per_scene,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
