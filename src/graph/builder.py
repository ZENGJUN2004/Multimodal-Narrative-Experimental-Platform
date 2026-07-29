"""
叙事图谱构建器 (Narrative Graph Builder)
========================================
从 FilmObject + PipelineResult + CPI 结果构建完整的多层级叙事知识图谱。

图谱层级结构：
  Film (D-001)
    └── Scene (D-003)
          ├── Shot (D-002) ── counterpoint_result (Phase 2 CPI)
          │                    ├── references → data_reference
          │                    └── maps_to → theory_concept
          ├── Character (D-005)
          └── Dialogue (D-006)

附加叙事语义边：
  - temporal_next: 镜头/场景间的时间顺序
  - counterpoint_pair: 对位镜头与 NKO 的关联
  - emotional_trajectory: 情感轨迹
"""

from __future__ import annotations
from typing import Any, Optional

from src.ai.knowledge_graph import KnowledgeGraph, KGNode, KGEdge
from src.domain.models import FilmObject, Shot, Scene, Character, Dialogue
from src.data_pipeline.pipeline import PipelineResult
from .schema import GraphNodeType, GraphEdgeType, NODE_LABELS, EDGE_LABELS


class NarrativeGraphBuilder:
    """
    叙事图谱构建器

    用法：
        builder = NarrativeGraphBuilder()
        kg = builder.build_from_pipeline(
            film=pr.film,
            pipeline_result=pr,
            cpi_results=cpi_results,
        )
    """

    def __init__(self):
        self.kg = KnowledgeGraph()
        self._node_cache: dict[str, str] = {}

    # ================================================================
    # 节点生成工具
    # ================================================================

    def _add_node(
        self,
        node_id: str,
        node_type: GraphNodeType,
        label: Optional[str] = None,
        properties: Optional[dict[str, Any]] = None,
    ) -> KGNode:
        if label is None:
            label = node_id
        props = properties or {}
        props.setdefault("node_type", node_type.value)
        node = KGNode(
            id=node_id,
            label=label,
            node_type=node_type.value,
            properties=props,
        )
        return self.kg.add_node(node)

    def _add_edge(
        self,
        source: str,
        target: str,
        edge_type: GraphEdgeType,
        weight: float = 1.0,
        properties: Optional[dict[str, Any]] = None,
    ) -> Optional[KGEdge]:
        edge = KGEdge(
            source=source,
            target=target,
            edge_type=edge_type.value,
            weight=weight,
            properties=properties or {},
        )
        return self.kg.add_edge(edge)

    # ================================================================
    # 构建入口
    # ================================================================

    def build_from_pipeline(
        self,
        film: FilmObject,
        pipeline_result: Optional[PipelineResult] = None,
        cpi_results: Optional[list] = None,
    ) -> KnowledgeGraph:
        """
        从 PipelineResult 构建完整叙事图谱

        Args:
            film: FilmObject（包含 shots/scenes/characters/dialogues）
            pipeline_result: DataPipeline 产出
            cpi_results: Phase 2 CPI 分析结果列表

        Returns:
            KnowledgeGraph: 构建完成的叙事知识图谱
        """
        self._build_film_node(film)
        self._build_shot_nodes(film)
        self._build_scene_nodes(film)
        self._build_character_nodes(film)
        self._build_dialogue_nodes(film)
        self._build_temporal_edges(film)
        self._film = film
        self._pipeline_result = pipeline_result

        if cpi_results:
            self._build_counterpoint_nodes(cpi_results)

        return self.kg

    # ================================================================
    # L2 数据节点构建
    # ================================================================

    def _build_film_node(self, film: FilmObject) -> KGNode:
        return self._add_node(
            node_id=f"film:{film.film_id}",
            node_type=GraphNodeType.FILM,
            label=film.title,
            properties={
                "film_id": film.film_id,
                "title": film.title,
                "duration": film.duration,
                "shot_count": len(film.shots),
                "scene_count": len(film.scenes),
                "director": film.director,
            },
        )

    def _build_shot_nodes(self, film: FilmObject) -> None:
        for shot in film.shots:
            shot_id = f"shot:{shot.shot_id}"
            self._add_node(
                node_id=shot_id,
                node_type=GraphNodeType.SHOT,
                label=shot.shot_id,
                properties={
                    "shot_id": shot.shot_id,
                    "start_time": shot.start_time,
                    "end_time": shot.end_time,
                    "duration": shot.duration,
                    "frame_count": shot.frame_count,
                },
            )
            # shot → film
            self._add_edge(
                source=shot_id,
                target=f"film:{film.film_id}",
                edge_type=GraphEdgeType.PART_OF,
            )

    def _build_scene_nodes(self, film: FilmObject) -> None:
        for scene in film.scenes:
            scene_id = f"scene:{scene.scene_id}"
            self._add_node(
                node_id=scene_id,
                node_type=GraphNodeType.SCENE,
                label=scene.scene_id,
                properties={
                    "scene_id": scene.scene_id,
                    "location": scene.location,
                    "time_of_day": scene.time_of_day,
                    "shot_count": scene.shot_count,
                    "character_ids": scene.characters,
                },
            )
            # scene → film
            self._add_edge(
                source=scene_id,
                target=f"film:{film.film_id}",
                edge_type=GraphEdgeType.PART_OF,
            )
            # shot → scene
            for shot in scene.shots:
                shot_id = f"shot:{shot.shot_id}"
                if self.kg.get_node(shot_id):
                    self._add_edge(
                        source=shot_id,
                        target=scene_id,
                        edge_type=GraphEdgeType.PART_OF,
                    )

    def _build_character_nodes(self, film: FilmObject) -> None:
        for char in film.characters:
            char_id = f"char:{char.character_id}"
            self._add_node(
                node_id=char_id,
                node_type=GraphNodeType.CHARACTER,
                label=char.name or char.character_id,
                properties={
                    "character_id": char.character_id,
                    "name": char.name,
                    "role": char.role,
                },
            )
            # character → scene (出现关系)
            for scene_id in char.appearances:
                sid = f"scene:{scene_id}"
                if self.kg.get_node(sid):
                    self._add_edge(
                        source=char_id,
                        target=sid,
                        edge_type=GraphEdgeType.APPEARS_IN,
                    )

    def _build_dialogue_nodes(self, film: FilmObject) -> None:
        for dl in film.dialogues:
            dl_id = f"dl:{dl.dialogue_id}"
            self._add_node(
                node_id=dl_id,
                node_type=GraphNodeType.DIALOGUE,
                label=dl.dialogue_id,
                properties={
                    "dialogue_id": dl.dialogue_id,
                    "speaker_id": dl.speaker_id,
                    "text": dl.text[:100],
                    "start_time": dl.start_time,
                    "emotion": dl.emotion,
                },
            )

    # ================================================================
    # 时间/叙事边构建
    # ================================================================

    def _build_temporal_edges(self, film: FilmObject) -> None:
        """构建镜头间/场景间的时间顺序边"""
        # 镜头间 temporal_next
        sorted_shots = sorted(film.shots, key=lambda s: s.start_time)
        for i in range(len(sorted_shots) - 1):
            src = f"shot:{sorted_shots[i].shot_id}"
            tgt = f"shot:{sorted_shots[i + 1].shot_id}"
            self._add_edge(
                source=src,
                target=tgt,
                edge_type=GraphEdgeType.TEMPORAL_NEXT,
                weight=1.0,
                properties={"time_delta": sorted_shots[i + 1].start_time - sorted_shots[i].end_time},
            )

        # 场景间 temporal_next
        sorted_scenes = sorted(film.scenes, key=lambda s: min(
            (shot.start_time for shot in s.shots), default=0
        ))
        for i in range(len(sorted_scenes) - 1):
            src = f"scene:{sorted_scenes[i].scene_id}"
            tgt = f"scene:{sorted_scenes[i + 1].scene_id}"
            self._add_edge(
                source=src,
                target=tgt,
                edge_type=GraphEdgeType.TEMPORAL_NEXT,
            )

    # ================================================================
    # Phase 2 CPI 结果 → 图谱
    # ================================================================

    def _build_counterpoint_nodes(self, cpi_results: list) -> None:
        """将 CPI 分析结果注入图谱"""
        for cr in cpi_results:
            shot_id = cr.shot_id
            cpi_res = cr.cpi_result
            nko = cr.nko

            cp_id = f"cp:{shot_id}"
            self._add_node(
                node_id=cp_id,
                node_type=GraphNodeType.COUNTERPOINT_RESULT,
                label=f"CPI {shot_id}",
                properties={
                    "shot_id": shot_id,
                    "CPI": cpi_res.get("CPI", 0.0),
                    "S_emo": cpi_res.get("S_emo", 0.0),
                    "S_sem": cpi_res.get("S_sem", 0.0),
                    "S_rhy": cpi_res.get("S_rhy", 0.0),
                    "relation": cpi_res.get("relation", "Unknown"),
                },
            )
            # counterpoint → shot
            self._add_edge(
                source=cp_id,
                target=f"shot:{shot_id}",
                edge_type=GraphEdgeType.PART_OF,
            )

            # 视觉/音频锚点关联
            v_anchor = cpi_res.get("visual_top_anchor", "")
            a_anchor = cpi_res.get("audio_top_anchor", "")
            if v_anchor:
                v_id = f"theory:{v_anchor}"
                if not self.kg.get_node(v_id):
                    self._add_node(v_id, GraphNodeType.THEORY_CONCEPT, v_anchor)
                self._add_edge(cp_id, v_id, GraphEdgeType.CPI_ANCHOR_VISUAL)
            if a_anchor:
                a_id = f"theory:{a_anchor}"
                if not self.kg.get_node(a_id):
                    self._add_node(a_id, GraphNodeType.THEORY_CONCEPT, a_anchor)
                self._add_edge(cp_id, a_id, GraphEdgeType.CPI_ANCHOR_AUDIO)

            # 对位关系标记：Counterpoint 镜头连接到 NKO
            if nko is not None:
                nko_id = nko.nko_id
                self._add_node(
                    node_id=nko_id,
                    node_type=GraphNodeType.NKO,
                    label=nko.title,
                    properties={
                        "analysis_type": nko.analysis_type,
                        "confidence": nko.confidence,
                        "conclusion": nko.conclusion[:120],
                    },
                )
                self._add_edge(cp_id, nko_id, GraphEdgeType.COUNTERPOINT_PAIR)

                # NKO → 理论概念（从 NKO 的 theory_mappings）
                for tm in nko.theory_mappings:
                    tc_id = f"theory:{tm.theory_concept}"
                    if not self.kg.get_node(tc_id):
                        self._add_node(
                            tc_id, GraphNodeType.THEORY_CONCEPT, tm.theory_concept
                        )
                    self._add_edge(
                        nko_id, tc_id, GraphEdgeType.MAPS_TO,
                        weight=tm.confidence,
                    )

                # NKO → 数据引用
            for ref in nko.data_references:
                ref_id = f"ref:{ref.ref_type}:{ref.ref_id}"
                if not self.kg.get_node(ref_id):
                    self._add_node(
                        ref_id, GraphNodeType.DATA_REF, ref.ref_label
                    )
                self._add_edge(nko_id, ref_id, GraphEdgeType.REFERENCES)

    # ================================================================
    # Phase 3 动态叙事图谱：高频冲突区 / 情感轨迹 / 节奏演变 / 叙事弧线
    # ================================================================

    def build_dynamic_from_pipeline(
        self,
        pipeline_result=None,
        cpi_results: Optional[list] = None,
        shot_va_coords: Optional[dict[str, dict]] = None,
        shot_motion_scores: Optional[dict[str, float]] = None,
        shot_audio_energy: Optional[dict[str, float]] = None,
    ) -> None:
        """
        从已有管线数据构建 Phase 3 动态叙事图谱。
        必须在 `build_from_pipeline()` 之后调用。
        """
        film = self._film
        if not film:
            return

        # 1) 高频冲突区（从 conflict_zones 逻辑构造 CONFLICT_ZONE 节点）
        self._build_conflict_zones(cpi_results=cpi_results)

        # 2) 逐镜头情感采样
        self._build_emotion_samples(
            film, cpi_results=cpi_results,
            shot_va_coords=shot_va_coords,
        )

        # 3) 节奏演变节点
        self._build_rhythm_evolution(
            film, shot_motion_scores=shot_motion_scores,
            shot_audio_energy=shot_audio_energy,
        )

        # 4) 叙事弧线关键点（基于上面构建的数据再推断一次，但直接写入节点供 query 读取）
        self._build_narrative_arc_points(film)

    # ----------------------------------------------------------------
    # 冲突区节点
    # ----------------------------------------------------------------

    def _build_conflict_zones(self, cpi_results) -> None:
        """构造 CONFLICT_ZONE 节点 + ZONE_CONTAINS / PART_OF_ZONE 边"""
        if not cpi_results:
            return

        # 先计算时间顺序的高 CPI shots
        shot_cpi_pairs = []
        for cr in cpi_results:
            cpi = cr.cpi_result if hasattr(cr, "cpi_result") else cr
            cpi_val = float(cpi.get("CPI", 0.0))
            if cpi_val < 0.65:
                continue
            sid = cr.shot_id if hasattr(cr, "shot_id") else cpi.get("shot_id", "")
            # 查 shot 时间
            shot_node = self.kg.get_node(f"shot:{sid}")
            if not shot_node:
                continue
            start = float(shot_node.properties.get("start_time", 0.0))
            end = float(shot_node.properties.get("end_time", 0.0))
            shot_cpi_pairs.append((sid, cpi, start, end))

        if not shot_cpi_pairs:
            return

        shot_cpi_pairs.sort(key=lambda t: t[2])

        # 合并相邻 <2s 的
        zones: list[list[tuple]] = []
        current = [shot_cpi_pairs[0]]
        for item in shot_cpi_pairs[1:]:
            last_end = current[-1][3]
            cur_start = item[2]
            if (cur_start - last_end) <= 2.0:
                current.append(item)
            else:
                zones.append(current)
                current = [item]
        if current:
            zones.append(current)

        # 写节点 + 边
        for i, z in enumerate(zones):
            zone_id = f"zone:ZONE-{i+1:03d}"
            starts = [t[2] for t in z]
            ends = [t[3] for t in z]
            cpis = [float(t[1].get("CPI", 0.0)) for t in z]
            sids = [t[0] for t in z]

            self._add_node(
                node_id=zone_id,
                node_type=GraphNodeType.CONFLICT_ZONE,
                label=f"冲突区 ZONE-{i+1:03d}",
                properties={
                    "zone_id": f"ZONE-{i+1:03d}",
                    "shot_ids": sids,
                    "start_time": round(min(starts), 4),
                    "end_time": round(max(ends), 4),
                    "duration_seconds": round(max(ends) - min(starts), 4),
                    "cpi_mean": round(float(sum(cpis)) / len(cpis), 4),
                    "cpi_max": round(max(cpis), 4),
                    "cpi_min": round(min(cpis), 4),
                    "shot_count": len(sids),
                },
            )
            self._add_edge(
                f"film:{self._film.film_id}", zone_id,
                GraphEdgeType.CONTAINS,
            )
            for sid in sids:
                self._add_edge(
                    zone_id, f"shot:{sid}",
                    GraphEdgeType.ZONE_CONTAINS,
                )
                self._add_edge(
                    f"shot:{sid}", zone_id,
                    GraphEdgeType.PART_OF_ZONE,
                )

    # ----------------------------------------------------------------
    # 情感采样节点
    # ----------------------------------------------------------------

    def _build_emotion_samples(
        self,
        film: FilmObject,
        cpi_results,
        shot_va_coords: Optional[dict[str, dict]],
    ) -> None:
        """逐 shot 生成 EMOTION_SAMPLE 节点 + 串接边 + 归属边"""
        # 构建 shot id → cpi 映射
        shot_cpi_map: dict[str, dict] = {}
        if cpi_results:
            for cr in cpi_results:
                cpi = cr.cpi_result if hasattr(cr, "cpi_result") else cr
                sid = cr.shot_id if hasattr(cr, "shot_id") else cpi.get("shot_id", "")
                shot_cpi_map[sid] = cpi

        sample_ids: list[str] = []
        for shot in film.shots:
            sid = shot.shot_id
            sample_id = f"emo:{sid}"

            # 优先用显式 VA 坐标
            v_va: Optional[list[float]] = None
            a_va: Optional[list[float]] = None
            if shot_va_coords and sid in shot_va_coords:
                coords = shot_va_coords[sid]
                if "v_va" in coords:
                    v_va = [float(x) for x in coords["v_va"]]
                if "a_va" in coords:
                    a_va = [float(x) for x in coords["a_va"]]

            # 否则从 CPI 锚点回退
            if (v_va is None or a_va is None) and sid in shot_cpi_map:
                from .query import NarrativeGraphQuery
                v_top = shot_cpi_map[sid].get("visual_top_anchor", "")
                a_top = shot_cpi_map[sid].get("audio_top_anchor", "")
                _v, _a = NarrativeGraphQuery._anchor_to_approx_va(v_top, a_top)
                v_va = v_va or _v
                a_va = a_va or _a

            if v_va is None:
                v_va = [0.0, 0.0]
            if a_va is None:
                a_va = [0.0, 0.0]

            divergence = round(
                0.5 * (abs(v_va[0] - a_va[0]) + abs(v_va[1] - a_va[1])),
                4,
            )

            self._add_node(
                node_id=sample_id,
                node_type=GraphNodeType.EMOTION_SAMPLE,
                label=f"情感采样 {sid}",
                properties={
                    "shot_id": sid,
                    "timestamp": round(shot.start_time, 4),
                    "visual_va": [round(float(x), 4) for x in v_va],
                    "audio_va": [round(float(x), 4) for x in a_va],
                    "divergence_va": divergence,
                },
            )
            self._add_edge(
                sample_id, f"shot:{sid}", GraphEdgeType.EMOTION_OF,
            )
            sample_ids.append(sample_id)

        # 串接情感前后边
        for a, b in zip(sample_ids[:-1], sample_ids[1:]):
            self._add_edge(a, b, GraphEdgeType.EMOTION_FOLLOWS)

    # ----------------------------------------------------------------
    # 节奏演变节点
    # ----------------------------------------------------------------

    def _build_rhythm_evolution(
        self,
        film: FilmObject,
        shot_motion_scores: Optional[dict[str, float]],
        shot_audio_energy: Optional[dict[str, float]],
    ) -> None:
        """逐 scene 生成 RHYTHM_EVOLUTION 节点 + FOLLOWS 链"""
        # 如果没有 scenes，则把全片视为一个 scene
        scenes = film.scenes or []
        if not scenes and film.shots:
            scenes = [Scene(scene_id="SC_000", shots=list(film.shots))]

        # 把 shots 映射到每个 scene（若 scene 不含 shots，则从 film.shots 按时间过滤）
        scene_shots_map: dict[str, list[Shot]] = {}
        for sc in scenes:
            sc_shots = sc.shots or []
            if not sc_shots:
                sc_start = min((s.start_time for s in film.shots), default=0.0)
                sc_end = max((s.end_time for s in film.shots), default=0.0)
                sc_shots = [s for s in film.shots
                            if s.start_time >= sc_start and s.end_time <= sc_end]
            scene_shots_map[sc.scene_id] = sc_shots

        rnode_ids: list[str] = []
        for sc in scenes:
            shots = scene_shots_map.get(sc.scene_id, [])
            if not shots:
                continue
            durations = [max(0.001, s.end_time - s.start_time) for s in shots]
            asl = float(sum(durations)) / len(durations)
            motions = [
                float(shot_motion_scores[s.shot_id])
                if shot_motion_scores and s.shot_id in shot_motion_scores
                else 0.5
                for s in shots
            ]
            energies = [
                float(shot_audio_energy[s.shot_id])
                if shot_audio_energy and s.shot_id in shot_audio_energy
                else 0.5
                for s in shots
            ]
            avg_m = float(sum(motions)) / len(motions)
            avg_e = float(sum(energies)) / len(energies)
            if asl < 1.5:
                state = "FastCut"
            elif asl > 6.0:
                state = "LongTake"
            else:
                state = "Balanced"

            start_ts = min(s.start_time for s in shots)
            rn_id = f"rhythm:{sc.scene_id}"
            self._add_node(
                node_id=rn_id,
                node_type=GraphNodeType.RHYTHM_EVOLUTION,
                label=f"节奏 {sc.scene_id}",
                properties={
                    "scene_id": sc.scene_id,
                    "timestamp": round(start_ts, 4),
                    "asl_seconds": round(asl, 4),
                    "avg_motion_score": round(avg_m, 4),
                    "avg_audio_energy": round(avg_e, 4),
                    "rhythm_state": state,
                    "shot_count": len(shots),
                },
            )
            self._add_edge(rn_id, f"scene:{sc.scene_id}", GraphEdgeType.RHYTHM_OF)
            rnode_ids.append(rn_id)

        # 串接节奏 follows 链
        for a, b in zip(rnode_ids[:-1], rnode_ids[1:]):
            self._add_edge(a, b, GraphEdgeType.RHYTHM_FOLLOWS)

    # ----------------------------------------------------------------
    # 叙事弧线关键点
    # ----------------------------------------------------------------

    def _build_narrative_arc_points(self, film: FilmObject) -> None:
        """构造 NARRATIVE_ARC_POINT 节点（五段式），与 scenes 建立覆盖边"""
        scenes = film.scenes or []
        if not scenes and film.shots:
            scenes = [Scene(scene_id="SC_000", shots=list(film.shots))]
        if not scenes:
            return

        # 先查 CONFLICT_ZONE 以确定 climax 位置
        climax_idx = min(len(scenes) - 1, max(2, len(scenes) * 2 // 3))
        zone_nodes = self.kg.query(node_type=GraphNodeType.CONFLICT_ZONE.value)
        if zone_nodes:
            best = 0
            best_start = 1e9
            for i, zn in enumerate(zone_nodes):
                st = float(zn.properties.get("start_time", 1e9))
                if st < best_start:
                    best_start = st
                    best = i
            # 将 climax 设在最晚冲突区附近（取最后一个）
            if zone_nodes:
                last_start = max(float(z.properties.get("start_time", 0)) for z in zone_nodes)
                # 找最接近的 scene
                closest = 0
                dist = 1e9
                for i, sc in enumerate(scenes):
                    sc_ts = min((s.start_time for s in sc.shots), default=0.0) if sc.shots else 0.0
                    if abs(sc_ts - last_start) < dist:
                        dist = abs(sc_ts - last_start)
                        closest = i
                climax_idx = closest
        n = len(scenes)

        boundaries = [
            ("Setup", 0, max(1, n * 1 // 5)),
            ("Rising Action", max(1, n * 1 // 5), max(climax_idx, 2)),
            ("Climax", max(climax_idx, 2), min(n, climax_idx + max(1, n * 1 // 5))),
            ("Falling Action", min(n, climax_idx + max(1, n * 1 // 5)), max(min(n, climax_idx + max(1, n * 1 // 5)) + 1, n * 4 // 5)),
            ("Resolution", max(n * 4 // 5, n - 1), n),
        ]

        arc_ids_ordered: list[str] = []
        for name, s, e in boundaries:
            s = int(max(0, min(n, s)))
            e = int(max(s, min(n, e)))
            if s >= e:
                continue
            sc_slice = scenes[s:e]
            sc_ids = [sc.scene_id for sc in sc_slice]
            sc_times = [
                min((sh.start_time for sh in sc.shots), default=0.0)
                for sc in sc_slice if sc.shots
            ]
            sc_ends = [
                max((sh.end_time for sh in sc.shots), default=0.0)
                for sc in sc_slice if sc.shots
            ]
            start_ts = min(sc_times) if sc_times else 0.0
            end_ts = max(sc_ends) if sc_ends else 0.0
            arc_id = f"arc:{name.replace(' ', '_')}"
            intensity = round(
                1.0 - (s / max(1, n)) + (e - s) / max(1, n) * 0.5,
                4,
            )
            self._add_node(
                node_id=arc_id,
                node_type=GraphNodeType.NARRATIVE_ARC_POINT,
                label=f"叙事弧线 · {name}",
                properties={
                    "arc_name": name,
                    "scene_ids": sc_ids,
                    "start_timestamp": round(start_ts, 4),
                    "end_timestamp": round(end_ts, 4),
                    "intensity_score": intensity,
                    "scene_count": len(sc_ids),
                },
            )
            self._add_edge(
                f"film:{film.film_id}", arc_id,
                GraphEdgeType.ARC_PART_OF_FILM,
            )
            for sc_id in sc_ids:
                self._add_edge(
                    arc_id, f"scene:{sc_id}",
                    GraphEdgeType.ARC_COVERS_SCENE,
                )
            arc_ids_ordered.append(arc_id)

        # 串接 arc follows 链
        for a, b in zip(arc_ids_ordered[:-1], arc_ids_ordered[1:]):
            self._add_edge(a, b, GraphEdgeType.ARC_FOLLOWS)

    # ================================================================
    # 辅助方法
    # ================================================================

    def build_from_engine(
        self,
        engine,
        film: FilmObject,
        cpi_results: Optional[list] = None,
    ) -> KnowledgeGraph:
        """从 NarrativeComputingEngine 构建图谱（包含 engine 内部 NKO）"""
        self.build_from_pipeline(film=film, cpi_results=cpi_results)

        # 注入 engine 产出的 NKO
        for nko in engine.nkos:
            nko_id = nko.nko_id
            self._add_node(
                node_id=nko_id,
                node_type=GraphNodeType.NKO,
                label=nko.title,
                properties={
                    "analysis_type": nko.analysis_type,
                    "confidence": nko.confidence,
                    "conclusion": nko.conclusion[:120],
                },
            )
            # NKO → film
            self._add_edge(nko_id, f"film:{film.film_id}", GraphEdgeType.PART_OF)

            # NKO → 理论概念
            for tm in nko.theory_mappings:
                tc_id = f"theory:{tm.theory_concept}"
                if not self.kg.get_node(tc_id):
                    self._add_node(tc_id, GraphNodeType.THEORY_CONCEPT, tm.theory_concept)
                self._add_edge(nko_id, tc_id, GraphEdgeType.MAPS_TO, weight=tm.confidence)

            # NKO → 数据引用
            for ref in nko.data_references:
                ref_id = f"ref:{ref.ref_type}:{ref.ref_id}"
                if not self.kg.get_node(ref_id):
                    self._add_node(ref_id, GraphNodeType.DATA_REF, ref.ref_label)
                self._add_edge(nko_id, ref_id, GraphEdgeType.REFERENCES)

        return self.kg
