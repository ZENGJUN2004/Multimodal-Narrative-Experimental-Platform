"""
OpenFilmDH Conceptual Glossary v0.1
概念本体·第一版

采用 IEEE/ISO 四级结构：术语(Term) → 定义(Definition) → 范围(Scope) → 关系(Relations)
后续可直接转换为 RDF/OWL 本体。

四层概念架构：
  L1 Core Theoretical Concepts  — 理论基础
  L2 Data Concepts              — 数据语义
  L3 AI Concepts                — 智能能力
  L4 Infrastructure Concepts    — 工程实现
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ============================================================
# 基础枚举
# ============================================================

class ConceptLayer(Enum):
    """概念层级"""
    L1_CORE = "L1"        # 核心理论概念
    L2_DATA = "L2"        # 数据概念
    L3_AI = "L3"          # AI概念
    L4_INFRA = "L4"       # 基础设施概念


class TermStatus(Enum):
    """术语状态"""
    CORE = "Core"           # 核心术语，不可更改
    STANDARD = "Standard"   # 标准术语，经评审可修改
    PROPOSED = "Proposed"   # 提议术语，待评审


class RelationType(Enum):
    """概念间关系类型（对标 RDF/OWL 属性）"""
    CONTAINS = "contains"           # 包含（整体-部分）
    IMPLEMENTS = "implements"       # 实现（接口-实现）
    PRODUCES = "produces"           # 产生（过程-产物）
    EXTENDS = "extends"             # 继承/扩展
    DEPENDS_ON = "depends_on"       # 依赖
    MAPS_TO = "maps_to"             # 映射到
    REFERENCES = "references"       # 引用
    ENABLES = "enables"             # 使能/支撑
    PART_OF = "part_of"             # 属于（部分-整体）


# ============================================================
# Term 数据结构
# ============================================================

@dataclass(frozen=True)
class Term:
    """
    术语定义（四级结构：Term → Definition → Scope → Relations）

    每个术语拥有唯一 ID，可被全系统引用。
    """
    term_id: str                    # 如 "G-001", "D-002"
    en_name: str                    # 英文术语名
    zh_name: str                    # 中文术语名
    abbreviation: Optional[str]     # 缩写，如 "FRI"
    layer: ConceptLayer             # 所属层级
    definition: str                 # 定义
    scope_includes: list[str]       # 范围：包含
    scope_excludes: list[str]       # 范围：不包含
    status: TermStatus              # 术语状态
    relations: list[tuple[str, RelationType]]  # [(target_id, relation_type), ...]
    note: Optional[str] = None      # 备注


# ============================================================
# L1: 核心理论概念 (Core Theoretical Concepts)
# ============================================================

L1_CORE_TERMS: list[Term] = [
    Term(
        term_id="G-001",
        en_name="Film Research Infrastructure",
        zh_name="电影研究基础设施",
        abbreviation="FRI",
        layer=ConceptLayer.L1_CORE,
        definition=(
            "支撑电影研究全过程的数据资源、软件工具、知识组织、开放标准、"
            "人工智能能力以及协同研究环境的综合体系，其目标不是提供单一分析功能，"
            "而是形成开放、互操作、可持续演进的研究生态。"
        ),
        scope_includes=[
            "数据资源", "数据标准", "分析工具", "AI服务",
            "知识图谱", "可视化", "数字出版", "API", "插件生态",
        ],
        scope_excludes=["具体算法", "单一软件", "单一数据库"],
        status=TermStatus.CORE,
        relations=[
            ("G-002", RelationType.CONTAINS),
            ("G-007", RelationType.IMPLEMENTS),
        ],
    ),
    Term(
        term_id="G-002",
        en_name="Film Narrative Intelligence",
        zh_name="电影叙事智能",
        abbreviation="FNI",
        layer=ConceptLayer.L1_CORE,
        definition=(
            "一种面向电影叙事研究的新型智能研究范式，通过整合电影多模态数据、"
            "叙事理论、人工智能推理、知识组织与学术工作流，实现从叙事识别、"
            "理论解释到知识生产的全过程智能支持。"
        ),
        scope_includes=["叙事识别", "理论解释", "知识生产", "多模态数据整合"],
        scope_excludes=["单纯模式识别", "无理论支撑的AI"],
        status=TermStatus.CORE,
        relations=[
            ("G-001", RelationType.PART_OF),
            ("G-003", RelationType.IMPLEMENTS),
            ("G-004", RelationType.PRODUCES),
        ],
        note="定位为 Research Paradigm（研究范式），而非 Capability（能力）。",
    ),
    Term(
        term_id="G-003",
        en_name="Theory-aware AI",
        zh_name="理论感知AI",
        abbreviation=None,
        layer=ConceptLayer.L1_CORE,
        definition=(
            "一种以电影理论、叙事学、风格学、认知电影学等理论框架为知识基础，"
            "使人工智能能够对电影数据进行解释、比较、推理和知识组织，"
            "而不仅仅进行识别和分类的智能计算范式。"
        ),
        scope_includes=["理论驱动推理", "理论框架映射", "可解释AI"],
        scope_excludes=["纯数据驱动Vision AI", "无理论约束的LLM"],
        status=TermStatus.CORE,
        relations=[
            ("G-002", RelationType.ENABLES),
            ("G-009", RelationType.IMPLEMENTS),
        ],
        note="强调 Theory 而非 Pattern，区别于 Vision AI / LLM / Multimodal AI。",
    ),
    Term(
        term_id="G-004",
        en_name="Knowledge Production Lifecycle",
        zh_name="知识生产生命周期",
        abbreviation="KPL",
        layer=ConceptLayer.L1_CORE,
        definition=(
            "描述电影研究成果从数据采集到学术传播的完整生命周期，"
            "包括数据获取、信息抽取、知识建模、理论推理、成果生成、"
            "开放共享以及知识反馈等阶段。"
        ),
        scope_includes=[
            "数据获取", "信息抽取", "知识建模", "理论推理",
            "成果生成", "开放共享", "知识反馈", "Reuse", "Knowledge Growth",
        ],
        scope_excludes=["一次性流水线", "无反馈循环"],
        status=TermStatus.CORE,
        relations=[
            ("G-002", RelationType.PRODUCES),
            ("G-008", RelationType.PRODUCES),
        ],
        note="工程术语保留 KPP (Knowledge Production Pipeline)，学术论文使用 KPL。",
    ),
    Term(
        term_id="G-005",
        en_name="Computational Film Studies",
        zh_name="计算电影学",
        abbreviation=None,
        layer=ConceptLayer.L1_CORE,
        definition=(
            "运用计算方法、统计建模、人工智能等技术对电影进行大规模、"
            "系统性分析的跨学科研究领域。"
        ),
        scope_includes=["计算分析", "统计建模", "大规模语料", "量化风格学"],
        scope_excludes=["传统手工影评", "纯定性分析"],
        status=TermStatus.STANDARD,
        relations=[("G-006", RelationType.PART_OF), ("G-010", RelationType.ENABLES)],
    ),
    Term(
        term_id="G-006",
        en_name="Digital Humanities",
        zh_name="数字人文",
        abbreviation="DH",
        layer=ConceptLayer.L1_CORE,
        definition="将数字技术与人文学科研究方法相融合的跨学科研究领域。",
        scope_includes=["数字化", "计算分析", "知识组织", "开放科学"],
        scope_excludes=["纯计算机科学", "传统人文学科"],
        status=TermStatus.STANDARD,
        relations=[("G-005", RelationType.CONTAINS)],
    ),
    Term(
        term_id="G-007",
        en_name="Open Research Infrastructure",
        zh_name="开放研究基础设施",
        abbreviation=None,
        layer=ConceptLayer.L1_CORE,
        definition=(
            "基于开放标准、开放数据、开放源码原则构建的，"
            "支撑学术研究可持续发展的公共服务体系。"
        ),
        scope_includes=["开放标准", "互操作", "FAIR原则", "可持续演进"],
        scope_excludes=["封闭商业系统", "一次性项目"],
        status=TermStatus.STANDARD,
        relations=[("G-001", RelationType.IMPLEMENTS)],
    ),
    # ---- 三大原创术语 ----
    Term(
        term_id="G-008",
        en_name="Narrative Knowledge Object",
        zh_name="叙事知识对象",
        abbreviation="NKO",
        layer=ConceptLayer.L1_CORE,
        definition=(
            "电影叙事分析之后形成的可引用、可计算、可共享的知识对象。"
            "它不是纯文本，而是结构化的知识实体，包含分析结论、证据链、"
            "理论映射和可追溯的数据引用，是构成知识图谱的基本单元。"
        ),
        scope_includes=[
            "可引用（Citable）", "可计算（Computable）", "可共享（Shareable）",
            "证据链", "理论映射", "数据引用",
        ],
        scope_excludes=["纯文本报告", "无结构化数据"],
        status=TermStatus.CORE,
        relations=[
            ("G-004", RelationType.PRODUCES),
            ("G-010", RelationType.PRODUCES),
            ("A-003", RelationType.PART_OF),
        ],
        note="原创术语：整个知识图谱由 NKO 组成。",
    ),
    Term(
        term_id="G-009",
        en_name="Theory Mapping",
        zh_name="理论映射",
        abbreviation=None,
        layer=ConceptLayer.L1_CORE,
        definition=(
            "将电影数据（镜头、人物、对白、事件等）自动映射到电影理论、"
            "叙事理论、风格理论、文化理论框架的过程。"
            "这是 Theory-aware AI 的核心能力。"
        ),
        scope_includes=[
            "数据→理论映射", "叙事理论映射", "风格理论映射",
            "文化理论映射", "认知电影学映射",
        ],
        scope_excludes=["无理论依据的分类", "纯统计聚类"],
        status=TermStatus.CORE,
        relations=[("G-003", RelationType.IMPLEMENTS), ("G-008", RelationType.ENABLES)],
        note="原创术语：Theory-aware AI 的核心能力。",
    ),
    Term(
        term_id="G-010",
        en_name="Narrative Computing",
        zh_name="叙事计算",
        abbreviation=None,
        layer=ConceptLayer.L1_CORE,
        definition=(
            "利用计算方法、人工智能、多模态分析和知识组织技术，"
            "对叙事结构、叙事事件、叙事逻辑及其理论意义进行建模、"
            "分析和知识生产的研究方法体系。"
        ),
        scope_includes=[
            "叙事结构建模", "叙事事件识别", "叙事逻辑推理",
            "多模态分析", "知识生产", "理论意义解释",
        ],
        scope_excludes=["单纯叙事分析（Narrative Analysis）", "无计算成分"],
        status=TermStatus.CORE,
        relations=[
            ("G-005", RelationType.EXTENDS),
            ("G-008", RelationType.PRODUCES),
            ("G-004", RelationType.IMPLEMENTS),
        ],
        note="原创术语：不是 Narrative Analysis，而是 Computing。更高层次的方法论概念。",
    ),
]


# ============================================================
# L2: 数据概念 (Data Concepts)
# ============================================================

L2_DATA_TERMS: list[Term] = [
    Term(
        term_id="D-001", en_name="Film Object", zh_name="电影对象",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="一部电影的完整数字对象，包含元数据、音视频数据、字幕及所有衍生分析数据。",
        scope_includes=["元数据", "音视频数据", "字幕", "分析数据"],
        scope_excludes=["非电影内容"], status=TermStatus.STANDARD,
        relations=[("D-002", RelationType.CONTAINS), ("D-005", RelationType.CONTAINS)],
    ),
    Term(
        term_id="D-002", en_name="Shot", zh_name="镜头",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="摄影机从开机到关机所记录的连续画面，是电影最基本的构成单元。",
        scope_includes=["连续画面", "时间码", "视觉特征", "构图信息"],
        scope_excludes=["剪辑后的片段"], status=TermStatus.STANDARD,
        relations=[("D-001", RelationType.PART_OF), ("D-003", RelationType.PART_OF)],
    ),
    Term(
        term_id="D-003", en_name="Scene", zh_name="场景",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="由一组连续镜头构成、发生在同一时空内的叙事单元。",
        scope_includes=["连续镜头", "同一时空", "叙事功能"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("D-002", RelationType.CONTAINS), ("D-004", RelationType.PART_OF)],
    ),
    Term(
        term_id="D-004", en_name="Sequence", zh_name="段落",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="由多个场景构成的、具有完整叙事功能的较大叙事段落。",
        scope_includes=["多场景", "叙事功能", "主题统一"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("D-003", RelationType.CONTAINS), ("D-001", RelationType.PART_OF)],
    ),
    Term(
        term_id="D-005", en_name="Character", zh_name="人物",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="电影中出现的角色，包含其身份、关系、行为和叙事功能等信息。",
        scope_includes=["角色身份", "人物关系", "行为", "叙事功能"],
        scope_excludes=["演员本人"], status=TermStatus.STANDARD,
        relations=[("D-001", RelationType.PART_OF), ("D-006", RelationType.REFERENCES)],
    ),
    Term(
        term_id="D-006", en_name="Dialogue", zh_name="对白",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="电影中角色所说的台词，包含说话者、内容、时间及情感信息。",
        scope_includes=["说话者", "台词内容", "时间码", "情感信息"],
        scope_excludes=["旁白", "字幕描述"], status=TermStatus.STANDARD,
        relations=[("D-005", RelationType.REFERENCES), ("D-002", RelationType.PART_OF)],
    ),
    Term(
        term_id="D-007", en_name="Event", zh_name="事件",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="电影叙事中发生的有意义的行为或变化，是叙事结构的基本构件。",
        scope_includes=["行为", "变化", "参与者", "时间", "因果关系"],
        scope_excludes=["无叙事意义的变化"], status=TermStatus.STANDARD,
        relations=[("D-008", RelationType.PART_OF)],
    ),
    Term(
        term_id="D-008", en_name="Narrative Unit", zh_name="叙事单元",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="由一组相关事件构成的、具有相对独立叙事意义的最小分析单元。",
        scope_includes=["相关事件", "叙事意义", "最小分析单元"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("D-007", RelationType.CONTAINS), ("D-009", RelationType.PART_OF)],
    ),
    Term(
        term_id="D-009", en_name="Narrative Arc", zh_name="叙事弧",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="贯穿电影或段落的叙事发展轨迹，包含张力变化、情感走向和主题演进。",
        scope_includes=["张力变化", "情感走向", "主题演进", "发展轨迹"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("D-008", RelationType.CONTAINS), ("D-010", RelationType.REFERENCES)],
    ),
    Term(
        term_id="D-010", en_name="Narrative Pattern", zh_name="叙事模式",
        abbreviation=None, layer=ConceptLayer.L2_DATA,
        definition="在多部电影中反复出现的叙事结构或策略，可被识别、比较和理论化。",
        scope_includes=["复现结构", "叙事策略", "可比较", "可理论化"],
        scope_excludes=["一次性叙事"], status=TermStatus.STANDARD,
        relations=[("D-009", RelationType.REFERENCES), ("G-010", RelationType.ENABLES)],
    ),
]


# ============================================================
# L3: AI概念 (AI Concepts)
# ============================================================

L3_AI_TERMS: list[Term] = [
    Term(
        term_id="A-001", en_name="AI Agent", zh_name="AI智能体",
        abbreviation=None, layer=ConceptLayer.L3_AI,
        definition="能够自主感知环境、理解任务、调用工具并产出分析结果的智能代理。",
        scope_includes=["自主感知", "任务理解", "工具调用", "分析产出"],
        scope_excludes=["被动执行的脚本"], status=TermStatus.STANDARD,
        relations=[("G-003", RelationType.IMPLEMENTS), ("A-002", RelationType.EXTENDS)],
    ),
    Term(
        term_id="A-002", en_name="Research Copilot", zh_name="研究副驾驶",
        abbreviation=None, layer=ConceptLayer.L3_AI,
        definition="与研究者协同工作的AI智能体，能够理解研究意图、建议分析方法、执行分析并辅助知识生产。",
        scope_includes=["研究意图理解", "方法建议", "分析执行", "知识生产辅助"],
        scope_excludes=["完全自动化的研究"], status=TermStatus.STANDARD,
        relations=[("A-001", RelationType.EXTENDS), ("G-002", RelationType.ENABLES)],
    ),
    Term(
        term_id="A-003", en_name="Knowledge Graph", zh_name="知识图谱",
        abbreviation="KG", layer=ConceptLayer.L3_AI,
        definition="以图谱形式组织电影叙事知识的结构化知识库，节点为概念或实体，边为关系。",
        scope_includes=["节点", "边", "关系", "推理", "查询"],
        scope_excludes=["非结构化数据库"], status=TermStatus.STANDARD,
        relations=[("G-008", RelationType.CONTAINS), ("A-007", RelationType.IMPLEMENTS)],
    ),
    Term(
        term_id="A-004", en_name="Large Language Model", zh_name="大语言模型",
        abbreviation="LLM", layer=ConceptLayer.L3_AI,
        definition="基于大规模文本预训练的神经网络模型，具备自然语言理解和生成能力。",
        scope_includes=["文本理解", "文本生成", "推理", "摘要"],
        scope_excludes=["专用小模型"], status=TermStatus.STANDARD,
        relations=[("A-001", RelationType.ENABLES), ("A-006", RelationType.ENABLES)],
    ),
    Term(
        term_id="A-005", en_name="Embedding", zh_name="嵌入表示",
        abbreviation=None, layer=ConceptLayer.L3_AI,
        definition="将多模态数据（文本、图像、音频）映射到统一维度的向量空间中的表示方法。",
        scope_includes=["向量空间", "语义相似度", "跨模态对齐"],
        scope_excludes=["离散特征"], status=TermStatus.STANDARD,
        relations=[("A-003", RelationType.ENABLES), ("G-009", RelationType.ENABLES)],
    ),
    Term(
        term_id="A-006", en_name="Retrieval-Augmented Generation", zh_name="检索增强生成",
        abbreviation="RAG", layer=ConceptLayer.L3_AI,
        definition="结合检索和生成的AI范式，通过检索外部知识增强模型的生成质量和可信度。",
        scope_includes=["知识检索", "上下文增强", "可溯源生成"],
        scope_excludes=["纯参数化生成"], status=TermStatus.STANDARD,
        relations=[("A-004", RelationType.EXTENDS), ("A-003", RelationType.DEPENDS_ON)],
    ),
    Term(
        term_id="A-007", en_name="Ontology", zh_name="本体",
        abbreviation=None, layer=ConceptLayer.L3_AI,
        definition="对特定领域知识进行形式化描述的概念体系，包含概念、属性、关系和公理。",
        scope_includes=["概念", "属性", "关系", "公理", "推理规则"],
        scope_excludes=["非形式化术语表"], status=TermStatus.STANDARD,
        relations=[("A-003", RelationType.IMPLEMENTS), ("G-001", RelationType.ENABLES)],
    ),
    Term(
        term_id="A-008", en_name="Reasoning", zh_name="推理",
        abbreviation=None, layer=ConceptLayer.L3_AI,
        definition="基于已有知识和规则，通过演绎、归纳或类比推导新结论的过程。",
        scope_includes=["演绎推理", "归纳推理", "类比推理", "因果推断"],
        scope_excludes=["模式匹配"], status=TermStatus.STANDARD,
        relations=[("G-003", RelationType.IMPLEMENTS), ("A-003", RelationType.DEPENDS_ON)],
    ),
]


# ============================================================
# L4: 基础设施概念 (Infrastructure Concepts)
# ============================================================

L4_INFRA_TERMS: list[Term] = [
    Term(
        term_id="I-001", en_name="Plugin", zh_name="插件",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="可独立开发、动态加载的功能模块，遵循统一接口规范扩展平台能力。",
        scope_includes=["独立开发", "动态加载", "统一接口"],
        scope_excludes=["硬编码功能"], status=TermStatus.STANDARD,
        relations=[("I-005", RelationType.IMPLEMENTS)],
    ),
    Term(
        term_id="I-002", en_name="Software Development Kit", zh_name="软件开发工具包",
        abbreviation="SDK", layer=ConceptLayer.L4_INFRA,
        definition="为开发者提供的编程接口库，封装平台核心功能以便二次开发。",
        scope_includes=["API封装", "工具函数", "文档", "示例"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("I-003", RelationType.IMPLEMENTS)],
    ),
    Term(
        term_id="I-003", en_name="Application Programming Interface", zh_name="应用程序接口",
        abbreviation="API", layer=ConceptLayer.L4_INFRA,
        definition="平台对外暴露的标准化编程接口，支持数据查询、分析调用和系统集成。",
        scope_includes=["REST接口", "GraphQL", "认证", "限流"],
        scope_excludes=["内部函数"], status=TermStatus.STANDARD,
        relations=[("G-001", RelationType.PART_OF)],
    ),
    Term(
        term_id="I-004", en_name="Workflow", zh_name="工作流",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="由多个分析步骤组成的可编排、可执行、可复用的数据处理流程。",
        scope_includes=["步骤编排", "可执行", "可复用", "DAG"],
        scope_excludes=["手动操作"], status=TermStatus.STANDARD,
        relations=[("G-004", RelationType.IMPLEMENTS), ("I-006", RelationType.PART_OF)],
    ),
    Term(
        term_id="I-005", en_name="Module", zh_name="模块",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="平台内部的功能单元，具有明确职责和接口，可被工作流或其他模块调用。",
        scope_includes=["功能单元", "明确职责", "可调用接口"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("G-001", RelationType.PART_OF)],
    ),
    Term(
        term_id="I-006", en_name="Service", zh_name="服务",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="独立部署的后台处理单元，提供特定能力如特征提取、字幕识别、图谱查询等。",
        scope_includes=["独立部署", "特定能力", "可伸缩"],
        scope_excludes=["前端组件"], status=TermStatus.STANDARD,
        relations=[("I-003", RelationType.IMPLEMENTS)],
    ),
    Term(
        term_id="I-007", en_name="Repository", zh_name="数据仓库",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="存储和管理电影数据、分析结果及知识对象的持久化系统。",
        scope_includes=["持久化", "版本管理", "数据检索", "元数据管理"],
        scope_excludes=["临时缓存"], status=TermStatus.STANDARD,
        relations=[("I-008", RelationType.CONTAINS), ("I-009", RelationType.CONTAINS)],
    ),
    Term(
        term_id="I-008", en_name="Dataset", zh_name="数据集",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="具有特定主题和结构的结构化数据集合，可被引用、分析和共享。",
        scope_includes=["结构化", "可引用", "可分析", "可共享"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("I-007", RelationType.PART_OF), ("I-009", RelationType.PART_OF)],
    ),
    Term(
        term_id="I-009", en_name="Corpus", zh_name="语料库",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="用于特定研究目的的电影或文本集合，具有明确的选取标准和元数据。",
        scope_includes=["选取标准", "元数据", "研究目的"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("I-007", RelationType.PART_OF), ("I-010", RelationType.CONTAINS)],
    ),
    Term(
        term_id="I-010", en_name="Collection", zh_name="收藏集",
        abbreviation=None, layer=ConceptLayer.L4_INFRA,
        definition="用户或项目自定义的资源集合，可包含数据集、语料库及分析结果。",
        scope_includes=["自定义", "资源集合", "项目管理"],
        scope_excludes=[], status=TermStatus.STANDARD,
        relations=[("I-009", RelationType.PART_OF)],
    ),
]


# ============================================================
# Glossary 注册表
# ============================================================

class Glossary:
    """
    概念本体注册表（Single Source of Truth）

    所有术语通过 term_id 注册，可被全系统查询和引用。
    """

    def __init__(self):
        self._terms: dict[str, Term] = {}
        self._by_layer: dict[ConceptLayer, list[Term]] = {
            ConceptLayer.L1_CORE: [],
            ConceptLayer.L2_DATA: [],
            ConceptLayer.L3_AI: [],
            ConceptLayer.L4_INFRA: [],
        }
        self._by_name: dict[str, Term] = {}

    def register(self, term: Term) -> None:
        if term.term_id in self._terms:
            raise ValueError(f"术语ID已存在: {term.term_id}")
        self._terms[term.term_id] = term
        self._by_layer[term.layer].append(term)
        self._by_name[term.en_name.lower()] = term
        if term.abbreviation:
            self._by_name[term.abbreviation.lower()] = term

    def register_all(self, terms: list[Term]) -> None:
        for t in terms:
            self.register(t)

    def get(self, term_id: str) -> Optional[Term]:
        return self._terms.get(term_id)

    def get_by_name(self, name: str) -> Optional[Term]:
        return self._by_name.get(name.lower())

    def get_by_layer(self, layer: ConceptLayer) -> list[Term]:
        return list(self._by_layer[layer])

    def all_terms(self) -> list[Term]:
        return list(self._terms.values())

    def get_relations(self, term_id: str) -> list[tuple[Term, RelationType]]:
        term = self.get(term_id)
        if not term:
            return []
        return [
            (self.get(tid), rel)
            for tid, rel in term.relations
            if self.get(tid) is not None
        ]

    def summary(self) -> dict:
        return {
            "total": len(self._terms),
            "by_layer": {
                layer.value: len(self._by_layer[layer])
                for layer in ConceptLayer
            },
            "by_status": {
                status.value: sum(1 for t in self._terms.values() if t.status == status)
                for status in TermStatus
            },
        }

    def export_dict(self) -> dict:
        """导出为可序列化的字典（用于 JSON/RDF 转换）"""
        return {
            t.term_id: {
                "en_name": t.en_name,
                "zh_name": t.zh_name,
                "abbreviation": t.abbreviation,
                "layer": t.layer.value,
                "definition": t.definition,
                "scope_includes": t.scope_includes,
                "scope_excludes": t.scope_excludes,
                "status": t.status.value,
                "relations": [
                    {"target": tid, "type": rel.value}
                    for tid, rel in t.relations
                ],
                "note": t.note,
            }
            for t in self._terms.values()
        }


# ============================================================
# 全局注册表实例
# ============================================================

GLOSSARY = Glossary()
GLOSSARY.register_all(L1_CORE_TERMS)
GLOSSARY.register_all(L2_DATA_TERMS)
GLOSSARY.register_all(L3_AI_TERMS)
GLOSSARY.register_all(L4_INFRA_TERMS)
