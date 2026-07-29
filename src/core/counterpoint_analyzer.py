"""
音画对位分析器 (AudioVisualCounterpointAnalyzer)
实现基于Text-Anchor的跨模态共享空间映射与CPI计算

核心功能：
1. 跨模态概率分布投影（CLIP视觉 → 锚点空间，CLAP音频 → 锚点空间）
2. 三维冲突度指标计算：S_emo, S_sem, S_rhy
3. 综合音画对位指数 (CPI) 计算与状态分类
"""

import torch
import torch.nn.functional as F
import numpy as np


class AudioVisualCounterpointAnalyzer:
    def __init__(self, anchor_texts, tau=0.07, alpha=0.45, beta=0.40, gamma=0.15):
        """
        初始化音画对位分析器
        
        Args:
            anchor_texts: 锚点文本列表 (如 ["violent scene", "joyful music", ...])
            tau: 温度系数，控制Softmax分布的尖锐程度
            alpha: S_emo的权重（情感极性反向度）
            beta: S_sem的权重（跨模态语义分散度）
            gamma: S_rhy的权重（动态节奏失配度）
        """
        self.anchor_texts = anchor_texts
        self.tau = tau
        self.alpha = alpha  # S_emo权重
        self.beta = beta    # S_sem权重
        self.gamma = gamma  # S_rhy权重
        
        # 预计算的锚点文本嵌入（由外部调用方设置）
        self.clip_text_embeds = None  # CLIP文本嵌入 [K, D_v]
        self.clap_text_embeds = None  # CLAP文本嵌入 [K, D_a]
        
        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def set_anchor_embeddings(self, clip_text_embeds, clap_text_embeds):
        """
        设置预计算的锚点文本嵌入
        
        Args:
            clip_text_embeds: CLIP模型对锚点文本的嵌入，形状 [K, D_v]
            clap_text_embeds: CLAP模型对锚点文本的嵌入，形状 [K, D_a]
        """
        self.clip_text_embeds = clip_text_embeds.to(self.device)
        self.clap_text_embeds = clap_text_embeds.to(self.device)
    
    def compute_anchor_distribution(self, visual_feat, audio_feat):
        """
        计算视觉和音频在锚点空间上的概率分布
        
        Args:
            visual_feat: 视觉特征向量，形状 [D_v] 或 [1, D_v]
            audio_feat: 音频特征向量，形状 [D_a] 或 [1, D_a]
        
        Returns:
            p_v: 视觉在锚点空间上的概率分布，形状 [K]
            p_a: 音频在锚点空间上的概率分布，形状 [K]
        """
        # 确保特征为二维 [1, D]
        if visual_feat.dim() == 1:
            visual_feat = visual_feat.unsqueeze(0)
        if audio_feat.dim() == 1:
            audio_feat = audio_feat.unsqueeze(0)
        
        visual_feat = visual_feat.to(self.device)
        audio_feat = audio_feat.to(self.device)
        
        # 1. 计算视觉在锚点空间上的概率分布 p_v
        v_sim = F.cosine_similarity(visual_feat, self.clip_text_embeds, dim=-1)
        p_v = F.softmax(v_sim / self.tau, dim=-1)
        
        # 2. 计算音频在锚点空间上的概率分布 p_a
        a_sim = F.cosine_similarity(audio_feat, self.clap_text_embeds, dim=-1)
        p_a = F.softmax(a_sim / self.tau, dim=-1)
        
        return p_v.squeeze(), p_a.squeeze()
    
    def compute_js_divergence(self, p, q):
        """
        计算两个概率分布之间的 Jensen-Shannon 散度
        
        Args:
            p, q: 两个概率分布，形状 [K]
        
        Returns:
            js_div: JS散度值（0表示完全相同，1表示完全不同）
        """
        # 确保输入是概率分布（求和为1）
        p = p / p.sum() if p.sum() > 0 else p
        q = q / q.sum() if q.sum() > 0 else q
        
        # 计算均值分布
        m = 0.5 * (p + q)
        
        # 避免log(0)
        p = p.clamp(min=1e-10)
        q = q.clamp(min=1e-10)
        m = m.clamp(min=1e-10)
        
        # 计算KL散度
        kl_pm = F.kl_div(p.log(), m, reduction='batchmean')
        kl_qm = F.kl_div(q.log(), m, reduction='batchmean')
        
        return (0.5 * (kl_pm + kl_qm)).item()
    
    def compute_s_emo(self, v_va_coords, a_va_coords):
        """
        计算情感极性反向度 (S_emo)
        
        将视听语义映射至心理学 Valence-Arousal 情感空间，计算坐标差值。
        
        Args:
            v_va_coords: 视觉的VA坐标，格式 [valence, arousal]
            a_va_coords: 音频的VA坐标，格式 [valence, arousal]
        
        Returns:
            S_emo: 情感极性反向度，范围 [0, 1]
        """
        v_valence, v_arousal = v_va_coords
        a_valence, a_arousal = a_va_coords
        
        # S_emo = 0.5 * (|V_v - V_a| + |A_v - A_a|)
        # VA坐标范围为[-1, 1]，所以差值范围为[0, 2]，S_emo理论范围为[0, 2]
        raw_S_emo = 0.5 * (abs(v_valence - a_valence) + abs(v_arousal - a_arousal))
        
        # 正确归一化到 [0, 1] 范围（除以理论最大值2）
        S_emo = raw_S_emo / 2.0
        
        # 确保在有效范围内
        S_emo = min(max(S_emo, 0.0), 1.0)
        
        return S_emo
    
    def compute_s_rhy(self, motion_score, audio_energy_score):
        """
        计算动态节奏失配度 (S_rhy)
        
        对比画面光流运动量/剪辑密度与音频RMS能量/BPM节奏的失配度。
        
        Args:
            motion_score: 视觉运动分数（已归一化，0-1）
            audio_energy_score: 音频能量分数（已归一化，0-1）
        
        Returns:
            S_rhy: 动态节奏失配度，范围 [0, 1]
        """
        S_rhy = abs(motion_score - audio_energy_score)
        return min(max(S_rhy, 0.0), 1.0)
    
    def analyze_frame_audio_pair(self, visual_feat, audio_feat, 
                                  v_va_coords, a_va_coords, 
                                  motion_score=0.5, audio_energy_score=0.5):
        """
        分析单帧-音频对的音画对位关系
        
        Args:
            visual_feat: CLIP提取的视觉特征向量
            audio_feat: CLAP提取的音频特征向量
            v_va_coords: 视觉的VA情感坐标 [valence, arousal]
            a_va_coords: 音频的VA情感坐标 [valence, arousal]
            motion_score: 视觉运动分数（0-1，默认0.5）
            audio_energy_score: 音频能量分数（0-1，默认0.5）
        
        Returns:
            dict: 包含CPI及各维度指标的分析结果
        """
        # 1. 锚点分布计算
        p_v, p_a = self.compute_anchor_distribution(visual_feat, audio_feat)
        
        # 2. S_sem: 语义冲突度（JS散度）
        S_sem = self.compute_js_divergence(p_v, p_a)
        
        # 3. S_emo: 情感极性反向度
        S_emo = self.compute_s_emo(v_va_coords, a_va_coords)
        
        # 4. S_rhy: 动态/节奏不匹配度
        S_rhy = self.compute_s_rhy(motion_score, audio_energy_score)
        
        # 5. 综合 CPI 计算
        # CPI = α · S_emo + β · S_sem + γ · S_rhy
        CPI = self.alpha * S_emo + self.beta * S_sem + self.gamma * S_rhy
        
        # 6. 状态分类判定
        if CPI >= 0.65:
            relation = "Counterpoint / Irony (音画对位/反讽)"
        elif CPI >= 0.25:
            relation = "Complementarity (音画互补)"
        else:
            relation = "Parallelism (音画同步)"
        
        # 获取最匹配的锚点文本
        v_top_idx = p_v.argmax().item()
        a_top_idx = p_a.argmax().item()
        v_top_anchor = self.anchor_texts[v_top_idx]
        a_top_anchor = self.anchor_texts[a_top_idx]
        
        return {
            "CPI": round(CPI, 4),
            "S_emo": round(S_emo, 4),
            "S_sem": round(S_sem, 4),
            "S_rhy": round(S_rhy, 4),
            "relation": relation,
            "visual_top_anchor": v_top_anchor,
            "audio_top_anchor": a_top_anchor,
            "weights": {
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma
            }
        }
    
    def analyze_sequence(self, visual_feats, audio_feats, 
                         v_va_coords_list, a_va_coords_list,
                         motion_scores=None, audio_energy_scores=None):
        """
        分析视频序列的音画对位关系
        
        Args:
            visual_feats: 视觉特征序列，形状 [N, D_v]
            audio_feats: 音频特征序列，形状 [N, D_a]
            v_va_coords_list: 视觉VA坐标列表，长度为N
            a_va_coords_list: 音频VA坐标列表，长度为N
            motion_scores: 视觉运动分数列表，长度为N（可选）
            audio_energy_scores: 音频能量分数列表，长度为N（可选）
        
        Returns:
            list: 每帧的分析结果列表
            dict: 序列级别的统计摘要
        """
        n_frames = len(v_va_coords_list)
        
        # 默认值处理
        if motion_scores is None:
            motion_scores = [0.5] * n_frames
        if audio_energy_scores is None:
            audio_energy_scores = [0.5] * n_frames
        
        results = []
        for i in range(n_frames):
            result = self.analyze_frame_audio_pair(
                visual_feats[i],
                audio_feats[i],
                v_va_coords_list[i],
                a_va_coords_list[i],
                motion_scores[i],
                audio_energy_scores[i]
            )
            result["frame_index"] = i
            results.append(result)
        
        # 计算序列级统计
        cpi_values = [r["CPI"] for r in results]
        s_emo_values = [r["S_emo"] for r in results]
        s_sem_values = [r["S_sem"] for r in results]
        s_rhy_values = [r["S_rhy"] for r in results]
        
        summary = {
            "total_frames": n_frames,
            "CPI_mean": round(np.mean(cpi_values), 4),
            "CPI_std": round(np.std(cpi_values), 4),
            "CPI_min": round(min(cpi_values), 4),
            "CPI_max": round(max(cpi_values), 4),
            "S_emo_mean": round(np.mean(s_emo_values), 4),
            "S_sem_mean": round(np.mean(s_sem_values), 4),
            "S_rhy_mean": round(np.mean(s_rhy_values), 4),
            "counterpoint_ratio": round(sum(1 for r in results if r["CPI"] >= 0.65) / n_frames, 4),
            "complementarity_ratio": round(sum(1 for r in results if 0.25 <= r["CPI"] < 0.65) / n_frames, 4),
            "parallelism_ratio": round(sum(1 for r in results if r["CPI"] < 0.25) / n_frames, 4),
        }
        
        return results, summary


# 测试代码
if __name__ == "__main__":
    # 创建测试用锚点文本
    test_anchors = [
        "happy joyful scene",
        "sad depressing scene",
        "violent intense action",
        "peaceful calm nature",
        "romantic love moment",
        "scary horror scene",
        "exciting adventure",
        "melancholic nostalgic",
    ]
    
    # 初始化分析器
    analyzer = AudioVisualCounterpointAnalyzer(test_anchors)
    
    # 模拟随机特征（实际使用时由CLIP/CLAP提取）
    np.random.seed(42)
    visual_feat = torch.randn(512)  # CLIP特征通常为512维
    audio_feat = torch.randn(512)   # CLAP特征通常为512维
    
    # 模拟VA坐标
    v_va = [0.8, 0.6]  # 高愉悦度，中高唤醒度（快乐）
    a_va = [-0.7, 0.8] # 低愉悦度，高唤醒度（紧张/恐惧）
    
    # 设置模拟的锚点嵌入
    clip_embeds = torch.randn(len(test_anchors), 512)
    clap_embeds = torch.randn(len(test_anchors), 512)
    analyzer.set_anchor_embeddings(clip_embeds, clap_embeds)
    
    # 运行分析
    result = analyzer.analyze_frame_audio_pair(visual_feat, audio_feat, v_va, a_va)
    
    print("单帧音画对位分析结果:")
    for key, value in result.items():
        if key != "weights":
            print(f"  {key}: {value}")
    print(f"  weights: {result['weights']}")
