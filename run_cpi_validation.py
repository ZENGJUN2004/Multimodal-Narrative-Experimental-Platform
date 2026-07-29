"""
CPI计算验证主脚本
运行阶段二的核心算法验证：
1. 加载锚点文本集合
2. 初始化多模态特征提取器（CLIP + CLAP）
3. 生成合成测试数据（图像+音频）
4. 计算CPI指数并验证分类准确性
"""

import os
import sys
import json
import numpy as np
import soundfile as sf
from PIL import Image

# 添加项目路径到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.core.anchor_texts import ALL_ANCHOR_TEXTS, get_anchor_stats
from src.core.counterpoint_analyzer import AudioVisualCounterpointAnalyzer
from src.features.multimodal_extractor import MultimodalFeatureExtractor
from src.utils.test_data_generator import TestDataGenerator


def run_cpi_validation():
    """运行完整的CPI验证流程"""
    print("=" * 80)
    print("多模态叙事分析 - CPI计算验证")
    print("=" * 80)
    
    # 1. 加载锚点文本集合
    print("\n[1/5] 加载锚点文本集合...")
    stats = get_anchor_stats()
    print(f"  总锚点数: {stats['total']}")
    print(f"  分类分布:")
    for cat, count in stats['categories'].items():
        print(f"    - {cat}: {count}")
    
    # 2. 初始化多模态特征提取器
    print("\n[2/5] 初始化多模态特征提取器...")
    extractor = MultimodalFeatureExtractor()
    
    # 3. 预计算锚点文本嵌入
    print("\n[3/5] 预计算锚点文本嵌入...")
    clip_anchor_embeds = extractor.encode_text_clip(ALL_ANCHOR_TEXTS)
    clap_anchor_embeds = extractor.encode_text_clap(ALL_ANCHOR_TEXTS)
    print(f"  CLIP锚点嵌入形状: {clip_anchor_embeds.shape}")
    print(f"  CLAP锚点嵌入形状: {clap_anchor_embeds.shape}")
    
    # 4. 初始化CPI分析器
    print("\n[4/5] 初始化音画对位分析器...")
    analyzer = AudioVisualCounterpointAnalyzer(ALL_ANCHOR_TEXTS)
    analyzer.set_anchor_embeddings(clip_anchor_embeds, clap_anchor_embeds)
    
    # 5. 生成测试用例并运行验证
    print("\n[5/5] 生成测试用例并运行CPI验证...")
    generator = TestDataGenerator(seed=42)
    test_cases = generator.create_test_cases()
    
    # 创建临时目录
    temp_dir = os.path.join(os.path.dirname(__file__), "data", "temp_test_data")
    os.makedirs(temp_dir, exist_ok=True)
    
    results = []
    correct_predictions = 0
    
    for i, case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"测试用例 {i+1}/{len(test_cases)}: {case['name']}")
        print(f"描述: {case['description']}")
        print(f"预期关系: {case['expected_relation']}")
        print(f"预期CPI范围: {case['expected_cpi_range']}")
        
        # 生成合成图像和音频
        visual_emotion = case['visual_emotion']
        audio_emotion = case['audio_emotion']
        
        # 生成帧序列（用于计算光流motion_score）
        print("生成帧序列...")
        frames = generator.generate_frame_sequence(visual_emotion, num_frames=5)
        # 保存第一帧作为主图像
        image_path = os.path.join(temp_dir, f"{case['name']}_image.png")
        frames[0].save(image_path)
        
        # 生成音频
        audio = generator.generate_synthetic_audio(audio_emotion, duration=2.0)
        audio_path = os.path.join(temp_dir, f"{case['name']}_audio.wav")
        sf.write(audio_path, audio, 44100)
        
        # 提取特征
        print("提取视觉特征...")
        visual_feat = extractor.extract_visual_feature(image_path)
        
        print("提取音频特征...")
        audio_feat = extractor.extract_audio_feature(audio_path)
        
        # 计算VA坐标（基于特征在锚点空间上的投影）
        # 这里简化处理：使用最匹配的锚点文本的VA坐标
        print("计算VA情感坐标...")
        
        # 获取视觉特征最匹配的锚点（计算余弦相似度）
        v_sim = (visual_feat @ clip_anchor_embeds.T).numpy()
        v_top_idx = np.argmax(v_sim)
        v_top_anchor = ALL_ANCHOR_TEXTS[v_top_idx]
        
        # 获取音频特征最匹配的锚点（计算余弦相似度）
        a_sim = (audio_feat @ clap_anchor_embeds.T).numpy()
        a_top_idx = np.argmax(a_sim)
        a_top_anchor = ALL_ANCHOR_TEXTS[a_top_idx]
        
        # 计算VA坐标
        v_va_coords = extractor.compute_va_coordinates(
            extractor.encode_text_clip([v_top_anchor]), model_type="clip"
        )[0]
        a_va_coords = extractor.compute_va_coordinates(
            extractor.encode_text_clap([a_top_anchor]), model_type="clap"
        )[0]
        
        # 计算音频能量分数
        audio_energy_score = extractor.compute_audio_energy_score(audio_path)
        
        # 计算运动分数（使用光流计算连续帧之间的motion_score）
        print("计算运动分数（光流）...")
        motion_scores = []
        for j in range(len(frames) - 1):
            ms = extractor.compute_motion_score(frames[j], frames[j+1])
            motion_scores.append(ms)
        motion_score = np.mean(motion_scores)
        print(f"  运动分数: {motion_score:.4f}")
        
        # 运行CPI分析
        print("运行CPI分析...")
        result = analyzer.analyze_frame_audio_pair(
            visual_feat, audio_feat,
            v_va_coords, a_va_coords,
            motion_score=motion_score,  # 使用真实计算值
            audio_energy_score=audio_energy_score
        )
        
        # 验证结果
        cpi = result['CPI']
        expected_min, expected_max = case['expected_cpi_range']
        is_cpi_correct = expected_min <= cpi <= expected_max
        
        # 判断关系分类是否正确
        expected_relation = case['expected_relation']
        actual_relation = result['relation']
        
        if expected_relation == "Parallelism":
            is_relation_correct = "Parallelism" in actual_relation
        elif expected_relation == "Complementarity":
            is_relation_correct = "Complementarity" in actual_relation
        elif expected_relation == "Counterpoint":
            is_relation_correct = "Counterpoint" in actual_relation
        else:
            is_relation_correct = False
        
        if is_cpi_correct and is_relation_correct:
            correct_predictions += 1
            status = "✓ PASS"
        else:
            status = "✗ FAIL"
        
        print(f"\n分析结果:")
        print(f"  CPI指数: {cpi}")
        print(f"  S_emo (情感反向度): {result['S_emo']}")
        print(f"  S_sem (语义分散度): {result['S_sem']}")
        print(f"  S_rhy (节奏失配度): {result['S_rhy']}")
        print(f"  音画关系: {actual_relation}")
        print(f"  视觉最匹配锚点: {v_top_anchor}")
        print(f"  音频最匹配锚点: {a_top_anchor}")
        print(f"  视觉VA坐标: {v_va_coords}")
        print(f"  音频VA坐标: {a_va_coords}")
        print(f"  验证状态: {status}")
        
        # 保存结果
        case_result = {
            "name": case['name'],
            "description": case['description'],
            "visual_emotion": visual_emotion,
            "audio_emotion": audio_emotion,
            "expected_relation": expected_relation,
            "expected_cpi_range": case['expected_cpi_range'],
            "actual_cpi": cpi,
            "actual_relation": actual_relation,
            "S_emo": result['S_emo'],
            "S_sem": result['S_sem'],
            "S_rhy": result['S_rhy'],
            "visual_top_anchor": v_top_anchor,
            "audio_top_anchor": a_top_anchor,
            "v_va_coords": v_va_coords,
            "a_va_coords": a_va_coords,
            "is_cpi_correct": is_cpi_correct,
            "is_relation_correct": is_relation_correct,
            "status": status
        }
        results.append(case_result)
    
    # 输出汇总报告
    print("\n" + "="*80)
    print("验证结果汇总")
    print("="*80)
    
    accuracy = correct_predictions / len(test_cases) * 100
    print(f"\n总测试用例数: {len(test_cases)}")
    print(f"正确预测数: {correct_predictions}")
    print(f"准确率: {accuracy:.2f}%")
    
    # 按类型统计
    parallel_cases = [r for r in results if r['expected_relation'] == 'Parallelism']
    complement_cases = [r for r in results if r['expected_relation'] == 'Complementarity']
    counterpoint_cases = [r for r in results if r['expected_relation'] == 'Counterpoint']
    
    print(f"\n按关系类型统计:")
    print(f"  平行 (Parallelism): {len(parallel_cases)} 个用例")
    print(f"    正确: {sum(1 for r in parallel_cases if r['is_cpi_correct'])}")
    print(f"  互补 (Complementarity): {len(complement_cases)} 个用例")
    print(f"    正确: {sum(1 for r in complement_cases if r['is_cpi_correct'])}")
    print(f"  对位 (Counterpoint): {len(counterpoint_cases)} 个用例")
    print(f"    正确: {sum(1 for r in counterpoint_cases if r['is_cpi_correct'])}")
    
    # 保存结果到JSON文件
    output_path = os.path.join(os.path.dirname(__file__), "output", "cpi_validation_results.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "summary": {
                "total_cases": len(test_cases),
                "correct_predictions": correct_predictions,
                "accuracy": accuracy,
                "timestamp": "2026-07-26"
            },
            "results": results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n验证结果已保存到: {output_path}")
    
    # 生成可视化图表
    generate_visualization(results)
    
    return results, accuracy


def generate_visualization(results):
    """生成验证结果可视化图表"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # 设置风格
        sns.set_style("whitegrid")
        
        # 1. CPI分布图
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # CPI值分布
        cpi_values = [r['actual_cpi'] for r in results]
        relation_labels = [r['expected_relation'] for r in results]
        
        palette = {
            'Parallelism': 'green',
            'Complementarity': 'blue',
            'Counterpoint': 'red'
        }
        
        ax1 = axes[0]
        sns.boxplot(x=relation_labels, y=cpi_values, ax=ax1, palette=palette)
        ax1.set_title('CPI值按预期关系类型分布')
        ax1.set_xlabel('预期关系类型')
        ax1.set_ylabel('CPI指数')
        ax1.axhline(y=0.25, color='orange', linestyle='--', label='平行/互补边界')
        ax1.axhline(y=0.65, color='purple', linestyle='--', label='互补/对位边界')
        ax1.legend()
        
        # 2. 各维度得分
        ax2 = axes[1]
        categories = ['S_emo', 'S_sem', 'S_rhy']
        x = np.arange(len(results))
        width = 0.25
        
        s_emo_values = [r['S_emo'] for r in results]
        s_sem_values = [r['S_sem'] for r in results]
        s_rhy_values = [r['S_rhy'] for r in results]
        
        ax2.bar(x - width, s_emo_values, width, label='S_emo')
        ax2.bar(x, s_sem_values, width, label='S_sem')
        ax2.bar(x + width, s_rhy_values, width, label='S_rhy')
        
        ax2.set_title('各维度得分')
        ax2.set_xlabel('测试用例')
        ax2.set_ylabel('得分')
        ax2.set_xticks(x)
        ax2.set_xticklabels([r['name'][:8] for r in results], rotation=45)
        ax2.legend()
        
        plt.tight_layout()
        plot_path = os.path.join(os.path.dirname(__file__), "output", "cpi_validation_plot.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"可视化图表已保存到: {plot_path}")
        
    except ImportError as e:
        print(f"警告: 无法生成可视化图表，缺少依赖: {e}")


if __name__ == "__main__":
    results, accuracy = run_cpi_validation()
    
    # 输出最终结论
    print("\n" + "="*80)
    print("验证结论")
    print("="*80)
    
    if accuracy >= 80:
        print("\n✓ CPI计算算法验证通过！")
        print("  核心算法能够有效区分音画平行、互补和对位三种关系类型。")
        print("  可以继续推进阶段一（数据底座）的开发。")
    elif accuracy >= 50:
        print("\n~ CPI计算算法基本有效，但需要优化")
        print("  建议调整锚点文本集合或权重参数。")
    else:
        print("\n✗ CPI计算算法需要重新评估")
        print("  建议检查特征提取流程和VA坐标计算方法。")
