"""
多模态特征提取器 (MultimodalFeatureExtractor)
集成CLIP视觉特征提取与CLAP音频特征提取
提供统一的跨模态特征提取接口
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import librosa

# CLIP相关导入
import open_clip
from open_clip import tokenizer

# CLAP相关导入（使用transformers库）
from transformers import ClapModel, ClapProcessor


class MultimodalFeatureExtractor:
    def __init__(self, clip_model_name="ViT-B-32", clip_pretrained="laion2b_s34b_b79k",
                 clap_model_name="laion/clap-htsat-unfused"):
        """
        初始化多模态特征提取器
        
        Args:
            clip_model_name: CLIP模型名称，如 "ViT-B-32", "ViT-L-14"
            clip_pretrained: CLIP预训练权重名称
            clap_model_name: CLAP模型名称（从HuggingFace加载）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # CLIP模型初始化
        print(f"加载CLIP模型: {clip_model_name}")
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            clip_model_name, 
            pretrained=clip_pretrained,
            device=self.device
        )
        self.clip_model.eval()
        self.clip_tokenizer = tokenizer._tokenizer
        
        # CLAP模型初始化（使用transformers库）
        print(f"加载CLAP模型: {clap_model_name}")
        self.clap_processor = ClapProcessor.from_pretrained(clap_model_name)
        self.clap_model = ClapModel.from_pretrained(clap_model_name)
        self.clap_model = self.clap_model.to(self.device)
        self.clap_model.eval()
        
        print(f"多模态特征提取器已初始化，设备: {self.device}")
    
    def extract_visual_feature(self, image_path):
        """
        从图像提取CLIP视觉特征
        
        Args:
            image_path: 图像文件路径
        
        Returns:
            visual_feat: 视觉特征向量，形状 [D_v]
        """
        image = Image.open(image_path).convert("RGB")
        image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            visual_feat = self.clip_model.encode_image(image_input)
            visual_feat = F.normalize(visual_feat, dim=-1)
        
        return visual_feat.squeeze().cpu()
    
    def extract_visual_features_from_frames(self, frames):
        """
        从图像帧列表提取CLIP视觉特征
        
        Args:
            frames: PIL图像帧列表
        
        Returns:
            visual_feats: 视觉特征矩阵，形状 [N, D_v]
        """
        image_inputs = torch.stack([self.clip_preprocess(frame.convert("RGB")) for frame in frames])
        image_inputs = image_inputs.to(self.device)
        
        with torch.no_grad():
            visual_feats = self.clip_model.encode_image(image_inputs)
            visual_feats = F.normalize(visual_feats, dim=-1)
        
        return visual_feats.cpu()
    
    def extract_audio_feature(self, audio_path, sample_rate=48000):
        """
        从音频文件提取CLAP音频特征
        
        Args:
            audio_path: 音频文件路径 (wav, mp3等)
            sample_rate: 采样率（CLAP模型需要48000Hz）
        
        Returns:
            audio_feat: 音频特征向量，形状 [D_a]
        """
        # 先读取音频文件
        audio_data, sr = librosa.load(audio_path, sr=sample_rate)
        
        # 使用CLAP处理器处理音频数据
        audio_inputs = self.clap_processor(audio=audio_data, sampling_rate=sample_rate, return_tensors="pt")
        audio_inputs = {k: v.to(self.device) for k, v in audio_inputs.items()}
        
        with torch.no_grad():
            audio_outputs = self.clap_model.get_audio_features(**audio_inputs)
            # 提取实际的特征张量
            if isinstance(audio_outputs, torch.Tensor):
                audio_feat = audio_outputs
            elif hasattr(audio_outputs, 'audio_embeds'):
                audio_feat = audio_outputs.audio_embeds
            elif hasattr(audio_outputs, 'pooler_output'):
                audio_feat = audio_outputs.pooler_output
            elif hasattr(audio_outputs, 'last_hidden_state'):
                audio_feat = audio_outputs.last_hidden_state[:, 0, :]
            else:
                audio_feat = audio_outputs
            audio_feat = F.normalize(audio_feat, dim=-1)
        
        return audio_feat.squeeze().cpu()
    
    def extract_audio_feature_from_array(self, audio_array, sample_rate=48000):
        """
        从音频数组提取CLAP音频特征
        
        Args:
            audio_array: 音频数据数组
            sample_rate: 采样率（CLAP模型需要48000Hz）
        
        Returns:
            audio_feat: 音频特征向量，形状 [D_a]
        """
        # 使用CLAP处理器处理音频数组
        audio_inputs = self.clap_processor(audio=audio_array, sampling_rate=sample_rate, return_tensors="pt")
        audio_inputs = {k: v.to(self.device) for k, v in audio_inputs.items()}
        
        with torch.no_grad():
            audio_outputs = self.clap_model.get_audio_features(**audio_inputs)
            # 提取实际的特征张量
            if isinstance(audio_outputs, torch.Tensor):
                audio_feat = audio_outputs
            elif hasattr(audio_outputs, 'audio_embeds'):
                audio_feat = audio_outputs.audio_embeds
            elif hasattr(audio_outputs, 'pooler_output'):
                audio_feat = audio_outputs.pooler_output
            elif hasattr(audio_outputs, 'last_hidden_state'):
                audio_feat = audio_outputs.last_hidden_state[:, 0, :]
            else:
                audio_feat = audio_outputs
            audio_feat = F.normalize(audio_feat, dim=-1)
        
        return audio_feat.squeeze().cpu()
    
    def encode_text_clip(self, texts):
        """
        使用CLIP编码文本
        
        Args:
            texts: 文本字符串或文本列表
        
        Returns:
            text_embeds: 文本嵌入矩阵，形状 [N, D_v]
        """
        if isinstance(texts, str):
            texts = [texts]
        
        text_tokens = open_clip.tokenize(texts).to(self.device)
        
        with torch.no_grad():
            text_embeds = self.clip_model.encode_text(text_tokens)
            text_embeds = F.normalize(text_embeds, dim=-1)
        
        return text_embeds.cpu()
    
    def encode_text_clap(self, texts):
        """
        使用CLAP编码文本
        
        Args:
            texts: 文本字符串或文本列表
        
        Returns:
            text_embeds: 文本嵌入矩阵，形状 [N, D_a]
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # 使用CLAP处理器编码文本
        text_inputs = self.clap_processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        
        with torch.no_grad():
            text_outputs = self.clap_model.get_text_features(**text_inputs)
            # 提取实际的特征张量
            if hasattr(text_outputs, 'text_embeds'):
                text_embeds = text_outputs.text_embeds
            elif hasattr(text_outputs, 'pooler_output'):
                text_embeds = text_outputs.pooler_output
            else:
                text_embeds = text_outputs
            text_embeds = F.normalize(text_embeds, dim=-1)
        
        return text_embeds.cpu()
    
    def compute_va_coordinates(self, text_embeds, model_type="clip"):
        """
        计算文本嵌入的Valence-Arousal坐标
        
        使用预定义的情感锚点进行投影计算VA坐标。
        
        Args:
            text_embeds: 文本嵌入矩阵，形状 [N, D]
            model_type: "clip" 或 "clap"
        
        Returns:
            va_coords: VA坐标列表，每个元素为 [valence, arousal]
        """
        # 情感锚点文本
        valence_anchors_positive = ["happy", "joyful", "pleased", "content", "cheerful"]
        valence_anchors_negative = ["sad", "unhappy", "depressed", "gloomy", "miserable"]
        arousal_anchors_high = ["excited", "energetic", "intense", "agitated", "nervous"]
        arousal_anchors_low = ["calm", "relaxed", "serene", "peaceful", "quiet"]
        
        # 编码情感锚点
        if model_type == "clip":
            pos_valence_embeds = self.encode_text_clip(valence_anchors_positive).mean(dim=0)
            neg_valence_embeds = self.encode_text_clip(valence_anchors_negative).mean(dim=0)
            high_arousal_embeds = self.encode_text_clip(arousal_anchors_high).mean(dim=0)
            low_arousal_embeds = self.encode_text_clip(arousal_anchors_low).mean(dim=0)
        else:  # clap
            pos_valence_embeds = self.encode_text_clap(valence_anchors_positive).mean(dim=0)
            neg_valence_embeds = self.encode_text_clap(valence_anchors_negative).mean(dim=0)
            high_arousal_embeds = self.encode_text_clap(arousal_anchors_high).mean(dim=0)
            low_arousal_embeds = self.encode_text_clap(arousal_anchors_low).mean(dim=0)
        
        # 计算VA坐标
        va_coords = []
        for embed in text_embeds:
            # Valence: 与正情感锚点的相似度减去与负情感锚点的相似度
            valence_pos_sim = F.cosine_similarity(embed, pos_valence_embeds, dim=0).item()
            valence_neg_sim = F.cosine_similarity(embed, neg_valence_embeds, dim=0).item()
            valence = valence_pos_sim - valence_neg_sim
            
            # Arousal: 与高唤醒锚点的相似度减去与低唤醒锚点的相似度
            arousal_high_sim = F.cosine_similarity(embed, high_arousal_embeds, dim=0).item()
            arousal_low_sim = F.cosine_similarity(embed, low_arousal_embeds, dim=0).item()
            arousal = arousal_high_sim - arousal_low_sim
            
            # 归一化到 [-1, 1]
            valence = max(min(valence, 1.0), -1.0)
            arousal = max(min(arousal, 1.0), -1.0)
            
            va_coords.append([valence, arousal])
        
        return va_coords
    
    def compute_audio_energy_score(self, audio_path, sample_rate=44100):
        """
        计算音频能量分数（用于S_rhy计算）
        
        使用统计归一化替代简单的RMS×10，避免能量饱和问题。
        
        Args:
            audio_path: 音频文件路径
            sample_rate: 采样率
        
        Returns:
            energy_score: 归一化的音频能量分数 (0-1)
        """
        y, sr = librosa.load(audio_path, sr=sample_rate)
        
        # 计算RMS能量序列
        rms = librosa.feature.rms(y=y)
        
        # 计算统计特征
        rms_mean = np.mean(rms)
        rms_std = np.std(rms)
        rms_max = np.max(rms)
        
        # 使用均值/最大值比率进行归一化
        # 这种方式更鲁棒，避免能量饱和
        if rms_max > 0:
            normalized = rms_mean / rms_max
        else:
            normalized = 0.0
        
        # 应用非线性映射增强区分度
        # 使用sigmoid函数增强中间值的区分度
        normalized = 1 / (1 + np.exp(-10 * (normalized - 0.5)))
        
        # 确保在[0,1]范围内
        energy_score = min(max(normalized, 0.0), 1.0)
        
        return float(energy_score)
    
    def compute_motion_score(self, frame1, frame2):
        """
        计算两帧之间的运动分数（用于S_rhy计算）
        
        Args:
            frame1, frame2: PIL图像帧
        
        Returns:
            motion_score: 归一化的运动分数 (0-1)
        """
        import cv2
        
        # 转换为灰度图
        gray1 = cv2.cvtColor(np.array(frame1), cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(np.array(frame2), cv2.COLOR_RGB2GRAY)
        
        # 计算光流
        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # 计算光流幅度
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        motion_score = np.mean(magnitude)
        
        # 归一化
        motion_score = min(max(motion_score / 10, 0.0), 1.0)
        
        return float(motion_score)
    
    def extract_features_for_analysis(self, image_path, audio_path):
        """
        提取完整的分析所需特征
        
        Args:
            image_path: 图像文件路径
            audio_path: 音频文件路径
        
        Returns:
            dict: 包含视觉特征、音频特征、VA坐标等
        """
        # 提取特征
        visual_feat = self.extract_visual_feature(image_path)
        audio_feat = self.extract_audio_feature(audio_path)
        
        # 计算VA坐标（基于最匹配的锚点）
        # 这里简化处理，直接计算特征本身的VA投影
        # 实际应用中可能需要更复杂的方法
        
        # 计算音频能量分数
        audio_energy_score = self.compute_audio_energy_score(audio_path)
        
        # 默认运动分数（单帧无法计算，需要相邻帧）
        motion_score = 0.5
        
        return {
            "visual_feat": visual_feat,
            "audio_feat": audio_feat,
            "audio_energy_score": audio_energy_score,
            "motion_score": motion_score,
        }


# 测试代码
if __name__ == "__main__":
    import os
    
    # 创建特征提取器
    extractor = MultimodalFeatureExtractor()
    
    # 测试文本编码
    test_texts = ["happy joyful scene", "sad depressing scene"]
    clip_embeds = extractor.encode_text_clip(test_texts)
    clap_embeds = extractor.encode_text_clap(test_texts)
    
    print(f"CLIP文本嵌入形状: {clip_embeds.shape}")
    print(f"CLAP文本嵌入形状: {clap_embeds.shape}")
    
    # 测试VA坐标计算
    clip_va = extractor.compute_va_coordinates(clip_embeds, model_type="clip")
    clap_va = extractor.compute_va_coordinates(clap_embeds, model_type="clap")
    
    print(f"\nCLIP VA坐标: {clip_va}")
    print(f"CLAP VA坐标: {clap_va}")
    
    # 如果有测试文件，测试特征提取
    test_image = "test_image.jpg"
    test_audio = "test_audio.wav"
    
    if os.path.exists(test_image) and os.path.exists(test_audio):
        features = extractor.extract_features_for_analysis(test_image, test_audio)
        print(f"\n视觉特征形状: {features['visual_feat'].shape}")
        print(f"音频特征形状: {features['audio_feat'].shape}")
        print(f"音频能量分数: {features['audio_energy_score']}")
    else:
        print("\n提示: 如需测试完整特征提取，请提供 test_image.jpg 和 test_audio.wav 文件")
