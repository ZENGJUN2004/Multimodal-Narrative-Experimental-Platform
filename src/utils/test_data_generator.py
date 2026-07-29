"""
测试数据生成器 (TestDataGenerator)
生成用于CPI验证的合成测试数据
模拟三种典型的音画关系场景：
1. 平行（Parallelism）- 音画情绪一致
2. 互补（Complementarity）- 音画提供不同视角
3. 对位（Counterpoint）- 音画产生强对抗
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class TestDataGenerator:
    """生成合成测试数据"""
    
    def __init__(self, seed=42):
        """初始化生成器"""
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def generate_synthetic_image(self, emotion_type="happy", resolution=(224, 224), frame_index=0, total_frames=1):
        """
        生成合成图像（支持帧序列生成，用于光流计算）
        
        Args:
            emotion_type: 情感类型，可选 "happy", "sad", "violent", "peaceful", "scary"
            resolution: 图像分辨率
            frame_index: 当前帧索引（用于生成运动效果）
            total_frames: 总帧数
        
        Returns:
            PIL.Image: 合成图像
        """
        width, height = resolution
        
        # 根据情感类型设置颜色方案和运动参数
        color_schemes = {
            "happy": {
                "bg_color": (255, 200, 100),  # 暖黄色背景
                "shape_color": (255, 150, 50),
                "text": ":)",
                "text_color": (255, 100, 50),
                "motion_type": "smooth"  # 平滑运动
            },
            "sad": {
                "bg_color": (100, 150, 200),  # 冷蓝色背景
                "shape_color": (100, 100, 150),
                "text": ":(",
                "text_color": (50, 50, 100),
                "motion_type": "slow"  # 慢速运动
            },
            "violent": {
                "bg_color": (100, 50, 50),    # 深红色背景
                "shape_color": (200, 50, 50),
                "text": "!!!",
                "text_color": (255, 255, 255),
                "motion_type": "fast"  # 快速运动
            },
            "peaceful": {
                "bg_color": (150, 200, 150),  # 绿色背景
                "shape_color": (100, 180, 100),
                "text": "~",
                "text_color": (50, 100, 50),
                "motion_type": "static"  # 静态
            },
            "scary": {
                "bg_color": (30, 30, 50),     # 深紫色背景
                "shape_color": (80, 30, 80),
                "text": "O_O",
                "text_color": (200, 50, 200),
                "motion_type": "jitter"  # 抖动运动
            },
            "exciting": {
                "bg_color": (255, 100, 150),  # 粉红背景
                "shape_color": (255, 50, 100),
                "text": "^^",
                "text_color": (200, 0, 50),
                "motion_type": "fast"  # 快速运动
            },
            "melancholic": {
                "bg_color": (150, 150, 180),  # 灰色背景
                "shape_color": (120, 120, 150),
                "text": ":/",
                "text_color": (80, 80, 100),
                "motion_type": "slow"  # 慢速运动
            }
        }
        
        scheme = color_schemes.get(emotion_type, color_schemes["happy"])
        
        # 创建图像
        image = Image.new("RGB", (width, height), scheme["bg_color"])
        draw = ImageDraw.Draw(image)
        
        # 绘制中心形状（圆形或方形），根据帧索引添加运动效果
        center_x, center_y = width // 2, height // 2
        radius = min(width, height) // 4
        
        # 根据运动类型计算偏移量
        motion_offset_x, motion_offset_y = 0, 0
        if scheme["motion_type"] == "smooth":
            # 正弦波平滑运动
            motion_offset_x = int(10 * np.sin(2 * np.pi * frame_index / total_frames))
            motion_offset_y = int(10 * np.cos(2 * np.pi * frame_index / total_frames))
        elif scheme["motion_type"] == "fast":
            # 快速线性运动
            motion_offset_x = int(20 * frame_index / total_frames) - 10
            motion_offset_y = int(15 * np.sin(4 * np.pi * frame_index / total_frames))
        elif scheme["motion_type"] == "slow":
            # 慢速运动
            motion_offset_x = int(5 * frame_index / total_frames) - 2
            motion_offset_y = int(5 * np.cos(2 * np.pi * frame_index / total_frames))
        elif scheme["motion_type"] == "jitter":
            # 随机抖动
            np.random.seed(frame_index)
            motion_offset_x = int(np.random.uniform(-15, 15))
            motion_offset_y = int(np.random.uniform(-15, 15))
        
        center_x += motion_offset_x
        center_y += motion_offset_y
        
        # 根据情感类型绘制不同形状
        if emotion_type in ["happy", "peaceful"]:
            draw.ellipse([center_x - radius, center_y - radius, 
                          center_x + radius, center_y + radius], 
                         fill=scheme["shape_color"])
        elif emotion_type in ["violent", "scary"]:
            draw.rectangle([center_x - radius, center_y - radius, 
                            center_x + radius, center_y + radius], 
                           fill=scheme["shape_color"])
            # 添加一些尖锐的线条
            for i in range(8):
                angle = i * 45 + frame_index * 10  # 旋转效果
                end_x = center_x + int(radius * 1.5 * np.cos(np.radians(angle)))
                end_y = center_y + int(radius * 1.5 * np.sin(np.radians(angle)))
                draw.line([center_x, center_y, end_x, end_y], 
                          fill=(255, 255, 255), width=2)
        else:
            draw.polygon([
                (center_x, center_y - radius),
                (center_x + radius, center_y + radius),
                (center_x - radius, center_y + radius)
            ], fill=scheme["shape_color"])
        
        # 绘制文字
        try:
            font = ImageFont.truetype("arial.ttf", 40)
        except:
            font = ImageFont.load_default()
        
        text_bbox = draw.textbbox((0, 0), scheme["text"], font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        draw.text(
            (center_x - text_width // 2, height - 60), 
            scheme["text"], 
            fill=scheme["text_color"], 
            font=font
        )
        
        return image
    
    def generate_frame_sequence(self, emotion_type="happy", resolution=(224, 224), num_frames=5):
        """
        生成帧序列（用于计算光流motion_score）
        
        Args:
            emotion_type: 情感类型
            resolution: 图像分辨率
            num_frames: 帧数
        
        Returns:
            list: PIL图像帧列表
        """
        frames = []
        for i in range(num_frames):
            frame = self.generate_synthetic_image(emotion_type, resolution, i, num_frames)
            frames.append(frame)
        return frames
    
    def generate_synthetic_audio(self, emotion_type="happy", duration=2.0, sample_rate=48000):
        """
        生成合成音频
        
        Args:
            emotion_type: 情感类型
            duration: 音频时长（秒）
            sample_rate: 采样率
        
        Returns:
            np.ndarray: 音频数据
        """
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        
        # 根据情感类型生成不同的音频特征
        if emotion_type == "happy":
            # 欢快的大调旋律
            freq1 = 523.25  # C5
            freq2 = 659.25  # E5
            freq3 = 783.99  # G5
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.3 +
                     np.sin(2 * np.pi * freq2 * t) * 0.2 +
                     np.sin(2 * np.pi * freq3 * t) * 0.3)
            audio *= np.sin(np.pi * t / duration)  # 淡入淡出
            
        elif emotion_type == "sad":
            # 悲伤的小调旋律
            freq1 = 440.0   # A4
            freq2 = 493.88  # B4
            freq3 = 523.25  # C5
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.4 +
                     np.sin(2 * np.pi * freq2 * t) * 0.2 +
                     np.sin(2 * np.pi * freq3 * t) * 0.3)
            audio *= 0.5 * (1 + np.cos(np.pi * t / duration))  # 平缓包络
            
        elif emotion_type == "violent":
            # 激烈的不和谐音
            freq1 = 220.0
            freq2 = 233.08
            freq3 = 261.63
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.3 +
                     np.sin(2 * np.pi * freq2 * t) * 0.3 +
                     np.sin(2 * np.pi * freq3 * t) * 0.3 +
                     np.random.randn(len(t)) * 0.2)  # 添加噪音
            
        elif emotion_type == "peaceful":
            # 平静的环境音
            freq1 = 220.0   # A3
            freq2 = 329.63  # E4
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.2 +
                     np.sin(2 * np.pi * freq2 * t) * 0.15)
            audio *= np.exp(-t / duration)  # 指数衰减
            
        elif emotion_type == "scary":
            # 恐怖的低频嗡嗡声
            freq1 = 55.0    # A1
            freq2 = 65.41   # C2
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.4 +
                     np.sin(2 * np.pi * freq2 * t) * 0.3)
            # 添加随机的高频尖叫
            scream_times = np.random.uniform(0, duration, 5)
            for st in scream_times:
                scream_mask = np.exp(-((t - st) * 50) ** 2)
                audio += np.sin(2 * np.pi * 1500 * t) * 0.1 * scream_mask
                
        elif emotion_type == "exciting":
            # 激动人心的节奏
            freq1 = 329.63  # E4
            freq2 = 392.0   # G4
            freq3 = 440.0   # A4
            rhythm = np.where(np.mod(t, 0.2) < 0.1, 1.0, 0.5)
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.3 +
                     np.sin(2 * np.pi * freq2 * t) * 0.2 +
                     np.sin(2 * np.pi * freq3 * t) * 0.3) * rhythm
            
        elif emotion_type == "melancholic":
            # 忧郁的慢旋律
            freq1 = 261.63  # C4
            freq2 = 311.13  # D#4
            freq3 = 392.0   # G4
            audio = (np.sin(2 * np.pi * freq1 * t) * 0.3 +
                     np.sin(2 * np.pi * freq2 * t) * 0.2 +
                     np.sin(2 * np.pi * freq3 * t) * 0.3)
            audio *= np.sin(np.pi * t / duration) * 0.5
            
        else:
            # 默认随机噪音
            audio = np.random.randn(len(t)) * 0.1
        
        # 归一化
        audio = audio / np.max(np.abs(audio) + 1e-8)
        
        return audio
    
    def create_test_cases(self):
        """
        创建测试用例
        
        Returns:
            list: 测试用例列表，每个用例包含图像和音频的情感类型，以及预期的CPI范围
        """
        test_cases = [
            # 场景1: 平行（Parallelism）- 音画情绪一致
            {
                "name": "happy_parallel",
                "visual_emotion": "happy",
                "audio_emotion": "happy",
                "expected_cpi_range": (0.0, 0.25),
                "expected_relation": "Parallelism",
                "description": "欢快画面 + 欢快音乐 = 音画同步"
            },
            {
                "name": "sad_parallel",
                "visual_emotion": "sad",
                "audio_emotion": "sad",
                "expected_cpi_range": (0.0, 0.25),
                "expected_relation": "Parallelism",
                "description": "悲伤画面 + 悲伤音乐 = 音画同步"
            },
            {
                "name": "peaceful_parallel",
                "visual_emotion": "peaceful",
                "audio_emotion": "peaceful",
                "expected_cpi_range": (0.0, 0.25),
                "expected_relation": "Parallelism",
                "description": "平静画面 + 平静音乐 = 音画同步"
            },
            
            # 场景2: 互补（Complementarity）- 音画提供不同视角
            {
                "name": "exciting_complement",
                "visual_emotion": "happy",
                "audio_emotion": "exciting",
                "expected_cpi_range": (0.25, 0.65),
                "expected_relation": "Complementarity",
                "description": "欢快画面 + 激动音乐 = 音画互补"
            },
            {
                "name": "peaceful_sad_complement",
                "visual_emotion": "peaceful",
                "audio_emotion": "melancholic",
                "expected_cpi_range": (0.25, 0.65),
                "expected_relation": "Complementarity",
                "description": "平静画面 + 忧郁音乐 = 音画互补"
            },
            
            # 场景3: 对位（Counterpoint）- 音画产生强对抗
            {
                "name": "happy_scary_counterpoint",
                "visual_emotion": "happy",
                "audio_emotion": "scary",
                "expected_cpi_range": (0.65, 1.0),
                "expected_relation": "Counterpoint",
                "description": "欢快画面 + 恐怖音乐 = 音画对位/反讽"
            },
            {
                "name": "peaceful_violent_counterpoint",
                "visual_emotion": "peaceful",
                "audio_emotion": "violent",
                "expected_cpi_range": (0.65, 1.0),
                "expected_relation": "Counterpoint",
                "description": "平静画面 + 激烈音乐 = 音画对位/反讽"
            },
            {
                "name": "sad_happy_counterpoint",
                "visual_emotion": "sad",
                "audio_emotion": "happy",
                "expected_cpi_range": (0.65, 1.0),
                "expected_relation": "Counterpoint",
                "description": "悲伤画面 + 欢快音乐 = 音画对位/反讽"
            },
        ]
        
        return test_cases


# 测试代码
if __name__ == "__main__":
    generator = TestDataGenerator()
    
    # 生成测试用例
    test_cases = generator.create_test_cases()
    
    print("测试用例列表:")
    for i, case in enumerate(test_cases):
        print(f"\n{i+1}. {case['name']}")
        print(f"   描述: {case['description']}")
        print(f"   视觉情感: {case['visual_emotion']}")
        print(f"   音频情感: {case['audio_emotion']}")
        print(f"   预期CPI范围: {case['expected_cpi_range']}")
        print(f"   预期关系: {case['expected_relation']}")
    
    # 生成一个测试图像
    test_image = generator.generate_synthetic_image("happy")
    test_image.save("test_happy_image.png")
    print("\n已生成测试图像: test_happy_image.png")
    
    # 生成测试音频
    import soundfile as sf
    test_audio = generator.generate_synthetic_audio("happy")
    sf.write("test_happy_audio.wav", test_audio, 48000)
    print("已生成测试音频: test_happy_audio.wav")
