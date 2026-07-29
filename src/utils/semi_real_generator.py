"""
半真实测试数据生成器 (SemiRealGenerator)
=========================================
解决之前 CLIP 嵌入坍塌问题：纯色背景+几何图形导致所有帧的视觉特征
几乎不可区分，锚点匹配 TOP-1 永远是最泛化的锚点（如"a piece of music"）。

本生成器用以下策略让帧在视觉上具备语义性与区分度：

  1. 渐变 + 噪点纹理背景            —— 非纯色，含高频纹理
  2. 场景语义化主色盘                —— 每个情感段有可辨识主色调
     (happy=黄橙田野 / sad=蓝灰雨夜 / violent=暗红火焰 /
      peaceful=青绿湖色 / scary=暗夜紫黑 / exciting=粉红集市)
  3. 每个场景绘制语义化元素集合      —— CLIP 训练集中能见到的常见事物
     如 happy: 太阳、花朵、笑脸 emoji 轮廓
        violent: 锯齿火焰纹、红色飞溅斑点
        peaceful: 水波曲线、山峦剪影、树冠圆形
  4. 随帧做镜头运动 + 元素微位移    —— 保证光流可计算

与 TestDataGenerator 的区别：
  - TestDataGenerator：用于光流/能量等纯算法检验（简单几何）
  - SemiRealGenerator：用于 CLIP 锚点匹配和端到端 CPI 验证（语义纹理）

用法：
    gen = SemiRealGenerator()
    frames = gen.generate_scene("happy", num_frames=5, resolution=(224, 224))
    multi_scene_frames, timestamps, boundaries = gen.generate_film_frames(
        scenes=["happy", "sad", "violent", "peaceful"], frames_per_scene=8
    )
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# ============================================================
# 场景预设：背景渐变 + 语义元素集合
# ============================================================

@dataclass
class ScenePreset:
    """场景视觉预设（每个对应一种情感/叙事氛围）"""
    name: str
    # 背景渐变：(R1,G1,B1) → (R2,G2,B2)
    bg_gradient_from: tuple[int, int, int]
    bg_gradient_to: tuple[int, int, int]
    # 纹理强度：噪点标准差
    noise_sigma: float = 12.0
    # 语义元素列表（由绘制函数渲染）
    semantic_elements: list[str] = field(default_factory=list)
    # 典型锚点：期望 CLIP 从锚点表中能匹配的关键词
    expected_topics: list[str] = field(default_factory=list)


_SCENE_PRESETS: dict[str, ScenePreset] = {
    "happy": ScenePreset(
        name="happy",
        bg_gradient_from=(255, 225, 140),   # 上：暖黄
        bg_gradient_to=(255, 160, 80),      # 下：橙
        noise_sigma=8.0,
        semantic_elements=["sun_circle", "flower_petals", "smiley_face", "field_horizon"],
        expected_topics=["sunny landscape", "happy people smiling", "warm joyful scene"],
    ),
    "sad": ScenePreset(
        name="sad",
        bg_gradient_from=(90, 110, 160),    # 上：灰蓝
        bg_gradient_to=(50, 50, 90),        # 下：深靛蓝
        noise_sigma=14.0,
        semantic_elements=["rain_lines", "silhouette_figure", "dark_cloud", "window_frame"],
        expected_topics=["rainy day", "sad lonely person", "depressing scene"],
    ),
    "violent": ScenePreset(
        name="violent",
        bg_gradient_from=(140, 30, 30),     # 上：暗红
        bg_gradient_to=(40, 0, 0),          # 下：近黑
        noise_sigma=18.0,
        semantic_elements=["jagged_flames", "blood_splats", "broken_glass", "dark_fog"],
        expected_topics=["violent intense action", "fire explosion scene", "horror dark scene"],
    ),
    "peaceful": ScenePreset(
        name="peaceful",
        bg_gradient_from=(180, 210, 190),   # 上：淡青绿
        bg_gradient_to=(80, 140, 130),      # 下：湖水绿
        noise_sigma=7.0,
        semantic_elements=["lake_reflection", "tree_canopy", "mountain_silhouette", "calm_water"],
        expected_topics=["peaceful calm nature", "green mountain landscape", "calm lake reflection"],
    ),
    "scary": ScenePreset(
        name="scary",
        bg_gradient_from=(30, 20, 50),      # 上：紫黑
        bg_gradient_to=(5, 0, 15),          # 下：纯黑
        noise_sigma=22.0,
        semantic_elements=["tall_shadow", "moon_crescent", "dead_branches", "fog_overlay"],
        expected_topics=["scary horror scene", "dark haunted house", "creepy night forest"],
    ),
    "exciting": ScenePreset(
        name="exciting",
        bg_gradient_from=(255, 120, 180),   # 上：粉红
        bg_gradient_to=(180, 50, 90),       # 下：洋红
        noise_sigma=15.0,
        semantic_elements=["sparkles", "confetti", "crowd_silhouettes", "bright_lights"],
        expected_topics=["exciting concert", "party celebration scene", "colorful festival"],
    ),
}


class SemiRealGenerator:
    """
    半真实合成帧生成器

    目标：让 CLIP 视觉嵌入具有区分度，锚点匹配 TOP-1 具有语义相关性。
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._scene_cache: dict[tuple[str, int, int, int, int], list[Image.Image]] = {}

    # ============================================================
    # 主 API
    # ============================================================

    def generate_scene(
        self,
        scene_name: str,
        num_frames: int = 5,
        resolution: tuple[int, int] = (224, 224),
        motion_intensity: Optional[str] = None,
    ) -> list[Image.Image]:
        """
        生成单个场景的帧序列

        Args:
            scene_name: 预设场景名（happy/sad/violent/peaceful/scary/exciting）
            num_frames: 帧数
            resolution: (width, height)
            motion_intensity: 运动强度 smooth|slow|fast|jitter|static，None 则用场景默认

        Returns:
            list[PIL.Image]
        """
        preset = _SCENE_PRESETS.get(scene_name)
        if preset is None:
            raise ValueError(f"未知场景: {scene_name}，可选 {list(_SCENE_PRESETS)}")

        width, height = resolution
        cache_key = (scene_name, num_frames, width, height,
                     self.seed + (hash(motion_intensity) if motion_intensity else 0))
        if cache_key in self._scene_cache:
            return [f.copy() for f in self._scene_cache[cache_key]]

        # 运动策略
        if motion_intensity is None:
            motion_intensity = {
                "happy": "smooth", "sad": "slow", "violent": "fast",
                "peaceful": "static", "scary": "jitter", "exciting": "fast",
            }.get(scene_name, "smooth")

        frames: list[Image.Image] = []
        for i in range(num_frames):
            frames.append(self._render_single_frame(
                preset, i, num_frames, width, height, motion_intensity,
            ))

        self._scene_cache[cache_key] = [f.copy() for f in frames]
        return frames

    def generate_film_frames(
        self,
        scenes: list[str] | None = None,
        frames_per_scene: int = 5,
        resolution: tuple[int, int] = (224, 224),
        fps: float = 2.0,
    ) -> tuple[list[Image.Image], list[float], list[int]]:
        """
        生成多个场景拼接的完整"电影"帧序列

        Returns:
            frames: 全部帧列表
            timestamps: 每帧时间码（秒）
            scene_boundary_indices: 每个场景的起始帧下标
        """
        scenes = scenes or ["happy", "sad", "violent", "peaceful"]
        frames: list[Image.Image] = []
        timestamps: list[float] = []
        boundaries: list[int] = []
        t = 0.0
        for sc in scenes:
            boundaries.append(len(frames))
            sc_frames = self.generate_scene(sc, num_frames=frames_per_scene, resolution=resolution)
            for f in sc_frames:
                frames.append(f)
                timestamps.append(t)
                t += 1.0 / fps
        return frames, timestamps, boundaries

    @property
    def available_scenes(self) -> list[str]:
        return list(_SCENE_PRESETS.keys())

    # ============================================================
    # 单帧渲染流水线
    # ============================================================

    def _render_single_frame(
        self,
        preset: ScenePreset,
        frame_idx: int, total_frames: int,
        width: int, height: int,
        motion: str,
    ) -> Image.Image:
        # 1. 渐变背景
        img = self._render_gradient_bg(preset, width, height)
        # 2. 背景噪点纹理
        img = self._add_noise(img, preset.noise_sigma)
        # 3. 镜头位移（模拟镜头运动）
        cam_dx, cam_dy = self._camera_offset(frame_idx, total_frames, motion, width, height)
        # 4. 语义元素（按相机偏移变换位置）
        img = self._draw_semantic_elements(img, preset, frame_idx, total_frames, cam_dx, cam_dy)
        # 5. 抖动/虚化（按运动类型）
        img = self._apply_motion_mb(img, motion, frame_idx, total_frames)
        return img.convert("RGB")

    @staticmethod
    def _render_gradient_bg(preset: ScenePreset, w: int, h: int) -> Image.Image:
        c1 = np.array(preset.bg_gradient_from, dtype=np.float32)
        c2 = np.array(preset.bg_gradient_to, dtype=np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        arr = c1 * (1 - y) + c2 * y
        arr = np.broadcast_to(arr, (h, w, 3))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    def _add_noise(self, img: Image.Image, sigma: float) -> Image.Image:
        if sigma <= 0:
            return img
        arr = np.array(img, dtype=np.float32)
        noise = self._rng.normal(0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    @staticmethod
    def _camera_offset(
        fi: int, tf: int, motion: str, w: int, h: int
    ) -> tuple[int, int]:
        """模拟相机位移（像素），返回 (dx, dy)，用于绘制语义元素时整体偏移"""
        if motion == "static":
            return 0, 0
        if motion == "smooth":
            return (int(12 * math.sin(2 * math.pi * fi / max(tf, 1))),
                    int(10 * math.cos(2 * math.pi * fi / max(tf, 1))))
        if motion == "slow":
            return (int(4 * fi / max(tf, 1)) - 2,
                    int(5 * math.cos(2 * math.pi * fi / max(tf, 1))))
        if motion == "fast":
            return (int(24 * fi / max(tf, 1)) - 12,
                    int(18 * math.sin(4 * math.pi * fi / max(tf, 1))))
        if motion == "jitter":
            # 伪随机抖动，用 fi 作种子避免每次重绘都变
            r = np.random.default_rng(fi)
            return int(r.uniform(-18, 18)), int(r.uniform(-18, 18))
        return 0, 0

    def _draw_semantic_elements(
        self, img: Image.Image, preset: ScenePreset,
        fi: int, tf: int, cam_dx: int, cam_dy: int,
    ) -> Image.Image:
        draw = ImageDraw.Draw(img)
        w, h = img.size
        cx, cy = w // 2 + cam_dx, h // 2 + cam_dy

        for el in preset.semantic_elements:
            if el == "sun_circle":
                r = min(w, h) // 5
                self._draw_circle(draw, (cx + w // 4, cy - h // 3 + int(3 * math.sin(fi))), r,
                                  (255, 240, 150), outline=(255, 180, 80))
            elif el == "flower_petals":
                # 花朵：6 个圆围绕中心
                fcx, fcy = cx - w // 4, cy + h // 4
                fr = r = min(w, h) // 10
                for k in range(6):
                    ang = 2 * math.pi * k / 6 + 0.2 * fi / max(tf, 1)
                    self._draw_circle(draw,
                                      (int(fcx + 1.5 * fr * math.cos(ang)),
                                       int(fcy + 1.5 * fr * math.sin(ang))),
                                      fr, (255, 120, 180))
                self._draw_circle(draw, (fcx, fcy), fr // 2, (255, 220, 100))
            elif el == "smiley_face":
                r = min(w, h) // 6
                self._draw_circle(draw, (cx, cy - 10), r, (255, 255, 180), outline=(200, 120, 0))
                # 眼睛
                self._draw_circle(draw, (cx - r // 2, cy - r // 2), r // 6, (0, 0, 0))
                self._draw_circle(draw, (cx + r // 2, cy - r // 2), r // 6, (0, 0, 0))
                # 嘴
                box = (cx - r // 2, cy - 8, cx + r // 2, cy + r // 2)
                draw.arc(box, start=20, end=160, fill=(0, 0, 0), width=2)
            elif el == "field_horizon":
                horizon = int(h * 0.65 + cam_dy * 0.1)
                # 地面
                draw.rectangle([0, horizon, w, h], fill=(120, 180, 90))
                # 地平线
                draw.line([(0, horizon), (w, horizon)], fill=(60, 90, 50), width=2)
            elif el == "rain_lines":
                for _ in range(50):
                    x = int(self._rng.uniform(0, w))
                    y1 = int(self._rng.uniform(0, h - 20))
                    draw.line([(x, y1), (x - 2, y1 + 14)], fill=(200, 220, 255), width=1)
            elif el == "silhouette_figure":
                bx, by = cx - 10, cy + 30
                # 头
                self._draw_circle(draw, (bx, by - 14), 8, (20, 20, 30))
                # 身体
                draw.rectangle([bx - 8, by - 6, bx + 8, by + 22], fill=(20, 20, 30))
            elif el == "dark_cloud":
                for i in range(3):
                    self._draw_circle(draw,
                                      (int(w * 0.2) + i * 40, int(h * 0.15 + i * 3)),
                                      20, (40, 40, 60))
            elif el == "window_frame":
                x0, y0 = int(w * 0.15), int(h * 0.15)
                x1, y1 = int(w * 0.85), int(h * 0.75)
                draw.rectangle([x0, y0, x1, y1], outline=(30, 30, 40), width=4)
                draw.line([((x0 + x1) // 2, y0), ((x0 + x1) // 2, y1)], fill=(30, 30, 40), width=3)
                draw.line([(x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2)], fill=(30, 30, 40), width=3)
            elif el == "jagged_flames":
                # 锯齿三角形火焰群
                for i in range(8):
                    bx = int(w * 0.1) + i * (w // 10)
                    top = int(h * 0.3 + self._rng.uniform(-10, 10))
                    bottom = int(h * 0.95)
                    draw.polygon(
                        [(bx, bottom), (bx + w // 20, top), (bx + w // 10, bottom)],
                        fill=(255, 80 + i * 10, 0)
                    )
            elif el == "blood_splats":
                for _ in range(8):
                    c = (int(self._rng.uniform(w * 0.1, w * 0.9)),
                         int(self._rng.uniform(h * 0.1, h * 0.9)))
                    self._draw_circle(draw, c, int(self._rng.uniform(4, 14)), (180, 20, 20))
            elif el == "broken_glass":
                for _ in range(5):
                    a = (int(self._rng.uniform(0, w)), int(self._rng.uniform(0, h)))
                    b = (int(self._rng.uniform(0, w)), int(self._rng.uniform(0, h)))
                    draw.line([a, b], fill=(220, 220, 220), width=1)
            elif el == "dark_fog":
                arr = np.array(img).astype(np.float32)
                arr = arr * 0.7 + np.array([15, 10, 20], dtype=np.float32)
                img_ = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                return img_
            elif el == "lake_reflection":
                horizon = int(h * 0.55)
                # 湖水反射：把上半部分上下翻转+变暗叠加
                upper = img.crop((0, 0, w, horizon))
                upper = upper.transpose(Image.FLIP_TOP_BOTTOM)
                lower = img.crop((0, horizon, w, h))
                overlay = Image.blend(lower, upper.resize(lower.size), 0.35)
                img_ = img.copy()
                img_.paste(overlay, (0, horizon))
                return img_
            elif el == "tree_canopy":
                for i in range(3):
                    bx = int(w * 0.2) + i * (w // 4)
                    by = int(h * 0.5)
                    self._draw_circle(draw, (bx, by), 32, (50, 110, 55))
                    # 树干
                    draw.rectangle([bx - 4, by, bx + 4, by + 40], fill=(90, 60, 30))
            elif el == "mountain_silhouette":
                horizon = int(h * 0.55)
                for i in range(4):
                    left = i * (w // 4)
                    peak = horizon - int(self._rng.uniform(h * 0.15, h * 0.3))
                    draw.polygon(
                        [(left, horizon), (left + w // 8, peak),
                         (left + w // 4, horizon)],
                        fill=(50, 70, 85),
                    )
            elif el == "calm_water":
                horizon = int(h * 0.55)
                for i in range(10):
                    y = horizon + i * (h - horizon) // 10
                    draw.line([(0, y), (w, y + (i % 2) * 2)],
                              fill=(140, 190, 210), width=1)
            elif el == "tall_shadow":
                bx, by = int(w * 0.55 + cam_dx), int(h * 0.35 + cam_dy)
                draw.rectangle([bx, by, bx + 16, by + int(h * 0.45)], fill=(5, 5, 15))
                # 头
                self._draw_circle(draw, (bx + 8, by - 6), 9, (5, 5, 15))
            elif el == "moon_crescent":
                mx, my = int(w * 0.75), int(h * 0.18)
                self._draw_circle(draw, (mx, my), 28, (230, 230, 210))
                # 遮掉一部分形成月牙
                self._draw_circle(draw, (mx + 10, my - 4), 26, (30, 20, 50))
            elif el == "dead_branches":
                start = (int(w * 0.2), int(h * 0.5))
                draw.line([start, (int(w * 0.25), int(h * 0.3))], fill=(30, 20, 30), width=2)
                draw.line([(int(w * 0.25), int(h * 0.3)),
                           (int(w * 0.22), int(h * 0.18))], fill=(30, 20, 30), width=2)
                draw.line([(int(w * 0.25), int(h * 0.3)),
                           (int(w * 0.3), int(h * 0.22))], fill=(30, 20, 30), width=2)
            elif el == "fog_overlay":
                arr = np.array(img).astype(np.float32)
                fog = np.random.default_rng(fi).normal(0, 20, arr.shape).astype(np.float32)
                arr = np.clip(arr * 0.6 + 10 + fog * 0.5, 0, 255).astype(np.uint8)
                return Image.fromarray(arr)
            elif el == "sparkles":
                for _ in range(40):
                    p = (int(self._rng.uniform(0, w)), int(self._rng.uniform(0, h)))
                    c = self._rng.choice([(255, 255, 255), (255, 255, 100), (255, 200, 255)])
                    draw.point(p, fill=tuple(c))
            elif el == "confetti":
                for _ in range(20):
                    x = int(self._rng.uniform(0, w - 10))
                    y = int(self._rng.uniform(0, h - 10))
                    c = tuple(self._rng.integers(80, 255, 3))
                    draw.rectangle([x, y, x + 6, y + 6], fill=c)
            elif el == "crowd_silhouettes":
                base_y = int(h * 0.72)
                for i in range(10):
                    bx = int(w * 0.05) + i * (w // 10)
                    height = int(self._rng.uniform(h * 0.15, h * 0.22))
                    draw.ellipse([bx, base_y - height, bx + w // 14, base_y],
                                 fill=(20, 10, 30))
            elif el == "bright_lights":
                for i in range(6):
                    x = int(w * 0.1) + i * (w // 7)
                    y = int(h * 0.3)
                    for r in (14, 20, 28):
                        draw.ellipse([x - r, y - r, x + r, y + r],
                                     fill=(255, 255, 200, 50) if False else (255, 255, 200))
        return img

    @staticmethod
    def _apply_motion_mb(
        img: Image.Image, motion: str, fi: int, tf: int,
    ) -> Image.Image:
        """按运动策略应用虚化/抖动"""
        if motion in ("fast", "jitter"):
            # 轻微高斯模糊模拟运动模糊
            img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
        return img

    @staticmethod
    def _draw_circle(
        draw: ImageDraw.ImageDraw, center: tuple[int, int], radius: int,
        fill: tuple, outline: tuple | None = None,
    ) -> None:
        cx, cy = center
        box = [cx - radius, cy - radius, cx + radius, cy + radius]
        if outline is not None:
            draw.ellipse(box, fill=fill, outline=outline, width=2)
        else:
            draw.ellipse(box, fill=fill)
