"""
影视叙事锚点文本集合 (Text-Anchor Set)
用于跨模态共享空间映射的中介桥梁
覆盖情感极性、场景类型、叙事张力、视听风格等维度
"""

# ========== 情感维度 (Valence-Arousal) ==========
EMOTION_ANCHORS = [
    # 高愉悦度 - 高唤醒度
    "joyful and energetic scene",
    "happy celebration",
    "exciting action sequence",
    "romantic and passionate moment",
    "triumphant victory",
    
    # 高愉悦度 - 低唤醒度
    "peaceful and serene scene",
    "calm contemplation",
    "warm nostalgic memory",
    "gentle love scene",
    "content tranquility",
    
    # 低愉悦度 - 高唤醒度
    "violent and intense scene",
    "horrifying nightmare",
    "dramatic confrontation",
    "anxious tension",
    "aggressive conflict",
    
    # 低愉悦度 - 低唤醒度
    "sad and melancholic scene",
    "gloomy despair",
    "somber funeral",
    "lonely isolation",
    "depressing atmosphere",
]

# ========== 场景类型 (Scene Types) ==========
SCENE_TYPE_ANCHORS = [
    "action chase scene",
    "romantic love scene",
    "mystery investigation",
    "comedy funny moment",
    "drama emotional conflict",
    "horror scary scene",
    "thriller suspense scene",
    "war battlefield",
    "crime heist",
    "sci-fi futuristic city",
    "fantasy magical world",
    "historical period drama",
    "documentary interview",
    "musical dance number",
    "sports competition",
]

# ========== 叙事张力 (Narrative Tension) ==========
TENSION_ANCHORS = [
    "high tension suspense",
    "climax dramatic peak",
    "rising action building",
    "calm before storm",
    "anticipation and dread",
    "emotional release",
    "subtle undercurrent tension",
    "explosive confrontation",
    "slow burn tension",
    "sudden shocking twist",
]

# ========== 镜头语言 (Cinematography) ==========
CINEMATOGRAPHY_ANCHORS = [
    "extreme close-up intense emotion",
    "wide establishing shot",
    "slow motion dramatic effect",
    "fast cut chaotic scene",
    "long take immersive",
    "dolly shot moving perspective",
    "handheld shaky camera",
    "extreme wide shot vastness",
    "close-up intimate moment",
    "tracking shot following action",
]

# ========== 音乐风格 (Music Style) ==========
MUSIC_STYLE_ANCHORS = [
    "orchestral epic score",
    "minimalist piano melody",
    "electronic synth wave",
    "jazz improvisation",
    "classical symphony",
    "rock energetic guitar",
    "ambient atmospheric soundscape",
    "dissonant atonal music",
    "romantic violin concerto",
    "tension-building drone",
]

# ========== 声学氛围 (Acoustic Atmosphere) ==========
ATMOSPHERE_ANCHORS = [
    "quiet whispering",
    "loud explosive noise",
    "echoing empty space",
    "busy crowded environment",
    "suspenseful silence",
    "chaotic overlapping sounds",
    "melodic harmonious music",
    "dissonant jarring sounds",
    "ominous low frequency rumble",
    "serene natural sounds",
]

# ========== 色彩与光影 (Color & Lighting) ==========
COLOR_LIGHT_ANCHORS = [
    "bright colorful vibrant scene",
    "dark moody dim lighting",
    "high contrast chiaroscuro",
    "warm golden hour lighting",
    "cold blue tinted scene",
    "saturated vivid colors",
    "desaturated muted tones",
    "neon lights urban night",
    "natural daylight scene",
    "harsh shadow dramatic lighting",
]

# ========== 完整锚点集合 ==========
ALL_ANCHOR_TEXTS = (
    EMOTION_ANCHORS +
    SCENE_TYPE_ANCHORS +
    TENSION_ANCHORS +
    CINEMATOGRAPHY_ANCHORS +
    MUSIC_STYLE_ANCHORS +
    ATMOSPHERE_ANCHORS +
    COLOR_LIGHT_ANCHORS
)

# 锚点统计信息
def get_anchor_stats():
    stats = {
        "total": len(ALL_ANCHOR_TEXTS),
        "categories": {
            "emotion": len(EMOTION_ANCHORS),
            "scene_type": len(SCENE_TYPE_ANCHORS),
            "tension": len(TENSION_ANCHORS),
            "cinematography": len(CINEMATOGRAPHY_ANCHORS),
            "music_style": len(MUSIC_STYLE_ANCHORS),
            "atmosphere": len(ATMOSPHERE_ANCHORS),
            "color_light": len(COLOR_LIGHT_ANCHORS),
        }
    }
    return stats

if __name__ == "__main__":
    stats = get_anchor_stats()
    print(f"锚点文本集合统计:")
    print(f"  总锚点数: {stats['total']}")
    print(f"  分类分布:")
    for cat, count in stats['categories'].items():
        print(f"    - {cat}: {count}")
