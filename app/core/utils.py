import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import cv2
from PIL import Image, ImageEnhance
import json

def setup_logging(level=logging.INFO):
    """设置日志配置"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('app.log', encoding='utf-8')
        ]
    )

def load_image(image_path: str) -> Optional[np.ndarray]:
    """加载图片为numpy数组"""
    try:
        # 使用PIL加载图片（支持更多格式）
        pil_image = Image.open(image_path)
        
        # 转换为RGB（如果是RGBA或灰度图）
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # 转换为numpy数组
        image_array = np.array(pil_image)
        
        # 如果图片有透明度通道，移除它
        if image_array.shape[2] == 4:
            image_array = image_array[:, :, :3]
            
        return image_array
        
    except Exception as e:
        logging.error(f"加载图片失败 {image_path}: {str(e)}")
        return None

def save_image(image_array: np.ndarray, save_path: str, quality: int = 95):
    """保存numpy数组为图片"""
    try:
        # 确保目录存在
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 转换并保存
        pil_image = Image.fromarray(image_array)
        pil_image.save(save_path, quality=quality)
        
        logging.info(f"图片已保存: {save_path}")
        
    except Exception as e:
        logging.error(f"保存图片失败 {save_path}: {str(e)}")

def preprocess_image(image: np.ndarray, target_size: Tuple[int, int] = None) -> np.ndarray:
    """图片预处理"""
    processed = image.copy()
    
    # 调整尺寸
    if target_size is not None:
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # 保持宽高比调整
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 归一化到0-1范围
    processed = processed.astype(np.float32) / 255.0
    
    return processed

def enhance_contrast(image: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """增强图片对比度"""
    pil_image = Image.fromarray(image.astype(np.uint8))
    enhancer = ImageEnhance.Contrast(pil_image)
    enhanced = enhancer.enhance(factor)
    return np.array(enhanced)

def remove_noise(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """去除图片噪声"""
    return cv2.medianBlur(image, kernel_size)

def extract_contours(mask: np.ndarray) -> List[np.ndarray]:
    """从掩膜中提取轮廓"""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    return contours

def calculate_bbox(contour: np.ndarray) -> Tuple[int, int, int, int]:
    """计算轮廓的边界框"""
    x, y, w, h = cv2.boundingRect(contour)
    return (x, y, x + w, y + h)

def calculate_area(contour: np.ndarray) -> float:
    """计算轮廓面积"""
    return cv2.contourArea(contour)

def overlay_mask(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (255, 0, 0), alpha: float = 0.5) -> np.ndarray:
    """在图片上叠加掩膜"""
    result = image.copy()
    
    # 创建彩色掩膜
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color
    
    # 叠加
    cv2.addWeighted(colored_mask, alpha, result, 1 - alpha, 0, result)
    
    return result

def create_color_palette(n_colors: int) -> List[Tuple[int, int, int]]:
    """创建颜色调色板"""
    import colorsys
    
    colors = []
    for i in range(n_colors):
        hue = i / n_colors
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.8)
        colors.append(tuple(int(c * 255) for c in rgb))
    
    return colors

def format_file_size(size_bytes: int) -> str:
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"

def get_image_info(image_path: str) -> Dict[str, Any]:
    """获取图片信息"""
    try:
        with Image.open(image_path) as img:
            return {
                'format': img.format,
                'size': img.size,
                'mode': img.mode,
                'file_size': Path(image_path).stat().st_size
            }
    except Exception as e:
        logging.error(f"获取图片信息失败: {str(e)}")
        return {}

def validate_image_file(file_path: str) -> bool:
    """验证图片文件"""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False

class Timer:
    """计时器类"""
    
    def __init__(self, name: str = ""):
        self.name = name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        elapsed = time.time() - self.start_time
        logging.info(f"{self.name} 耗时: {elapsed:.2f}s")
    
    def elapsed(self) -> float:
        """获取已用时间"""
        if self.start_time is None:
            return 0
        return time.time() - self.start_time