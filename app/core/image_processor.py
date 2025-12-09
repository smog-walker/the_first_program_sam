import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
from typing import List, Dict, Any, Optional, Tuple
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

class ImageProcessor:
    """图像处理器 - 负责图像I/O、预处理和后处理"""
    
    def __init__(self):
        """初始化图像处理器"""
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        logger.info("图像处理器初始化完成")
    
    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        加载图片
        
        Args:
            image_path: 图片路径
            
        Returns:
            numpy数组或None（失败时）
        """
        try:
            if not os.path.exists(image_path):
                logger.error(f"图片文件不存在: {image_path}")
                return None
            
            # 检查文件格式
            file_ext = Path(image_path).suffix.lower()
            if file_ext not in self.supported_formats:
                logger.warning(f"不支持的图片格式: {file_ext}")
            
            # 使用OpenCV加载（保持原始色彩）
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            
            if image is None:
                # 如果OpenCV失败，尝试使用PIL
                try:
                    pil_image = Image.open(image_path)
                    image = np.array(pil_image)
                    
                    # 转换BGR到RGB（如果需要）
                    if len(image.shape) == 3 and image.shape[2] == 3:
                        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                except Exception as e:
                    logger.error(f"使用PIL加载图片失败: {str(e)}")
                    return None
            
            if image is None:
                logger.error(f"无法加载图片: {image_path}")
                return None
            
            logger.info(f"图片加载成功: {image_path}, 尺寸: {image.shape}")
            return image
            
        except Exception as e:
            logger.error(f"加载图片失败 {image_path}: {str(e)}")
            return None
    
    def save_image(self, image: np.ndarray, save_path: str, quality: int = 95):
        """
        保存图片
        
        Args:
            image: 要保存的图片
            save_path: 保存路径
            quality: 图片质量（0-100）
        """
        try:
            # 确保目录存在
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            
            # 保存图片
            success = cv2.imwrite(save_path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            
            if success:
                logger.info(f"图片已保存: {save_path}")
            else:
                logger.error(f"保存图片失败: {save_path}")
                
        except Exception as e:
            logger.error(f"保存图片异常 {save_path}: {str(e)}")
    
    def preprocess(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        图片预处理
        
        Args:
            image: 输入图片
            **kwargs: 预处理参数
            
        Returns:
            预处理后的图片
        """
        processed = image.copy()
        
        # 尺寸调整
        target_size = kwargs.get('target_size')
        if target_size:
            h, w = image.shape[:2]
            target_h, target_w = target_size
            
            # 保持宽高比调整
            scale = min(target_h / h, target_w / w)
            new_h, new_w = int(h * scale), int(w * scale)
            
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 对比度增强
        if kwargs.get('enhance_contrast', False):
            processed = self.enhance_contrast(processed)
        
        # 噪声去除
        if kwargs.get('remove_noise', False):
            kernel_size = kwargs.get('noise_kernel', 3)
            processed = cv2.medianBlur(processed, kernel_size)
        
        # 归一化
        if kwargs.get('normalize', True):
            processed = processed.astype(np.float32) / 255.0
        
        return processed
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """增强对比度"""
        # 使用CLAHE（对比度受限的自适应直方图均衡化）
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def batch_process(self, image_paths: List[str], output_dir: str, **kwargs) -> List[str]:
        """
        批量处理图片
        
        Args:
            image_paths: 图片路径列表
            output_dir: 输出目录
            **kwargs: 处理参数
            
        Returns:
            处理后的图片路径列表
        """
        processed_paths = []
        
        for image_path in image_paths:
            try:
                # 加载图片
                image = self.load_image(image_path)
                if image is None:
                    continue
                
                # 预处理
                processed = self.preprocess(image, **kwargs)
                
                # 生成输出路径
                output_path = Path(output_dir) / f"processed_{Path(image_path).name}"
                
                # 保存处理后的图片
                self.save_image(processed, str(output_path))
                processed_paths.append(str(output_path))
                
                logger.info(f"批量处理完成: {image_path} -> {output_path}")
                
            except Exception as e:
                logger.error(f"批量处理失败 {image_path}: {str(e)}")
                continue
        
        return processed_paths
    
    def extract_metadata(self, image_path: str) -> Dict[str, Any]:
        """提取图片元数据"""
        try:
            with Image.open(image_path) as img:
                return {
                    'format': img.format,
                    'size': img.size,
                    'mode': img.mode,
                    'info': img.info
                }
        except Exception as e:
            logger.error(f"提取元数据失败: {str(e)}")
            return {}
    
    # 后处理方法
    def apply_mask(self, image: np.ndarray, mask: np.ndarray, 
                  color: Tuple[int, int, int] = (0, 255, 0), 
                  alpha: float = 0.5) -> np.ndarray:
        """
        在图片上应用掩膜
        
        Args:
            image: 原始图片
            mask: 掩膜
            color: 掩膜颜色
            alpha: 透明度
            
        Returns:
            叠加后的图片
        """
        result = image.copy()
        
        # 创建彩色掩膜
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color
        
        # 叠加
        cv2.addWeighted(colored_mask, alpha, result, 1 - alpha, 0, result)
        
        return result
    
    def extract_contours(self, mask: np.ndarray) -> List[np.ndarray]:
        """从掩膜中提取轮廓"""
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        return contours
    
    def calculate_bbox(self, contour: np.ndarray) -> Tuple[int, int, int, int]:
        """计算边界框"""
        x, y, w, h = cv2.boundingRect(contour)
        return (x, y, x + w, y + h)
    
    def calculate_area(self, contour: np.ndarray) -> float:
        """计算轮廓面积"""
        return cv2.contourArea(contour)
    
    def visualize_results(self, image: np.ndarray, masks: List[Dict[str, Any]], 
                         show_bbox: bool = True, show_contour: bool = True) -> np.ndarray:
        """
        可视化分割结果
        
        Args:
            image: 原始图片
            masks: 掩膜列表
            show_bbox: 是否显示边界框
            show_contour: 是否显示轮廓
            
        Returns:
            可视化后的图片
        """
        result = image.copy()
        colors = self._generate_colors(len(masks))
        
        for i, mask_data in enumerate(masks):
            mask = mask_data.get('mask')
            contour = mask_data.get('contour')
            bbox = mask_data.get('bbox')
            confidence = mask_data.get('confidence', 0)
            
            color = colors[i]
            
            # 应用掩膜
            if mask is not None:
                result = self.apply_mask(result, mask, color, 0.3)
            
            # 绘制轮廓
            if show_contour and contour is not None:
                cv2.drawContours(result, [np.array(contour)], -1, color, 2)
            
            # 绘制边界框
            if show_bbox and bbox is not None:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
                
                # 添加置信度标签
                label = f"{confidence:.2f}"
                cv2.putText(result, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result
    
    def _generate_colors(self, n_colors: int) -> List[Tuple[int, int, int]]:
        """生成颜色列表"""
        import colorsys
        
        colors = []
        for i in range(n_colors):
            hue = i / n_colors
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.8)
            colors.append(tuple(int(c * 255) for c in rgb))
        
        return colors
    
    def create_composite_image(self, original: np.ndarray, masks: List[Dict[str, Any]]) -> np.ndarray:
        """创建合成图片（原图+掩膜+轮廓）"""
        # 创建可视化结果
        visualized = self.visualize_results(original, masks)
        
        # 如果图片太大，调整尺寸以便显示
        h, w = original.shape[:2]
        if max(h, w) > 1000:
            scale = 1000 / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            visualized = cv2.resize(visualized, (new_w, new_h))
        
        return visualized
    
    def quality_assessment(self, image: np.ndarray) -> Dict[str, float]:
        """图片质量评估"""
        # 计算清晰度（使用拉普拉斯方差）
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 计算对比度
        contrast = gray.std()
        
        # 计算亮度
        brightness = gray.mean()
        
        return {
            'sharpness': float(laplacian_var),
            'contrast': float(contrast),
            'brightness': float(brightness)
        }