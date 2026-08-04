import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
import cv2
from typing import List, Dict, Any, Optional, Tuple
import time
import logging

logger = logging.getLogger(__name__)

class SAMProcessor:
    """SAM模型处理器"""
    
    def __init__(self, model_path: str = None, model_type: str = None, device: str = None, min_mask_area: int = 100, morph_kernel: int = 3):
        """
        初始化SAM处理器
        
        Args:
            model_path: 模型权重路径
            model_type: 模型类型 ('vit_h', 'vit_l', 'vit_b')
            device: 设备 ('cuda' 或 'cpu')
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type or "vit_h"  # 支持动态模型类型
        
        # 默认模型路径
        if model_path is None:
            import os
            if self.model_type == "vit_h":
                model_path = os.path.join(
                    os.path.dirname(__file__), 
                    "..", "data", "models", "sam_vit_h_4b8939.pth"
                )
            elif self.model_type == "vit_l":
                model_path = os.path.join(
                    os.path.dirname(__file__), 
                    "..", "data", "models", "sam_vit_l_0b3195.pth"
                )
            elif self.model_type == "vit_b":
                model_path = os.path.join(
                    os.path.dirname(__file__), 
                    "..", "data", "models", "sam_vit_b_01ec64.pth"
                )
        
        self.model_path = model_path
        self.model = None
        self.predictor = None
        self.min_mask_area = min_mask_area
        self.morph_kernel = morph_kernel
        
        logger.info(f"初始化SAM处理器，模型类型: {self.model_type}, 设备: {self.device}")
    
    def load_model(self):
        """加载SAM模型"""
        if self.model is not None:
            return True
        
        try:
            logger.info(f"正在加载SAM模型: {self.model_path}")
            
            # 加载模型
            self.model = sam_model_registry[self.model_type](checkpoint=self.model_path)
            self.model.to(device=self.device)
            
            # 创建预测器
            self.predictor = SamPredictor(self.model)
            
            logger.info("SAM模型加载完成")
            return True
            
        except Exception as e:
            logger.error(f"加载SAM模型失败: {str(e)}")
            raise
    
    def segment(
        self,
        image: np.ndarray,
        points: Optional[List[List[int]]] = None,
        boxes: Optional[List[List[int]]] = None,
        labels: Optional[List[int]] = None,
        multimask_output: bool = True
    ) -> Dict[str, Any]:
        """
        执行图像分割
        
        Args:
            image: 输入图像 (H, W, 3) 或 (H, W)
            points: 提示点坐标 [[x1, y1], [x2, y2], ...]
            boxes: 提示框坐标 [[x1, y1, x2, y2], ...]
            labels: 提示标签 (0: 背景, 1: 前景)
            multimask_output: 是否输出多个掩膜
            
        Returns:
            分割结果字典
        """
        if self.predictor is None:
            self.load_model()
        
        start_time = time.time()
        
        try:
            # 设置图像（转换为RGB）
            if image is not None and len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image
            self.predictor.set_image(rgb_image)
            
            # 准备输入
            input_points = None
            input_labels = None
            input_boxes = None
            
            if points is not None and len(points) > 0:
                input_points = np.array(points)
                input_labels = np.array(labels) if labels is not None else np.ones(len(points))
            
            if boxes is not None and len(boxes) > 0:
                input_boxes = np.array(boxes[0])
            
            # 执行预测
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=input_boxes,
                multimask_output=multimask_output
            )
            
            # 处理结果
            results = self._process_masks(image, masks, scores)
            
            # 添加处理时间
            processing_time = time.time() - start_time
            results["processing_time"] = processing_time
            results["image_size"] = image.shape[:2]
            
            logger.info(f"分割完成，耗时: {processing_time:.2f}s, 检测到{len(results['masks'])}个区域")
            
            return results
            
        except Exception as e:
            logger.error(f"分割失败: {str(e)}")
            raise
    
    def _process_masks(
        self, 
        image: np.ndarray, 
        masks: np.ndarray, 
        scores: np.ndarray
    ) -> Dict[str, Any]:
        """
        处理掩膜结果
        
        Args:
            masks: 掩膜数组
            scores: 置信度分数
            
        Returns:
            处理后的结果
        """
        results = {
            "masks": [],
            "scores": [],
            "bounding_boxes": [],
            "areas": []
        }
        
        for i, (mask, score) in enumerate(zip(masks, scores)):
            binary_mask = (mask > 0).astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel))
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, k)
            
            contours, _ = cv2.findContours(
                binary_mask, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if len(contours) > 0:
                contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(contour)
                bbox = [x, y, x + w, y + h]
                
                area = cv2.contourArea(contour)
                if area < self.min_mask_area:
                    continue
                
                mask_result = {
                    "id": i + 1,
                    "mask": binary_mask,
                    "contour": contour.tolist(),
                    "bbox": bbox,
                    "area": float(area),
                    "confidence": float(score)
                }
                
                results["masks"].append(mask_result)
                results["scores"].append(float(score))
                results["bounding_boxes"].append(bbox)
                results["areas"].append(float(area))
        
        return results
    
    def segment_automatically(
        self, 
        image: np.ndarray, 
        grid_size: int = 100
    ) -> Dict[str, Any]:
        """
        自动分割（无需手动提示）
        
        Args:
            image: 输入图像
            grid_size: 网格大小
            
        Returns:
            分割结果
        """
        h, w = image.shape[:2]
        
        # 生成网格点
        points = []
        for y in range(grid_size // 2, h, grid_size):
            for x in range(grid_size // 2, w, grid_size):
                points.append([x, y])
        
        # 使用所有点作为前景
        labels = [1] * len(points)
        
        return self.segment(image, points, None, labels, multimask_output=True)
    
    def cleanup(self):
        """清理资源"""
        if self.model is not None:
            del self.model
            self.model = None
            self.predictor = None
            torch.cuda.empty_cache()
            logger.info("SAM模型资源已释放")
