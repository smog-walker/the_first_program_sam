"""
YOLO+SAM集成核心模块 - 实现自动矿石检测和精确分割
"""

import torch
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
import time

logger = logging.getLogger(__name__)


class YOLOSAMIntegrator:
    """YOLO和SAM集成器 - 核心处理模块"""
    
    def __init__(self, yolo_model_path: str = None, sam_model_path: str = None, 
                 device: str = None, imgsz: int = 640, conf: float = 0.5, 
                 iou: float = 0.5, half: bool = False, fast_mode: bool = False,
                 conf_gate: float = 0.7, min_box_area: int = 2500):
        """
        初始化集成器
        
        Args:
            yolo_model_path: YOLO模型路径
            sam_model_path: SAM模型路径
            device: 运行设备
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.yolo_model = None
        self.sam_processor = None
        self.models_loaded = False
        self.ultralytics_available = False
        
        # 矿石类别映射
        self.mineral_classes = {
            0: '石英',      # Quartz
            1: '方解石',    # Calcite
            2: '黄铁矿',    # Pyrite
            3: '赤铁矿',    # Hematite
            4: '磁铁矿',    # Magnetite
            5: '长石',      # Feldspar
            6: '云母',      # Mica
            7: '其他矿石'   # Other minerals
        }
        
        # 检测参数
        self.confidence_threshold = conf
        self.iou_threshold = iou
        self.imgsz = imgsz
        self.half = half
        self.fast_mode = fast_mode
        self.conf_gate = conf_gate
        self.min_box_area = min_box_area
        self.show_contour = True
        self.quality_level = 7
        
        # 加载模型
        self._load_models(yolo_model_path, sam_model_path)
    
    def _load_models(self, yolo_path: str, sam_path: str):
        """加载YOLO和SAM模型"""
        try:
            # 加载YOLO模型
            self._load_yolo_model(yolo_path)
            
            # 加载SAM模型
            self._load_sam_model(sam_path)
            
            self.models_loaded = True
            logger.info("YOLO和SAM模型加载完成")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            self.models_loaded = False
    
    def _load_yolo_model(self, model_path: str):
        try:
            from ultralytics import YOLO
            default_model = "yolov8n.pt"
            path = model_path or default_model
            self.yolo_model = YOLO(path)
            self.ultralytics_available = True
            try:
                names = getattr(self.yolo_model.model, "names", None)
                if names:
                    if isinstance(names, dict):
                        self.mineral_classes = {int(k): v for k, v in names.items()}
                    elif isinstance(names, (list, tuple)):
                        self.mineral_classes = {i: str(names[i]) for i in range(len(names))}
            except Exception:
                pass
            logger.info("YOLO模型初始化完成")
        except Exception as e:
            self.yolo_model = "yolo_simulation"
            self.ultralytics_available = False
            logger.info("YOLO模型初始化为模拟模式")
    
    def _load_sam_model(self, model_path: str):
        """加载SAM模型"""
        try:
            # 导入SAM相关模块
            from .sam_model import SAMProcessor
            
            # 加载SAM处理器
            self.sam_processor = SAMProcessor(model_path=model_path, device=self.device, min_mask_area=50, morph_kernel=3)
            self.sam_processor.load_model()
            
            logger.info("SAM模型加载完成")
            
        except Exception as e:
            logger.error(f"SAM模型加载失败: {e}")
            raise
    
    def process_image(self, image: np.ndarray) -> Dict:
        """
        处理单张图像 - 完整的YOLO检测+SAM分割流程
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            处理结果字典
        """
        if not self.models_loaded:
            raise RuntimeError("模型未加载，无法进行处理")
        
        start_time = time.time()
        
        try:
            # 步骤1: YOLO检测矿石目标
            detection_results = self._yolo_detection(image)
            
            # 步骤2: SAM精确分割
            segmentation_results = self._sam_segmentation(image, detection_results)
            
            # 步骤3: 结果融合和分析
            final_results = self._fuse_results(detection_results, segmentation_results)
            
            # 计算处理时间
            processing_time = time.time() - start_time
            final_results['processing_time'] = processing_time
            
            logger.info(f"图像处理完成，耗时: {processing_time:.2f}s, "
                       f"检测到 {len(detection_results['boxes'])} 个目标")
            
            return final_results
            
        except Exception as e:
            logger.error(f"图像处理失败: {e}")
            raise
    
    def _yolo_detection(self, image: np.ndarray) -> Dict:
        if self.ultralytics_available:
            device_arg = 0 if self.device == 'cuda' else 'cpu'
            results = self.yolo_model.predict(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=device_arg,
                half=True if self.device == 'cuda' else False,
                verbose=False
            )
            boxes = []
            confidences = []
            class_ids = []
            if results:
                r = results[0]
                for b in r.boxes:
                    xyxy = b.xyxy[0].tolist()
                    x1, y1, x2, y2 = xyxy
                    boxes.append([int(x1), int(y1), int(x2), int(y2)])
                    confidences.append(float(b.conf.item()))
                    class_ids.append(int(b.cls.item()))
            # 若无检测，尝试降阈值与增大尺寸进行一次回退检测
            if len(boxes) == 0:
                try:
                    fallback_conf = max(0.25, float(self.confidence_threshold) * 0.5)
                    fallback_imgsz = min(1280, int(self.imgsz * 1.5))
                    r2 = self.yolo_model.predict(
                        image,
                        conf=fallback_conf,
                        iou=self.iou_threshold,
                        imgsz=fallback_imgsz,
                        device=device_arg,
                        half=True if self.device == 'cuda' else False,
                        verbose=False
                    )
                    if r2:
                        rr = r2[0]
                        for b in rr.boxes:
                            xyxy = b.xyxy[0].tolist()
                            x1, y1, x2, y2 = xyxy
                            boxes.append([int(x1), int(y1), int(x2), int(y2)])
                            confidences.append(float(b.conf.item()))
                            class_ids.append(int(b.cls.item()))
                except Exception:
                    pass
            return {
                'boxes': boxes,
                'confidences': confidences,
                'class_ids': class_ids,
                'mineral_names': [self.mineral_classes.get(cid, '未知') for cid in class_ids]
            }
        height, width = image.shape[:2]
        boxes = []
        confidences = []
        class_ids = []
        num_detections = max(2, min(8, (height * width) // (200*200)))
        for i in range(num_detections):
            w = np.random.randint(80, min(300, width//2))
            h = np.random.randint(80, min(300, height//2))
            x = np.random.randint(0, width - w)
            y = np.random.randint(0, height - h)
            box = [x, y, x + w, y + h]
            confidence = np.random.uniform(0.6, 0.95)
            class_id = np.random.randint(0, len(self.mineral_classes))
            boxes.append(box)
            confidences.append(confidence)
            class_ids.append(class_id)
        return {
            'boxes': boxes,
            'confidences': confidences,
            'class_ids': class_ids,
            'mineral_names': [self.mineral_classes.get(cid, '未知') for cid in class_ids]
        }
    
    def _sam_segmentation(self, image: np.ndarray, detection_results: Dict) -> List[Dict]:
        """SAM精确分割"""
        segmentation_results = []
        
        for i, box in enumerate(detection_results['boxes']):
            try:
                x1, y1, x2, y2 = box
                area = max(0, (x2 - x1) * (y2 - y1))
                conf_v = detection_results['confidences'][i]
                if self.fast_mode and (conf_v < self.conf_gate or area < self.min_box_area):
                    mask_result = {
                        'masks': []
                    }
                else:
                    h, w = image.shape[:2]
                    ex = int(0.1 * (x2 - x1))
                    ey = int(0.1 * (y2 - y1))
                    nx1 = max(0, x1 - ex)
                    ny1 = max(0, y1 - ey)
                    nx2 = min(w - 1, x2 + ex)
                    ny2 = min(h - 1, y2 + ey)
                    pts = []
                    q = int(getattr(self, 'quality_level', 7))
                    q = 1 if q < 1 else (10 if q > 10 else q)
                    shrink_factor = 0.25 - 0.015 * q
                    bw = x2 - x1
                    bh = y2 - y1
                    sx1 = int(max(nx1, x1 + bw * shrink_factor))
                    sy1 = int(max(ny1, y1 + bh * shrink_factor))
                    sx2 = int(min(nx2, x2 - bw * shrink_factor))
                    sy2 = int(min(ny2, y2 - bh * shrink_factor))
                    if sx2 <= sx1:
                        sx1, sx2 = nx1, nx2
                    if sy2 <= sy1:
                        sy1, sy2 = ny1, ny2

                    box_area = max(0, (x2 - x1) * (y2 - y1))
                    gx = 2 if q <= 7 else 3
                    gy = 2 if q <= 7 else 3
                    if box_area > 5000:
                        for yy in np.linspace(sy1 + 1, sy2 - 1, gy):
                            for xx in np.linspace(sx1 + 1, sx2 - 1, gx):
                                pts.append([int(xx), int(yy)])
                    else:
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        pts.append([cx, cy])
                        if q >= 8:
                            d = max(2, int(min(bw, bh) * 0.08))
                            pts.append([max(nx1, cx - d), cy])
                            pts.append([min(nx2, cx + d), cy])
                            pts.append([cx, max(ny1, cy - d)])
                            pts.append([cx, min(ny2, cy + d)])

                    labels = [1] * len(pts)
                    mask_result = self.sam_processor.segment(image, points=pts, boxes=[[nx1, ny1, nx2, ny2]], labels=labels, multimask_output=False)
                    if mask_result and 'masks' in mask_result and isinstance(mask_result['masks'], list) and len(mask_result['masks']) > 1:
                        try:
                            best = max(mask_result['masks'], key=lambda m: (float(m.get('confidence', 0)), float(m.get('area', 0))))
                            mask_result['masks'] = [best]
                        except Exception:
                            mask_result['masks'] = mask_result['masks'][:1]
                
                # 添加检测信息
                mask_result['detection_info'] = {
                    'box': box,
                    'confidence': detection_results['confidences'][i],
                    'class_id': detection_results['class_ids'][i],
                    'mineral_type': detection_results['mineral_names'][i]
                }
                
                segmentation_results.append(mask_result)
                
            except Exception as e:
                logger.warning(f"目标 {i} 的分割失败: {e}")
        
        return segmentation_results
    
    def _fuse_results(self, detection_results: Dict, segmentation_results: List[Dict]) -> Dict:
        """融合检测和分割结果"""
        # 统计信息
        total_detections = len(detection_results['boxes'])
        successful_segmentations = len(segmentation_results)
        
        # 矿物分布统计
        mineral_distribution = {}
        for mineral_name in detection_results['mineral_names']:
            mineral_distribution[mineral_name] = mineral_distribution.get(mineral_name, 0) + 1
        
        # 面积统计
        total_area = 0
        areas = []
        for result in segmentation_results:
            if 'masks' in result and result['masks']:
                area = result['masks'][0].get('area', 0)
                total_area += area
                areas.append(area)
        
        return {
            'detection_results': detection_results,
            'segmentation_results': segmentation_results,
            'statistics': {
                'total_detections': total_detections,
                'successful_segmentations': successful_segmentations,
                'success_rate': successful_segmentations / total_detections if total_detections > 0 else 0,
                'mineral_distribution': mineral_distribution,
                'total_area': total_area,
                'average_area': np.mean(areas) if areas else 0,
                'unique_minerals': len(set(detection_results['mineral_names']))
            },
            'image_info': {
                'height': detection_results['boxes'][0][3] - detection_results['boxes'][0][1] if detection_results['boxes'] else 0,
                'width': detection_results['boxes'][0][2] - detection_results['boxes'][0][0] if detection_results['boxes'] else 0
            }
        }
    
    def batch_process(self, image_paths: List[str]) -> List[Dict]:
        """批量处理多张图像"""
        results = []
        
        for i, image_path in enumerate(image_paths):
            try:
                # 加载图像
                image = cv2.imread(image_path)
                if image is None:
                    logger.warning(f"无法加载图像: {image_path}")
                    continue
                
                # 处理图像
                result = self.process_image(image)
                result['image_path'] = image_path
                result['batch_index'] = i + 1
                
                results.append(result)
                
                logger.info(f"批量处理进度: {i+1}/{len(image_paths)} - {image_path}")
                
            except Exception as e:
                logger.error(f"处理图像失败 {image_path}: {e}")
                # 添加错误结果
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'batch_index': i + 1
                })
        
        return results
    
    def visualize_results(self, image: np.ndarray, results: Dict) -> np.ndarray:
        """可视化处理结果"""
        result_image = image.copy()
        
        # 绘制检测框和分割结果
        for i, seg_result in enumerate(results.get('segmentation_results', [])):
            detection_info = seg_result.get('detection_info', {})
            
            # 获取边界框和矿物类型
            box = detection_info.get('box', [0, 0, 0, 0])
            mineral_type = detection_info.get('mineral_type', '未知')
            confidence = detection_info.get('confidence', 0)
            
            # 绘制边界框
            x1, y1, x2, y2 = map(int, box)
            color = self._get_mineral_color(mineral_type)
            
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 3)
            
            # 绘制标签
            label = f"{mineral_type}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # 标签背景
            cv2.rectangle(result_image, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # 标签文字
            cv2.putText(result_image, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 绘制分割轮廓（如果存在）
            if 'masks' in seg_result and seg_result['masks']:
                mask_info = seg_result['masks'][0]
                if self.show_contour and 'contour' in mask_info:
                    contour = np.array(mask_info['contour'], dtype=np.int32)
                    cv2.drawContours(result_image, [contour], -1, color, 2)
        
        return result_image
    
    def _get_mineral_color(self, mineral_type: str) -> Tuple[int, int, int]:
        """根据矿物类型获取颜色"""
        color_map = {
            '石英': (0, 255, 0),      # 绿色
            '方解石': (255, 165, 0),  # 橙色
            '黄铁矿': (0, 255, 255),   # 黄色
            '赤铁矿': (0, 0, 255),     # 红色
            '磁铁矿': (128, 128, 128), # 灰色
            '长石': (255, 0, 255),    # 紫色
            '云母': (255, 255, 0),    # 青色
            '其他矿石': (128, 0, 128)  # 深紫
        }
        return color_map.get(mineral_type, (255, 255, 255))  # 默认白色


def create_mineral_analysis_system(yolo_model_path: Optional[str] = None,
                                   sam_model_variant: str = "vit_h",
                                   device: Optional[str] = None,
                                   imgsz: int = 768,
                                   conf: float = 0.7,
                                   iou: float = 0.5,
                                   half: bool = False,
                                   fast_mode: bool = False,
                                   conf_gate: float = 0.7,
                                   min_box_area: int = 2500) -> YOLOSAMIntegrator:
    """创建矿物分析系统实例"""
    # 默认模型路径
    model_name_map = {
        "vit_h": "sam_vit_h_4b8939.pth",
        "vit_l": "sam_vit_l_0b3195.pth",
        "vit_b": "sam_vit_b_01ec64.pth"
    }
    sam_model_file = model_name_map.get(sam_model_variant, model_name_map["vit_h"])
    sam_model_path = Path(__file__).parent / ".." / "data" / "models" / sam_model_file
    
    # 创建集成器实例
    integrator = YOLOSAMIntegrator(
        yolo_model_path=yolo_model_path,
        sam_model_path=str(sam_model_path),
        device=device,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        half=half,
        fast_mode=fast_mode,
        conf_gate=conf_gate,
        min_box_area=min_box_area
    )
    
    return integrator


if __name__ == "__main__":
    # 测试代码
    integrator = create_mineral_analysis_system()
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # 处理图像
    results = integrator.process_image(test_image)
    
    print("处理结果:")
    print(f"检测到目标数: {results['statistics']['total_detections']}")
    print(f"矿物分布: {results['statistics']['mineral_distribution']}")
    print(f"处理时间: {results['processing_time']:.2f}s")
