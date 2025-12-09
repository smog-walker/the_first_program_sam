from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QTimer
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QBrush, QColor, QWheelEvent, QMouseEvent
import numpy as np
import cv2
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class ImageViewer(QWidget):
    """图片查看器 - 显示图片并支持交互操作"""
    
    # 信号定义
    points_added = Signal(list)  # 添加提示点
    mask_selected = Signal(int)  # 选择掩膜
    image_loaded = Signal(str)   # 图片加载完成
    
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.display_image = None
        self.current_masks = []
        self.prompt_points = []  # 提示点列表 [(x, y, label)]
        self.prompt_boxes = []   # 提示框列表 [(x1, y1, x2, y2)]
        
        # 显示参数
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.is_dragging = False
        self.last_mouse_pos = QPoint()
        
        # 交互模式
        self.interaction_mode = "point"  # "point", "box", "none"
        self.point_type = "foreground"   # "foreground", "background"
        
        # 颜色设置
        self.colors = {
            "foreground_point": QColor(0, 255, 0),    # 绿色 - 前景点
            "background_point": QColor(255, 0, 0),    # 红色 - 背景点
            "mask": QColor(255, 165, 0, 100),         # 橙色半透明 - 掩膜
            "contour": QColor(255, 255, 0),           # 黄色 - 轮廓
            "bbox": QColor(0, 255, 255),              # 青色 - 边界框
            "prompt_box": QColor(255, 0, 255)         # 紫色 - 提示框
        }
        
        self.init_ui()
    
    def init_ui(self):
        """初始化用户界面"""
        self.setMinimumSize(400, 300)
        
        # 主布局
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # 滚动区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        
        # 图片显示标签
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(100, 100)
        self.image_label.setStyleSheet("background-color: #2b2b2b; border: 1px solid #555;")
        
        self.scroll_area.setWidget(self.image_label)
        layout.addWidget(self.scroll_area)
        
        # 状态标签
        self.status_label = QLabel("就绪 - 拖动图片进行平移，滚轮缩放")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)
    
    def load_image(self, image_path: str) -> bool:
        """加载图片"""
        try:
            # 使用OpenCV加载图片
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"无法加载图片: {image_path}")
                return False
            
            # 转换为RGB格式
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.original_image = image
            
            # 重置显示参数
            self.scale_factor = 1.0
            self.offset_x = 0
            self.offset_y = 0
            self.prompt_points.clear()
            self.prompt_boxes.clear()
            self.current_masks.clear()
            
            # 更新显示
            self.update_display()
            self.status_label.setText(f"图片加载成功: {Path(image_path).name}")
            
            # 发送信号
            self.image_loaded.emit(image_path)
            
            logger.info(f"图片加载成功: {image_path}, 尺寸: {image.shape}")
            return True
            
        except Exception as e:
            logger.error(f"加载图片失败: {str(e)}")
            self.status_label.setText("图片加载失败")
            return False
    
    def get_image_data(self) -> np.ndarray:
        """获取当前图片数据"""
        return self.original_image.copy() if self.original_image is not None else None
    
    def update_display(self):
        """更新图片显示"""
        if self.original_image is None:
            return
        
        # 创建显示图像副本
        display_image = self.original_image.copy()
        h, w = display_image.shape[:2]
        
        # 应用缩放和平移
        if self.scale_factor != 1.0:
            new_w = int(w * self.scale_factor)
            new_h = int(h * self.scale_factor)
            display_image = cv2.resize(display_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 转换为QImage
        height, width, channel = display_image.shape
        bytes_per_line = 3 * width
        q_image = QImage(display_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # 创建QPixmap用于绘制
        pixmap = QPixmap.fromImage(q_image)
        
        # 创建绘图器
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 绘制提示点
        self._draw_prompt_points(painter, width, height)
        
        # 绘制提示框
        self._draw_prompt_boxes(painter, width, height)
        
        # 绘制掩膜
        self._draw_masks(painter, width, height)
        
        painter.end()
        
        # 更新显示
        self.image_label.setPixmap(pixmap)
        self.display_image = display_image
    
    def _draw_prompt_points(self, painter: QPainter, img_width: int, img_height: int):
        """绘制提示点"""
        point_radius = 8 * self.scale_factor
        
        for point in self.prompt_points:
            x, y, label = point
            # 转换为缩放后的坐标
            scaled_x = int(x * self.scale_factor)
            scaled_y = int(y * self.scale_factor)
            
            # 设置颜色
            if label == 1:  # 前景点
                color = self.colors["foreground_point"]
            else:  # 背景点
                color = self.colors["background_point"]
            
            # 绘制点
            painter.setPen(QPen(color, 2))
            painter.setBrush(QBrush(color))
            painter.drawEllipse(scaled_x - point_radius, scaled_y - point_radius, 
                              point_radius * 2, point_radius * 2)
    
    def _draw_prompt_boxes(self, painter: QPainter, img_width: int, img_height: int):
        """绘制提示框"""
        for box in self.prompt_boxes:
            x1, y1, x2, y2 = box
            # 转换为缩放后的坐标
            scaled_x1 = int(x1 * self.scale_factor)
            scaled_y1 = int(y1 * self.scale_factor)
            scaled_x2 = int(x2 * self.scale_factor)
            scaled_y2 = int(y2 * self.scale_factor)
            
            # 绘制框
            painter.setPen(QPen(self.colors["prompt_box"], 2, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(scaled_x1, scaled_y1, scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)
    
    def _draw_masks(self, painter: QPainter, img_width: int, img_height: int):
        """绘制掩膜"""
        if not self.current_masks:
            return
        
        for mask_data in self.current_masks:
            mask = mask_data.get('mask')
            contour = mask_data.get('contour')
            bbox = mask_data.get('bbox')
            confidence = mask_data.get('confidence', 0)
            
            if mask is not None:
                # 绘制掩膜区域（半透明）
                mask_color = self.colors["mask"]
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(mask_color))
                
                # 这里简化处理，实际应该绘制掩膜轮廓
                if bbox:
                    x1, y1, x2, y2 = bbox
                    scaled_x1 = int(x1 * self.scale_factor)
                    scaled_y1 = int(y1 * self.scale_factor)
                    scaled_x2 = int(x2 * self.scale_factor)
                    scaled_y2 = int(y2 * self.scale_factor)
                    
                    painter.drawRect(scaled_x1, scaled_y1, scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)
            
            # 绘制边界框
            if bbox:
                x1, y1, x2, y2 = bbox
                scaled_x1 = int(x1 * self.scale_factor)
                scaled_y1 = int(y1 * self.scale_factor)
                scaled_x2 = int(x2 * self.scale_factor)
                scaled_y2 = int(y2 * self.scale_factor)
                
                painter.setPen(QPen(self.colors["bbox"], 2))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(scaled_x1, scaled_y1, scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)
                
                # 添加置信度标签
                label_text = f"{confidence:.2f}"
                painter.setPen(QPen(Qt.white, 1))
                painter.drawText(scaled_x1, scaled_y1 - 5, label_text)
    
    def show_masks(self, masks_data: dict):
        """显示分割结果"""
        self.current_masks = masks_data.get('masks', [])
        self.update_display()
        self.status_label.setText(f"显示 {len(self.current_masks)} 个分割区域")
    
    def clear_masks(self):
        """清除所有掩膜"""
        self.current_masks.clear()
        self.update_display()
    
    def clear_prompts(self):
        """清除所有提示"""
        self.prompt_points.clear()
        self.prompt_boxes.clear()
        self.update_display()
    
    def add_point(self, x: int, y: int, label: int = 1):
        """添加提示点"""
        if self.original_image is None:
            return
        
        # 转换为原始图片坐标
        orig_x = int(x / self.scale_factor)
        orig_y = int(y / self.scale_factor)
        
        self.prompt_points.append((orig_x, orig_y, label))
        self.update_display()
        
        # 发送信号
        self.points_added.emit([(orig_x, orig_y, label)])
    
    def add_box(self, x1: int, y1: int, x2: int, y2: int):
        """添加提示框"""
        if self.original_image is None:
            return
        
        # 转换为原始图片坐标
        orig_x1 = int(x1 / self.scale_factor)
        orig_y1 = int(y1 / self.scale_factor)
        orig_x2 = int(x2 / self.scale_factor)
        orig_y2 = int(y2 / self.scale_factor)
        
        self.prompt_boxes.append((orig_x1, orig_y1, orig_x2, orig_y2))
        self.update_display()
    
    def get_prompts(self) -> dict:
        """获取当前提示信息"""
        points = [(x, y) for x, y, label in self.prompt_points]
        labels = [label for x, y, label in self.prompt_points]
        
        return {
            "points": points,
            "labels": labels,
            "boxes": self.prompt_boxes.copy()
        }
    
    # 交互事件处理
    def wheelEvent(self, event: QWheelEvent):
        """滚轮缩放事件"""
        if self.original_image is None:
            return
        
        # 计算缩放因子
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9
        
        # 限制缩放范围
        new_scale = self.scale_factor * zoom_factor
        if 0.1 <= new_scale <= 5.0:
            self.scale_factor = new_scale
            self.update_display()
            self.status_label.setText(f"缩放: {self.scale_factor:.1f}x")
    
    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下事件"""
        if self.original_image is None:
            return
        
        if event.button() == Qt.LeftButton:
            if self.interaction_mode == "point":
                # 添加提示点
                label = 1 if self.point_type == "foreground" else 0
                self.add_point(event.pos().x(), event.pos().y(), label)
            
            elif self.interaction_mode == "box":
                # 开始绘制框
                self.dragging_box = True
                self.box_start = event.pos()
            
            else:
                # 开始拖动
                self.is_dragging = True
                self.last_mouse_pos = event.pos()
        
        elif event.button() == Qt.RightButton:
            # 右键清除最近的点
            if self.prompt_points:
                self.prompt_points.pop()
                self.update_display()
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动事件"""
        if self.is_dragging and self.original_image is not None:
            # 计算移动距离
            delta = event.pos() - self.last_mouse_pos
            self.offset_x += delta.x()
            self.offset_y += delta.y()
            self.last_mouse_pos = event.pos()
            
            # 更新滚动条位置（简化处理）
            # 实际应该更新滚动区域的位置
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放事件"""
        if event.button() == Qt.LeftButton:
            self.is_dragging = False
            
            if hasattr(self, 'dragging_box') and self.dragging_box:
                # 完成框绘制
                self.dragging_box = False
                x1, y1 = self.box_start.x(), self.box_start.y()
                x2, y2 = event.pos().x(), event.pos().y()
                
                # 确保坐标正确
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                
                self.add_box(x1, y1, x2, y2)
    
    def zoom_in(self):
        """放大"""
        if self.original_image is not None and self.scale_factor < 5.0:
            self.scale_factor *= 1.2
            self.update_display()
    
    def zoom_out(self):
        """缩小"""
        if self.original_image is not None and self.scale_factor > 0.1:
            self.scale_factor /= 1.2
            self.update_display()
    
    def zoom_reset(self):
        """重置缩放"""
        if self.original_image is not None:
            self.scale_factor = 1.0
            self.offset_x = 0
            self.offset_y = 0
            self.update_display()
    
    def set_interaction_mode(self, mode: str):
        """设置交互模式"""
        self.interaction_mode = mode
        if mode == "point":
            self.status_label.setText("点模式: 点击图片添加前景/背景点")
        elif mode == "box":
            self.status_label.setText("框模式: 拖动绘制选择区域")
        else:
            self.status_label.setText("查看模式: 拖动平移，滚轮缩放")
    
    def set_point_type(self, point_type: str):
        """设置点类型"""
        self.point_type = point_type
    
    def save_result_image(self, save_path: str):
        """保存结果图片"""
        if self.display_image is not None:
            # 转换为BGR格式保存
            bgr_image = cv2.cvtColor(self.display_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, bgr_image)
            logger.info(f"结果图片已保存: {save_path}")