from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from PySide6.QtCore import Qt, Signal, QPoint, QRect
from PySide6.QtGui import QPixmap, QPainter, QPen, QBrush, QColor, QMouseEvent, QImage
import numpy as np
import cv2
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

class ImageCanvas(QWidget):
    """图片画布控件 - 用于显示图片和交互操作"""
    
    # 信号定义
    points_added = Signal(list)      # 添加提示点
    mask_selected = Signal(int)      # 选择掩膜
    view_changed = Signal(dict)      # 视图变化
    
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.display_image = None
        self.masks = []
        self.points = []  # [(x, y, label), ...]
        self.boxes = []   # [(x1, y1, x2, y2), ...]
        
        # 视图参数
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.is_panning = False
        self.last_mouse_pos = QPoint(0, 0)
        
        # 交互模式
        self.interaction_mode = "point"  # "point", "box", "none"
        self.point_type = "foreground"   # "foreground", "background"
        
        self.init_ui()
    
    def init_ui(self):
        """初始化界面"""
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        
        # 布局
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # 状态标签
        self.status_label = QLabel("就绪")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)
    
    def load_image(self, image_array: np.ndarray) -> bool:
        """加载图片"""
        try:
            self.original_image = image_array
            self._update_display_image()
            self.masks = []
            self.points = []
            self.boxes = []
            self.zoom_factor = 1.0
            self.pan_offset = QPoint(0, 0)
            
            self.update()
            self.status_label.setText(f"图片已加载: {image_array.shape[1]}x{image_array.shape[0]}")
            return True
            
        except Exception as e:
            logger.error(f"加载图片失败: {str(e)}")
            self.status_label.setText("加载图片失败")
            return False
    
    def show_masks(self, masks_data: Dict[str, Any]):
        """显示掩膜"""
        self.masks = masks_data.get('masks', [])
        self.update()
        self.status_label.setText(f"显示 {len(self.masks)} 个掩膜")
    
    def clear_masks(self):
        """清空掩膜"""
        self.masks = []
        self.update()
    
    def set_interaction_mode(self, mode: str, point_type: str = "foreground"):
        """设置交互模式"""
        self.interaction_mode = mode
        self.point_type = point_type
        self.status_label.setText(f"模式: {mode}, 类型: {point_type}")
    
    def _update_display_image(self):
        """更新显示图片"""
        if self.original_image is None:
            return
        
        # 调整图片大小（如果太大）
        h, w = self.original_image.shape[:2]
        max_size = 2000
        
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(self.original_image, (new_w, new_h))
            self.display_image = resized
        else:
            self.display_image = self.original_image.copy()
    
    def paintEvent(self, event):
        """绘制事件"""
        if self.display_image is None:
            return
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 绘制背景
        painter.fillRect(self.rect(), QColor(50, 50, 50))
        
        # 计算绘制区域
        img_h, img_w = self.display_image.shape[:2]
        scale = min(self.width() / img_w, self.height() / img_h) * self.zoom_factor
        draw_w, draw_h = int(img_w * scale), int(img_h * scale)
        
        # 计算绘制位置（居中）
        x = (self.width() - draw_w) // 2 + self.pan_offset.x()
        y = (self.height() - draw_h) // 2 + self.pan_offset.y()
        
        # 转换图片为QPixmap
        rgb_image = cv2.cvtColor(self.display_image, cv2.COLOR_BGR2RGB)
        height, width, channel = rgb_image.shape
        bytes_per_line = 3 * width
        q_img = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        
        # 绘制图片
        painter.drawPixmap(x, y, draw_w, draw_h, pixmap)
        
        # 绘制掩膜
        self._draw_masks(painter, x, y, scale)
        
        # 绘制提示点和框
        self._draw_points(painter, x, y, scale)
        self._draw_boxes(painter, x, y, scale)
    
    def _draw_masks(self, painter: QPainter, x: int, y: int, scale: float):
        """绘制掩膜"""
        colors = self._get_mask_colors()
        
        for i, mask_data in enumerate(self.masks):
            color = colors[i % len(colors)]
            pen = QPen(QColor(*color), 2)
            brush = QBrush(QColor(*color, 50))  # 半透明填充
            
            painter.setPen(pen)
            painter.setBrush(brush)
            
            # 绘制轮廓
            contour = mask_data.get('contour')
            if contour:
                scaled_contour = []
                for point in contour:
                    px = x + point[0] * scale
                    py = y + point[1] * scale
                    scaled_contour.append(QPoint(int(px), int(py)))
                
                if len(scaled_contour) > 2:
                    painter.drawPolygon(scaled_contour)
    
    def _draw_points(self, painter: QPainter, x: int, y: int, scale: float):
        """绘制提示点"""
        for px, py, label in self.points:
            screen_x = x + px * scale
            screen_y = y + py * scale
            
            # 设置颜色（前景绿色，背景红色）
            if label == 1:  # 前景
                color = QColor(0, 255, 0)
            else:  # 背景
                color = QColor(255, 0, 0)
            
            painter.setPen(QPen(color, 2))
            painter.setBrush(QBrush(color))
            
            # 绘制点
            radius = 6
            painter.drawEllipse(int(screen_x - radius/2), int(screen_y - radius/2), radius, radius)
    
    def _draw_boxes(self, painter: QPainter, x: int, y: int, scale: float):
        """绘制提示框"""
        for x1, y1, x2, y2 in self.boxes:
            screen_x1 = x + x1 * scale
            screen_y1 = y + y1 * scale
            screen_x2 = x + x2 * scale
            screen_y2 = y + y2 * scale
            
            painter.setPen(QPen(QColor(255, 255, 0), 2))
            painter.setBrush(Qt.NoBrush)
            
            painter.drawRect(int(screen_x1), int(screen_y1), 
                           int(screen_x2 - screen_x1), int(screen_y2 - screen_y1))
    
    def _get_mask_colors(self) -> List[Tuple[int, int, int]]:
        """获取掩膜颜色"""
        return [
            (255, 82, 82),   # 红色
            (255, 152, 0),   # 橙色
            (255, 235, 59),  # 黄色
            (76, 175, 80),   # 绿色
            (33, 150, 243),  # 蓝色
            (156, 39, 176),  # 紫色
            (233, 30, 99),   # 粉色
            (121, 85, 72)    # 棕色
        ]
    
    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            if self.interaction_mode == "point":
                self._add_point(event.pos())
            elif self.interaction_mode == "box":
                self.last_mouse_pos = event.pos()
            else:
                self.is_panning = True
                self.last_mouse_pos = event.pos()
        
        elif event.button() == Qt.RightButton:
            self.is_panning = True
            self.last_mouse_pos = event.pos()
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动事件"""
        if self.is_panning:
            delta = event.pos() - self.last_mouse_pos
            self.pan_offset += delta
            self.last_mouse_pos = event.pos()
            self.update()
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放事件"""
        self.is_panning = False
        
        if event.button() == Qt.LeftButton and self.interaction_mode == "box":
            self._add_box(self.last_mouse_pos, event.pos())
    
    def wheelEvent(self, event):
        """滚轮事件（缩放）"""
        zoom_delta = 0.1
        old_zoom = self.zoom_factor
        
        if event.angleDelta().y() > 0:
            self.zoom_factor = min(self.zoom_factor + zoom_delta, 3.0)
        else:
            self.zoom_factor = max(self.zoom_factor - zoom_delta, 0.1)
        
        self.update()
    
    def _add_point(self, screen_pos: QPoint):
        """添加提示点"""
        if self.display_image is None:
            return
        
        # 转换屏幕坐标到图片坐标
        img_h, img_w = self.display_image.shape[:2]
        scale = min(self.width() / img_w, self.height() / img_h) * self.zoom_factor
        x = (self.width() - img_w * scale) // 2 + self.pan_offset.x()
        y = (self.height() - img_h * scale) // 2 + self.pan_offset.y()
        
        img_x = int((screen_pos.x() - x) / scale)
        img_y = int((screen_pos.y() - y) / scale)
        
        # 检查坐标是否在图片范围内
        if 0 <= img_x < img_w and 0 <= img_y < img_h:
            label = 1 if self.point_type == "foreground" else 0
            self.points.append((img_x, img_y, label))
            self.update()
            
            # 发射信号
            self.points_added.emit(self.points)
    
    def _add_box(self, start_pos: QPoint, end_pos: QPoint):
        """添加提示框"""
        if self.display_image is None:
            return
        
        # 转换屏幕坐标到图片坐标
        img_h, img_w = self.display_image.shape[:2]
        scale = min(self.width() / img_w, self.height() / img_h) * self.zoom_factor
        x = (self.width() - img_w * scale) // 2 + self.pan_offset.x()
        y = (self.height() - img_h * scale) // 2 + self.pan_offset.y()
        
        x1 = int((start_pos.x() - x) / scale)
        y1 = int((start_pos.y() - y) / scale)
        x2 = int((end_pos.x() - x) / scale)
        y2 = int((end_pos.y() - y) / scale)
        
        # 确保坐标有效
        x1, x2 = max(0, min(x1, x2)), min(img_w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(img_h, max(y1, y2))
        
        if x2 > x1 and y2 > y1:  # 确保框有效
            self.boxes.append((x1, y1, x2, y2))
            self.update()