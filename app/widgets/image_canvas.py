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
        if self.original_image is None or self.display_image is None:
            return

        colors = self._get_mask_colors()
        
        # 计算原始图片到显示图片的缩放比例
        orig_h, orig_w = self.original_image.shape[:2]
        disp_h, disp_w = self.display_image.shape[:2]
        ratio_x = disp_w / orig_w
        ratio_y = disp_h / orig_h
        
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
                    # 1. 映射回 display_image 坐标
                    disp_px = point[0] * ratio_x
                    disp_py = point[1] * ratio_y
                    
                    # 2. 映射回屏幕坐标
                    px = x + disp_px * scale
                    py = y + disp_py * scale
                    scaled_contour.append(QPoint(int(px), int(py)))
                
                if len(scaled_contour) > 2:
                    painter.drawPolygon(scaled_contour)
    
    def _draw_points(self, painter: QPainter, x: int, y: int, scale: float):
        """绘制提示点"""
        if self.original_image is None or self.display_image is None:
            return

        # 计算原始图片到显示图片的缩放比例
        orig_h, orig_w = self.original_image.shape[:2]
        disp_h, disp_w = self.display_image.shape[:2]
        ratio_x = disp_w / orig_w
        ratio_y = disp_h / orig_h

        for px, py, label in self.points:
            # 1. 将原始图片坐标映射到 display_image 坐标
            disp_px = px * ratio_x
            disp_py = py * ratio_y
            
            # 2. 将 display_image 坐标映射到屏幕坐标
            screen_x = x + disp_px * scale
            screen_y = y + disp_py * scale
            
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
        if self.original_image is None or self.display_image is None:
            return

        # 计算原始图片到显示图片的缩放比例
        orig_h, orig_w = self.original_image.shape[:2]
        disp_h, disp_w = self.display_image.shape[:2]
        ratio_x = disp_w / orig_w
        ratio_y = disp_h / orig_h

        for x1, y1, x2, y2 in self.boxes:
            # 1. 映射回 display_image 坐标
            disp_x1 = x1 * ratio_x
            disp_y1 = y1 * ratio_y
            disp_x2 = x2 * ratio_x
            disp_y2 = y2 * ratio_y
            
            # 2. 映射回屏幕坐标
            screen_x1 = x + disp_x1 * scale
            screen_y1 = y + disp_y1 * scale
            screen_x2 = x + disp_x2 * scale
            screen_y2 = y + disp_y2 * scale
            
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
        if self.display_image is None or self.original_image is None:
            return
        
        # 1. 计算 display_image 在画布上的显示区域
        img_h, img_w = self.display_image.shape[:2]
        scale = min(self.width() / img_w, self.height() / img_h) * self.zoom_factor
        draw_w, draw_h = int(img_w * scale), int(img_h * scale)
        
        # 计算显示区域的左上角坐标（包含平移）
        x = (self.width() - draw_w) // 2 + self.pan_offset.x()
        y = (self.height() - draw_h) // 2 + self.pan_offset.y()
        
        # 2. 将屏幕坐标转换为 display_image 上的坐标
        if draw_w > 0 and draw_h > 0:
            disp_x = (screen_pos.x() - x) / draw_w * img_w
            disp_y = (screen_pos.y() - y) / draw_h * img_h
        else:
            return
        
        # 3. 如果 original_image 和 display_image 尺寸不同，需要映射回 original_image
        orig_h, orig_w = self.original_image.shape[:2]
        ratio_x = orig_w / img_w
        ratio_y = orig_h / img_h
        
        final_x = int(disp_x * ratio_x)
        final_y = int(disp_y * ratio_y)
        
        # 检查坐标是否在原始图片范围内
        if 0 <= final_x < orig_w and 0 <= final_y < orig_h:
            label = 1 if self.point_type == "foreground" else 0
            self.points.append((final_x, final_y, label))
            self.update()
            
            # 发射信号
            self.points_added.emit(self.points)
    
    def _add_box(self, start_pos: QPoint, end_pos: QPoint):
        """添加提示框"""
        if self.display_image is None or self.original_image is None:
            return
        
        # 1. 计算 display_image 在画布上的显示区域
        img_h, img_w = self.display_image.shape[:2]
        scale = min(self.width() / img_w, self.height() / img_h) * self.zoom_factor
        draw_w, draw_h = int(img_w * scale), int(img_h * scale)
        
        # 计算显示区域的左上角坐标（包含平移）
        x = (self.width() - draw_w) // 2 + self.pan_offset.x()
        y = (self.height() - draw_h) // 2 + self.pan_offset.y()
        
        if draw_w <= 0 or draw_h <= 0:
            return

        # 2. 将屏幕坐标转换为 display_image 上的坐标
        disp_x1 = (start_pos.x() - x) / draw_w * img_w
        disp_y1 = (start_pos.y() - y) / draw_h * img_h
        disp_x2 = (end_pos.x() - x) / draw_w * img_w
        disp_y2 = (end_pos.y() - y) / draw_h * img_h
        
        # 3. 映射回 original_image 坐标
        orig_h, orig_w = self.original_image.shape[:2]
        ratio_x = orig_w / img_w
        ratio_y = orig_h / img_h
        
        final_x1 = int(disp_x1 * ratio_x)
        final_y1 = int(disp_y1 * ratio_y)
        final_x2 = int(disp_x2 * ratio_x)
        final_y2 = int(disp_y2 * ratio_y)
        
        # 确保坐标有效
        x1, x2 = max(0, min(final_x1, final_x2)), min(orig_w, max(final_x1, final_x2))
        y1, y2 = max(0, min(final_y1, final_y2)), min(orig_h, max(final_y1, final_y2))
        
        if x2 > x1 and y2 > y1:  # 确保框有效
            self.boxes.append((x1, y1, x2, y2))
            self.update()