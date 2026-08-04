from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QTimer, QEvent
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QBrush, QColor, QWheelEvent, QMouseEvent, QPolygon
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
        
        # 安装事件过滤器
        self.image_label.installEventFilter(self)
        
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
        
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            self._draw_prompt_points(painter, width, height)
            self._draw_prompt_boxes(painter, width, height)
            self._draw_masks(painter, width, height)
        finally:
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
        
        for seg_entry in self.current_masks:
            masks_list = seg_entry.get('masks', [])
            if masks_list and isinstance(masks_list, list):
                for m in masks_list:
                    bbox = m.get('bbox')
                    confidence = m.get('confidence', 0)
                    if bbox:
                        x1, y1, x2, y2 = bbox
                        scaled_x1 = int(x1 * self.scale_factor)
                        scaled_y1 = int(y1 * self.scale_factor)
                        scaled_x2 = int(x2 * self.scale_factor)
                        scaled_y2 = int(y2 * self.scale_factor)
                        painter.setPen(Qt.NoPen)
                        painter.setBrush(QBrush(self.colors["mask"]))
                        painter.drawRect(scaled_x1, scaled_y1, scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)
                        painter.setPen(QPen(Qt.white, 1))
                        painter.drawText(scaled_x1, scaled_y1 - 5, f"{confidence:.2f}")
            else:
                bbox = seg_entry.get('bbox')
                confidence = seg_entry.get('confidence', 0)
                if bbox:
                    x1, y1, x2, y2 = bbox
                    scaled_x1 = int(x1 * self.scale_factor)
                    scaled_y1 = int(y1 * self.scale_factor)
                    scaled_x2 = int(x2 * self.scale_factor)
                    scaled_y2 = int(y2 * self.scale_factor)
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QBrush(self.colors["mask"]))
                    painter.drawRect(scaled_x1, scaled_y1, scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)
                    painter.setPen(QPen(Qt.white, 1))
                    painter.drawText(scaled_x1, scaled_y1 - 5, f"{confidence:.2f}")
    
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
    
    def eventFilter(self, obj, event):
        """事件过滤器"""
        if obj == self.image_label:
            if event.type() == QEvent.MouseButtonPress:
                self.handle_mouse_press(event)
                return True
            elif event.type() == QEvent.MouseMove:
                self.handle_mouse_move(event)
                return True
            elif event.type() == QEvent.MouseButtonRelease:
                self.handle_mouse_release(event)
                return True
            elif event.type() == QEvent.Wheel:
                # 转发滚轮事件
                self.wheelEvent(event)
                return True
                
        return super().eventFilter(obj, event)

    def _get_image_coords(self, pos: QPoint):
        """将控件坐标转换为原始图像坐标"""
        if self.original_image is None or self.image_label.pixmap() is None:
            return None
            
        pixmap = self.image_label.pixmap()
        pw, ph = pixmap.width(), pixmap.height()
        lw, lh = self.image_label.width(), self.image_label.height()
        
        # 计算图片在Label中的偏移量（因为居中对齐）
        offset_x = (lw - pw) // 2 if lw > pw else 0
        offset_y = (lh - ph) // 2 if lh > ph else 0
        
        # 相对于图片的坐标
        rel_x = pos.x() - offset_x
        rel_y = pos.y() - offset_y
        
        # 检查是否在图片范围内
        if 0 <= rel_x < pw and 0 <= rel_y < ph:
            orig_x = int(rel_x / self.scale_factor)
            orig_y = int(rel_y / self.scale_factor)
            
            # 确保不超出原始图片边界
            orig_h, orig_w = self.original_image.shape[:2]
            orig_x = max(0, min(orig_x, orig_w - 1))
            orig_y = max(0, min(orig_y, orig_h - 1))
            
            return orig_x, orig_y
        
        return None

    def handle_mouse_press(self, event: QMouseEvent):
        """处理鼠标按下事件"""
        if self.original_image is None:
            return
        
        coords = self._get_image_coords(event.pos())
        
        if event.button() == Qt.LeftButton:
            if self.interaction_mode == "point":
                if coords:
                    label = 1 if self.point_type == "foreground" else 0
                    self.add_point(coords[0], coords[1], label)
            
            elif self.interaction_mode == "box":
                if coords:
                    self.dragging_box = True
                    self.box_start_coords = coords
            
            else:
                # 拖动模式 - 转发给 ScrollArea 处理或自定义处理
                # 这里简单处理为记录位置
                self.is_dragging = True
                self.last_mouse_pos = event.globalPos()
        
        elif event.button() == Qt.RightButton:
            if self.prompt_points:
                self.prompt_points.pop()
                self.update_display()
    
    def handle_mouse_move(self, event: QMouseEvent):
        """处理鼠标移动事件"""
        if self.is_dragging and self.interaction_mode not in ["point", "box"]:
            # 处理拖动滚动
            delta = event.globalPos() - self.last_mouse_pos
            self.last_mouse_pos = event.globalPos()
            
            h_bar = self.scroll_area.horizontalScrollBar()
            v_bar = self.scroll_area.verticalScrollBar()
            
            h_bar.setValue(h_bar.value() - delta.x())
            v_bar.setValue(v_bar.value() - delta.y())
            
    def handle_mouse_release(self, event: QMouseEvent):
        """处理鼠标释放事件"""
        if event.button() == Qt.LeftButton:
            self.is_dragging = False
            
            if hasattr(self, 'dragging_box') and self.dragging_box:
                self.dragging_box = False
                coords = self._get_image_coords(event.pos())
                
                if coords and hasattr(self, 'box_start_coords'):
                    x1, y1 = self.box_start_coords
                    x2, y2 = coords
                    
                    # 确保坐标正确
                    x1, x2 = min(x1, x2), max(x1, x2)
                    y1, y2 = min(y1, y2), max(y1, y2)
                    
                    self.add_box(x1, y1, x2, y2)
    
    def mousePressEvent(self, event: QMouseEvent):
        """保留原有方法以兼容旧代码，但实际逻辑已移至 handle_mouse_press"""
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        super().mouseReleaseEvent(event)
    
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
    
    def update_image_with_results(self, visualized_image: np.ndarray, results: dict):
        """使用YOLO+SAM分析结果更新图像显示"""
        try:
            # 转换为RGB格式
            if len(visualized_image.shape) == 3 and visualized_image.shape[2] == 3:
                if visualized_image.dtype == np.uint8:
                    # 假设是BGR格式，转换为RGB
                    rgb_image = cv2.cvtColor(visualized_image, cv2.COLOR_BGR2RGB)
                else:
                    # 已经是RGB格式
                    rgb_image = visualized_image
            else:
                logger.error("可视化图像格式不支持")
                return
            
            # 更新原始图像
            self.original_image = rgb_image
            
            # 重置显示参数
            self.scale_factor = 1.0
            self.offset_x = 0
            self.offset_y = 0
            self.prompt_points.clear()
            self.prompt_boxes.clear()
            
            # 更新掩膜信息（如果有）
            if 'segmentation_results' in results:
                self.current_masks = results['segmentation_results']
            else:
                self.current_masks = []
            
            # 更新显示
            self.update_display()
            
            # 更新状态
            stats = results.get('statistics', {})
            total_detections = stats.get('total_detections', 0)
            successful_segmentations = stats.get('successful_segmentations', 0)
            self.status_label.setText(f"YOLO分析完成: 检测{total_detections}个目标，分割{successful_segmentations}个")
            
            logger.info(f"图像已更新YOLO分析结果")
            
        except Exception as e:
            logger.error(f"更新图像显示失败: {e}")
            self.status_label.setText(f"更新显示失败: {e}")
