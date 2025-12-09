from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QColorDialog
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QBrush
import logging

logger = logging.getLogger(__name__)

class ColorPaletteWidget(QWidget):
    """颜色调色板控件"""
    
    # 信号定义
    color_selected = Signal(QColor)  # 颜色选择
    
    def __init__(self):
        super().__init__()
        self.colors = self._get_default_colors()
        self.selected_color = QColor(255, 0, 0)  # 默认红色
        
        self.init_ui()
        self.init_connections()
    
    def init_ui(self):
        """初始化界面"""
        layout = QVBoxLayout(self)
        layout.setSpacing(5)
        
        # 标题
        title_label = QLabel("颜色调色板")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title_label)
        
        # 颜色按钮网格
        self.color_buttons = []
        colors_layout = QHBoxLayout()
        
        for i, color in enumerate(self.colors):
            if i > 0 and i % 4 == 0:
                layout.addLayout(colors_layout)
                colors_layout = QHBoxLayout()
            
            color_btn = QPushButton()
            color_btn.setFixedSize(30, 30)
            color_btn.setStyleSheet(f"background-color: {color}; border: 2px solid #ccc;")
            color_btn.setProperty("color", color)
            
            colors_layout.addWidget(color_btn)
            self.color_buttons.append(color_btn)
        
        if colors_layout.count() > 0:
            layout.addLayout(colors_layout)
        
        # 自定义颜色按钮
        custom_layout = QHBoxLayout()
        self.custom_color_btn = QPushButton("自定义颜色")
        self.custom_color_btn.setFixedSize(120, 30)
        custom_layout.addWidget(self.custom_color_btn)
        custom_layout.addStretch()
        layout.addLayout(custom_layout)
        
        # 当前选择颜色显示
        current_layout = QHBoxLayout()
        current_layout.addWidget(QLabel("当前颜色:"))
        
        self.current_color_display = QLabel()
        self.current_color_display.setFixedSize(40, 20)
        self.current_color_display.setStyleSheet(f"background-color: {self.selected_color.name()}; border: 1px solid #000;")
        
        current_layout.addWidget(self.current_color_display)
        current_layout.addStretch()
        layout.addLayout(current_layout)
        
        layout.addStretch()
    
    def init_connections(self):
        """初始化信号连接"""
        for btn in self.color_buttons:
            btn.clicked.connect(self._on_color_button_clicked)
        
        self.custom_color_btn.clicked.connect(self._on_custom_color_clicked)
    
    def _on_color_button_clicked(self):
        """颜色按钮点击"""
        sender = self.sender()
        color_str = sender.property("color")
        color = QColor(color_str)
        
        self.selected_color = color
        self._update_current_color_display()
        self.color_selected.emit(color)
    
    def _on_custom_color_clicked(self):
        """自定义颜色点击"""
        color = QColorDialog.getColor(self.selected_color, self, "选择颜色")
        
        if color.isValid():
            self.selected_color = color
            self._update_current_color_display()
            self.color_selected.emit(color)
    
    def _update_current_color_display(self):
        """更新当前颜色显示"""
        self.current_color_display.setStyleSheet(f"background-color: {self.selected_color.name()}; border: 1px solid #000;")
    
    def _get_default_colors(self) -> list:
        """获取默认颜色列表"""
        return [
            "#FF5252",  # 红色
            "#FF9800",  # 橙色
            "#FFEB3B",  # 黄色
            "#4CAF50",  # 绿色
            "#2196F3",  # 蓝色
            "#9C27B0",  # 紫色
            "#E91E63",  # 粉色
            "#795548",  # 棕色
            "#607D8B",  # 蓝色灰色
            "#000000",  # 黑色
            "#FFFFFF",  # 白色
            "#FFC107"   # 琥珀色
        ]
    
    def get_selected_color(self) -> QColor:
        """获取当前选择的颜色"""
        return self.selected_color
    
    def set_selected_color(self, color: QColor):
        """设置当前选择的颜色"""
        self.selected_color = color
        self._update_current_color_display()