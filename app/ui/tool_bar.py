"""
工具栏组件
"""

from PySide6.QtWidgets import QToolBar, QWidget, QSizePolicy
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QIcon, QAction
import logging

logger = logging.getLogger(__name__)

class ToolBar(QToolBar):
    """自定义工具栏"""
    
    # 信号定义
    open_file_requested = Signal()
    save_file_requested = Signal()
    zoom_in_requested = Signal()
    zoom_out_requested = Signal()
    reset_zoom_requested = Signal()
    point_mode_requested = Signal()
    box_mode_requested = Signal()
    clear_marks_requested = Signal()
    
    def __init__(self):
        super().__init__("工具栏")
        self.init_ui()
        self.init_connections()
    
    def init_ui(self):
        """初始化界面"""
        self.setMovable(True)
        self.setFloatable(True)
        self.setIconSize(QSize(24, 24))
        
        # 文件操作
        self.open_action = QAction("打开", self)
        # self.open_action.setIcon(QIcon(":/icons/open.png"))  # 需要图标资源
        self.open_action.setToolTip("打开图片文件")
        
        self.save_action = QAction("保存", self)
        # self.save_action.setIcon(QIcon(":/icons/save.png"))
        self.save_action.setToolTip("保存结果")
        
        self.addAction(self.open_action)
        self.addAction(self.save_action)
        self.addSeparator()
        
        # 视图操作
        self.zoom_in_action = QAction("放大", self)
        # self.zoom_in_action.setIcon(QIcon(":/icons/zoom_in.png"))
        self.zoom_in_action.setToolTip("放大视图")
        
        self.zoom_out_action = QAction("缩小", self)
        # self.zoom_out_action.setIcon(QIcon(":/icons/zoom_out.png"))
        self.zoom_out_action.setToolTip("缩小视图")
        
        self.reset_zoom_action = QAction("重置", self)
        # self.reset_zoom_action.setIcon(QIcon(":/icons/reset_zoom.png"))
        self.reset_zoom_action.setToolTip("重置缩放")
        
        self.addAction(self.zoom_in_action)
        self.addAction(self.zoom_out_action)
        self.addAction(self.reset_zoom_action)
        self.addSeparator()
        
        # 交互模式
        self.point_mode_action = QAction("点模式", self)
        # self.point_mode_action.setIcon(QIcon(":/icons/point.png"))
        self.point_mode_action.setToolTip("点标注模式")
        self.point_mode_action.setCheckable(True)
        
        self.box_mode_action = QAction("框模式", self)
        # self.box_mode_action.setIcon(QIcon(":/icons/box.png"))
        self.box_mode_action.setToolTip("框标注模式")
        self.box_mode_action.setCheckable(True)
        
        self.addAction(self.point_mode_action)
        self.addAction(self.box_mode_action)
        self.addSeparator()
        
        # 清除操作
        self.clear_action = QAction("清除", self)
        # self.clear_action.setIcon(QIcon(":/icons/clear.png"))
        self.clear_action.setToolTip("清除所有标注")
        
        self.addAction(self.clear_action)
        
        # 添加弹性空间
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.addWidget(spacer)
    
    def init_connections(self):
        """初始化信号连接"""
        self.open_action.triggered.connect(self.open_file_requested.emit)
        self.save_action.triggered.connect(self.save_file_requested.emit)
        self.zoom_in_action.triggered.connect(self.zoom_in_requested.emit)
        self.zoom_out_action.triggered.connect(self.zoom_out_requested.emit)
        self.reset_zoom_action.triggered.connect(self.reset_zoom_requested.emit)
        self.point_mode_action.triggered.connect(self._on_point_mode)
        self.box_mode_action.triggered.connect(self._on_box_mode)
        self.clear_action.triggered.connect(self.clear_marks_requested.emit)
    
    def _on_point_mode(self):
        """点模式切换"""
        if self.point_mode_action.isChecked():
            self.box_mode_action.setChecked(False)
            self.point_mode_requested.emit()
        else:
            self.point_mode_action.setChecked(True)  # 至少保持一个模式选中
    
    def _on_box_mode(self):
        """框模式切换"""
        if self.box_mode_action.isChecked():
            self.point_mode_action.setChecked(False)
            self.box_mode_requested.emit()
        else:
            self.box_mode_action.setChecked(True)  # 至少保持一个模式选中
    
    def set_interaction_mode(self, mode: str):
        """设置交互模式"""
        if mode == "point":
            self.point_mode_action.setChecked(True)
            self.box_mode_action.setChecked(False)
        elif mode == "box":
            self.point_mode_action.setChecked(False)
            self.box_mode_action.setChecked(True)