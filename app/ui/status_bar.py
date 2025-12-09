"""
状态栏组件
"""

from PySide6.QtWidgets import QStatusBar, QLabel
from PySide6.QtCore import Qt, Signal
import logging

logger = logging.getLogger(__name__)

class StatusBar(QStatusBar):
    """自定义状态栏"""
    
    # 信号定义
    status_changed = Signal(str)  # 状态变化
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """初始化界面"""
        # 状态标签
        self.status_label = QLabel("就绪")
        self.addWidget(self.status_label)
        
        # 进度标签
        self.progress_label = QLabel("")
        self.progress_label.setAlignment(Qt.AlignRight)
        self.addPermanentWidget(self.progress_label)
    
    def set_status(self, message: str):
        """设置状态信息"""
        self.status_label.setText(message)
        self.status_changed.emit(message)
        logger.info(f"状态栏更新: {message}")
    
    def set_progress(self, message: str):
        """设置进度信息"""
        self.progress_label.setText(message)
    
    def clear_progress(self):
        """清空进度信息"""
        self.progress_label.setText("")