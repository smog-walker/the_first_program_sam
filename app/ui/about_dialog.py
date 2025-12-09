"""
关于对话框
"""

from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QFont
import sys
import platform

class AboutDialog(QDialog):
    """关于对话框"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("关于 SAM矿石分割系统")
        self.setFixedSize(400, 500)
        self.init_ui()
    
    def init_ui(self):
        """初始化界面"""
        layout = QVBoxLayout(self)
        layout.setSpacing(20)
        layout.setContentsMargins(30, 30, 30, 30)
        
        # 标题
        title_label = QLabel("SAM矿石分割系统")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        # 版本信息
        version_label = QLabel("版本 1.0.0")
        version_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(version_label)
        
        # 描述信息
        description_text = QTextEdit()
        description_text.setReadOnly(True)
        description_text.setHtml(self._get_description_html())
        description_text.setFixedHeight(200)
        layout.addWidget(description_text)
        
        # 系统信息
        system_info = QLabel(self._get_system_info())
        system_info.setAlignment(Qt.AlignLeft)
        system_info.setStyleSheet("font-family: monospace; font-size: 10px;")
        layout.addWidget(system_info)
        
        # 按钮
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        button_layout.addWidget(close_button)
        
        layout.addLayout(button_layout)
    
    def _get_description_html(self) -> str:
        """获取描述HTML"""
        return """
        <p><b>SAM矿石分割系统</b>是基于Meta的Segment Anything Model (SAM)开发的专用矿石图像分割工具。</p>
        
        <p><b>主要功能：</b></p>
        <ul>
            <li>支持多种矿石图像格式</li>
            <li>智能交互式分割标注</li>
            <li>实时结果统计和分析</li>
            <li>多种格式导出功能</li>
            <li>用户友好的图形界面</li>
        </ul>
        
        <p><b>技术栈：</b></p>
        <ul>
            <li>PySide6 - 图形界面框架</li>
            <li>OpenCV - 图像处理</li>
            <li>NumPy - 数值计算</li>
            <li>Segment Anything Model - 分割算法</li>
        </ul>
        
        <p>开发团队：YourUniversity</p>
        """
    
    def _get_system_info(self) -> str:
        """获取系统信息"""
        return f"""
Python版本: {sys.version}
操作系统: {platform.system()} {platform.release()}
平台: {platform.platform()}
处理器: {platform.processor()}
        """