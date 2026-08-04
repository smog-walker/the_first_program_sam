"""
简化版控制面板 - 只保留YOLO+SAM自动模式
删除所有手动交互功能
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, 
    QPushButton, QSlider, QProgressBar, QScrollArea, QCheckBox
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
import logging

logger = logging.getLogger(__name__)


class ControlPanelAuto(QWidget):
    """简化版控制面板 - 只保留自动模式"""
    
    # 信号定义
    yolo_analysis_requested = Signal()
    fast_mode_changed = Signal(bool)
    show_contour_changed = Signal(bool)
    best_mask_only_changed = Signal(bool)
    confidence_threshold_changed = Signal(float)
    quality_level_changed = Signal(int)
    
    def __init__(self):
        super().__init__()
        self.processing = False
        
        self.init_ui()
        self.init_connections()
    
    def init_ui(self):
        """初始化用户界面 - 简化版本"""
        # 创建滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # 主容器
        main_widget = QWidget()
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(15)
        layout.setContentsMargins(10, 10, 10, 10)

        # 1. 系统标题
        title_label = QLabel("智能矿物分析系统")
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(14)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("QLabel { color: #2c3e50; margin-bottom: 10px; }")
        layout.addWidget(title_label)
        
        # 2. YOLO自动检测组
        yolo_group = self._create_yolo_detection_group()
        layout.addWidget(yolo_group)
        
        # 3. 检测参数组
        params_group = self._create_parameters_group()
        layout.addWidget(params_group)
        
        # 4. 处理控制组
        process_group = self._create_process_group()
        layout.addWidget(process_group)
        
        layout.addStretch()
        
        # 设置滚动区域的内容
        scroll_area.setWidget(main_widget)
        
        # 设置主布局
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll_area)
        
        # 设置尺寸策略
        self.setMinimumWidth(300)
        self.setMaximumWidth(400)
        self.setMinimumHeight(350)
    
    def _create_yolo_detection_group(self) -> QGroupBox:
        """创建YOLO自动检测功能组"""
        group = QGroupBox("检测模式")
        layout = QVBoxLayout(group)
        
        # 模式说明
        mode_label = QLabel("YOLO自动检测 + SAM精确分割")
        mode_label.setAlignment(Qt.AlignCenter)
        mode_label.setStyleSheet("QLabel { color: #27ae60; font-weight: bold; }")
        layout.addWidget(mode_label)
        
        # 模式描述
        desc_label = QLabel("系统将自动检测矿石目标并进行精确分割")
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setStyleSheet("QLabel { color: #7f8c8d; font-size: 11px; }")
        layout.addWidget(desc_label)
        
        self.fast_mode_checkbox = QCheckBox("快速模式")
        layout.addWidget(self.fast_mode_checkbox)
        self.show_contour_checkbox = QCheckBox("显示分割轮廓")
        self.show_contour_checkbox.setChecked(True)
        layout.addWidget(self.show_contour_checkbox)
        # 移除大小掩膜勾选按钮
        
        return group
    
    def _create_parameters_group(self) -> QGroupBox:
        """创建检测参数组"""
        group = QGroupBox("检测参数")
        layout = QVBoxLayout(group)
        
        # 置信度阈值
        confidence_layout = QHBoxLayout()
        confidence_layout.addWidget(QLabel("置信度阈值:"))
        
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setMinimum(30)
        self.confidence_slider.setMaximum(95)
        self.confidence_slider.setValue(50)
        confidence_layout.addWidget(self.confidence_slider)
        
        self.confidence_label = QLabel("0.50")
        self.confidence_label.setMinimumWidth(40)
        confidence_layout.addWidget(self.confidence_label)
        layout.addLayout(confidence_layout)
        
        # 分割质量
        quality_layout = QHBoxLayout()
        quality_layout.addWidget(QLabel("分割质量:"))
        
        self.quality_slider = QSlider(Qt.Horizontal)
        self.quality_slider.setMinimum(1)
        self.quality_slider.setMaximum(10)
        self.quality_slider.setValue(7)
        quality_layout.addWidget(self.quality_slider)
        
        self.quality_label = QLabel("7")
        self.quality_label.setMinimumWidth(30)
        quality_layout.addWidget(self.quality_label)
        layout.addLayout(quality_layout)
        
        return group
    
    def _create_process_group(self) -> QGroupBox:
        """创建处理控制组"""
        group = QGroupBox("处理控制")
        layout = QVBoxLayout(group)
        
        # 分析按钮
        self.analyze_button = QPushButton("开始自动分析")
        self.analyze_button.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                font-weight: bold;
                font-size: 13px;
                padding: 8px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #2ecc71;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
                color: #7f8c8d;
            }
        """)
        layout.addWidget(self.analyze_button)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #bdc3c7;
                border-radius: 3px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 2px;
            }
        """)
        layout.addWidget(self.progress_bar)
        
        # 状态标签
        self.status_label = QLabel("就绪 - 请加载图像后开始分析")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("QLabel { color: #7f8c8d; font-size: 11px; }")
        layout.addWidget(self.status_label)
        
        return group
    
    def init_connections(self):
        """初始化信号连接"""
        self.analyze_button.clicked.connect(self._on_analyze_clicked)
        self.confidence_slider.valueChanged.connect(self._on_confidence_changed)
        self.quality_slider.valueChanged.connect(self._on_quality_changed)
        self.fast_mode_checkbox.stateChanged.connect(self._on_fast_mode_changed)
        self.show_contour_checkbox.stateChanged.connect(self._on_show_contour_changed)
        # 移除大小掩膜勾选按钮连接
    
    def _on_analyze_clicked(self):
        """YOLO自动分析按钮点击"""
        self.yolo_analysis_requested.emit()
    
    def _on_confidence_changed(self, value):
        """置信度滑块变化"""
        confidence = value / 100.0
        self.confidence_label.setText(f"{confidence:.2f}")
        self.confidence_threshold_changed.emit(confidence)
    
    def _on_quality_changed(self, value):
        """分割质量变化"""
        self.quality_label.setText(str(value))
        self.quality_level_changed.emit(int(value))
    
    def _on_fast_mode_changed(self, state):
        self.fast_mode_changed.emit(self.fast_mode_checkbox.isChecked())
    
    def _on_show_contour_changed(self, state):
        self.show_contour_changed.emit(self.show_contour_checkbox.isChecked())
    
    # 移除大小掩膜开关回调
    
    def set_processing_state(self, processing: bool):
        """设置处理状态"""
        self.processing = processing
        self.analyze_button.setEnabled(not processing)
        
        if processing:
            self.analyze_button.setText("分析中...")
            self.progress_bar.setVisible(True)
            self.status_label.setText("正在分析图像...")
        else:
            self.analyze_button.setText("开始自动分析")
            self.progress_bar.setVisible(False)
            self.status_label.setText("就绪 - 分析完成")
    
    def update_progress(self, value: int, text: str = ""):
        """更新进度"""
        self.progress_bar.setValue(value)
        if text:
            self.status_label.setText(text)
    
    def set_processing_enabled(self, enabled: bool):
        """设置处理按钮可用状态"""
        self.analyze_button.setEnabled(enabled and not self.processing)
        
        if not enabled:
            self.status_label.setText("请先加载图像")
        elif not self.processing:
            self.status_label.setText("就绪 - 可以开始分析")
    
    def get_settings(self) -> dict:
        """获取当前设置"""
        return {
            'confidence_threshold': self.confidence_slider.value() / 100.0,
            'quality_level': self.quality_slider.value(),
            'fast_mode': self.fast_mode_checkbox.isChecked(),
            'show_contour': self.show_contour_checkbox.isChecked(),
            # 移除大小掩膜设置返回项
        }
