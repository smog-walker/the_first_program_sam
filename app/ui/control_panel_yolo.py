"""
集成YOLO自动检测功能的控制面板
保持原有第一版软件的交互风格
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, 
    QPushButton, QCheckBox, QRadioButton, QSlider, QSpinBox,
    QDoubleSpinBox, QProgressBar, QButtonGroup, QFrame, QScrollArea,
    QComboBox, QTextEdit
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
import logging

logger = logging.getLogger(__name__)


class ControlPanelYOLO(QWidget):
    """集成YOLO自动检测功能的控制面板"""
    
    # 信号定义
    process_requested = Signal(dict)  # 请求处理
    settings_changed = Signal(dict)   # 设置改变
    yolo_analysis_requested = Signal()  # YOLO自动分析请求
    
    def __init__(self):
        super().__init__()
        self.processing = False
        
        self.init_ui()
        self.init_connections()
    
    def init_ui(self):
        """初始化用户界面 - 保持原有风格"""
        # 创建滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # 主容器
        main_widget = QWidget()
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(5, 5, 5, 5)

        # 1. YOLO自动检测组（新增功能）
        yolo_group = self._create_yolo_detection_group()
        layout.addWidget(yolo_group)
        
        # 2. 模型控制组（原有功能）
        model_group = self._create_model_group()
        layout.addWidget(model_group)
        
        # 3. 分割参数组（原有功能）
        params_group = self._create_parameters_group()
        layout.addWidget(params_group)
        
        # 4. 交互控制组（原有功能）
        interaction_group = self._create_interaction_group()
        layout.addWidget(interaction_group)
        
        # 5. 处理控制组（原有功能）
        process_group = self._create_process_group()
        layout.addWidget(process_group)
        
        layout.addStretch()
        
        # 设置滚动区域的内容
        scroll_area.setWidget(main_widget)
        
        # 设置主布局
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll_area)
        
        # 设置尺寸策略 - 保持原有尺寸
        self.setMinimumWidth(320)
        self.setMaximumWidth(450)
        self.setMinimumHeight(400)
    
    def _create_yolo_detection_group(self) -> QGroupBox:
        """创建YOLO自动检测功能组"""
        group = QGroupBox("YOLO自动检测")
        layout = QVBoxLayout(group)
        
        # 检测模式选择
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("检测模式:"))
        
        self.detection_mode = QComboBox()
        self.detection_mode.addItem("手动交互模式", "manual")
        self.detection_mode.addItem("YOLO自动检测", "auto")
        self.detection_mode.addItem("混合模式", "hybrid")
        mode_layout.addWidget(self.detection_mode)
        
        mode_layout.addStretch()
        layout.addLayout(mode_layout)
        
        # 检测参数
        params_layout = QHBoxLayout()
        params_layout.addWidget(QLabel("置信度:"))
        
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setMinimum(30)
        self.confidence_slider.setMaximum(95)
        self.confidence_slider.setValue(50)
        params_layout.addWidget(self.confidence_slider)
        
        self.confidence_label = QLabel("0.50")
        params_layout.addWidget(self.confidence_label)
        layout.addLayout(params_layout)
        
        # 分析按钮
        self.analyze_button = QPushButton("开始自动分析")
        self.analyze_button.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }")
        layout.addWidget(self.analyze_button)
        
        # 状态显示
        self.yolo_status_label = QLabel("就绪 - 选择检测模式")
        self.yolo_status_label.setStyleSheet("QLabel { color: #666; font-size: 10px; }")
        layout.addWidget(self.yolo_status_label)
        
        return group
    
    def _create_model_group(self) -> QGroupBox:
        """创建模型控制组（原有功能）"""
        group = QGroupBox("模型设置")
        layout = QVBoxLayout(group)
        
        # GPU加速选项
        self.gpu_checkbox = QCheckBox("使用GPU加速")
        self.gpu_checkbox.setChecked(True)
        layout.addWidget(self.gpu_checkbox)
        
        # 模型选择
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("模型类型:"))
        
        self.model_group = QButtonGroup(self)
        
        self.vit_h_radio = QRadioButton("ViT-H")
        self.vit_h_radio.setChecked(True)
        self.model_group.addButton(self.vit_h_radio, 0)
        model_layout.addWidget(self.vit_h_radio)
        
        self.vit_l_radio = QRadioButton("ViT-L")
        self.model_group.addButton(self.vit_l_radio, 1)
        model_layout.addWidget(self.vit_l_radio)
        
        self.vit_b_radio = QRadioButton("ViT-B")
        self.model_group.addButton(self.vit_b_radio, 2)
        model_layout.addWidget(self.vit_b_radio)
        
        model_layout.addStretch()
        layout.addLayout(model_layout)
        
        return group
    
    def _create_parameters_group(self) -> QGroupBox:
        """创建分割参数组（原有功能）"""
        group = QGroupBox("分割参数")
        layout = QVBoxLayout(group)
        
        # 分割质量
        quality_layout = QHBoxLayout()
        quality_layout.addWidget(QLabel("分割质量:"))
        
        self.quality_slider = QSlider(Qt.Horizontal)
        self.quality_slider.setMinimum(1)
        self.quality_slider.setMaximum(10)
        self.quality_slider.setValue(5)
        quality_layout.addWidget(self.quality_slider)
        
        self.quality_label = QLabel("5")
        quality_layout.addWidget(self.quality_label)
        layout.addLayout(quality_layout)
        
        # 稳定性阈值
        stability_layout = QHBoxLayout()
        stability_layout.addWidget(QLabel("稳定性:"))
        
        self.stability_spinbox = QDoubleSpinBox()
        self.stability_spinbox.setMinimum(0.0)
        self.stability_spinbox.setMaximum(1.0)
        self.stability_spinbox.setValue(0.5)
        self.stability_spinbox.setSingleStep(0.1)
        stability_layout.addWidget(self.stability_spinbox)
        
        stability_layout.addStretch()
        layout.addLayout(stability_layout)
        
        return group
    
    def _create_interaction_group(self) -> QGroupBox:
        """创建交互控制组（原有功能）"""
        group = QGroupBox("交互控制")
        layout = QVBoxLayout(group)
        
        # 交互模式
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("交互模式:"))
        
        self.interaction_group = QButtonGroup(self)
        
        self.point_radio = QRadioButton("点选")
        self.point_radio.setChecked(True)
        self.interaction_group.addButton(self.point_radio, 0)
        mode_layout.addWidget(self.point_radio)
        
        self.box_radio = QRadioButton("框选")
        self.interaction_group.addButton(self.box_radio, 1)
        mode_layout.addWidget(self.box_radio)
        
        mode_layout.addStretch()
        layout.addLayout(mode_layout)
        
        # 清除按钮
        self.clear_button = QPushButton("清除所有掩膜")
        self.clear_button.setStyleSheet("QPushButton { background-color: #f44336; color: white; }")
        layout.addWidget(self.clear_button)
        
        return group
    
    def _create_process_group(self) -> QGroupBox:
        """创建处理控制组（原有功能）"""
        group = QGroupBox("处理控制")
        layout = QVBoxLayout(group)
        
        # 处理按钮
        self.process_button = QPushButton("开始分割")
        self.process_button.setStyleSheet("QPushButton { background-color: #2196F3; color: white; font-weight: bold; }")
        layout.addWidget(self.process_button)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # 状态标签
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("QLabel { color: #666; font-size: 10px; }")
        layout.addWidget(self.status_label)
        
        return group
    
    def init_connections(self):
        """初始化信号连接"""
        # YOLO相关连接
        self.analyze_button.clicked.connect(self._on_analyze_clicked)
        self.confidence_slider.valueChanged.connect(self._on_confidence_changed)
        self.detection_mode.currentIndexChanged.connect(self._on_detection_mode_changed)
        
        # 原有功能连接
        self.gpu_checkbox.stateChanged.connect(self._on_settings_changed)
        self.quality_slider.valueChanged.connect(self._on_quality_changed)
        self.stability_spinbox.valueChanged.connect(self._on_settings_changed)
        self.process_button.clicked.connect(self._on_process_clicked)
        self.clear_button.clicked.connect(self._on_clear_clicked)
    
    def _on_analyze_clicked(self):
        """YOLO自动分析按钮点击"""
        self.yolo_analysis_requested.emit()
    
    def _on_confidence_changed(self, value):
        """置信度滑块变化"""
        confidence = value / 100.0
        self.confidence_label.setText(f"{confidence:.2f}")
        self._on_settings_changed()
    
    def _on_detection_mode_changed(self, index):
        """检测模式变化"""
        mode = self.detection_mode.currentData()
        status_text = {
            "manual": "手动模式 - 点击图像进行分割",
            "auto": "自动模式 - YOLO将自动检测目标",
            "hybrid": "混合模式 - 自动检测+手动优化"
        }
        self.yolo_status_label.setText(status_text.get(mode, "就绪"))
        self._on_settings_changed()
    
    def _on_quality_changed(self, value):
        """分割质量变化"""
        self.quality_label.setText(str(value))
        self._on_settings_changed()
    
    def _on_process_clicked(self):
        """开始分割按钮点击"""
        settings = self._get_current_settings()
        self.process_requested.emit(settings)
    
    def _on_clear_clicked(self):
        """清除按钮点击"""
        # 发送清除信号
        settings = self._get_current_settings()
        settings['action'] = 'clear'
        self.process_requested.emit(settings)
    
    def _on_settings_changed(self):
        """设置变化"""
        settings = self._get_current_settings()
        self.settings_changed.emit(settings)
    
    def _get_current_settings(self) -> dict:
        """获取当前设置"""
        return {
            'detection_mode': self.detection_mode.currentData(),
            'confidence_threshold': self.confidence_slider.value() / 100.0,
            'use_gpu': self.gpu_checkbox.isChecked(),
            'model_type': self.model_group.checkedId(),
            'quality_level': self.quality_slider.value(),
            'stability_threshold': self.stability_spinbox.value(),
            'interaction_mode': self.interaction_group.checkedId()
        }
    
    def set_processing_state(self, processing: bool):
        """设置处理状态"""
        self.processing = processing
        self.process_button.setEnabled(not processing)
        self.analyze_button.setEnabled(not processing)
        
        if processing:
            self.process_button.setText("处理中...")
            self.analyze_button.setText("分析中...")
            self.progress_bar.setVisible(True)
        else:
            self.process_button.setText("开始分割")
            self.analyze_button.setText("开始自动分析")
            self.progress_bar.setVisible(False)
    
    def set_processing_enabled(self, enabled: bool):
        """设置处理按钮可用状态"""
        self.process_button.setEnabled(enabled and not self.processing)
        self.analyze_button.setEnabled(enabled)
    
    def update_progress(self, value: int, text: str = ""):
        """更新进度"""
        self.progress_bar.setValue(value)
        if text:
            self.status_label.setText(text)
            self.yolo_status_label.setText(text)