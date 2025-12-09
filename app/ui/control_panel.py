from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, 
    QPushButton, QCheckBox, QRadioButton, QSlider, QSpinBox,
    QDoubleSpinBox, QProgressBar, QButtonGroup, QFrame, QScrollArea
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
import logging

logger = logging.getLogger(__name__)

class ControlPanel(QWidget):
    """控制面板 - 模型设置、分割参数和交互控制"""
    
    # 信号定义
    process_requested = Signal(dict)  # 请求处理
    settings_changed = Signal(dict)   # 设置改变
    
    def __init__(self):
        super().__init__()
        self.processing = False
        
        self.init_ui()
        self.init_connections()
    
    def init_ui(self):
        """初始化用户界面"""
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

        # 模型控制组
        model_group = self._create_model_group()
        layout.addWidget(model_group)
        
        # 分割参数组
        params_group = self._create_parameters_group()
        layout.addWidget(params_group)
        
        # 交互控制组
        interaction_group = self._create_interaction_group()
        layout.addWidget(interaction_group)
        
        # 处理控制组
        process_group = self._create_process_group()
        layout.addWidget(process_group)
        
        layout.addStretch()
        
        # 设置滚动区域的内容
        scroll_area.setWidget(main_widget)
        
        # 设置主布局
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll_area)
        
        # 设置尺寸策略 - 适应新的布局
        self.setMinimumWidth(320)
        self.setMaximumWidth(450)  # 限制最大宽度
        self.setMinimumHeight(400)
    
    def _create_model_group(self) -> QGroupBox:
        """创建模型控制组"""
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
        
        # 自动下载
        self.auto_download_checkbox = QCheckBox("自动下载模型权重")
        self.auto_download_checkbox.setChecked(True)
        layout.addWidget(self.auto_download_checkbox)
        
        return group
    
    def _create_parameters_group(self) -> QGroupBox:
        """创建分割参数组"""
        group = QGroupBox("分割参数")
        layout = QVBoxLayout(group)
        
        # 置信度阈值
        confidence_layout = QHBoxLayout()
        confidence_layout.addWidget(QLabel("置信度阈值:"))
        
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(0, 100)
        self.confidence_slider.setValue(85)
        confidence_layout.addWidget(self.confidence_slider)
        
        self.confidence_label = QLabel("0.85")
        self.confidence_label.setFixedWidth(40)
        confidence_layout.addWidget(self.confidence_label)
        
        layout.addLayout(confidence_layout)
        
        # 最小面积
        area_layout = QHBoxLayout()
        area_layout.addWidget(QLabel("最小面积:"))
        
        self.area_spinbox = QSpinBox()
        self.area_spinbox.setRange(1, 10000)
        self.area_spinbox.setValue(100)
        self.area_spinbox.setSuffix(" px²")
        area_layout.addWidget(self.area_spinbox)
        
        layout.addLayout(area_layout)
        
        # 网格大小（自动分割用）
        grid_layout = QHBoxLayout()
        grid_layout.addWidget(QLabel("网格大小:"))
        
        self.grid_spinbox = QSpinBox()
        self.grid_spinbox.setRange(10, 500)
        self.grid_spinbox.setValue(50)
        self.grid_spinbox.setSuffix(" px")
        grid_layout.addWidget(self.grid_spinbox)
        
        layout.addLayout(grid_layout)
        
        # 多掩膜输出
        self.multimask_checkbox = QCheckBox("多掩膜输出")
        self.multimask_checkbox.setChecked(True)
        layout.addWidget(self.multimask_checkbox)
        
        return group
    
    def _create_interaction_group(self) -> QGroupBox:
        """创建交互控制组"""
        group = QGroupBox("交互控制")
        layout = QVBoxLayout(group)
        
        # 交互模式选择
        mode_layout = QHBoxLayout()
        
        self.mode_group = QButtonGroup(self)
        
        self.point_mode_radio = QRadioButton("点模式")
        self.point_mode_radio.setChecked(True)
        self.mode_group.addButton(self.point_mode_radio, 0)
        mode_layout.addWidget(self.point_mode_radio)
        
        self.box_mode_radio = QRadioButton("框模式")
        self.mode_group.addButton(self.box_mode_radio, 1)
        mode_layout.addWidget(self.box_mode_radio)
        
        mode_layout.addStretch()
        layout.addLayout(mode_layout)
        
        # 点类型选择
        point_type_layout = QHBoxLayout()
        
        self.point_type_group = QButtonGroup(self)
        
        self.foreground_radio = QRadioButton("前景点")
        self.foreground_radio.setChecked(True)
        self.point_type_group.addButton(self.foreground_radio, 0)
        point_type_layout.addWidget(self.foreground_radio)
        
        self.background_radio = QRadioButton("背景点")
        self.point_type_group.addButton(self.background_radio, 1)
        point_type_layout.addWidget(self.background_radio)
        
        point_type_layout.addStretch()
        layout.addLayout(point_type_layout)
        
        # 提示管理按钮
        prompt_buttons_layout = QHBoxLayout()
        
        self.clear_points_btn = QPushButton("清空提示")
        prompt_buttons_layout.addWidget(self.clear_points_btn)
        
        self.undo_btn = QPushButton("撤销")
        prompt_buttons_layout.addWidget(self.undo_btn)
        
        self.redo_btn = QPushButton("重做")
        prompt_buttons_layout.addWidget(self.redo_btn)
        
        layout.addLayout(prompt_buttons_layout)
        
        return group
    
    def _create_process_group(self) -> QGroupBox:
        """创建处理控制组"""
        group = QGroupBox("处理控制")
        layout = QVBoxLayout(group)
        
        # 处理按钮
        buttons_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("▶ 开始分割")
        self.start_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }")
        self.start_btn.setEnabled(False)
        buttons_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("■ 停止")
        self.stop_btn.setEnabled(False)
        buttons_layout.addWidget(self.stop_btn)
        
        self.restart_btn = QPushButton("⟳ 重新分割")
        buttons_layout.addWidget(self.restart_btn)
        
        layout.addLayout(buttons_layout)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        return group
    
    def init_connections(self):
        """初始化信号连接"""
        # 模型设置变化
        self.gpu_checkbox.toggled.connect(self._on_settings_changed)
        self.vit_h_radio.toggled.connect(self._on_settings_changed)
        self.vit_l_radio.toggled.connect(self._on_settings_changed)
        self.vit_b_radio.toggled.connect(self._on_settings_changed)
        
        # 参数变化
        self.confidence_slider.valueChanged.connect(self._on_confidence_changed)
        self.area_spinbox.valueChanged.connect(self._on_settings_changed)
        self.grid_spinbox.valueChanged.connect(self._on_settings_changed)
        self.multimask_checkbox.toggled.connect(self._on_settings_changed)
        
        # 交互模式变化
        self.point_mode_radio.toggled.connect(self._on_interaction_mode_changed)
        self.box_mode_radio.toggled.connect(self._on_interaction_mode_changed)
        self.foreground_radio.toggled.connect(self._on_point_type_changed)
        self.background_radio.toggled.connect(self._on_point_type_changed)
        
        # 按钮点击
        self.start_btn.clicked.connect(self._on_start_clicked)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        self.restart_btn.clicked.connect(self._on_restart_clicked)
        self.clear_points_btn.clicked.connect(self._on_clear_points)
        self.undo_btn.clicked.connect(self._on_undo)
        self.redo_btn.clicked.connect(self._on_redo)
    
    def _on_confidence_changed(self, value: int):
        """置信度滑块变化"""
        confidence = value / 100.0
        self.confidence_label.setText(f"{confidence:.2f}")
        self._on_settings_changed()
    
    def _on_interaction_mode_changed(self):
        """交互模式变化"""
        mode = "point" if self.point_mode_radio.isChecked() else "box"
        self.settings_changed.emit({"interaction_mode": mode})
    
    def _on_point_type_changed(self):
        """点类型变化"""
        point_type = "foreground" if self.foreground_radio.isChecked() else "background"
        self.settings_changed.emit({"point_type": point_type})
    
    def _on_settings_changed(self):
        """设置变化"""
        settings = self.get_settings()
        self.settings_changed.emit(settings)
    
    def _on_start_clicked(self):
        """开始按钮点击"""
        if not self.processing:
            self.set_processing(True)
            params = self.get_parameters()
            self.process_requested.emit(params)
    
    def _on_stop_clicked(self):
        """停止按钮点击"""
        if self.processing:
            self.set_processing(False)
            # 发送停止信号
            self.settings_changed.emit({"action": "stop"})
    
    def _on_restart_clicked(self):
        """重新分割按钮点击"""
        self.settings_changed.emit({"action": "restart"})
    
    def _on_clear_points(self):
        """清空提示点"""
        self.settings_changed.emit({"action": "clear_points"})
    
    def _on_undo(self):
        """撤销"""
        self.settings_changed.emit({"action": "undo"})
    
    def _on_redo(self):
        """重做"""
        self.settings_changed.emit({"action": "redo"})
    
    def get_settings(self) -> dict:
        """获取当前设置"""
        # 模型设置
        model_type = "vit_h"
        if self.vit_l_radio.isChecked():
            model_type = "vit_l"
        elif self.vit_b_radio.isChecked():
            model_type = "vit_b"
        
        return {
            "model": {
                "use_gpu": self.gpu_checkbox.isChecked(),
                "type": model_type,
                "auto_download": self.auto_download_checkbox.isChecked()
            },
            "parameters": {
                "confidence_threshold": self.confidence_slider.value() / 100.0,
                "min_area": self.area_spinbox.value(),
                "grid_size": self.grid_spinbox.value(),
                "multimask_output": self.multimask_checkbox.isChecked()
            }
        }
    
    def get_parameters(self) -> dict:
        """获取分割参数"""
        return {
            "confidence_threshold": self.confidence_slider.value() / 100.0,
            "min_area": self.area_spinbox.value(),
            "grid_size": self.grid_spinbox.value(),
            "multimask": self.multimask_checkbox.isChecked(),
            "use_gpu": self.gpu_checkbox.isChecked()
        }
    
    def set_processing(self, processing: bool):
        """设置处理状态"""
        self.processing = processing
        self.start_btn.setEnabled(not processing)
        self.stop_btn.setEnabled(processing)
        self.progress_bar.setVisible(processing)
        
        if processing:
            self.start_btn.setText("处理中...")
            self.progress_bar.setRange(0, 0)  # 无限进度
        else:
            self.start_btn.setText("▶ 开始分割")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
    
    def set_processing_enabled(self, enabled: bool):
        """设置处理按钮可用状态"""
        self.start_btn.setEnabled(enabled and not self.processing)
        self.restart_btn.setEnabled(enabled)
    
    def update_progress(self, value: int, maximum: int = 100):
        """更新进度条"""
        if maximum > 0:
            self.progress_bar.setRange(0, maximum)
        self.progress_bar.setValue(value)
    
    def set_interaction_mode(self, mode: str):
        """设置交互模式"""
        if mode == "point":
            self.point_mode_radio.setChecked(True)
        elif mode == "box":
            self.box_mode_radio.setChecked(True)
    
    def set_point_type(self, point_type: str):
        """设置点类型"""
        if point_type == "foreground":
            self.foreground_radio.setChecked(True)
        elif point_type == "background":
            self.background_radio.setChecked(True)