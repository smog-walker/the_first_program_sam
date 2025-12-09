"""
设置对话框
"""

from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, 
                               QLabel, QPushButton, QCheckBox, QComboBox, 
                               QSpinBox, QDoubleSpinBox, QGroupBox)
from PySide6.QtCore import Qt, Signal
import logging

logger = logging.getLogger(__name__)

class SettingsDialog(QDialog):
    """设置对话框"""
    
    # 信号定义
    settings_changed = Signal(dict)  # 设置变化
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("系统设置")
        self.setFixedSize(500, 600)
        self.settings = {}
        self.init_ui()
        self.load_default_settings()
    
    def init_ui(self):
        """初始化界面"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 通用设置组
        general_group = QGroupBox("通用设置")
        general_layout = QFormLayout(general_group)
        
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["浅色主题", "深色主题", "系统主题"])
        general_layout.addRow("界面主题:", self.theme_combo)
        
        self.language_combo = QComboBox()
        self.language_combo.addItems(["中文", "English"])
        general_layout.addRow("语言:", self.language_combo)
        
        self.auto_save_check = QCheckBox("自动保存结果")
        general_layout.addRow(self.auto_save_check)
        
        layout.addWidget(general_group)
        
        # 模型设置组
        model_group = QGroupBox("模型设置")
        model_layout = QFormLayout(model_group)
        
        self.gpu_accel_check = QCheckBox("启用GPU加速")
        model_layout.addRow(self.gpu_accel_check)
        
        self.model_type_combo = QComboBox()
        self.model_type_combo.addItems(["SAM ViT-B", "SAM ViT-L", "SAM ViT-H"])
        model_layout.addRow("模型类型:", self.model_type_combo)
        
        layout.addWidget(model_group)
        
        # 分割参数组
        segmentation_group = QGroupBox("分割参数")
        segmentation_layout = QFormLayout(segmentation_group)
        
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        segmentation_layout.addRow("置信度阈值:", self.confidence_spin)
        
        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(0, 10000)
        self.min_area_spin.setSingleStep(10)
        segmentation_layout.addRow("最小面积(像素):", self.min_area_spin)
        
        self.grid_size_spin = QSpinBox()
        self.grid_size_spin.setRange(1, 100)
        self.grid_size_spin.setSingleStep(1)
        segmentation_layout.addRow("网格大小:", self.grid_size_spin)
        
        layout.addWidget(segmentation_group)
        
        # 界面设置组
        ui_group = QGroupBox("界面设置")
        ui_layout = QFormLayout(ui_group)
        
        self.show_toolbar_check = QCheckBox("显示工具栏")
        ui_layout.addRow(self.show_toolbar_check)
        
        self.show_statusbar_check = QCheckBox("显示状态栏")
        ui_layout.addRow(self.show_statusbar_check)
        
        self.animation_check = QCheckBox("启用动画效果")
        ui_layout.addRow(self.animation_check)
        
        layout.addWidget(ui_group)
        
        # 按钮
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        self.reset_button = QPushButton("恢复默认")
        self.reset_button.clicked.connect(self.reset_settings)
        button_layout.addWidget(self.reset_button)
        
        self.apply_button = QPushButton("应用")
        self.apply_button.clicked.connect(self.apply_settings)
        button_layout.addWidget(self.apply_button)
        
        self.ok_button = QPushButton("确定")
        self.ok_button.clicked.connect(self.accept_and_apply)
        button_layout.addWidget(self.ok_button)
        
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_button)
        
        layout.addLayout(button_layout)
    
    def load_default_settings(self):
        """加载默认设置"""
        self.settings = {
            'theme': 'light',
            'language': 'zh',
            'auto_save': True,
            'gpu_acceleration': True,
            'model_type': 'vit_b',
            'confidence_threshold': 0.5,
            'min_area': 100,
            'grid_size': 32,
            'show_toolbar': True,
            'show_statusbar': True,
            'enable_animations': True
        }
        self.update_ui_from_settings()
    
    def update_ui_from_settings(self):
        """根据设置更新UI"""
        # 主题
        theme_map = {'light': 0, 'dark': 1, 'system': 2}
        self.theme_combo.setCurrentIndex(theme_map.get(self.settings['theme'], 0))
        
        # 语言
        lang_map = {'zh': 0, 'en': 1}
        self.language_combo.setCurrentIndex(lang_map.get(self.settings['language'], 0))
        
        # 复选框
        self.auto_save_check.setChecked(self.settings['auto_save'])
        self.gpu_accel_check.setChecked(self.settings['gpu_acceleration'])
        self.show_toolbar_check.setChecked(self.settings['show_toolbar'])
        self.show_statusbar_check.setChecked(self.settings['show_statusbar'])
        self.animation_check.setChecked(self.settings['enable_animations'])
        
        # 模型类型
        model_map = {'vit_b': 0, 'vit_l': 1, 'vit_h': 2}
        self.model_type_combo.setCurrentIndex(model_map.get(self.settings['model_type'], 0))
        
        # 数值设置
        self.confidence_spin.setValue(self.settings['confidence_threshold'])
        self.min_area_spin.setValue(self.settings['min_area'])
        self.grid_size_spin.setValue(self.settings['grid_size'])
    
    def get_settings_from_ui(self) -> dict:
        """从UI获取设置"""
        return {
            'theme': ['light', 'dark', 'system'][self.theme_combo.currentIndex()],
            'language': ['zh', 'en'][self.language_combo.currentIndex()],
            'auto_save': self.auto_save_check.isChecked(),
            'gpu_acceleration': self.gpu_accel_check.isChecked(),
            'model_type': ['vit_b', 'vit_l', 'vit_h'][self.model_type_combo.currentIndex()],
            'confidence_threshold': self.confidence_spin.value(),
            'min_area': self.min_area_spin.value(),
            'grid_size': self.grid_size_spin.value(),
            'show_toolbar': self.show_toolbar_check.isChecked(),
            'show_statusbar': self.show_statusbar_check.isChecked(),
            'enable_animations': self.animation_check.isChecked()
        }
    
    def reset_settings(self):
        """恢复默认设置"""
        self.load_default_settings()
        logger.info("设置已恢复为默认值")
    
    def apply_settings(self):
        """应用设置"""
        new_settings = self.get_settings_from_ui()
        self.settings.update(new_settings)
        self.settings_changed.emit(self.settings)
        logger.info("设置已应用")
    
    def accept_and_apply(self):
        """确定并应用设置"""
        self.apply_settings()
        self.accept()
    
    def get_current_settings(self) -> dict:
        """获取当前设置"""
        return self.settings.copy()
    
    def set_settings(self, settings: dict):
        """设置当前设置"""
        self.settings.update(settings)
        self.update_ui_from_settings()