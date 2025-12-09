from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QLabel
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QBrush
import logging

logger = logging.getLogger(__name__)

class MaskSelector(QWidget):
    """掩膜选择器控件"""
    
    # 信号定义
    mask_selected = Signal(int)      # 选择掩膜
    mask_visibility_changed = Signal(int, bool)  # 掩膜可见性变化
    
    def __init__(self):
        super().__init__()
        self.masks = []
        self.mask_visibility = {}  # {mask_id: visible}
        
        self.init_ui()
    
    def init_ui(self):
        """初始化界面"""
        layout = QVBoxLayout(self)
        
        # 标题
        title_label = QLabel("掩膜列表")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title_label)
        
        # 掩膜列表
        self.mask_list = QListWidget()
        self.mask_list.setSelectionMode(QListWidget.SingleSelection)
        layout.addWidget(self.mask_list)
        
        # 控制按钮
        button_layout = QHBoxLayout()
        
        self.show_all_btn = QPushButton("显示全部")
        self.hide_all_btn = QPushButton("隐藏全部")
        self.clear_btn = QPushButton("清空")
        
        button_layout.addWidget(self.show_all_btn)
        button_layout.addWidget(self.hide_all_btn)
        button_layout.addWidget(self.clear_btn)
        
        layout.addLayout(button_layout)
        
        # 连接信号
        self.mask_list.itemClicked.connect(self._on_mask_clicked)
        self.mask_list.itemChanged.connect(self._on_mask_changed)
        
        self.show_all_btn.clicked.connect(self.show_all_masks)
        self.hide_all_btn.clicked.connect(self.hide_all_masks)
        self.clear_btn.clicked.connect(self.clear_masks)
    
    def update_masks(self, masks_data: list):
        """更新掩膜列表"""
        self.masks = masks_data
        self.mask_list.clear()
        
        for mask_data in masks_data:
            mask_id = mask_data.get('id', 0)
            confidence = mask_data.get('confidence', 0)
            area = mask_data.get('area', 0)
            
            # 创建列表项
            item = QListWidgetItem(f"掩膜 {mask_id} - 置信度: {confidence:.2f} - 面积: {area:.1f}")
            item.setData(Qt.UserRole, mask_id)
            
            # 设置复选框
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.mask_visibility[mask_id] = True
            
            self.mask_list.addItem(item)
    
    def _on_mask_clicked(self, item):
        """掩膜点击事件"""
        mask_id = item.data(Qt.UserRole)
        self.mask_selected.emit(mask_id)
    
    def _on_mask_changed(self, item):
        """掩膜状态变化"""
        mask_id = item.data(Qt.UserRole)
        visible = item.checkState() == Qt.Checked
        self.mask_visibility[mask_id] = visible
        self.mask_visibility_changed.emit(mask_id, visible)
    
    def show_all_masks(self):
        """显示所有掩膜"""
        for i in range(self.mask_list.count()):
            item = self.mask_list.item(i)
            item.setCheckState(Qt.Checked)
    
    def hide_all_masks(self):
        """隐藏所有掩膜"""
        for i in range(self.mask_list.count()):
            item = self.mask_list.item(i)
            item.setCheckState(Qt.Unchecked)
    
    def clear_masks(self):
        """清空掩膜"""
        self.masks = []
        self.mask_list.clear()
        self.mask_visibility.clear()