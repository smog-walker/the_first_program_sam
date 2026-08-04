from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, 
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
    QCheckBox, QComboBox, QTextEdit, QFrame, QScrollArea
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class ResultsPanel(QWidget):
    """结果面板 - 显示分割结果和统计信息"""
    
    # 信号定义
    mask_selected = Signal(int)      # 选择掩膜
    export_requested = Signal(dict)  # 导出请求
    
    def __init__(self):
        super().__init__()
        self.current_results = []
        self.selected_masks = set()
        
        self.init_ui()
        self.init_connections()
        self.apply_styles()  # 应用样式
    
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
        
        # 结果列表组
        results_group = self._create_results_group()
        layout.addWidget(results_group)
        
        # 统计信息组
        stats_group = self._create_statistics_group()
        layout.addWidget(stats_group)
        
        # 导出选项组
        export_group = self._create_export_group()
        layout.addWidget(export_group)
        
        layout.addStretch()
        
        # 设置滚动区域的内容
        scroll_area.setWidget(main_widget)
        
        # 设置主布局
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll_area)
        
        # 设置尺寸策略 - 适应新的布局
        self.setMinimumHeight(300)
        self.setMaximumHeight(600)  # 限制最大高度
    
    def apply_styles(self):
        """应用样式设置 - 确保文字清晰可见"""
        # 设置结果面板的样式，确保所有文字为黑色
        self.setStyleSheet("""
            QGroupBox {
                color: black;
                font-weight: bold;
            }
            QLabel {
                color: black;
            }
            QTableWidget {
                color: black;
                background-color: white;
                alternate-background-color: #f8f9fa;
                gridline-color: #e0e0e0;
            }
            QTableWidget::item {
                color: black;
                padding: 5px;
                border-bottom: 1px solid #f0f0f0;
            }
            QTableWidget::item:selected {
                background-color: #E3F2FD;
                color: black;
            }
            QHeaderView::section {
                background-color: #f0f0f0;
                color: black;
                padding: 8px;
                border: none;
                border-right: 1px solid #e0e0e0;
                border-bottom: 1px solid #e0e0e0;
                font-weight: bold;
            }
            QTextEdit {
                color: black;
                background-color: white;
                border: 1px solid #BDBDBD;
                border-radius: 4px;
                padding: 5px;
            }
            QCheckBox {
                color: black;
                spacing: 5px;
            }
            QComboBox {
                color: black;
                background-color: white;
            }
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
        """)

    def _create_results_group(self) -> QGroupBox:
        """创建结果列表组"""
        group = QGroupBox("检测结果")
        layout = QVBoxLayout(group)
        
        # 结果表格
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(6)
        self.results_table.setHorizontalHeaderLabels(["选择", "ID", "类型", "面积", "置信度", "操作"])
        
        # 设置表格属性
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 选择列自适应
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # ID列自适应
        header.setSectionResizeMode(2, QHeaderView.Stretch)           # 类型列拉伸
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)  # 面积列自适应
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)  # 置信度列自适应
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)  # 操作列自适应
        
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setAlternatingRowColors(True)  # 交替行颜色
        self.results_table.setMinimumHeight(200)  # 设置最小高度
        
        layout.addWidget(self.results_table)
        
        # 统计信息
        self.summary_label = QLabel("总计: 0个区域")
        self.summary_label.setAlignment(Qt.AlignRight)
        layout.addWidget(self.summary_label)
        
        return group
    
    def _create_statistics_group(self) -> QGroupBox:
        """创建统计信息组"""
        group = QGroupBox("统计信息")
        layout = QVBoxLayout(group)
        
        # 统计信息显示区域
        self.stats_text = QTextEdit()
        self.stats_text.setMaximumHeight(150)
        self.stats_text.setReadOnly(True)
        self.stats_text.setPlainText("暂无统计信息")
        # 确保文字颜色为黑色
        self.stats_text.setStyleSheet("color: black;")
        
        layout.addWidget(self.stats_text)
        
        return group
    
    def _create_export_group(self) -> QGroupBox:
        """创建导出选项组"""
        group = QGroupBox("导出选项")
        layout = QVBoxLayout(group)
        
        # 导出格式选择
        format_layout = QHBoxLayout()
        format_label = QLabel("导出格式:")
        format_label.setStyleSheet("color: black;")
        format_layout.addWidget(format_label)
        
        self.export_format = QComboBox()
        self.export_format.addItems(["PNG图片", "JSON数据", "CSV表格", "PDF报告"])
        format_layout.addWidget(self.export_format)
        
        format_layout.addStretch()
        layout.addLayout(format_layout)
        
        # 导出选项
        options_layout = QVBoxLayout()
        
        self.export_image_check = QCheckBox("保存为图片 (PNG)")
        self.export_image_check.setChecked(True)
        self.export_image_check.setStyleSheet("color: black;")
        options_layout.addWidget(self.export_image_check)
        
        self.export_json_check = QCheckBox("保存为JSON数据")
        self.export_json_check.setStyleSheet("color: black;")
        options_layout.addWidget(self.export_json_check)
        
        self.export_csv_check = QCheckBox("保存为CSV表格")
        self.export_csv_check.setStyleSheet("color: black;")
        options_layout.addWidget(self.export_csv_check)
        
        self.export_pdf_check = QCheckBox("生成报告 (PDF)")
        self.export_pdf_check.setStyleSheet("color: black;")
        options_layout.addWidget(self.export_pdf_check)
        
        layout.addLayout(options_layout)
        
        # 导出按钮
        self.export_btn = QPushButton("导出选择的结果")
        self.export_btn.setStyleSheet("QPushButton { background-color: #2196F3; color: white; }")
        layout.addWidget(self.export_btn)
        
        return group
    
    def init_connections(self):
        """初始化信号连接"""
        # 表格选择变化
        self.results_table.cellClicked.connect(self._on_table_cell_clicked)
        
        # 导出按钮
        self.export_btn.clicked.connect(self._on_export_clicked)
    
    def _on_table_cell_clicked(self, row: int, column: int):
        """表格单元格点击"""
        if column == 0:  # 选择列
            # 切换选择状态
            item = self.results_table.item(row, column)
            if item:
                mask_id = int(self.results_table.item(row, 1).text())
                if mask_id in self.selected_masks:
                    self.selected_masks.remove(mask_id)
                    item.setText("□")
                else:
                    self.selected_masks.add(mask_id)
                    item.setText("☑")
        
        elif column == 5:  # 操作列
            # 查看掩膜详情
            mask_id = int(self.results_table.item(row, 1).text())
            self.mask_selected.emit(mask_id)
    
    def _on_export_clicked(self):
        """导出按钮点击"""
        export_options = {
            'format': self.export_format.currentText(),
            'export_image': self.export_image_check.isChecked(),
            'export_json': self.export_json_check.isChecked(),
            'export_csv': self.export_csv_check.isChecked(),
            'export_pdf': self.export_pdf_check.isChecked(),
            'selected_masks': list(self.selected_masks)
        }
        
        self.export_requested.emit(export_options)
    
    def update_results(self, results: Dict[str, Any]):
        """更新结果显示"""
        self.current_results = results.get('masks', [])
        self.selected_masks.clear()
        
        # 更新表格
        self._update_results_table()
        
        # 更新统计信息
        self._update_statistics()
        
        # 更新摘要
        self._update_summary()
    
    def _update_results_table(self):
        """更新结果表格"""
        self.results_table.setRowCount(len(self.current_results))
        
        for row, mask_data in enumerate(self.current_results):
            # 选择列
            select_item = QTableWidgetItem("□")
            select_item.setTextAlignment(Qt.AlignCenter)
            self.results_table.setItem(row, 0, select_item)
            
            # ID列
            id_item = QTableWidgetItem(str(mask_data.get('id', row + 1)))
            self.results_table.setItem(row, 1, id_item)
            
            # 类型列（暂时使用默认值）
            type_item = QTableWidgetItem("未知矿物")
            self.results_table.setItem(row, 2, type_item)
            
            # 面积列
            area = mask_data.get('area', 0)
            area_item = QTableWidgetItem(f"{area:.1f}")
            self.results_table.setItem(row, 3, area_item)
            
            # 置信度列
            confidence = mask_data.get('confidence', 0)
            confidence_item = QTableWidgetItem(f"{confidence:.2f}")
            self.results_table.setItem(row, 4, confidence_item)
            
            # 操作列
            action_item = QTableWidgetItem("👁️ 查看")
            action_item.setTextAlignment(Qt.AlignCenter)
            self.results_table.setItem(row, 5, action_item)
    
    def _update_statistics(self):
        """更新统计信息"""
        if not self.current_results:
            self.stats_text.setPlainText("暂无统计信息")
            return
        
        # 计算统计信息
        total_masks = len(self.current_results)
        total_area = sum(mask.get('area', 0) for mask in self.current_results)
        avg_area = total_area / total_masks if total_masks > 0 else 0
        max_area = max((mask.get('area', 0) for mask in self.current_results), default=0)
        avg_confidence = sum(mask.get('confidence', 0) for mask in self.current_results) / total_masks
        
        # 生成统计文本
        stats_text = f"""
矿物分布统计:
├─ 检测区域总数: {total_masks}个
├─ 总面积: {total_area:.1f}像素
├─ 平均面积: {avg_area:.1f}像素
├─ 最大面积: {max_area:.1f}像素
└─ 平均置信度: {avg_confidence:.2%}
        """
        
        self.stats_text.setPlainText(stats_text.strip())
    
    def _update_summary(self):
        """更新摘要信息"""
        total_masks = len(self.current_results)
        total_area = sum(mask.get('area', 0) for mask in self.current_results)
        self.summary_label.setText(f"总计: {total_masks}个区域，{total_area:.1f}像素")
    
    def clear_results(self):
        """清空结果"""
        self.current_results = []
        self.selected_masks.clear()
        self.results_table.setRowCount(0)
        self.stats_text.setPlainText("暂无统计信息")
        self.summary_label.setText("总计: 0个区域")
    
    def update_yolo_results(self, results: dict):
        """更新YOLO分析结果"""
        try:
            # 清空现有结果
            self.clear_results()
            
            # 提取分割结果
            segmentation_results = results.get('segmentation_results', [])
            detection_results = results.get('detection_results', {})
            statistics = results.get('statistics', {})
            
            # 转换结果为面板格式
            self.current_results = []
            
            for i, seg_result in enumerate(segmentation_results):
                detection_info = seg_result.get('detection_info', {})
                mask_info = seg_result.get('masks', [{}])[0] if seg_result.get('masks') else {}
                
                # 创建结果条目
                result_entry = {
                    'id': i,
                    'mineral_type': detection_info.get('mineral_type', '未知'),
                    'confidence': detection_info.get('confidence', 0.0),
                    'area': mask_info.get('area', 0),
                    'box': detection_info.get('box', [0, 0, 0, 0]),
                    'contour': mask_info.get('contour', [])
                }
                
                self.current_results.append(result_entry)
            
            # 更新界面
            self._update_results_table()
            self._update_statistics_yolo(statistics)
            self._update_summary()
            
            logger.info(f"YOLO结果更新完成: {len(self.current_results)}个目标")
            
        except Exception as e:
            logger.error(f"更新YOLO结果失败: {e}")
            self.stats_text.setPlainText(f"结果更新失败: {e}")
    
    def _update_statistics_yolo(self, statistics: dict):
        """更新YOLO分析的统计信息"""
        total_detections = statistics.get('total_detections', 0)
        successful_segmentations = statistics.get('successful_segmentations', 0)
        success_rate = statistics.get('success_rate', 0)
        total_area = statistics.get('total_area', 0)
        average_area = statistics.get('average_area', 0)
        mineral_distribution = statistics.get('mineral_distribution', {})
        
        # 生成详细的统计文本
        stats_text = f"""
YOLO分析统计报告:

检测概况:
├─ 检测目标总数: {total_detections}个
├─ 成功分割数量: {successful_segmentations}个
├─ 分割成功率: {success_rate:.1%}
├─ 总面积: {total_area:.1f}像素
└─ 平均面积: {average_area:.1f}像素

矿物分布:
"""
        
        # 添加矿物分布信息
        for mineral, count in mineral_distribution.items():
            stats_text += f"├─ {mineral}: {count}个\n"
        
        if mineral_distribution:
            stats_text += "└─ 矿物种类: {}种".format(len(mineral_distribution))
        else:
            stats_text += "└─ 暂无矿物分布数据"
        
        self.stats_text.setPlainText(stats_text.strip())