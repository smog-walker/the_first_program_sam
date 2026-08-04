"""
YOLO+SAM矿物分析系统 - 简化主程序
专注于自动矿石检测和分割功能
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QLabel, QPushButton, QTextEdit, QFileDialog, QProgressBar, QGroupBox, QHBoxLayout
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QPixmap
import cv2
import numpy as np
import logging
import torch

from app.core.yolo_sam_integrator import YOLOSAMIntegrator, create_mineral_analysis_system

logger = logging.getLogger(__name__)


class ProcessingThread(QThread):
    """处理线程"""
    
    progress = Signal(int, str)
    finished = Signal(dict)
    error = Signal(str)
    
    def __init__(self, integrator, image_path):
        super().__init__()
        self.integrator = integrator
        self.image_path = image_path
    
    def run(self):
        """执行处理"""
        try:
            # 加载图像
            self.progress.emit(10, "加载图像中...")
            image = cv2.imread(self.image_path)
            if image is None:
                raise ValueError(f"无法加载图像: {self.image_path}")
            
            # YOLO检测
            self.progress.emit(30, "YOLO检测矿石目标...")
            
            # SAM分割
            self.progress.emit(60, "SAM精确分割...")
            
            # 完整处理
            self.progress.emit(80, "结果融合和分析...")
            results = self.integrator.process_image(image)
            
            # 可视化结果
            self.progress.emit(90, "生成可视化结果...")
            visualized_image = self.integrator.visualize_results(image, results)
            results['visualized_image'] = visualized_image
            results['original_image'] = image
            
            self.progress.emit(100, "处理完成")
            self.finished.emit(results)
            
        except Exception as e:
            logger.error(f"处理失败: {e}")
            self.error.emit(str(e))


class YOLOSAMWindow(QMainWindow):
    """YOLO+SAM主窗口"""
    
    def __init__(self):
        super().__init__()
        self.integrator = None
        self.current_image_path = None
        self.processing_thread = None
        self.yolo_model_path = None
        
        self.init_ui()
        self.load_integrator()
    
    def init_ui(self):
        """初始化界面"""
        self.setWindowTitle("YOLO+SAM矿物分析系统 v2.0")
        self.setGeometry(100, 100, 1000, 700)
        
        # 中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        
        # 标题
        title_label = QLabel("智能矿物分析系统")
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(16)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        # 控制区域
        self.create_control_section(layout)
        
        # 进度区域
        self.create_progress_section(layout)
        
        # 结果显示区域
        self.create_results_section(layout)
    
    def create_control_section(self, parent_layout):
        """创建控制区域"""
        control_group = QGroupBox("控制面板")
        control_layout = QHBoxLayout(control_group)
        
        # 加载图像按钮
        self.load_button = QPushButton("加载矿石图像")
        self.load_button.clicked.connect(self.load_image)
        control_layout.addWidget(self.load_button)
        
        # 处理按钮
        self.process_button = QPushButton("开始分析")
        self.process_button.clicked.connect(self.start_processing)
        self.process_button.setEnabled(False)
        control_layout.addWidget(self.process_button)
        
        # 选择YOLO权重
        self.select_weight_button = QPushButton("选择YOLO权重")
        self.select_weight_button.clicked.connect(self.select_yolo_weight)
        control_layout.addWidget(self.select_weight_button)
        
        # 状态标签
        self.status_label = QLabel("就绪 - 请加载图像")
        control_layout.addWidget(self.status_label)
        
        parent_layout.addWidget(control_group)
    
    def create_progress_section(self, parent_layout):
        """创建进度区域"""
        progress_group = QGroupBox("处理进度")
        progress_layout = QVBoxLayout(progress_group)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        progress_layout.addWidget(self.progress_bar)
        
        # 进度文本
        self.progress_label = QLabel("")
        self.progress_label.setAlignment(Qt.AlignCenter)
        progress_layout.addWidget(self.progress_label)
        
        parent_layout.addWidget(progress_group)
    
    def create_results_section(self, parent_layout):
        """创建结果显示区域"""
        results_group = QGroupBox("分析结果")
        results_layout = QVBoxLayout(results_group)
        
        # 结果文本
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        results_layout.addWidget(self.results_text)
        
        parent_layout.addWidget(results_group)
    
    def load_integrator(self):
        """加载集成器"""
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.integrator = create_mineral_analysis_system(
                yolo_model_path=self.yolo_model_path,
                device=device,
                imgsz=768,
                conf=0.7
            )
            self.status_label.setText("系统就绪 - 模型加载成功")
            logger.info("YOLO+SAM集成器加载成功")
        except Exception as e:
            self.status_label.setText(f"系统错误: {e}")
            logger.error(f"集成器加载失败: {e}")
    
    def select_yolo_weight(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLO权重", "", 
            "模型文件 (*.pt)"
        )
        if file_path:
            self.yolo_model_path = file_path
            self.status_label.setText(f"已选择权重: {Path(file_path).name}")
            self.load_integrator()
    
    def load_image(self):
        """加载图像"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择矿石图像", "", 
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tiff)"
        )
        
        if file_path:
            self.current_image_path = file_path
            self.process_button.setEnabled(True)
            self.status_label.setText(f"已加载: {Path(file_path).name}")
            
            # 显示图像信息
            image = cv2.imread(file_path)
            if image is not None:
                info = f"图像尺寸: {image.shape[1]}x{image.shape[0]}, 通道: {image.shape[2]}"
                self.results_text.setText(f"已加载图像:\n{file_path}\n{info}")
    
    def start_processing(self):
        """开始处理"""
        if not self.current_image_path or not self.integrator:
            return
        
        # 禁用按钮
        self.load_button.setEnabled(False)
        self.process_button.setEnabled(False)
        
        # 显示进度
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # 创建处理线程
        self.processing_thread = ProcessingThread(self.integrator, self.current_image_path)
        self.processing_thread.progress.connect(self.on_progress)
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error.connect(self.on_processing_error)
        self.processing_thread.start()
    
    def on_progress(self, progress, message):
        """进度更新"""
        self.progress_bar.setValue(progress)
        self.progress_label.setText(message)
    
    def on_processing_finished(self, results):
        """处理完成"""
        # 启用按钮
        self.load_button.setEnabled(True)
        self.process_button.setEnabled(True)
        
        # 隐藏进度条
        self.progress_bar.setVisible(False)
        
        # 显示结果
        self.display_results(results)
        
        self.status_label.setText("分析完成")
    
    def on_processing_error(self, error_message):
        """处理错误"""
        # 启用按钮
        self.load_button.setEnabled(True)
        self.process_button.setEnabled(True)
        
        # 隐藏进度条
        self.progress_bar.setVisible(False)
        
        self.status_label.setText(f"处理失败: {error_message}")
        self.results_text.setText(f"错误: {error_message}")
    
    def display_results(self, results):
        """显示分析结果"""
        stats = results.get('statistics', {})
        detection_results = results.get('detection_results', {})
        
        result_text = "=== 矿物分析结果 ===\n\n"
        
        # 基本统计
        result_text += f"检测目标数: {stats.get('total_detections', 0)}\n"
        result_text += f"成功分割: {stats.get('successful_segmentations', 0)}\n"
        result_text += f"成功率: {stats.get('success_rate', 0)*100:.1f}%\n"
        result_text += f"总矿石面积: {stats.get('total_area', 0):.1f} px²\n"
        result_text += f"平均面积: {stats.get('average_area', 0):.1f} px²\n"
        result_text += f"处理时间: {results.get('processing_time', 0):.2f}秒\n\n"
        
        # 矿物分布
        mineral_dist = stats.get('mineral_distribution', {})
        if mineral_dist:
            result_text += "矿物分布:\n"
            for mineral, count in mineral_dist.items():
                result_text += f"  {mineral}: {count}个\n"
        
        # 检测详情
        if detection_results.get('boxes'):
            result_text += "\n检测详情:\n"
            for i, (box, mineral, confidence) in enumerate(zip(
                detection_results['boxes'],
                detection_results['mineral_names'],
                detection_results['confidences']
            )):
                result_text += f"目标{i+1}: {mineral} (置信度: {confidence:.2f})\n"
        
        self.results_text.setText(result_text)
        
        # 保存可视化结果（可选）
        if 'visualized_image' in results:
            output_path = str(Path(self.current_image_path).with_suffix('.result.jpg'))
            cv2.imwrite(output_path, results['visualized_image'])
            logger.info(f"可视化结果已保存: {output_path}")


def main():
    """主函数"""
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # 创建应用
    app = QApplication(sys.argv)
    app.setApplicationName("YOLO+SAM矿物分析系统")
    
    # 设置字体
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    
    # 创建主窗口
    window = YOLOSAMWindow()
    window.show()
    
    # 运行应用
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
