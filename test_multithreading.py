"""
多线程功能测试脚本
验证后台线程处理是否正常工作
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton, QLabel, QProgressBar
from PySide6.QtCore import QThread, Signal, QTimer
import time
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TestWorker(QThread):
    """测试工作线程"""
    
    progress = Signal(int, str)
    finished = Signal(str)
    
    def run(self):
        """模拟长时间操作"""
        for i in range(1, 101):
            time.sleep(0.05)  # 模拟处理时间
            self.progress.emit(i, f"处理中... {i}%")
        
        self.finished.emit("测试完成")


class TestWindow(QMainWindow):
    """测试窗口"""
    
    def __init__(self):
        super().__init__()
        self.worker = None
        self.init_ui()
    
    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("多线程测试")
        self.setGeometry(100, 100, 400, 200)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        
        # 测试按钮
        self.test_button = QPushButton("开始测试（主线程）")
        self.test_button.clicked.connect(self.test_main_thread)
        layout.addWidget(self.test_button)
        
        self.thread_button = QPushButton("开始测试（多线程）")
        self.thread_button.clicked.connect(self.test_multithread)
        layout.addWidget(self.thread_button)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # 状态标签
        self.status_label = QLabel("点击按钮开始测试")
        layout.addWidget(self.status_label)
        
        # 交互测试标签
        self.interactive_label = QLabel("尝试在测试过程中点击我或拖动窗口")
        self.interactive_label.mousePressEvent = lambda e: self.on_label_click()
        layout.addWidget(self.interactive_label)
    
    def on_label_click(self):
        """标签点击事件"""
        self.status_label.setText(f"标签被点击: {time.strftime('%H:%M:%S')}")
    
    def test_main_thread(self):
        """主线程测试（会冻结界面）"""
        self.status_label.setText("主线程测试开始 - 界面将冻结")
        self.test_button.setEnabled(False)
        
        # 模拟长时间操作（在主线程中）
        for i in range(1, 101):
            time.sleep(0.05)  # 模拟处理时间
            self.progress_bar.setValue(i)
            self.status_label.setText(f"主线程处理中... {i}%")
            # 强制UI更新（但效果有限）
            QApplication.processEvents()
        
        self.status_label.setText("主线程测试完成")
        self.test_button.setEnabled(True)
    
    def test_multithread(self):
        """多线程测试（界面保持响应）"""
        self.thread_button.setEnabled(False)
        self.test_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # 创建工作线程
        self.worker = TestWorker()
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()
        
        self.status_label.setText("多线程测试开始 - 界面保持响应")
    
    def on_worker_progress(self, progress, message):
        """工作线程进度更新"""
        self.progress_bar.setValue(progress)
        self.status_label.setText(message)
    
    def on_worker_finished(self, result):
        """工作线程完成"""
        self.progress_bar.setVisible(False)
        self.thread_button.setEnabled(True)
        self.test_button.setEnabled(True)
        self.status_label.setText(result)


def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    # 创建测试窗口
    window = TestWindow()
    window.show()
    
    # 运行应用
    sys.exit(app.exec())


if __name__ == "__main__":
    main()