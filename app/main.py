# SAM矿石分割系统 - 主程序入口
# 基于PySide6的桌面应用

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
except ImportError:
    print("缺少依赖: PySide6。请在当前Python环境安装依赖后重新运行。")
    sys.exit(1)

from app.ui.main_window import MainWindow
from app.core.data_manager import DataManager
from app.core.utils import setup_logging


def main():
    """主函数"""
    # 设置日志
    setup_logging()

    # 创建应用
    app = QApplication(sys.argv)
    app.setApplicationName("SAM矿石分割系统")
    app.setOrganizationName("YourUniversity")

    # 设置字体
    font = QFont("Microsoft YaHei", 10)  # Windows
    # font = QFont("PingFang SC", 11)    # macOS
    # font = QFont("Noto Sans CJK SC", 10)  # Linux
    app.setFont(font)

    # 设置样式
    app.setStyle("Fusion")

    # 初始化数据管理器
    data_manager = DataManager()

    # 创建主窗口
    window = MainWindow(data_manager)
    window.setWindowTitle("SAM矿石分割系统 v1.0")

    # 显示窗口
    window.show()
    window.showMaximized()  # 最大化显示

    # 运行应用
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
