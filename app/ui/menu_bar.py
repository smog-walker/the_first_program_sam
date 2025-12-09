"""
菜单栏组件
"""

from PySide6.QtWidgets import QMenuBar, QMenu
from PySide6.QtCore import Signal
from PySide6.QtGui import QKeySequence, QAction
import logging

logger = logging.getLogger(__name__)

class MenuBar(QMenuBar):
    """自定义菜单栏"""
    
    # 信号定义
    file_opened = Signal(str)      # 打开文件
    file_saved = Signal(str)       # 保存文件
    export_requested = Signal(str) # 导出请求
    settings_requested = Signal()  # 设置请求
    about_requested = Signal()     # 关于请求
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.init_connections()
    
    def init_ui(self):
        """初始化界面"""
        # 文件菜单
        file_menu = self.addMenu("文件(&F)")
        
        # 打开文件
        self.open_action = QAction("打开图片(&O)", self)
        self.open_action.setShortcut(QKeySequence.Open)
        file_menu.addAction(self.open_action)
        
        # 保存文件
        self.save_action = QAction("保存结果(&S)", self)
        self.save_action.setShortcut(QKeySequence.Save)
        file_menu.addAction(self.save_action)
        
        file_menu.addSeparator()
        
        # 导出子菜单
        export_menu = file_menu.addMenu("导出(&E)")
        
        self.export_png_action = QAction("导出为PNG", self)
        export_menu.addAction(self.export_png_action)
        
        self.export_json_action = QAction("导出为JSON", self)
        export_menu.addAction(self.export_json_action)
        
        self.export_csv_action = QAction("导出为CSV", self)
        export_menu.addAction(self.export_csv_action)
        
        self.export_pdf_action = QAction("导出为PDF", self)
        export_menu.addAction(self.export_pdf_action)
        
        file_menu.addSeparator()
        
        # 退出
        self.exit_action = QAction("退出(&X)", self)
        self.exit_action.setShortcut(QKeySequence.Quit)
        file_menu.addAction(self.exit_action)
        
        # 编辑菜单
        edit_menu = self.addMenu("编辑(&E)")
        
        self.undo_action = QAction("撤销(&U)", self)
        self.undo_action.setShortcut(QKeySequence.Undo)
        self.undo_action.setEnabled(False)
        edit_menu.addAction(self.undo_action)
        
        self.redo_action = QAction("重做(&R)", self)
        self.redo_action.setShortcut(QKeySequence.Redo)
        self.redo_action.setEnabled(False)
        edit_menu.addAction(self.redo_action)
        
        edit_menu.addSeparator()
        
        self.clear_action = QAction("清空标注(&C)", self)
        edit_menu.addAction(self.clear_action)
        
        # 视图菜单
        view_menu = self.addMenu("视图(&V)")
        
        self.zoom_in_action = QAction("放大(&I)", self)
        self.zoom_in_action.setShortcut(QKeySequence.ZoomIn)
        view_menu.addAction(self.zoom_in_action)
        
        self.zoom_out_action = QAction("缩小(&O)", self)
        self.zoom_out_action.setShortcut(QKeySequence.ZoomOut)
        view_menu.addAction(self.zoom_out_action)
        
        self.reset_zoom_action = QAction("重置缩放(&R)", self)
        view_menu.addAction(self.reset_zoom_action)
        
        view_menu.addSeparator()
        
        self.toggle_sidebar_action = QAction("显示/隐藏侧边栏(&S)", self)
        view_menu.addAction(self.toggle_sidebar_action)
        
        # 工具菜单
        tools_menu = self.addMenu("工具(&T)")
        
        self.settings_action = QAction("设置(&S)", self)
        tools_menu.addAction(self.settings_action)
        
        # 帮助菜单
        help_menu = self.addMenu("帮助(&H)")
        
        self.about_action = QAction("关于(&A)", self)
        help_menu.addAction(self.about_action)
    
    def init_connections(self):
        """初始化信号连接"""
        self.open_action.triggered.connect(self._on_open_file)
        self.save_action.triggered.connect(self._on_save_file)
        self.export_png_action.triggered.connect(lambda: self._on_export("PNG"))
        self.export_json_action.triggered.connect(lambda: self._on_export("JSON"))
        self.export_csv_action.triggered.connect(lambda: self._on_export("CSV"))
        self.export_pdf_action.triggered.connect(lambda: self._on_export("PDF"))
        self.exit_action.triggered.connect(self._on_exit)
        self.settings_action.triggered.connect(self._on_settings)
        self.about_action.triggered.connect(self._on_about)
    
    def _on_open_file(self):
        """打开文件"""
        logger.info("打开文件菜单被点击")
        # 实际文件选择将在主窗口中处理
        self.file_opened.emit("")
    
    def _on_save_file(self):
        """保存文件"""
        logger.info("保存文件菜单被点击")
        self.file_saved.emit("")
    
    def _on_export(self, format_type: str):
        """导出文件"""
        logger.info(f"导出为 {format_type} 菜单被点击")
        self.export_requested.emit(format_type)
    
    def _on_exit(self):
        """退出应用"""
        logger.info("退出菜单被点击")
        from PySide6.QtWidgets import QApplication
        QApplication.quit()
    
    def _on_settings(self):
        """打开设置"""
        logger.info("设置菜单被点击")
        self.settings_requested.emit()
    
    def _on_about(self):
        """打开关于"""
        logger.info("关于菜单被点击")
        self.about_requested.emit()