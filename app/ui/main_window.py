from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QSplitter, QStatusBar, QMenuBar, QToolBar,
    QMessageBox, QFileDialog, QDockWidget, QScrollArea, QLabel,
    QProgressBar, QSlider, QCheckBox
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QIcon, QKeySequence
import logging
from pathlib import Path
import torch
import cv2
from datetime import datetime
from app.ui.image_viewer import ImageViewer
from app.ui.control_panel_auto import ControlPanelAuto as ControlPanel
from app.ui.results_panel import ResultsPanel
from app.ui.styles import get_stylesheet
from app.core.background_worker import SegmentationWorker, ModelLoadingWorker
from app.core.yolo_sam_integrator import create_mineral_analysis_system

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """主窗口"""

    # 信号定义
    image_loaded = Signal(str)  # 图片加载完成
    segmentation_complete = Signal(dict)  # 分割完成
    mask_selected = Signal(int)  # 掩膜被选择

    def __init__(self, data_manager):
        super().__init__()
        self.data_manager = data_manager
        self.sam_processor = None
        self.current_image_path = None
        
        # 多线程相关
        self.segmentation_worker = None
        self.model_loading_worker = None
        self.is_processing = False
        self._last_export_dir = None

        # 初始化UI
        self.init_ui()
        self.init_menu()
        self.init_toolbar()
        self.init_statusbar()
        self.init_connections()
        try:
            self.toolbar_fast_mode_checkbox.setChecked(self.control_panel.fast_mode_checkbox.isChecked())
            self.toolbar_show_contour_checkbox.setChecked(self.control_panel.show_contour_checkbox.isChecked())
            self.toolbar_confidence_slider.setValue(self.control_panel.confidence_slider.value())
            self.toolbar_quality_slider.setValue(self.control_panel.quality_slider.value())
        except Exception:
            pass
        
        # 加载YOLO+SAM集成器
        self._load_yolo_sam_integrator()

        # 加载样式
        self.setStyleSheet(get_stylesheet())
        # 移除大小掩膜逻辑

    def init_ui(self):
        """初始化用户界面 - 新的三区域布局"""
        # 中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局 - 垂直布局，上方是图片和控制面板，下方是结果面板
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 上方区域：图片查看器和控制面板的水平分割
        top_splitter = QSplitter(Qt.Horizontal)
        top_splitter.setChildrenCollapsible(False)

        # 左侧：图片查看器（占据主要空间）
        self.image_viewer = ImageViewer()
        self.image_viewer.setMinimumWidth(600)  # 设置最小宽度
        top_splitter.addWidget(self.image_viewer)

        # 右侧：控制面板（带滚动区域）
        control_scroll_area = QScrollArea()
        control_scroll_area.setWidgetResizable(True)
        control_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        control_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        control_scroll_area.setMinimumWidth(350)  # 设置最小宽度
        control_scroll_area.setMaximumWidth(450)  # 设置最大宽度

        self.control_panel = ControlPanel()
        control_scroll_area.setWidget(self.control_panel)

        top_splitter.addWidget(control_scroll_area)

        # 设置上方区域的分割比例
        top_splitter.setStretchFactor(0, 3)  # 图片区域可拉伸，权重3
        top_splitter.setStretchFactor(1, 1)  # 控制面板固定宽度，权重1
        top_splitter.setSizes([800, 350])  # 初始比例

        # 下方区域：结果面板
        results_scroll_area = QScrollArea()
        results_scroll_area.setWidgetResizable(True)
        results_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        results_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        results_scroll_area.setMinimumHeight(300)  # 设置最小高度

        self.results_panel = ResultsPanel()
        results_scroll_area.setWidget(self.results_panel)

        # 主垂直分割器，将上方和下方区域分开
        main_splitter = QSplitter(Qt.Vertical)
        main_splitter.setChildrenCollapsible(False)
        
        # 添加上方区域
        main_splitter.addWidget(top_splitter)
        
        # 添加下方区域
        main_splitter.addWidget(results_scroll_area)

        # 设置主分割器的比例
        main_splitter.setStretchFactor(0, 2)  # 上方区域权重2
        main_splitter.setStretchFactor(1, 1)  # 下方区域权重1
        main_splitter.setSizes([600, 300])  # 初始比例

        main_layout.addWidget(main_splitter)

    def init_menu(self):
        """初始化菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")

        # 打开文件
        open_action = QAction("打开图片(&O)...", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        # 保存结果
        save_action = QAction("保存结果(&S)...", self)
        save_action.setShortcut(QKeySequence.Save)
        save_action.triggered.connect(self.save_results)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        # 取消操作
        cancel_action = QAction("取消操作(&C)", self)
        cancel_action.setShortcut(QKeySequence.Cancel)
        cancel_action.triggered.connect(self.cancel_processing)
        file_menu.addAction(cancel_action)

        file_menu.addSeparator()

        # 退出
        exit_action = QAction("退出(&X)", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 编辑菜单
        edit_menu = menubar.addMenu("编辑(&E)")

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")

        # 工具菜单
        tools_menu = menubar.addMenu("工具(&T)")

        # 分割操作
        segment_action = QAction("执行分割(&P)", self)
        segment_action.setShortcut("Ctrl+P")
        segment_action.triggered.connect(self.segment_image)
        tools_menu.addAction(segment_action)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        about_action = QAction("关于(&A)", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def init_toolbar(self):
        """初始化工具栏"""
        toolbar = self.addToolBar("工具栏")
        toolbar.setMovable(False)

        # 打开按钮
        open_action = QAction("📁 打开", self)
        open_action.triggered.connect(self.open_image)
        toolbar.addAction(open_action)

        # 分割按钮
        self.segment_action = QAction("🔍 分割", self)
        self.segment_action.triggered.connect(self.segment_image)
        toolbar.addAction(self.segment_action)

        # 取消按钮
        self.cancel_action = QAction("❌ 取消", self)
        self.cancel_action.triggered.connect(self.cancel_processing)
        self.cancel_action.setEnabled(False)
        toolbar.addAction(self.cancel_action)

        toolbar.addSeparator()

        # 缩放工具
        zoom_in_action = QAction("➕ 放大", self)
        zoom_in_action.triggered.connect(lambda: self.image_viewer.zoom_in())
        toolbar.addAction(zoom_in_action)

        zoom_out_action = QAction("➖ 缩小", self)
        zoom_out_action.triggered.connect(lambda: self.image_viewer.zoom_out())
        toolbar.addAction(zoom_out_action)

        toolbar.addSeparator()

        self.toolbar_fast_mode_checkbox = QCheckBox("快速模式")
        self.toolbar_fast_mode_checkbox.stateChanged.connect(
            lambda _: self.control_panel.fast_mode_checkbox.setChecked(self.toolbar_fast_mode_checkbox.isChecked())
        )
        toolbar.addWidget(self.toolbar_fast_mode_checkbox)

        self.toolbar_show_contour_checkbox = QCheckBox("显示轮廓")
        self.toolbar_show_contour_checkbox.setChecked(True)
        self.toolbar_show_contour_checkbox.stateChanged.connect(
            lambda _: self.control_panel.show_contour_checkbox.setChecked(self.toolbar_show_contour_checkbox.isChecked())
        )
        toolbar.addWidget(self.toolbar_show_contour_checkbox)

        toolbar.addSeparator()

        conf_label = QLabel("置信度")
        toolbar.addWidget(conf_label)

        self.toolbar_confidence_slider = QSlider(Qt.Horizontal)
        self.toolbar_confidence_slider.setMinimum(30)
        self.toolbar_confidence_slider.setMaximum(95)
        self.toolbar_confidence_slider.setValue(50)
        self.toolbar_confidence_slider.setFixedWidth(120)
        self.toolbar_confidence_slider.valueChanged.connect(
            lambda v: self.control_panel.confidence_slider.setValue(v)
        )
        toolbar.addWidget(self.toolbar_confidence_slider)

        self.toolbar_confidence_value = QLabel("0.50")
        self.toolbar_confidence_value.setMinimumWidth(40)
        toolbar.addWidget(self.toolbar_confidence_value)

        toolbar.addSeparator()

        quality_label = QLabel("质量")
        toolbar.addWidget(quality_label)

        self.toolbar_quality_slider = QSlider(Qt.Horizontal)
        self.toolbar_quality_slider.setMinimum(1)
        self.toolbar_quality_slider.setMaximum(10)
        self.toolbar_quality_slider.setValue(7)
        self.toolbar_quality_slider.setFixedWidth(100)
        self.toolbar_quality_slider.valueChanged.connect(
            lambda v: self.control_panel.quality_slider.setValue(v)
        )
        toolbar.addWidget(self.toolbar_quality_slider)

        self.toolbar_quality_value = QLabel("7")
        self.toolbar_quality_value.setMinimumWidth(20)
        toolbar.addWidget(self.toolbar_quality_value)

    def init_statusbar(self):
        """初始化状态栏"""
        self.statusBar().showMessage("就绪")

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)

        # 状态标签
        self.image_info_label = QLabel("无图片")
        self.process_info_label = QLabel("等待操作")

        self.statusBar().addPermanentWidget(self.image_info_label)
        self.statusBar().addPermanentWidget(self.process_info_label)

    def init_connections(self):
        """初始化信号连接 - 只保留自动模式"""
        # 连接控制面板信号
        self.control_panel.yolo_analysis_requested.connect(self.on_yolo_analysis_requested)
        self.control_panel.fast_mode_changed.connect(self.on_fast_mode_changed)
        # 移除大小掩膜开关连接
        if hasattr(self.control_panel, 'show_contour_changed'):
            self.control_panel.show_contour_changed.connect(self.on_show_contour_changed)
        if hasattr(self.control_panel, 'confidence_threshold_changed'):
            self.control_panel.confidence_threshold_changed.connect(self.on_confidence_threshold_changed)
        if hasattr(self.control_panel, 'quality_level_changed'):
            self.control_panel.quality_level_changed.connect(self.on_quality_level_changed)
        
        # 连接图片查看器信号（只保留图像加载）
        self.image_viewer.image_loaded.connect(self.on_image_loaded)
        self.results_panel.export_requested.connect(self.on_export_requested)

    @Slot()
    def on_process_requested(self):
        """处理控制面板的处理请求"""
        logger.info("处理请求信号接收")
        self.segment_image()

    @Slot(dict)
    def on_settings_changed(self, settings):
        """处理设置变更"""
        logger.info(f"设置变更: {settings}")
        # 这里可以添加设置变更处理逻辑

    @Slot(list)
    def on_points_added(self, points):
        """处理点添加"""
        logger.info(f"点添加: {points}")
        # 这里可以添加点添加处理逻辑

    @Slot(int)
    def on_mask_selected(self, mask_id):
        """处理掩膜选择"""
        logger.info(f"掩膜选择: {mask_id}")
        # 这里可以添加掩膜选择处理逻辑

    def on_mask_deleted(self, mask_id):
        """处理掩膜删除"""
        logger.info(f"删除掩膜: {mask_id}")
        # 从数据管理器中删除掩膜
        self.data_manager.delete_mask(mask_id)
        # 更新显示
        self.image_viewer.remove_mask(mask_id)
        self.results_panel.remove_mask(mask_id)
    
    def _load_yolo_sam_integrator(self):
        """加载YOLO+SAM集成器"""
        try:
            fast_mode = False
            try:
                fast_mode = self.control_panel.get_settings().get('fast_mode', False)
            except Exception:
                fast_mode = False
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # 自动查找最新的YOLO权重
            # 使用项目根目录下的 best.pt
            import sys
            import os
            
            # 获取项目根目录
            if getattr(sys, 'frozen', False):
                # 如果是打包后的 executable
                project_root = Path(sys.executable).parent
            else:
                # 如果是脚本运行
                project_root = Path(__file__).parent.parent.parent
                
            yolo_model_path = str(project_root / "best.pt")
            
            if not Path(yolo_model_path).exists():
                logger.warning(f"未找到YOLO模型文件: {yolo_model_path}，将尝试使用默认模型")
                yolo_model_path = None
            self.yolo_sam_integrator = create_mineral_analysis_system(
                yolo_model_path=yolo_model_path,
                device=device,
                imgsz=896,
                conf=0.5,
                fast_mode=fast_mode,
                conf_gate=0.6,
                min_box_area=1500
            )
            try:
                settings = self.control_panel.get_settings()
                self.yolo_sam_integrator.confidence_threshold = float(settings.get('confidence_threshold', 0.5))
                self.yolo_sam_integrator.quality_level = int(settings.get('quality_level', 7))
                self.yolo_sam_integrator.show_contour = bool(settings.get('show_contour', True))
            except Exception:
                pass
            logger.info("YOLO+SAM集成器加载成功")
            self.statusBar().showMessage("YOLO+SAM集成器就绪")
        except Exception as e:
            logger.error(f"YOLO+SAM集成器加载失败: {e}")
            self.statusBar().showMessage("YOLO+SAM集成器加载失败，使用手动模式")
    
    @Slot(bool)
    def on_fast_mode_changed(self, enabled: bool):
        if hasattr(self, 'yolo_sam_integrator') and self.yolo_sam_integrator:
            self.yolo_sam_integrator.fast_mode = enabled
        if hasattr(self, 'toolbar_fast_mode_checkbox'):
            if self.toolbar_fast_mode_checkbox.isChecked() != enabled:
                self.toolbar_fast_mode_checkbox.setChecked(enabled)
    
    @Slot(bool)
    def on_show_contour_changed(self, enabled: bool):
        if hasattr(self, 'yolo_sam_integrator') and self.yolo_sam_integrator:
            self.yolo_sam_integrator.show_contour = enabled
        if hasattr(self, 'toolbar_show_contour_checkbox'):
            if self.toolbar_show_contour_checkbox.isChecked() != enabled:
                self.toolbar_show_contour_checkbox.setChecked(enabled)

    @Slot(float)
    def on_confidence_threshold_changed(self, value: float):
        if hasattr(self, 'yolo_sam_integrator') and self.yolo_sam_integrator:
            self.yolo_sam_integrator.confidence_threshold = float(value)
        if hasattr(self, 'toolbar_confidence_value'):
            self.toolbar_confidence_value.setText(f"{float(value):.2f}")
        if hasattr(self, 'toolbar_confidence_slider'):
            v = int(round(float(value) * 100))
            if self.toolbar_confidence_slider.value() != v:
                self.toolbar_confidence_slider.setValue(v)

    @Slot(int)
    def on_quality_level_changed(self, value: int):
        if hasattr(self, 'yolo_sam_integrator') and self.yolo_sam_integrator:
            self.yolo_sam_integrator.quality_level = int(value)
        if hasattr(self, 'toolbar_quality_value'):
            self.toolbar_quality_value.setText(str(int(value)))
        if hasattr(self, 'toolbar_quality_slider'):
            if self.toolbar_quality_slider.value() != int(value):
                self.toolbar_quality_slider.setValue(int(value))

    @Slot(dict)
    def on_export_requested(self, export_options: dict):
        if not hasattr(self.image_viewer, 'display_image') or self.image_viewer.display_image is None:
            QMessageBox.warning(self, "警告", "当前没有可导出的结果图像")
            return

        export_image = bool(export_options.get('export_image', False))
        export_json = bool(export_options.get('export_json', False))
        export_csv = bool(export_options.get('export_csv', False))
        export_pdf = bool(export_options.get('export_pdf', False))

        if not (export_image or export_json or export_csv or export_pdf):
            QMessageBox.information(self, "提示", "请至少勾选一种导出内容")
            return

        base_dir = None
        if self._last_export_dir:
            base_dir = str(self._last_export_dir)
        elif self.current_image_path:
            try:
                base_dir = str(Path(self.current_image_path).parent)
            except Exception:
                base_dir = ""
        else:
            base_dir = ""

        unsupported = []

        if export_image:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"analysis_{ts}.png"
            default_path = str(Path(base_dir) / default_name) if base_dir else default_name
            save_path, _ = QFileDialog.getSaveFileName(
                self,
                "导出结果图片",
                default_path,
                "PNG图片 (*.png);;所有文件 (*.*)"
            )
            if save_path:
                try:
                    self.image_viewer.save_result_image(save_path)
                    self._last_export_dir = Path(save_path).parent
                    self.statusBar().showMessage(f"已导出: {save_path}")
                    QMessageBox.information(self, "成功", f"图片导出成功: {save_path}")
                except Exception as e:
                    QMessageBox.critical(self, "错误", f"图片导出失败: {e}")

        if export_json:
            unsupported.append("JSON")
        if export_csv:
            unsupported.append("CSV")
        if export_pdf:
            unsupported.append("PDF")

        if unsupported:
            QMessageBox.information(self, "提示", f"暂未实现: {', '.join(unsupported)}")
    
    # 移除大小掩膜回调
    
    def on_image_loaded(self, image_path: str):
        """处理图像加载完成信号"""
        self.current_image_path = image_path
        self.control_panel.set_processing_enabled(True)
        self.statusBar().showMessage(f"图像加载完成: {Path(image_path).name}")
        logger.info(f"图像加载完成: {image_path}")
    
    def on_yolo_analysis_requested(self):
        """处理YOLO自动分析请求"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先加载图像")
            return
        
        if not self.yolo_sam_integrator:
            QMessageBox.warning(self, "警告", "YOLO+SAM集成器未加载")
            return
        
        # 设置处理状态
        self.control_panel.set_processing_state(True)
        self.control_panel.update_progress(10, "开始YOLO自动分析...")
        
        # 在后台线程中执行YOLO分析
        self._start_yolo_analysis()
    
    def _start_yolo_analysis(self):
        """启动YOLO自动分析"""
        try:
            # 加载图像
            image = cv2.imread(self.current_image_path)
            if image is None:
                raise ValueError("无法加载图像")
            
            self.control_panel.update_progress(30, "YOLO检测矿石目标...")
            
            # 执行YOLO+SAM分析
            results = self.yolo_sam_integrator.process_image(image)
            
            self.control_panel.update_progress(80, "生成可视化结果...")
            
            # 可视化结果
            visualized_image = self.yolo_sam_integrator.visualize_results(image, results)
            
            # 更新界面
            self._update_after_yolo_analysis(results, visualized_image)
            
            self.control_panel.update_progress(100, "YOLO分析完成")
            
        except Exception as e:
            logger.error(f"YOLO分析失败: {e}")
            self.control_panel.update_progress(0, f"分析失败: {e}")
            QMessageBox.critical(self, "错误", f"YOLO分析失败: {e}")
        finally:
            # 恢复处理状态
            QTimer.singleShot(1000, lambda: self.control_panel.set_processing_state(False))
    
    def _update_after_yolo_analysis(self, results, visualized_image):
        """YOLO分析后更新界面"""
        self.image_viewer.update_image_with_results(visualized_image, results)
        
        # 更新结果面板
        self.results_panel.update_yolo_results(results)
        
        # 显示统计信息
        stats = results.get('statistics', {})
        message = (f"检测到 {stats.get('total_detections', 0)} 个目标, "
                  f"成功分割 {stats.get('successful_segmentations', 0)} 个")
        self.statusBar().showMessage(message)
        
        # 保存结果到数据管理器
        self.data_manager.save_yolo_results(results, self.current_image_path)
    
    # 移除大小掩膜筛选方法

    def on_mask_deleted(self, mask_id):
        logger.info(f"删除掩膜: {mask_id}")
        self.data_manager.delete_mask(mask_id)
        self.image_viewer.remove_mask(mask_id)
        self.results_panel.remove_mask(mask_id)

    def open_image(self):
        """打开图片文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择矿石图片",
            "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;所有文件 (*.*)"
        )

        if file_path:
            self.load_image(file_path)

    def load_image(self, file_path):
        """加载图片"""
        try:
            self.statusBar().showMessage(f"正在加载图片: {file_path}")

            # 加载图片到查看器
            success = self.image_viewer.load_image(file_path)

            if success:
                self.current_image_path = file_path
                self.image_info_label.setText(f"图片: {Path(file_path).name}")
                self.statusBar().showMessage(f"图片加载成功: {file_path}")

                # 启用处理按钮
                self.control_panel.set_processing_enabled(True)
                self.segment_action.setEnabled(True)
            else:
                QMessageBox.warning(self, "错误", "无法加载图片文件")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载图片失败: {str(e)}")

    def segment_image(self):
        """执行图片分割（多线程版本）"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先打开图片")
            return

        # 检查是否正在处理
        if self.is_processing:
            QMessageBox.information(self, "提示", "当前正在处理中，请等待完成")
            return

        # 检查模型是否加载
        if self.sam_processor is None:
            self.load_sam_model_async()
        else:
            self.start_segmentation()

    def load_sam_model_async(self):
        """异步加载SAM模型"""
        self.statusBar().showMessage("正在加载SAM模型...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # 禁用相关按钮
        self.segment_action.setEnabled(False)
        self.cancel_action.setEnabled(True)
        self.is_processing = True
    
        # 获取当前选择的模型类型
        settings = self.control_panel.get_settings()
        model_type = settings["model"]["type"]
        use_gpu = settings["model"]["use_gpu"]
    
        # 设置设备类型
        device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    
        # 创建模型加载工作线程
        self.model_loading_worker = ModelLoadingWorker(
            model_type=model_type,
            device=device
        )
        
        # 连接信号
        self.model_loading_worker.started.connect(self.on_model_loading_started)
        self.model_loading_worker.progress.connect(self.on_model_loading_progress)
        self.model_loading_worker.finished.connect(self.on_model_loading_finished)
        self.model_loading_worker.error.connect(self.on_model_loading_error)
        
        # 启动线程
        self.model_loading_worker.start()

    @Slot()
    def on_model_loading_started(self):
        """模型加载开始"""
        logger.info("SAM模型加载开始")
        self.statusBar().showMessage("正在初始化SAM模型...")

    @Slot(int, str)
    def on_model_loading_progress(self, progress, message):
        """模型加载进度更新"""
        self.progress_bar.setValue(progress)
        self.statusBar().showMessage(message)

    @Slot(object)
    def on_model_loading_finished(self, sam_processor):
        """模型加载完成"""
        self.sam_processor = sam_processor
        self.progress_bar.setVisible(False)
        self.cancel_action.setEnabled(False)
        self.is_processing = False
        
        logger.info("SAM模型加载完成")
        self.statusBar().showMessage("SAM模型加载完成，可以开始分割")
        
        # 启用分割按钮
        self.segment_action.setEnabled(True)
        
        # 开始分割
        self.start_segmentation()

    @Slot(str)
    def on_model_loading_error(self, error_message):
        """模型加载错误"""
        self.progress_bar.setVisible(False)
        self.cancel_action.setEnabled(False)
        self.is_processing = False
        self.segment_action.setEnabled(True)
        
        QMessageBox.critical(self, "错误", error_message)
        self.statusBar().showMessage("模型加载失败")

    def start_segmentation(self):
        """开始分割操作"""
        # 获取控制面板参数
        params = self.control_panel.get_parameters()

        # 获取图片数据
        image_data = self.image_viewer.get_image_data()

        if image_data is None:
            QMessageBox.warning(self, "警告", "无法获取图片数据")
            return

        # 设置处理状态
        self.is_processing = True
        self.control_panel.set_processing(True)
        self.segment_action.setEnabled(False)
        self.cancel_action.setEnabled(True)
        
        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 创建分割工作线程
        self.segmentation_worker = SegmentationWorker(
            self.sam_processor, image_data, params
        )
        
        # 连接信号
        self.segmentation_worker.started.connect(self.on_segmentation_started)
        self.segmentation_worker.progress.connect(self.on_segmentation_progress)
        self.segmentation_worker.finished.connect(self.on_segmentation_finished)
        self.segmentation_worker.error.connect(self.on_segmentation_error)
        
        # 启动线程
        self.segmentation_worker.start()

    @Slot()
    def on_segmentation_started(self):
        """分割开始"""
        logger.info("分割操作开始")
        self.statusBar().showMessage("正在执行矿石分割...")

    @Slot(int, str)
    def on_segmentation_progress(self, progress, message):
        """分割进度更新"""
        self.progress_bar.setValue(progress)
        self.statusBar().showMessage(message)

    @Slot(dict)
    def on_segmentation_finished(self, masks):
        """分割完成"""
        self.progress_bar.setVisible(False)
        self.control_panel.set_processing(False)
        self.segment_action.setEnabled(True)
        self.cancel_action.setEnabled(False)
        self.is_processing = False
        
        # 更新UI
        self.segmentation_complete.emit(masks)
        self.statusBar().showMessage("分割完成")

    @Slot(str)
    def on_segmentation_error(self, error_message):
        """分割错误"""
        self.progress_bar.setVisible(False)
        self.control_panel.set_processing(False)
        self.segment_action.setEnabled(True)
        self.cancel_action.setEnabled(False)
        self.is_processing = False
        
        QMessageBox.critical(self, "错误", error_message)
        self.statusBar().showMessage("分割失败")

    def cancel_processing(self):
        """取消当前处理操作"""
        if not self.is_processing:
            return
            
        if self.segmentation_worker and self.segmentation_worker.isRunning():
            self.segmentation_worker.cancel()
            self.statusBar().showMessage("正在取消分割操作...")
            
        if self.model_loading_worker and self.model_loading_worker.isRunning():
            self.model_loading_worker.cancel()
            self.statusBar().showMessage("正在取消模型加载...")

    @Slot(dict)
    def on_segmentation_complete(self, masks):
        """分割完成处理"""
        # 显示掩膜
        self.image_viewer.show_masks(masks)

        # 更新结果面板
        self.results_panel.update_results(masks)

    def save_results(self):
        """保存分割结果"""
        if not hasattr(self.image_viewer, 'current_masks'):
            QMessageBox.warning(self, "警告", "没有可保存的分割结果")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存分割结果",
            "",
            "JSON文件 (*.json);;图片文件 (*.png);;所有文件 (*.*)"
        )

        if save_path:
            try:
                if save_path.endswith('.json'):
                    self.data_manager.save_masks_as_json(
                        self.image_viewer.current_masks,
                        save_path
                    )
                else:
                    self.image_viewer.save_result_image(save_path)

                self.statusBar().showMessage(f"结果已保存: {save_path}")
                QMessageBox.information(self, "成功", "分割结果保存成功")

            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")

    def show_about(self):
        """显示关于对话框"""
        about_text = """
        <h2>SAM矿石分割系统 v1.0</h2>
        <p>基于Segment Anything Model的矿石智能分割系统</p>
        <p><b>功能特点：</b></p>
        <ul>
            <li>支持多种矿石图片格式</li>
            <li>智能分割矿石区域</li>
            <li>手动调整分割结果</li>
            <li>结果导出和统计</li>
            <li>多线程处理，界面不冻结</li>
        </ul>
        <p><b>开发团队：</b> 您的团队名称</p>
        <p><b>许可证：</b> MIT</p>
        """

        QMessageBox.about(self, "关于", about_text)

    def closeEvent(self, event):
        """关闭事件处理"""
        # 取消正在进行的操作
        if self.is_processing:
            self.cancel_processing()
            # 等待线程结束
            if self.segmentation_worker and self.segmentation_worker.isRunning():
                self.segmentation_worker.wait(2000)  # 等待2秒
            if self.model_loading_worker and self.model_loading_worker.isRunning():
                self.model_loading_worker.wait(2000)

        reply = QMessageBox.question(
            self, "确认退出",
            "确定要退出程序吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 清理资源
            if self.sam_processor:
                self.sam_processor.cleanup()
            event.accept()
        else:
            event.ignore()
