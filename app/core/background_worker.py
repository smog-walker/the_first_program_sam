"""
后台工作线程模块
处理SAM模型分割操作，避免UI线程阻塞
"""

import logging
from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker
import traceback

logger = logging.getLogger(__name__)


class SegmentationWorker(QThread):
    """分割工作线程"""
    
    # 信号定义
    started = Signal()  # 开始处理
    progress = Signal(int, str)  # 进度更新 (百分比, 消息)
    finished = Signal(dict)  # 处理完成 (结果)
    error = Signal(str)  # 错误发生 (错误消息)
    
    def __init__(self, sam_processor, image_data, parameters):
        """
        初始化工作线程
        
        Args:
            sam_processor: SAM处理器实例
            image_data: 图像数据
            parameters: 分割参数
        """
        super().__init__()
        self.sam_processor = sam_processor
        self.image_data = image_data
        self.parameters = parameters
        self.mutex = QMutex()
        self._is_cancelled = False
        
        logger.info("分割工作线程初始化完成")
    
    def run(self):
        """线程执行函数"""
        try:
            with QMutexLocker(self.mutex):
                self._is_cancelled = False
            
            # 发送开始信号
            self.started.emit()
            self.progress.emit(10, "正在准备分割参数...")
            
            # 检查是否取消
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            
            # 提取参数
            points = self.parameters.get("points", [])
            boxes = self.parameters.get("boxes", [])
            multimask_output = self.parameters.get("multimask", True)
            
            self.progress.emit(30, "正在设置图像...")
            
            # 检查是否取消
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            
            # 执行分割
            self.progress.emit(50, "正在执行SAM模型分割...")
            
            masks = self.sam_processor.segment(
                self.image_data,
                points=points,
                boxes=boxes,
                multimask_output=multimask_output
            )
            
            # 检查是否取消
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            
            self.progress.emit(90, "正在处理分割结果...")
            
            # 发送完成信号
            self.finished.emit(masks)
            self.progress.emit(100, "分割完成")
            
            logger.info("分割工作线程执行完成")
            
        except Exception as e:
            error_msg = f"分割过程中发生错误: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            self.error.emit(error_msg)
    
    def cancel(self):
        """取消操作"""
        with QMutexLocker(self.mutex):
            self._is_cancelled = True
        logger.info("分割操作已取消")


class ModelLoadingWorker(QThread):
    """模型加载工作线程"""
    
    # 信号定义
    started = Signal()  # 开始加载
    progress = Signal(int, str)  # 进度更新
    finished = Signal(object)  # 加载完成 (SAM处理器实例)
    error = Signal(str)  # 错误发生
    
    def __init__(self, model_type=None, model_path=None, device=None):
        """
        初始化模型加载线程
        
        Args:
            model_type: 模型类型 ('vit_h', 'vit_l', 'vit_b')
            model_path: 模型路径
            device: 设备类型
        """
        super().__init__()
        self.model_type = model_type
        self.model_path = model_path
        self.device = device
        self.mutex = QMutex()
        self._is_cancelled = False
        
        logger.info(f"模型加载工作线程初始化完成，模型类型: {model_type}")
    
    def run(self):
        """线程执行函数"""
        try:
            with QMutexLocker(self.mutex):
                self._is_cancelled = False
            
            # 发送开始信号
            self.started.emit()
            self.progress.emit(10, f"正在初始化{self.model_type.upper()}模型处理器...")
            
            # 检查是否取消
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            
            # 导入SAM处理器
            from app.core.sam_model import SAMProcessor
            
            self.progress.emit(30, "正在创建SAM处理器实例...")
            
            # 创建SAM处理器
            sam_processor = SAMProcessor(
                model_type=self.model_type,
                model_path=self.model_path,
                device=self.device
            )
            
            # 检查是否取消
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            
            self.progress.emit(60, f"正在加载{self.model_type.upper()}模型权重...")
            
            # 加载模型
            sam_processor.load_model()
            
            # 检查是否取消
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            
            self.progress.emit(90, f"{self.model_type.upper()}模型加载完成，正在初始化...")
            
            # 发送完成信号
            self.finished.emit(sam_processor)
            self.progress.emit(100, f"SAM {self.model_type.upper()}模型加载完成")
            
            logger.info(f"{self.model_type.upper()}模型加载工作线程执行完成")
            
        except Exception as e:
            error_msg = f"{self.model_type.upper()}模型加载过程中发生错误: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            self.error.emit(error_msg)
    
    def cancel(self):
        """取消操作"""
        with QMutexLocker(self.mutex):
            self._is_cancelled = True
        logger.info("模型加载操作已取消")