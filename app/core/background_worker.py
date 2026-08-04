import logging
from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker
import traceback
from app.core.sam_model import SAMProcessor as SAMProcessor

logger = logging.getLogger(__name__)


class SegmentationWorker(QThread):
    started = Signal()
    progress = Signal(int, str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, sam_processor, image_data=None, parameters=None):
        super().__init__()
        self.sam_processor = sam_processor
        self.image_data = image_data
        self.parameters = parameters or {}
        self.mutex = QMutex()
        self._is_cancelled = False
        logger.info("分割工作线程初始化完成")

    @property
    def is_cancelled(self) -> bool:
        return self._is_cancelled
    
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
        with QMutexLocker(self.mutex):
            self._is_cancelled = True
        logger.info("分割操作已取消")

    def perform_segmentation(self, image, input_points=None, input_labels=None):
        try:
            self.progress.emit(10, "准备分割")
            if self._is_cancelled:
                self.progress.emit(0, "操作已取消")
                return
            if hasattr(self.sam_processor, "segment_image"):
                self.progress.emit(40, "执行分割")
                result = self.sam_processor.segment_image(
                    image=image,
                    input_points=input_points or [],
                    input_labels=input_labels or []
                )
            else:
                self.progress.emit(40, "执行分割")
                result = self.sam_processor.segment(
                    image,
                    points=input_points or [],
                    boxes=[],
                    multimask_output=True
                )
            self.progress.emit(90, "处理结果")
            self.finished.emit(result if isinstance(result, dict) else {"result": result})
            self.progress.emit(100, "分割完成")
        except Exception as e:
            self.error.emit(f"分割失败: {e}")

    def perform_batch_segmentation(self, images, points_list=None, labels_list=None):
        results = []
        points_list = points_list or [[] for _ in images]
        labels_list = labels_list or [[] for _ in images]
        for idx, img in enumerate(images):
            if self._is_cancelled:
                break
            self.progress.emit(int(100 * (idx / max(1, len(images)))), f"处理第{idx+1}张")
            try:
                if hasattr(self.sam_processor, "segment_image"):
                    res = self.sam_processor.segment_image(
                        image=img,
                        input_points=points_list[idx],
                        input_labels=labels_list[idx]
                    )
                else:
                    res = self.sam_processor.segment(
                        img,
                        points=points_list[idx],
                        boxes=[],
                        multimask_output=True
                    )
                results.append(res)
            except Exception as e:
                self.error.emit(f"批量分割失败: {e}")
        self.progress.emit(100, "批量分割完成")
        return results


class ModelLoadingWorker(QThread):
    started = Signal()
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, model_path=None, model_type=None, device=None):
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
            
            self.progress.emit(30, "正在创建SAM处理器实例...")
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
