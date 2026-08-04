import json
import sqlite3
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

class DataManager:
    """数据管理器 - 负责项目数据、数据库和文件操作"""
    
    def __init__(self, db_path: str = None, config_path: str = None):
        """
        初始化数据管理器
        
        Args:
            db_path: SQLite数据库路径
            config_path: 配置文件路径
        """
        # 设置路径
        self.base_dir = Path(__file__).parent.parent.parent
        
        # 将路径转换为Path对象
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = self.base_dir / "data" / "project.db"
            
        if config_path:
            self.config_path = Path(config_path)
        else:
            self.config_path = self.base_dir / "data" / "config" / "settings.json"
        
        # 确保目录存在
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 初始化数据库
        self._init_database()
        
        # 加载配置
        self.config = self._load_config()
        
        logger.info("数据管理器初始化完成")
    
    def _init_database(self):
        """初始化SQLite数据库"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 创建项目表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # 创建图片表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER,
                    file_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_size INTEGER,
                    width INTEGER,
                    height INTEGER,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (project_id) REFERENCES projects (id)
                )
            ''')
            
            # 创建分割结果表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS segmentation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id INTEGER,
                    mask_id INTEGER,
                    confidence REAL,
                    area REAL,
                    bbox_x1 INTEGER,
                    bbox_y1 INTEGER,
                    bbox_x2 INTEGER,
                    bbox_y2 INTEGER,
                    mineral_type TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (image_id) REFERENCES images (id)
                )
            ''')
            
            # 创建使用统计表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS usage_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_type TEXT,
                    image_count INTEGER,
                    processing_time REAL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("数据库初始化完成")
            
        except Exception as e:
            logger.error(f"数据库初始化失败: {str(e)}")
            raise
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                # 创建默认配置
                default_config = {
                    "application": {
                        "name": "SAM矿石分割系统",
                        "version": "1.0.0"
                    },
                    "model": {
                        "type": "vit_h",
                        "device": "auto"
                    },
                    "ui": {
                        "theme": "light",
                        "language": "zh_CN"
                    }
                }
                self._save_config(default_config)
                return default_config
                
        except Exception as e:
            logger.error(f"加载配置失败: {str(e)}")
            return {}
    
    def _save_config(self, config: Dict[str, Any]):
        """保存配置文件"""
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存配置失败: {str(e)}")
    
    # 项目数据管理方法
    def create_project(self, name: str, description: str = "") -> int:
        """创建新项目"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(
                "INSERT INTO projects (name, description) VALUES (?, ?)",
                (name, description)
            )
            project_id = cursor.lastrowid
            
            conn.commit()
            conn.close()
            
            logger.info(f"创建项目: {name} (ID: {project_id})")
            return project_id
            
        except Exception as e:
            logger.error(f"创建项目失败: {str(e)}")
            raise
    
    def add_image(self, project_id: int, file_path: str) -> int:
        """添加图片到项目"""
        try:
            from PIL import Image
            import os
            
            # 获取图片信息
            with Image.open(file_path) as img:
                width, height = img.size
            
            file_size = os.path.getsize(file_path)
            file_name = Path(file_path).name
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO images (project_id, file_path, file_name, file_size, width, height)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (project_id, str(file_path), file_name, file_size, width, height))
            
            image_id = cursor.lastrowid
            conn.commit()
            conn.close()
            
            logger.info(f"添加图片: {file_name} (ID: {image_id})")
            return image_id
            
        except Exception as e:
            logger.error(f"添加图片失败: {str(e)}")
            raise
    
    def save_segmentation_results(self, image_id: int, masks: List[Dict[str, Any]]):
        """保存分割结果"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            for i, mask_data in enumerate(masks):
                cursor.execute('''
                    INSERT INTO segmentation_results 
                    (image_id, mask_id, confidence, area, bbox_x1, bbox_y1, bbox_x2, bbox_y2, mineral_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    image_id, i + 1, 
                    mask_data.get('confidence', 0.0),
                    mask_data.get('area', 0.0),
                    mask_data.get('bbox', [0, 0, 0, 0])[0],
                    mask_data.get('bbox', [0, 0, 0, 0])[1],
                    mask_data.get('bbox', [0, 0, 0, 0])[2],
                    mask_data.get('bbox', [0, 0, 0, 0])[3],
                    "未知矿物"  # 可以后续通过分类器识别
                ))
            
            conn.commit()
            conn.close()
            logger.info(f"保存分割结果: 图片ID {image_id}, {len(masks)}个掩膜")
            
        except Exception as e:
            logger.error(f"保存分割结果失败: {str(e)}")
            raise
    
    # 文件操作方法
    def save_masks_as_json(self, masks: List[Dict[str, Any]], file_path: str):
        """保存掩膜为JSON文件"""
        try:
            # 简化掩膜数据（避免保存大型数组）
            simplified_masks = []
            for mask_data in masks:
                simplified = {
                    'id': mask_data.get('id'),
                    'confidence': mask_data.get('confidence'),
                    'area': mask_data.get('area'),
                    'bbox': mask_data.get('bbox'),
                    'contour_points': len(mask_data.get('contour', []))
                }
                simplified_masks.append(simplified)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'masks': simplified_masks,
                    'export_time': datetime.now().isoformat(),
                    'total_masks': len(masks)
                }, f, indent=2, ensure_ascii=False)
            
            logger.info(f"掩膜数据已保存为JSON: {file_path}")
            
        except Exception as e:
            logger.error(f"保存JSON失败: {str(e)}")
            raise
    
    def export_results_csv(self, project_id: int, file_path: str):
        """导出结果为CSV文件"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # 查询项目数据
            query = '''
                SELECT 
                    i.file_name,
                    sr.mask_id,
                    sr.confidence,
                    sr.area,
                    sr.bbox_x1, sr.bbox_y1, sr.bbox_x2, sr.bbox_y2,
                    sr.mineral_type,
                    sr.created_at
                FROM segmentation_results sr
                JOIN images i ON sr.image_id = i.id
                WHERE i.project_id = ?
                ORDER BY i.file_name, sr.mask_id
            '''
            
            df = pd.read_sql_query(query, conn, params=(project_id,))
            df.to_csv(file_path, index=False, encoding='utf-8')
            
            conn.close()
            logger.info(f"结果已导出为CSV: {file_path}")
            
        except Exception as e:
            logger.error(f"导出CSV失败: {str(e)}")
            raise
    
    # 统计功能
    def get_project_statistics(self, project_id: int) -> Dict[str, Any]:
        """获取项目统计信息"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 基本统计
            cursor.execute('SELECT COUNT(*) FROM images WHERE project_id = ?', (project_id,))
            image_count = cursor.fetchone()[0]
            
            cursor.execute('''
                SELECT COUNT(*) FROM segmentation_results sr
                JOIN images i ON sr.image_id = i.id
                WHERE i.project_id = ?
            ''', (project_id,))
            mask_count = cursor.fetchone()[0]
            
            # 矿物类型统计
            cursor.execute('''
                SELECT mineral_type, COUNT(*) as count 
                FROM segmentation_results sr
                JOIN images i ON sr.image_id = i.id
                WHERE i.project_id = ?
                GROUP BY mineral_type
            ''', (project_id,))
            mineral_stats = dict(cursor.fetchall())
            
            conn.close()
            
            return {
                'image_count': image_count,
                'mask_count': mask_count,
                'mineral_distribution': mineral_stats
            }
            
        except Exception as e:
            logger.error(f"获取统计信息失败: {str(e)}")
            return {}
    
    def record_usage(self, action_type: str, image_count: int = 0, processing_time: float = 0):
        """记录使用统计"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO usage_stats (action_type, image_count, processing_time)
                VALUES (?, ?, ?)
            ''', (action_type, image_count, processing_time))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.warning(f"记录使用统计失败: {str(e)}")

    def save_yolo_results(self, results: Dict[str, Any], image_path: str):
        """保存YOLO分析结果为JSON并记录使用统计"""
        try:
            output_dir = self.base_dir / "data" / "results"
            output_dir.mkdir(parents=True, exist_ok=True)
            detection = results.get("detection_results", {})
            stats = results.get("statistics", {})
            export = {
                "image_path": image_path,
                "boxes": detection.get("boxes", []),
                "confidences": detection.get("confidences", []),
                "class_ids": detection.get("class_ids", []),
                "mineral_names": detection.get("mineral_names", []),
                "statistics": stats,
                "processing_time": results.get("processing_time", 0),
                "export_time": datetime.now().isoformat()
            }
            fname = Path(image_path).stem + ".yolo.json"
            with open(output_dir / fname, "w", encoding="utf-8") as f:
                json.dump(export, f, ensure_ascii=False, indent=2)
            self.record_usage("yolo_analysis", image_count=1, processing_time=results.get("processing_time", 0))
            logger.info(f"YOLO分析结果已保存: {output_dir / fname}")
        except Exception as e:
            logger.error(f"保存YOLO分析结果失败: {str(e)}")
            raise

    def delete_mask(self, mask_id: int):
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM segmentation_results WHERE mask_id = ?', (mask_id,))
            conn.commit()
            conn.close()
            logger.info(f"已删除掩膜记录: mask_id={mask_id}")
        except Exception as e:
            logger.error(f"删除掩膜失败: {str(e)}")
            raise
