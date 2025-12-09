"""
UI样式表定义
"""

def get_stylesheet(theme: str = "light") -> str:
    """
    获取样式表
    
    Args:
        theme: 主题 ('light' 或 'dark')
    
    Returns:
        样式表字符串
    """
    if theme == "dark":
        return _get_dark_stylesheet()
    else:
        return _get_light_stylesheet()

def _get_light_stylesheet() -> str:
    """浅色主题样式表"""
    return """
    /* 主窗口样式 */
    QMainWindow {
        background-color: #f5f5f5;
    }
    
    /* 分组框样式 */
    QGroupBox {
        font-weight: bold;
        font-size: 12px;
        border: 1px solid #cccccc;
        border-radius: 5px;
        margin-top: 10px;
        padding-top: 10px;
    }
    
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top center;
        padding: 0 5px;
        background-color: #f5f5f5;
    }
    
    /* 按钮样式 */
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
    
    QPushButton:pressed {
        background-color: #0D47A1;
    }
    
    QPushButton:disabled {
        background-color: #BDBDBD;
        color: #757575;
    }
    
    /* 表格样式 */
    QTableWidget {
        background-color: white;
        alternate-background-color: #f8f9fa;
        selection-background-color: #E3F2FD;
        gridline-color: #e0e0e0;
    }
    
    QTableWidget::item {
        padding: 5px;
        border-bottom: 1px solid #f0f0f0;
    }
    
    QTableWidget::item:selected {
        background-color: #E3F2FD;
    }
    
    QHeaderView::section {
        background-color: #f0f0f0;
        padding: 8px;
        border: none;
        border-right: 1px solid #e0e0e0;
        border-bottom: 1px solid #e0e0e0;
        font-weight: bold;
    }
    
    /* 复选框样式 */
    QCheckBox {
        spacing: 5px;
    }
    
    QCheckBox::indicator {
        width: 16px;
        height: 16px;
    }
    
    QCheckBox::indicator:unchecked {
        border: 2px solid #BDBDBD;
        background-color: white;
        border-radius: 3px;
    }
    
    QCheckBox::indicator:checked {
        border: 2px solid #2196F3;
        background-color: #2196F3;
        border-radius: 3px;
    }
    
    /* 下拉框样式 */
    QComboBox {
        border: 1px solid #BDBDBD;
        border-radius: 4px;
        padding: 5px;
        background-color: white;
        min-width: 100px;
    }
    
    QComboBox::drop-down {
        border: none;
        width: 20px;
    }
    
    QComboBox::down-arrow {
        image: none;
        border-left: 5px solid transparent;
        border-right: 5px solid transparent;
        border-top: 5px solid #757575;
        width: 0;
        height: 0;
    }
    
    /* 文本编辑框样式 */
    QTextEdit {
        border: 1px solid #BDBDBD;
        border-radius: 4px;
        background-color: white;
        padding: 5px;
    }
    
    /* 标签样式 */
    QLabel {
        color: #424242;
    }
    
    /* 进度条样式 */
    QProgressBar {
        border: 1px solid #BDBDBD;
        border-radius: 4px;
        text-align: center;
        background-color: #f0f0f0;
    }
    
    QProgressBar::chunk {
        background-color: #4CAF50;
        border-radius: 3px;
    }
    
    /* 分割器样式 */
    QSplitter::handle {
        background-color: #e0e0e0;
    }
    
    QSplitter::handle:horizontal {
        width: 2px;
    }
    
    QSplitter::handle:vertical {
        height: 2px;
    }
    """

def _get_dark_stylesheet() -> str:
    """深色主题样式表"""
    return """
    /* 主窗口样式 */
    QMainWindow {
        background-color: #2b2b2b;
        color: #ffffff;
    }
    
    /* 分组框样式 */
    QGroupBox {
        font-weight: bold;
        font-size: 12px;
        border: 1px solid #555555;
        border-radius: 5px;
        margin-top: 10px;
        padding-top: 10px;
        color: #ffffff;
    }
    
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top center;
        padding: 0 5px;
        background-color: #2b2b2b;
        color: #ffffff;
    }
    
    /* 按钮样式 */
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
    
    QPushButton:pressed {
        background-color: #0D47A1;
    }
    
    QPushButton:disabled {
        background-color: #555555;
        color: #888888;
    }
    
    /* 表格样式 */
    QTableWidget {
        background-color: #3c3c3c;
        color: #ffffff;
        alternate-background-color: #2b2b2b;
        selection-background-color: #2196F3;
        gridline-color: #555555;
    }
    
    QTableWidget::item {
        padding: 5px;
        border-bottom: 1px solid #444444;
        color: #ffffff;
    }
    
    QTableWidget::item:selected {
        background-color: #2196F3;
        color: white;
    }
    
    QHeaderView::section {
        background-color: #444444;
        padding: 8px;
        border: none;
        border-right: 1px solid #555555;
        border-bottom: 1px solid #555555;
        font-weight: bold;
        color: #ffffff;
    }
    
    /* 其他控件样式... */
    """

def get_color_palette() -> dict:
    """获取颜色调色板"""
    return {
        'primary': '#2196F3',
        'secondary': '#FF9800',
        'success': '#4CAF50',
        'warning': '#FFC107',
        'error': '#F44336',
        'info': '#00BCD4',
        
        'background_light': '#f5f5f5',
        'background_dark': '#2b2b2b',
        'text_light': '#424242',
        'text_dark': '#ffffff',
        
        'mask_colors': [
            '#FF5252', '#FF9800', '#FFEB3B', '#4CAF50', 
            '#2196F3', '#9C27B0', '#E91E63', '#795548'
        ]
    }