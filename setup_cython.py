"""
Cython模块构建脚本
用于编译优化的Cython模块
"""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
import os
import platform

# 定义Cython扩展模块
is_windows = platform.system().lower() == "windows"
compile_args = ['/O2'] if is_windows else ['-O3', '-ffast-math']
link_args = [] if is_windows else ['-O3']

extensions = [
    Extension(
        "app.core.image_processor_cython",
        ["app/core/image_processor_cython.pyx"],
        include_dirs=[numpy.get_include()],
        define_macros=[('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
        extra_compile_args=compile_args,
        extra_link_args=link_args
    ),
    Extension(
        "app.core.yolo_postprocess_cython", 
        ["app/core/yolo_postprocess_cython.pyx"],
        include_dirs=[numpy.get_include()],
        define_macros=[('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
        extra_compile_args=compile_args,
        extra_link_args=link_args
    ),
    Extension(
        "app.core.feature_extractor_cython",
        ["app/core/feature_extractor_cython.pyx"],
        include_dirs=[numpy.get_include()],
        define_macros=[('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
        extra_compile_args=compile_args,
        extra_link_args=link_args
    )
]

setup(
    name="mineral_analysis_cython",
    ext_modules=cythonize(extensions, compiler_directives={
        'boundscheck': False,
        'wraparound': False,
        'initializedcheck': False,
        'cdivision': True,
        'language_level': 3
    }),
    zip_safe=False,
)
