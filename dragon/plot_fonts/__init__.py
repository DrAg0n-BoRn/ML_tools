from ._plot_fonts import (
    configure_simplified_chinese_fonts,
    configure_traditional_chinese_fonts,
    configure_japanese_fonts,
    configure_korean_fonts,
)

from .._core import _imprimir_disponibles


__all__ = [
    "configure_simplified_chinese_fonts",
    "configure_traditional_chinese_fonts",
    "configure_japanese_fonts",
    "configure_korean_fonts",
]


def info():
    _imprimir_disponibles(__all__)
