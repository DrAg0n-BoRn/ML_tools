import platform

from matplotlib import font_manager, rcParams

from .._core import get_logger


_LOGGER = get_logger("Plot Fonts")


__all__ = [
    "configure_simplified_chinese_fonts",
    "configure_traditional_chinese_fonts",
    "configure_japanese_fonts",
    "configure_korean_fonts",
]


def _configure_fonts(
    language: str,
    *,
    macos: tuple[str, ...],
    windows: tuple[str, ...],
    portable: tuple[str, ...],
    verbose: bool,
) -> str | None:
    """Selects a registered font and makes it Matplotlib's first sans-serif choice."""
    system = platform.system()
    if system == "Darwin":
        candidates = macos + portable + windows
    elif system == "Windows":
        candidates = windows + portable + macos
    else:
        candidates = portable + macos + windows

    available = {font.name.casefold(): font.name for font in font_manager.fontManager.ttflist}
    for candidate in candidates:
        family = available.get(candidate.casefold())
        if family is None:
            continue

        fallbacks = [name for name in rcParams["font.sans-serif"] if name.casefold() != family.casefold()]
        rcParams["font.sans-serif"] = [family, *fallbacks]
        rcParams["axes.unicode_minus"] = False
        if verbose:
            _LOGGER.info(f"Matplotlib configured to use '{family}' for {language} ({system}).")
        return family

    if verbose:
        _LOGGER.warning(f"No suitable {language} font found for {system}. Text may not render correctly.")
    return None


def configure_simplified_chinese_fonts(verbose: bool = True) -> str | None:
    """
    Configures Matplotlib's sans-serif font preference for Simplified Chinese plots.

    Args:
        verbose (bool): If True, logs the selected family or a warning if none is available.

    Returns:
        str | None: The selected font family, or None if no suitable family is available.
    """
    return _configure_fonts(
        "Simplified Chinese",
        macos=("PingFang SC", "Heiti SC", "Hiragino Sans GB", "STHeiti"),
        windows=("SimHei", "Microsoft YaHei", "SimSun"),
        portable=("Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"),
        verbose=verbose,
    )


def configure_traditional_chinese_fonts(verbose: bool = True) -> str | None:
    """
    Configures Matplotlib's sans-serif font preference for Traditional Chinese plots.

    Args:
        verbose (bool): If True, logs the selected family or a warning if none is available.

    Returns:
        str | None: The selected font family, or None if no suitable family is available.
    """
    return _configure_fonts(
        "Traditional Chinese",
        macos=("PingFang TC", "Heiti TC", "PingFang HK"),
        windows=("Microsoft JhengHei", "MingLiU"),
        portable=("Noto Sans CJK TC", "Noto Sans TC", "Source Han Sans TC", "Noto Sans CJK HK", "Noto Sans HK"),
        verbose=verbose,
    )


def configure_japanese_fonts(verbose: bool = True) -> str | None:
    """
    Configures Matplotlib's sans-serif font preference for Japanese plots.

    Args:
        verbose (bool): If True, logs the selected family or a warning if none is available.

    Returns:
        str | None: The selected font family, or None if no suitable family is available.
    """
    return _configure_fonts(
        "Japanese",
        macos=("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro"),
        windows=("Yu Gothic", "Meiryo", "MS Gothic"),
        portable=("Noto Sans CJK JP", "Noto Sans JP", "Source Han Sans JP", "IPAexGothic", "IPAGothic"),
        verbose=verbose,
    )


def configure_korean_fonts(verbose: bool = True) -> str | None:
    """
    Configures Matplotlib's sans-serif font preference for Korean plots.

    Args:
        verbose (bool): If True, logs the selected family or a warning if none is available.

    Returns:
        str | None: The selected font family, or None if no suitable family is available.
    """
    return _configure_fonts(
        "Korean",
        macos=("Apple SD Gothic Neo", "AppleGothic"),
        windows=("Malgun Gothic", "Gulim", "Dotum"),
        portable=("Noto Sans CJK KR", "Noto Sans KR", "Source Han Sans KR", "NanumGothic", "Nanum Gothic"),
        verbose=verbose,
    )
