"""
Handle optional package dependencies and ensure compatible versions.

Authors: Qiushi Chris Tian
Updated: 2026-12-01
"""

import sys
import warnings

import matplotlib
from packaging.version import Version


def get_subplot_mosaic():
    mpl_version = Version(matplotlib.__version__)
    if mpl_version < Version('3.7.0'):
        raise ImportError(
            'Matplotlib 3.7.0 or higher is required. '
            f'You have Matplotlib {mpl_version}.'
        )
    return matplotlib.pyplot.subplot_mosaic


def pbar(iterable):
    try:
        from tqdm import tqdm
        return tqdm(iterable)
    except ImportError:
        kwarg_dict = {'stacklevel': 3}
        if sys.version_info >= (3, 12):
            kwarg_dict = {'skip_file_prefixes': ('deps',)}
        warnings.warn(
            'tqdm not found. Progress bar will not be displayed. '
            'Install tqdm with `pip install tqdm` or `conda install tqdm`.',
            **kwarg_dict
        )
        return iterable


def safe_warn(
    message: str,
    stacklevel: int = 2,
    skip_file_prefixes: tuple[str, ...] = ('deps',)
):
    """
    A Python-version-compatible wrapper around warnings.warn() that allows
    'skip_file_prefixes'.

    Args:
        message: The warning message.
        stacklevel: The stack level to use. One level higher than the
            'stacklevel' is always fed, even if Python >= 3.12, to mimic the
            behavior of calling warnings.warn() directly in a downstream
            function.
        skip_file_prefixes: A tuple of file prefixes to skip. If
            Python >= 3.12, `skip_file_prefixes` always includes 'deps', even
            if not explicitly provided. Has no effect if Python < 3.12.
    """
    if sys.version_info >= (3, 12):
        if 'deps' not in skip_file_prefixes:
            skip_file_prefixes = ('deps',) + skip_file_prefixes
        warnings.warn(
            message,
            stacklevel=stacklevel + 1,
            skip_file_prefixes=skip_file_prefixes
        )
    else:
        warnings.warn(message, stacklevel=stacklevel + 1)
