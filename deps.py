"""
Handle optional package dependencies and ensure compatible versions.

Authors: Qiushi Chris Tian
Updated: 2026-12-02

Copyright 2026 Ankita Dasgupta, Audrey Whitmer, and Qiushi Tian

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import sys
import warnings

import matplotlib
from packaging.version import Version


__all__ = [
    'get_subplot_mosaic',
    'pbar',
    'safe_warn'
]


def get_subplot_mosaic():
    mpl_version = Version(matplotlib.__version__)
    if mpl_version < Version('3.7.0'):
        # TODO i want to skip trace in in get_subplot_mosaic() getting printed
        # but `.with_traceback(e.__traceback__.tb_next)` doesnt work because
        # created exception doesn't have `__traceback__` attribute. 
        raise ImportError(
            'Matplotlib >= 3.7.0 is required for this to work properly. '
            f'You have Matplotlib {mpl_version}.'
        )
    return matplotlib.pyplot.subplot_mosaic


def get_tqdm():
    try:
        from tqdm import tqdm
        return tqdm
    except ImportError:
        safe_warn(
            'tqdm not found; '
            'install with `pip install tqdm` or `conda install tqdm`.',
            skip_file_prefixes=('deps',)
        )
        return None


def pbar(iterable, *args, **kwargs):
    try:
        from tqdm import tqdm
        return tqdm(iterable, *args, **kwargs)
    except ImportError:
        safe_warn(
            'tqdm not found. Progress bar will not be displayed. '
            'Install tqdm with `pip install tqdm` or `conda install tqdm`.',
            skip_file_prefixes=('deps',)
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
        stacklevel: The stack level desired as if you're calling
            `warnings.warn` directly. Under the hood, the actual stack level
            passed into `warnings.warn` is in fact `stacklevel + 1`. This
            ensures the stack level in `safe_warn` is equivalent to that in
            `warnings.warn`. However, the default here is 2 (instead of 1
            in `warnings.warn`), so the default behavior is different. Stack
            level is always fed, even if Python >= 3.12.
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
