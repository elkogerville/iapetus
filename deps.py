"""
Handle optional package dependencies and ensure compatible versions.

Authors: Qiushi Chris Tian
Updated: 2026-11-30
"""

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
        warnings.warn(
            'tqdm not found. Progress bar will not be displayed. '
            'Install tqdm with `pip install tqdm`.'
        )
        return iterable
