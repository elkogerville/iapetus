"""
Helper functions.

Authors: Qiushi Chris Tian
Updated: 2026-11-29
"""

import contextlib
import io
import itertools
from pathlib import Path
import sys
import threading
import time
from typing import Callable

import numpy as np

from amuse.datamodel import Particle, Particles
from amuse.io import read_set_from_file
from amuse.units.quantities import ScalarQuantity
from amuse.units import units

from deps import pbar


# See `amuse.ext.solarsystem.get_sun_and_planets`
AMUSE_ZERO_JD: ScalarQuantity = 2457099.500000000 | units.day


@contextlib.contextmanager
def spinner(message: str = 'Processing'):
    stop = threading.Event()
    stdout = sys.stdout  # Capture original stdout

    def animate():
        for char in itertools.cycle(
            "|/-\\"
            # ['.', '..', '...', '....', '.....']
        ):
            if stop.is_set():
                break
            stdout.write(f"\r{message}... {char}")
            stdout.flush()
            time.sleep(0.1)

        stdout.write(f"\r{message}... done!\n")
        stdout.flush()

    thread = threading.Thread(target=animate)
    thread.start()

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        stop.set()
        thread.join()


def get_abs_jd(delta_jd: ScalarQuantity):
    return AMUSE_ZERO_JD + delta_jd


def get_delta_jd(abs_jd: ScalarQuantity):
    return abs_jd - AMUSE_ZERO_JD


def get_index_from_name(particles: Particles, name: str) -> int:
    """
    Get the index of a particle by name. The input name is casefolded. The
    input particle set must be casefolded as well and must not contain bytes;
    this function does not call `casefold_and_replace_bytes`.
    
    Parameters
    ----------
    particles : Particles
        Particles to search in. Must be casefolded and must not
        contain bytes.
    name : str
        Name to search for. Will be casefolded.
    
    Returns
    -------
    int
        Index of the particle.
    
    Raises
    ------
    ValueError
        If the particle is not found or multiple particles are found.
    """
    name = name.casefold()
    where = (getattr(particles, 'name') == name).nonzero()[0]
    if len(where) == 0:
        raise ValueError(f"Particle with name '{name}' not found.")
    elif len(where) > 1:
        raise ValueError(f"Multiple particles found with name '{name}'.")
    return where[0]


def get_particles_from_dir(
    path: Path | str,
    n: int | NoneType = None
) -> list[Particles]:
    """
    Read files in a directory as particle sets and return a sorted list.
    
    Parameters
    ----------
    path : Path or str
        Path to the directory containing the particle files.
    
    Returns
    -------
    list[Particles]
        Sorted list of particle sets.
    """
    if not isinstance(path, Path):
        path = Path(path)
    sorted_paths = sorted(path.iterdir())
    print(f'Reading particle set files from: {path}')
    if n is not None:
        sorted_paths = sorted_paths[: n]
    particle_set_list = []
    for filename in pbar(sorted_paths):
        particle_set_list.append(read_set_from_file(filename))
    return particle_set_list


def get_particle(particles: Particles, name: str) -> Particle:
    """
    Get a particle by name.
    
    Parameters
    ----------
    particles : Particles
        Particles to search in. Must be casefolded and must not
        contain bytes.
    name : str
        Name to search for. Will be casefolded.
    
    Returns
    -------
    Particle
        The particle with the given name.
    
    Raises
    ------
    ValueError
        If the particle is not found or multiple particles are found.
    """
    return particles[get_index_from_name(particles, name)]


def get_time_jd(delta_jd: ScalarQuantity):
    """Alias for utils.get_abs_jd()."""
    return get_abs_jd(delta_jd)


def print_cyan(message, *args, **kwargs):
    print(f'\033[96m{message}\033[00m', *args, **kwargs)


def print_green(message, *args, **kwargs):
    print(f'\033[92m{message}\033[00m', *args, **kwargs)


def casefold_and_replace_bytes(
    particles: Particles,
    attributes: list[str] = ['name', 'hostname', 'type']
) -> None:
    """
    Casefold attributes and, if bytes-typed, replace with strings.
    """
    if not isinstance(attributes, (list, tuple, np.ndarray)):
        attributes = [attributes]

    for attr in attributes:
        if hasattr(particles, attr):
            if getattr(particles, attr).dtype.type == np.bytes_:
                values = [b.decode() for b in getattr(particles, attr)]
                delattr(particles, attr)
                setattr(particles, attr, values)
            if getattr(particles, attr).dtype.type == np.str_:
                values = [s.casefold() for s in getattr(particles, attr)]
                setattr(particles, attr, values)


# def run_with_spinner(message: str, func: Callable, *args, **kwargs):
#     stop, thread = _spinner(message)
#     try:
#         return func(*args, **kwargs)
#     finally:
#         stop.set()
#         thread.join()


# def silence(func: Callable, *args, **kwargs):
#     with contextlib.redirect_stdout(io.StringIO()):
#         return func(*args, **kwargs)


def orbital_radii(particles):
    moon = particles[0]
    debris = particles[1:]

    r = (
        (debris.x - moon.x)**2 +
        (debris.y - moon.y)**2 +
        (debris.z - moon.z)**2
    ).sqrt()

    return r.value_in(units.km)


def compare_radii(initial, final):
    r0 = orbital_radii(initial)
    r1 = orbital_radii(final)
    dr = r1 - r0

    print(f"Initial mean radius: {r0.mean():.3f} km")
    print(f"Final mean radius:   {r1.mean():.3f} km")
    print(f"Change in mean:      {dr.mean():.3f} km")
    print(f"Mean absolute change:{np.abs(dr).mean():.3f} km")
    print(f"Maximum change:      {np.abs(dr).max():.3f} km")
