"""
Helper functions.

Authors: Qiushi Chris Tian
Updated: 2026-11-29
"""

import contextlib
import io
import itertools
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Callable

import numpy as np

from amuse.datamodel import (
    AbstractParticleSet,
    Particle,
    Particles,
    ParticlesSubset
)
from amuse.io import read_set_from_file
from amuse.units.quantities import ScalarQuantity
from amuse.units import units

from deps import pbar


__all__ = [
    'AMUSE_ZERO_JD',
    'casefold_and_replace_bytes',
    'get_abs_jd',
    'get_delta_jd',
    'get_index_from_name',
    'get_orbit',
    'get_orbiting_bodies',
    'get_particles_from_dir',
    'get_particle',
    'get_time_jd',
    'handle_exist_mkdir',
    'print_cyan',
    'print_green',
    'spinner'
]


# See `amuse.ext.solarsystem.get_sun_and_planets`
AMUSE_ZERO_JD: ScalarQuantity = 2457099.500000000 | units.day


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


def get_abs_jd(delta_jd: ScalarQuantity):
    return AMUSE_ZERO_JD + delta_jd


def get_delta_jd(abs_jd: ScalarQuantity):
    return abs_jd - AMUSE_ZERO_JD


def get_index_from_name(particles: Particles, name: str) -> int:
    """
    Get the index of a particle by name. The input name is casefolded. The
    input particle set must be casefolded as well and must not contain bytes;
    this function does **not** call ``casefold_and_replace_bytes``.
    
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
    where = (getattr(particles, 'name') == name).nonzero()[0]  # TODO why getattr? can't we just use (particles.name == name).nonzero()[0]? b
    if len(where) == 0:
        raise ValueError(f"Particle with name '{name}' not found.")
    elif len(where) > 1:
        raise ValueError(f"Multiple particles found with name '{name}'.")
    return where[0]


def get_orbit():
    """convinient wrapper for amuse.ext.orbital_elements.get_orbital_elements_from_binary(l[1][1:3], return_dict=True)"""
    ...


def get_orbiting_bodies(
    particle_set: Particles,
    hostname: str
) -> ParticlesSubset:
    """
    Return a ParticlesSubset of objects whose hostname is 'hostname'.

    Args:
        particle_set: Particles.
            Particles to search in. Must be casefolded and must not
            contain bytes.
        hostname: str.
            Hostname to search for. Will be casefolded.
    
    Returns:
        ParticlesSubset: ParticlesSubset.
            Particles orbiting 'hostname'.
    """
    return particle_set[particle_set.hostname == hostname.casefold()]


def get_particles_from_dir(
    path: Path | str,
    n: int | None = None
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


def handle_exist_mkdir(
    path: Path,
    what: str,
    remove_for_overwrite: bool = False,
    mkdir: bool = True,
    verbose: bool = False
):
    def _mkdir(mkdir, path):
        if mkdir:
            # is_dir() fails if no trailing slash, so instead check path.suffix
            dir_to_make = path.parent if path.suffix else path
            dir_to_make.mkdir(parents=True, exist_ok=True)
            if verbose:
                print(f"{repr(_mkdir)}: mkdir == True; Made {dir_to_make}")
        else:
            if verbose:
                print(f"{repr(_mkdir)}: mkdir == False; Returning {path}")

    # if verbose:
    #     print(f"{repr(handle_exist_mkdir)}: verbose == True")

    path = Path(path)

    # Exists and, if directory, is not empty
    if path.exists() and (list(path.iterdir()) if path.is_dir() else True):
        response = input(
            f"{what.capitalize()} '{path}' already exists. "
            "You have three options now:\n"
            f"  (1) Enter 'OVERWRITE' in all-caps to overwrite '{path.name}'\n"
            "  (2) Enter any other string, "
            f"and write to '{path.parent}/<your_input>'\n"
            "  (3) Press <Enter> to abort\n"
            ">>> "
        )
        print()
        if not response:
            raise FileExistsError(
                f"Aborted by user because {what} '{path}' already exists."
            )
        if response == 'OVERWRITE':
            if verbose:
                print(f"{repr(handle_exist_mkdir)}: User chose to overwrite")
            if remove_for_overwrite:
                if verbose:
                    print(f"{repr(handle_exist_mkdir)}: remove_for_overwrite == True; Removing {path}")
                shutil.rmtree(path) if path.is_dir() else path.unlink()
                _mkdir(mkdir, path)
            else:
                if verbose:
                    print(f"{repr(handle_exist_mkdir)}: remove_for_overwrite == False; Returning {path}")
                return path
        else:
            if verbose:
                print(f"{repr(handle_exist_mkdir)}: Recursively calling with {path.with_name(response)}")
            return handle_exist_mkdir(
                path.with_name(response),
                what=what,
                remove_for_overwrite=remove_for_overwrite,
                mkdir=mkdir,
                verbose=verbose
            )
    else:
        if verbose:
            print(f"{repr(handle_exist_mkdir)}: Input does not exist or is an empty directory")
        _mkdir(mkdir, path)

    return path


def print_cyan(message, *args, **kwargs):
    print(f'\033[96m{message}\033[00m', *args, **kwargs)


def print_green(message, *args, **kwargs):
    print(f'\033[92m{message}\033[00m', *args, **kwargs)


def save_parameters():
    ...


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
