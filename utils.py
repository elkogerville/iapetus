"""
Helper functions.

Authors: Qiushi Chris Tian
Updated: 2026-12-08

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

import contextlib
import io
import itertools
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Callable

from astropy.table import QTable
import numpy as np

from amuse.datamodel import (
    AbstractParticleSet,
    Particle,
    Particles,
    ParticlesSubset,
    ParticleInformationChannel
)
from amuse.ext.orbital_elements import get_orbital_elements_from_binary
from amuse.io import read_set_from_file
from amuse.units.quantities import ScalarQuantity, VectorQuantity
from amuse.units import units

from deps import pbar


__all__ = [
    'AMUSE_ZERO_JD',
    'CHANNEL_OR_TUPLE_TYPE',
    'casefold_and_replace_bytes',
    'get_abs_jd',
    'get_delta_jd',
    'get_index_from_name',
    'get_orbit',
    'get_orbiting_bodies',
    'get_particle_by_name',
    'get_particle_in_set',
    'get_particles_from_dir',
    'get_time_jd',
    'handle_exist_mkdir',
    'print_cyan',
    'print_green',
    'spinner'
]


# See `amuse.ext.solarsystem.get_sun_and_planets`
AMUSE_ZERO_JD: ScalarQuantity = 2457099.500000000 | units.day
CHANNEL_OR_TUPLE_TYPE = \
    ParticleInformationChannel | tuple[ParticleInformationChannel]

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


def get_hill_radius(
) -> ...:
    """
    Return the Hill radius of a satellite orbiting a target.
    """
    ...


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


def get_orbit(
    particles: Particles,
    name: str,
    return_dict: bool = True
) -> dict[str, ScalarQuantity] | tuple[ScalarQuantity, ...]:
    """
    Return orbital parameters given a particle's name by calling
    `amuse.ext.orbital_elements.get_orbital_elements_from_binary`. Uses
    `hostname` attribute in the particle set, so it must be properly set. The
    particle set's `name` and `hostname` attributes must be casefolded as well
    and must not contain bytes — this function does **not** call
    `casefold_and_replace_bytes`.

    The keys in the returned dictionary (if `return_dict`) are 'mass_primary',
    'mass_secondary', 'semi_major_axis', 'eccentricity', 'true_anomaly', 
    'inclination', 'longitude_of_the_ascending_node', and
    'argument_of_periapsis'.

    Note that by default, this function returns a dictionary, as opposed to
    a tuple, which is the default for
    `amuse.ext.orbital_elements.get_orbital_elements_from_binary`.
    
    Parameters
    ----------
    particles : Particles
        Particles to search in. Must be casefolded and must not
        contain bytes.
    name : str
        Name to search for. Will be casefolded.
    return_dict : bool, default=True
        Whether to return a dictionary of orbital parameters instead of a
        tuple.
    
    Returns
    -------
    dict or tuple
        Dictionary or tuple of orbital parameters.
    """
    name = name.casefold()
    this_particle_index = get_index_from_name(particles, name)
    host_particle_index = get_index_from_name(
        particles, particles[this_particle_index].hostname
    )
    return get_orbital_elements_from_binary(
        particles[[host_particle_index, this_particle_index]],
        return_dict=return_dict
    )


def get_orbits(
    particle_sets: list[Particles] | str | Path | os.PathLike,
    name: str,
    return_dict: bool = True,
    n: int | None = None
) -> dict[str, VectorQuantity] | tuple[VectorQuantity, ...]:
    """
    Return a dictionary or tuple of orbital parameters as eight vector
    quantities from a list of particle sets or a directory containing particle
    set files.
    
    Note that by default, this function returns a dictionary, as opposed to
    a tuple, which is the default for
    `amuse.ext.orbital_elements.get_orbital_elements_from_binary`.

    Parameters
    ----------
    particle_sets : list[Particles] or str or Path or os.PathLike
        List of particle sets or path to directory containing particle set
        files.
    name : str
        Name to search for. Will be casefolded.
    return_dict : bool
        Whether to return a dictionary of orbital parameters instead of a
        tuple.
    n : int or None
        Number of particle files to read. If None, read all files.
    
    Returns
    -------
    dict or tuple
        Dictionary or tuple of orbital parameters.
    """
    if isinstance(particle_sets, (str, Path, os.PathLike)):
        particle_sets = get_particles_from_dir(particle_sets, n=n)
    array = np.array([get_orbit(ps, name, False) for ps in particle_sets])
    vqs = tuple(VectorQuantity.new_from_array(array[:, i],) for i in range(8))
    if return_dict:
        return {
            'mass_primary': vqs[0],
            'mass_secondary': vqs[1],
            'semi_major_axis': vqs[2],
            'eccentricity': vqs[3],
            'true_anomaly': vqs[4],
            'inclination': vqs[5],
            'longitude_of_the_ascending_node': vqs[6],
            'argument_of_periapsis': vqs[7]
        }
    else:
        return vqs


def get_orbiting_bodies(
    particles: Particles,
    hostname: str
) -> ParticlesSubset:
    """
    Return a ParticlesSubset of objects whose hostname is 'hostname'.

    Args:
        particles: Particles.
            Particles to search in. Must be casefolded and must not
            contain bytes.
        hostname: str.
            Hostname to search for. Will be casefolded.
    
    Returns:
        ParticlesSubset: ParticlesSubset.
            Particles orbiting 'hostname'.
    """
    return particles[particles.hostname == hostname.casefold()]


def get_particle_by_name(particles: Particles, name: str) -> Particle:
    """
    Get a particle by name in a particle set.
    
    Parameters
    ----------
    particles : Particles
        Particles to search in. Must be casefolded and must not
        contain bytes.
    name : str
        Name to search for. Will be casefolded.
    
    Returns
    -------
    particle : Particle
        The particle with the given name.
    """
    return particles[get_index_from_name(particles, name)]


def get_particle_in_set(
    particle: Particle,
    particle_set: Particles
) -> Particle:
    """
    Get a particle in a given particle set by its key. Useful for when you
    have a particle from one set and want to find it in another set.
    
    Parameters
    ----------
    particle : Particle
        The particle to retrieve from the set.
    particle_set : Particles
        The set to retrieve the particle from.
    
    Returns
    -------
    particle : Particle
        The particle in the given set.
    """
    return particle_set[particle_set.get_indices_of_keys(particle.key)]


def get_particles_from_dir(
    path: Path | str | os.PathLike,
    n: int | None = None
) -> list[Particles]:
    """
    Read files in a directory as particle sets and return a sorted list.
    
    Parameters
    ----------
    path : Path or str or os.PathLike
        Path to the directory containing the particle files.
    
    Returns
    -------
    list[Particles]
        Sorted list of particle sets.
    """
    def _natural_sort_key(p):
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', p.name)
        ]

    if not isinstance(path, Path):
        path = Path(path)
    sorted_paths = sorted(path.iterdir(), key=_natural_sort_key)
    print(f'Reading particle set files from: {path}')
    if n is not None:
        sorted_paths = sorted_paths[: n]
    particle_set_list = []
    for filename in pbar(sorted_paths):
        particle_set_list.append(read_set_from_file(filename))
    return particle_set_list


def get_roche_limit(
) -> ...:
    ...


def get_time_jd(delta_jd: ScalarQuantity):
    """Alias for utils.get_abs_jd()."""
    return get_abs_jd(delta_jd)


def get_vzlk_timescale():
    ...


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


def to_astropy_table(particles: Particles):
    """
    Convert a particle set to an Astropy QTable.
    
    Parameters
    ----------
    particles : amuse.datamodel.Particles
        Particle set to convert.
    
    Returns
    -------
    tab : astropy.table.QTable
        Table containing the particles.
    """
    colnames = particles.get_attribute_names_defined_in_store()
    tab = QTable()
    tab.add_column(particles.key, name='key')
    for colname in colnames:
        values = particles.get_all_values_of_attribute_in_store(colname)
        if isinstance(values, VectorQuantity):
            values = values.as_astropy_quantity()
        tab.add_column(values, name=colname)
    return tab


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
