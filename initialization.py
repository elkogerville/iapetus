"""
Initialize the AMUSE simulation.

Authors: Ankita Dasgupta, Qiushi Chris Tian, Audrey Whitmer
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

from collections.abc import Callable

import numpy as np

from amuse.community.interface.common import CommonCode
from amuse.community.ph4 import Ph4
from amuse.couple.bridge import Bridge
from amuse.datamodel import Particles, ParticleInformationChannel
from amuse.ext.solarsystem import solar_system_in_time
from amuse.ic.solar_system_moons import get_moons_for_planet
from amuse.units.quantities import ScalarQuantity
from amuse.units import units, constants, nbody_system

from utils import (
    casefold_and_replace_bytes,
    get_delta_jd,
    get_index_from_name,
    spinner
)


__all__ = [
    'make_system',
    'make_system_anki',
    'make_debris_disk',
    'add_particles_centered_on',
    'make_solver_and_channel',
    'make_bridge'
]


def make_system(jd: ScalarQuantity = 2457099.5 | units.day) -> Particles:
    """
    Creates a Sun–Saturn–Iapetus system with Jupiter.

    Parameters
    ----------
    jd : :class:`~amuse.units.quantities.ScalarQuantity`
        Julian date of the solar system.
        Must be in :class:`~amuse.units.units.day`.

    Returns
    -------
    system : :class:`~amuse.datamodel.particles.ParticlesSubset`
        A particle set object of the system containing the Sun, Jupiter,
        Saturn, and Iapetus.
    """
    # Create solar system with Sun, Jupiter, and Saturn
    with spinner('Creating solar system'):
        system = solar_system_in_time(jd)

    # Keep only Sun, Jupiter, and Saturn
    system = system[
        [n in ('Sun', 'Jupiter', 'Saturn') for n in system.name]
    ]

    # Set types
    system[0].type = 'star'
    system[1:].type = 'planet'

    # Get all moons for Saturn
    with spinner('Adding Iapetus'):
        saturn_moons = get_moons_for_planet(
            system[system.name == 'Saturn'][0],
            delta_JD=get_delta_jd(jd)
        )

    system.add_particle(
        saturn_moons[saturn_moons.name == b'Iapetus'][0]
    )

    system.move_to_center()
    casefold_and_replace_bytes(system)

    return system


def make_system_anki(  # TODO if not add_particles_centered_on then iapetus's pos and vel are all nans?
    sun_mass: ScalarQuantity = 1 | units.MSun,
    saturn_mass: ScalarQuantity = 5.683e26 | units.kg,
    iapetus_mass: ScalarQuantity = 1.81e21 | units.kg,
    sun_saturn_distance: ScalarQuantity = 9.5 | units.au,
    saturn_iapetus_distance: ScalarQuantity = 3.56e6 | units.km
) -> Particles:
    """"""
    #CREATE SUN, SATURN AND IAPETUS
    a = Particles(3)
    a.name = ('sun', 'saturn', 'iapetus')
    a.hostname = ('', 'sun', 'saturn')
    a.mass = (
        sun_mass.in_(units.kg),
        saturn_mass.in_(units.kg),
        iapetus_mass.in_(units.kg)
    )

    #Only Iapetus needs a physical radius for our surface-collision test using R_Iapetus = 735 km (Stickle & Roberts, 2018).
    #Sun and Saturn are treated as point particles for collision detection

    a.radius = [0, 0, 735] | units.km

    #Initially set all positions and velocities to zero

    a.position = [[0, 0, 0]] * 3 | units.km
    a.velocity = [[0, 0, 0]] * 3 | (units.km / units.s)

    #SUN-SATURN ORBIT
    # placing the Sun and Saturn in circular orbits around their common center of mass. using their relative circular orbital speed is: v = sqrt(G * (M1 + M2) / r). also divided that relative motion between the two bodies according to their masses.

    outer_speed = (constants.G * (sun_mass + saturn_mass) / sun_saturn_distance).sqrt()

    # positions along the x-axis, measured relative to the Sun-Saturn center of mass

    a[0].x = -sun_saturn_distance * saturn_mass / (sun_mass + saturn_mass)
    a[1].x = sun_saturn_distance * sun_mass / (sun_mass + saturn_mass)

    # vel are perpendicular to the separation, along the y-axis, producing an initially circular orbit. The two bodies move in opposite directions.

    a[0].vy = -outer_speed * saturn_mass / (sun_mass + saturn_mass)

    a[1].vy = outer_speed * sun_mass / (sun_mass + saturn_mass)

    #IAPETUS AROUND SATURN
    # we place Iapetus relative to Saturn. The position and velocity must include Saturn's own position and velocity around the Sun.
    # assume a circular, coplanar orbit and not yet using Iapetus's observed eccentricity and inclination from Chris's longer simulation.

    moon = a[2]
    moon.position = a[1].position + ([saturn_iapetus_distance.value_in(units.km), 0, 0]| units.km)

    #circular speed of Iapetus rel to Saturn = v = sqrt(G * (M_Saturn + M_Iapetus) / r)
    moon_speed = (constants.G * (saturn_mass + iapetus_mass) / saturn_iapetus_distance).sqrt()

    #Iapetus's velocity is Saturn's orbital velocity + its velocity around Saturn
    #This gives all bodies velocities in the same frame.

    moon.velocity = a[1].velocity + ([0, moon_speed.value_in(units.km / units.s), 0] | (units.km / units.s))

    a.move_to_center()
    casefold_and_replace_bytes(a)

    return a


def make_debris_disk(
    N: int,
    rotate_x: float = 0.0,
    rotate_y: float = 0.0,
    rotate_z: float = 0.0,
    center_mass: ScalarQuantity = 1.81e21 | units.kg,
    total_disk_mass_ratio: float = 1e-12,
    seed: int = 42,
    test_particles: bool = True,
    velocity_factor: float | None = None
) -> Particles:
    """
    Create a debris disk with optional inclination around a central body.
    
    Args
    ----
    N : int
        Number of particles in the debris disk.
    rotate_x : float, default=0.0
        Rotation angle around the x-axis **in radians**.
    rotate_y : float, default=0.0
        Rotation angle around the y-axis **in radians**.
    rotate_z : float, default=0.0
        Rotation angle around the z-axis **in radians**.
    center_mass : ScalarQuantity, default=1.81e21 | units.kg
        Mass of the central body around which the debris disk is created.
        Default is Iapetus's mass.
    total_disk_mass_ratio : float, optional, default=1e-12
        Ratio of the total disk mass to the central body's mass.
    seed : int, optional, default=42
        Seed for the random number generator.

    Returns
    -------
    debris_disk_particle_set : :class:`~amuse.datamodel.particles.Particles`
        Particle set containing the debris disk.
    """
    debris_disk_particle_set = Particles(N)
    debris_disk_particle_set.name = [f'debris_{i}' for i in range(N)]

    rng = np.random.default_rng(seed)

    # The initial ring lies between 1000 and 1800 km from Iapetus's center
    # This range is approximately within the Roche-limit region discussed by
    # Levison et al. (2011) and Dombard et al. (2012)
    r = rng.uniform(1000, 1800, N) | units.km

    # Random orbital angle between 0 and 2*pi
    theta = rng.uniform(0, 2 * np.pi, N)

    # Circular orbital velocity at each radius
    v = (constants.G * center_mass / r).sqrt().in_(units.kms)

    if velocity_factor is not None:
        v *= velocity_factor
    
    if test_particles:
        debris_disk_particle_set.mass = 0 | units.kg
    else:
        # Give particles very small gravitational masses. This is our numerical
        # tracer approximation: the particles primarily respond to Iapetus's
        # gravity instead of strongly perturbing each other.
        # These are NOT the physical masses of the debris. We will eventually
        # assign separate represented masses for the ridge-deposition calculation.
        debris_disk_particle_set.mass = (
            center_mass * total_disk_mass_ratio / N
        ).in_(units.kg)

    # Their physical sizes are not yet included
    debris_disk_particle_set.radius = 0 | units.km

    # Place particles in the x–y plane with zero z
    debris_disk_particle_set.x = r * np.cos(theta)
    debris_disk_particle_set.y = r * np.sin(theta)
    debris_disk_particle_set.z = 0 | units.km

    # Break tangential orbit velocity into x and y components
    debris_disk_particle_set.vx = - v * np.sin(theta)
    debris_disk_particle_set.vy = v * np.cos(theta)
    debris_disk_particle_set.vz = 0 | units.kms

    # Add disk inclination
    debris_disk_particle_set.rotate(rotate_x, rotate_y, rotate_z)

    if not test_particles: debris_disk_particle_set.move_to_center()
    casefold_and_replace_bytes(debris_disk_particle_set)

    return debris_disk_particle_set


def add_particles_centered_on(
    added_to: Particles,
    host_name: str,
    addition: Particles
) -> None:
    """
    Add `addition` to `added_to` centered on `host_name`.
    Adds the particle set in-place; does not return.

    Args
    ----
    added_to : :class:`~amuse.datamodel.particles.Particles`
        The particle set to add the debris disk to.
    addition : Particles
        The particles to add to `added_to`.
    host_name : str, optional
        The name of the host to center `addition` around. Default is 'iapetus'.
    """
    addition.hostname = host_name

    host_particle = added_to[get_index_from_name(added_to, host_name)]

    addition.x += host_particle.x
    addition.y += host_particle.y
    addition.z += host_particle.z

    addition.vx += host_particle.vx
    addition.vy += host_particle.vy
    addition.vz += host_particle.vz

    added_to.add_particles(addition)
    added_to.move_to_center()
    casefold_and_replace_bytes(added_to)


def make_solver_and_channel(
    code: Callable,
    particles: Particles,
    *,
    channel_dict: dict | None = None,
    channel_name: str | None = None,
    conv_1: ScalarQuantity | None = None,
    conv_2: ScalarQuantity | None = None,
    params: dict[str, Any] = {},
    **kwargs
) -> tuple[object, dict[str, ParticleInformationChannel]] | object:
    """
    Make and get a solver and its channels to and from the particle set.

    Args
    ----
    code : Callable
        The solver class object, e.g. `~amuse.community.ph4.Ph4`.
    particles : :class:`~amuse.datamodel.particles.Particles`
        The particles to add to the gravitational solver.
    channel_dict : dict[str, str] | None, optional, default=None
        The dictionary to which channels are added. If None, make a new one.
    channel_name : str, optional, default=None
        The name used as the channel dictionary's key.
        If None, use `code.__name__`.
    conv_1 : ScalarQuantity, optional, default=None
        The first conversion factor. If None, use `particles.mass.sum()`.
    conv_2 : ScalarQuantity, optional, default=None
        The second conversion factor.
        If None, use `np.mean(particles.position.lengths())`.
    params : dict[str, Any], default={}
        Setting for the code.parameters.
    **kwargs
        Additional keyword arguments to pass to the solver class constructor.

    Returns
    -------
    solver : object
        The solver.
    channels : dict[str, ParticleInformationChannel]
        A dictionary containing the channels to the gravitational solver.
    """
    def _add_channel(
        channel_dict: dict,
        key: str,
        value: ParticleInformationChannel
    ) -> None:
        if key in channel_dict:
            raise ValueError(f"Key '{key}' already exists.")
        channel_dict[key] = value

    channel_created = False
    if channel_dict is None:
        channel_dict = {}
        channel_created = True

    if channel_name is None:
        channel_name = code.__name__

    if conv_1 is None:
        conv_1 = particles.total_mass()
    if conv_2 is None:
        # TODO verify, was np.mean(particles.position.lengths())
        # Seems to cause trouble when particles are not centered
        conv_2 = particles.total_radius()

    converter = nbody_system.nbody_to_si(conv_1, conv_2)

    solver = code(converter, **kwargs)  # number_of_workers=n_workers, 

    # Accuracy/timestep control for Ph4
    # Timestep of 0.01 is a dimensionless integrator parameter
    # gravity.parameters.timestep_parameter = 0.01

    # copied the particles into the gravitational solver
    solver.particles.add_particles(particles)

    _add_channel(
        channel_dict, f'particles_to_{channel_name}',
        particles.new_channel_to(solver.particles)
    )
    _add_channel(
        channel_dict, f'{channel_name}_to_particles',
        solver.particles.new_channel_to(particles)
    )

    for key, value in params.items():
        setattr(solver.parameters, key, value)

    return (solver, converter, channel_dict) if channel_created else (solver, converter)


def make_bridge(
    code_1: CommonCode,
    code_2: CommonCode,
    timestep: ScalarQuantity | None = None,
    **bridge_kws
) -> Bridge:
    """
    Make a bridge between two codes.

    Parameters
    ----------
    code_1 : :class:`~amuse.community.common_code.CommonCode`
        The first code.
    code_2 : :class:`~amuse.community.common_code.CommonCode`
        The second code.
    timestep : :class:`~amuse.units.units.ScalarQuantity` | None, default=None
        The timestep to use for the bridge.
    **bridge_kws
        Additional keyword arguments to pass to the
        :class:`~amuse.core.bridge.Bridge` constructor.

    Returns
    -------
    my_bridge : :class:`~amuse.core.bridge.Bridge`
        The bridge between code_1 and code_2.
    """
    # ph4 doesn't respect bridge timestep unless force_sync (thanks, Erwan!)
    for code in [code_1, code_2]:
        if isinstance(code, Ph4):
            code.parameters.force_sync = 1  

    my_bridge = Bridge(**bridge_kws)
    my_bridge.add_system(code_1, (code_2,))
    my_bridge.add_system(code_2, (code_1,))

    if timestep is not None:
        my_bridge.timestep = timestep

    return my_bridge
