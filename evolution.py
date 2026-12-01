"""
Running and evolving simulations.

Authors: Qiushi Chris Tian
Updated: 2026-11-30
"""

from pathlib import Path
import shutil
import warnings

import numpy as np

from amuse.couple.bridge import Bridge
from amuse.datamodel import Particles, ParticleInformationChannel
from amuse.io import write_set_to_file
from amuse.units import units
from amuse.units.quantities import ScalarQuantity

from deps import pbar


CHANNEL_OR_TUPLE_TYPE = \
    ParticleInformationChannel | tuple[ParticleInformationChannel]


def evolve_to(time_days, particles):
    gravity = Huayno(converter, channel_type="sockets")
    try:
        gravity.particles.add_particles(particles)
        gravity.evolve_model(time_days | units.day)
        result = gravity.particles.copy()
    finally:
        gravity.stop()

    return result


def evolve_gravity(
    gravity,
    particles: Particles,  # TODO get rid of? Figure out how to return
                           # particles from gravity
    gravity_to_particles_channels: CHANNEL_OR_TUPLE_TYPE,
    particles_to_gravity_channels: CHANNEL_OR_TUPLE_TYPE | None = None,
    duration: ScalarQuantity = 100 | units.hour,
    n_frames: int = 100,
    detect_collision: bool = False,
    save_dir: Path = None
):
    """
    Evolve gravity for a certain duration, with `n_frames` diagnostic
    timesteps in between. Particle set at each diagnostic timesteps can
    optionally be saved.

    Upon KeyboardInterrupt, the function will warn and return the incomplete
    particle set list.
    
    Args:
        gravity: gravity object
        gravity_to_particles_channels: channels to update particle set with 
            information from gravity
        particles_to_gravity_channels: channels to update gravity with 
            information from the particle set
        particles: particles object
        duration: duration of evolution
        n_frames: number of frames
        detect_collision: whether to detect collision
    
    Returns:
        particle_set_list: list of particle sets at each frame
    """
    if save_dir is not None:
        # Clean up save_dir if it exists
        if save_dir.exists():
            if input(
                f"Particle set saving directory '{save_dir}' exists. "
                'Remove? [y/*] '
            ).casefold().startswith('y'):
                shutil.rmtree(save_dir)
            else:
                raise FileExistsError(
                    f"Particle set saving directory '{save_dir}' exists. "
                    'Aborted.'
                )
        save_dir.mkdir(parents=True, exist_ok=True)
    
    if not isinstance(gravity_to_particles_channels, (tuple, list)):
        gravity_to_particles_channels = (gravity_to_particles_channels,)
    
    if particles_to_gravity_channels is not None:
        if not isinstance(particles_to_gravity_channels, (tuple, list)):
            particles_to_gravity_channels = (particles_to_gravity_channels,)

    # TODO this won't work with bridge
    if detect_collision:
        collision_detection = gravity.stopping_conditions.collision_detection
        collision_detection.enable()
    
    # Prepare diagnostic timestep array
    timesteps = np.linspace(0, duration.value_in(units.day), n_frames)
    timesteps |= units.day

    # Prepare file names
    delta_t = timesteps[1] - timesteps[0]
    filename_unit = units.day
    filename_unit_str = 'd'
    if delta_t < 2 | units.day:
        filename_unit = units.hour
        filename_unit_str = 'h'

    particle_set_list = []
    
    try:
        for simulation_time in pbar(timesteps):
            gravity.evolve_model(simulation_time)
            for c in gravity_to_particles_channels:
                c.copy()

            if detect_collision and collision_detection.is_set():
                # print(f'Time is {simulation_time}')

                #Obtain the two groups of particles involvedin the detected collision pairs.
                first = collision_detection.particles(0)
                second = collision_detection.particles(1)

                # #AMUSE gives every particle a unique key. We use these keys to verify that the collision involved Iapetus and artificial test particle.
                # moon_key = a[2].key
                # test_key = impact_test[0].key

                # # Check both possible orders because Iapetus could appear in either collision group.
                # expected = any((p.key == moon_key and q.key == test_key) or (p.key == test_key and q.key == moon_key) for p, q in zip(first, second))

                # #model_time gives the actual simulation time when Ph4 stopped, not the requested end time.
                # print('Collision detected at:', gravity.model_time.in_(units.minute))
                # print('Iapetus + artificial test tracer:', expected)

                # if not expected:
                #     print('WARNING: collision involved a different particle pair')

            # else:
            #     print(f'WARNING: collision detector did not trigger in {EVOLVE_DURATION}')

            for c in particles_to_gravity_channels:
                c.copy()

            # Saving to file and to list
            this_particle_set = particles.savepoint(gravity.model_time)  # was simulation_time
            particle_set_list.append(this_particle_set)
            if save_dir is not None:
                filename = 'particles_'
                filename += f'{gravity.model_time.value_in(filename_unit):.0f}'  # was simulation_time
                filename += f'{filename_unit_str}'
                write_set_to_file(this_particle_set, save_dir / filename)

    except KeyboardInterrupt:
        print()
        warnings.warn(
            "\033[93m'evolve_gravity' is keyboard interrupted, "
            "returning incomplete particle set list. "
            "You might need to keyboard interrupt again to terminate."
            "\033[00m It's usually safe to disregard the ignored exception "
            "printed after the program exits.",
            stacklevel=2
        )
        # Assuming no need to stop ph4 because it would err, 
        # saying the code is already handling a message.
        # KeyboardInterrupt is potentially caught upstream as well?
        # But not for a bridge! Bridge needs to be stopped
        return particle_set_list

    # TODO below didn't work. got `Exception when calling function 
    # 'cleanup_code', of code 'ph4Interface', exception was 'You've tried to 
    # send a message to a code that is already handling a message, this is 
    # not correct'` again. Stopped in main.py
    # finally:
    #     gravity.stop() if isinstance(gravity, Bridge) else None

    gravity.stop()
    return particle_set_list
