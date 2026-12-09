"""
Running and evolving simulations.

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

from pathlib import Path
import shutil

from astropy.table import hstack, vstack, QTable
import numpy as np

from amuse.community.interface.stopping_conditions import StoppingCondition
from amuse.couple.bridge import Bridge
from amuse.datamodel import Particles
from amuse.io import write_set_to_file
from amuse.units import units
from amuse.units.quantities import ScalarQuantity, VectorQuantity

from deps import pbar, safe_warn
from stopping_condition import detect_infall
from utils import CHANNEL_OR_TUPLE_TYPE, handle_exist_mkdir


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
    save_dir: Path | str = None,
    nonstop: bool = False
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
        save_dir: directory to save particle sets
        nonstop: CAUTION! if True, workers are not stopped after finishing
    
    Returns:
        particle_set_list: list of particle sets at each frame
    """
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
    max_len = len(str(int(timesteps[-1].value_in(filename_unit) + 1)))

    particle_set_list = []
    
    try:
        for simulation_time in pbar(timesteps):
            gravity.evolve_model(simulation_time)
            for c in gravity_to_particles_channels:
                c.copy()

            if detect_collision and collision_detection.is_set():
                # print(f'Time is {simulation_time}')

                #Obtain the two groups of particles involved in the detected collision pairs.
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
                this_filename_time = gravity.model_time.value_in(filename_unit)
                filename = 'particles_'
                filename += f'{this_filename_time:.0f}'.rjust(max_len, '0')  # was simulation_time
                filename += f'{filename_unit_str}'
                write_set_to_file(this_particle_set, save_dir / filename)

    except KeyboardInterrupt:
        print()
        safe_warn(
            "\033[93mIMPORTANT: WORKERS MIGHT STILL BE RUNNING! CALL `<your-solver>.stop()` "
            "'evolve_gravity' is keyboard interrupted, "
            "returning incomplete particle set list. "
            "You might need to keyboard interrupt again because the script after the 'evolve_gravity' call might still be running."
            "\033[00m It's usually safe to disregard the ignored exception "
            "printed after the program exits.",
            skip_file_prefixes=('evolution',)
        )
        # Assuming no need to stop ph4 because it would err, 
        # saying the code is already handling a message.
        # KeyboardInterrupt is potentially caught upstream as well?
        # But not for a bridge! Bridge needs to be stopped
        return particle_set_list

    # TODO the finally statement below didn't work. got `Exception when
    # calling function 'cleanup_code', of code 'ph4Interface', exception was
    # 'You've tried to send a message to a code that is already handling a
    # message, this is not correct'` again. Stopped in main.py.
    # finally:
    #     gravity.stop() if isinstance(gravity, Bridge) else None

    if not nonstop:
        gravity.stop()
    return particle_set_list


def evolve_with_stopping_condition(
    gravity,
    particles: Particles,
    gravity_to_particles_channels: CHANNEL_OR_TUPLE_TYPE,
    particles_to_gravity_channels: CHANNEL_OR_TUPLE_TYPE,
    duration: ScalarQuantity,
    n_frames: int = 100,
    stopping_condition: StoppingCondition = None,
    save_dir: Path | str = '',
    code_dict: dict = None,
    explicit_sync: bool = False,
    nonstop: bool = False
) -> tuple[list[Particles], QTable]:
    """
    Evolve gravity for a certain duration, with `n_frames` diagnostic
    timesteps in between. Particle set at each diagnostic timesteps can
    optionally be saved.

    Upon KeyboardInterrupt, the function will warn and return the incomplete
    particle set list.
    
    Parameters
    ----------
    gravity : 
        The code
    particles : 
        The framework particle set.
    gravity_to_particles_channels : CHANNEL_OR_TUPLE_TYPE
        channels to update particle set with information from gravity
    particles_to_gravity_channels : CHANNEL_OR_TUPLE_TYPE
        channels to update gravity with information from the particle set
    duration : ScalarQuantity
        duration of evolution
    n_frames : int, default=100
        Number of frames
    save_dir : Path or str, optional
        Directory to save particle sets
    code_dict : dict, optional
        Dictionary of codes to save parameters from. Keys of the dictionary
        will be the keys in the saved filenames.
    explicitiy_sync : bool, default=False
        Whether to explicitly sync the codes
    nonstop : bool, default=False
        CAUTION! If True, workers are not stopped after finishing
    
    Returns
    -------
    particle_set_list : list[Particles]
        list of particle sets at each frame
    collision_table : QTable
        table of collided particles
    """
    if not isinstance(gravity_to_particles_channels, (tuple, list)):
        gravity_to_particles_channels = (gravity_to_particles_channels,)
    
    if particles_to_gravity_channels is not None:
        if not isinstance(particles_to_gravity_channels, (tuple, list)):
            particles_to_gravity_channels = (particles_to_gravity_channels,)
    
    if save_dir:
        save_dir = Path(save_dir)
        particle_set_dir = save_dir / 'particle_sets'
        particle_set_dir.mkdir(parents=True, exist_ok=True)
    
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
    max_len = len(str(int(timesteps[-1].value_in(filename_unit) + 1)))

    particle_set_list = []
    collision_table = QTable()
    
    try:
        for simulation_time in pbar(timesteps):
            # if explicit_sync:
            #     gravity.synchronize_model()

            gravity.evolve_model(simulation_time)
            for c in gravity_to_particles_channels: c.copy()

            collision_table = detect_infall(
                gravity,
                simulation_time,
                particles,
                stopping_condition,
                # channels_to_code=particles_to_gravity_channels,
                channels_to_framework=gravity_to_particles_channels,
                table=collision_table,
                save_dir=save_dir,
                metadata_conflicts='error'
            )
            if explicit_sync:
                gravity.synchronize_model()

            for c in particles_to_gravity_channels: c.copy()

            # Saving to file and to list
            this_particle_set = particles.savepoint(gravity.model_time)
            particle_set_list.append(this_particle_set)
            if save_dir:
                this_filename_time = gravity.model_time.value_in(filename_unit)
                this_filename_time = f'{this_filename_time:.0f}'.rjust(
                    max_len, '0'
                )
                this_filename_time += filename_unit_str
                filename = 'particles_' + this_filename_time
                write_set_to_file(
                    this_particle_set,
                    (particle_set_dir / filename).with_suffix('.amuse')
                )
            if code_dict:
                for key, code in code_dict.items():
                    stem_name = f'{key}_parameters'
                    code_params_dir = save_dir / stem_name
                    code_params_dir.mkdir(exist_ok=True)
                    with open(
                        code_params_dir / \
                            f'{stem_name}_{this_filename_time}.txt',
                        'w'
                    ) as f:
                        f.write(str(code.parameters))  # TODO also dump model time here

    except KeyboardInterrupt:
        print()
        safe_warn(
            "\033[93mIMPORTANT: WORKERS MIGHT STILL BE RUNNING! CALL `<your-solver>.stop()`.\033[00m "
            "'evolve_gravity_with_stopping_condition' is keyboard interrupted, "
            "returning incomplete particle set list and collision table. "
            "You might need to keyboard interrupt again because the script "
            "after the 'evolve_gravity_with_stopping_condition' call might still be running.",
            skip_file_prefixes=('evolution',)
        )
        return particle_set_list, collision_table

    if not nonstop:
        gravity.stop()
    return particle_set_list, collision_table


def evolve_with_stopping_condition_debug(
    gravity,
    particles: Particles,
    gravity_to_particles_channels: CHANNEL_OR_TUPLE_TYPE,
    particles_to_gravity_channels: CHANNEL_OR_TUPLE_TYPE,
    duration: ScalarQuantity,
    n_frames: int = 100,
    stopping_condition: StoppingCondition = None,
    save_dir: Path | str = '',
    nonstop: bool = False
) -> tuple[list[Particles], QTable]:
    """
    Evolve gravity for a certain duration, with `n_frames` diagnostic
    timesteps in between. Particle set at each diagnostic timesteps can
    optionally be saved.

    Upon KeyboardInterrupt, the function will warn and return the incomplete
    particle set list.
    
    Parameters
    ----------
    gravity : 
        The code
    particles : 
        The framework particle set.
    gravity_to_particles_channels : CHANNEL_OR_TUPLE_TYPE
        channels to update particle set with information from gravity
    particles_to_gravity_channels : CHANNEL_OR_TUPLE_TYPE
        channels to update gravity with information from the particle set
    duration : ScalarQuantity
        duration of evolution
    n_frames : int, default=100
        Number of frames
    save_dir : Path or str, optional
        Directory to save particle sets
    nonstop : bool, default=False
        CAUTION! If True, workers are not stopped after finishing
    
    Returns
    -------
    particle_set_list : list[Particles]
        list of particle sets at each frame
    collision_table : QTable
        table of collided particles
    """
    if not isinstance(gravity_to_particles_channels, (tuple, list)):
        gravity_to_particles_channels = (gravity_to_particles_channels,)
    
    if particles_to_gravity_channels is not None:
        if not isinstance(particles_to_gravity_channels, (tuple, list)):
            particles_to_gravity_channels = (particles_to_gravity_channels,)
    
    if save_dir:
        save_dir = Path(save_dir)
        particle_set_dir = save_dir / 'particle_sets'
        particle_set_dir.mkdir(parents=True, exist_ok=True)
    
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
    max_len = len(str(int(timesteps[-1].value_in(filename_unit) + 1)))

    particle_set_list = []
    collision_table = QTable()
    
    try:
        for simulation_time in pbar(timesteps):
            gravity.evolve_model(simulation_time)
            for c in gravity_to_particles_channels: c.copy()

            # collision_table = detect_infall(
            #     gravity,
            #     simulation_time,
            #     particles,
            #     stopping_condition,
            #     # channels_to_code=particles_to_gravity_channels,
            #     channels_to_framework=gravity_to_particles_channels,
            #     table=collision_table,
            #     save_dir=save_dir,
            #     metadata_conflicts='error'
            # )

            for c in particles_to_gravity_channels: c.copy()

            # Saving to file and to list
            this_particle_set = particles.savepoint(gravity.model_time)
            particle_set_list.append(this_particle_set)
            if save_dir:
                this_filename_time = gravity.model_time.value_in(filename_unit)
                filename = 'particles_'
                filename += f'{this_filename_time:.0f}'.rjust(max_len, '0')
                filename += f'{filename_unit_str}'
                write_set_to_file(
                    this_particle_set,
                    (particle_set_dir / filename).with_suffix('.amuse')
                )

    except KeyboardInterrupt:
        print()
        safe_warn(
            "\033[93mIMPORTANT: WORKERS MIGHT STILL BE RUNNING! CALL `<your-solver>.stop()`.\033[00m "
            "'evolve_gravity_with_stopping_condition' is keyboard interrupted, "
            "returning incomplete particle set list and collision table. "
            "You might need to keyboard interrupt again because the script "
            "after the 'evolve_gravity_with_stopping_condition' call might still be running.",
            skip_file_prefixes=('evolution',)
        )
        return particle_set_list, collision_table

    if not nonstop:
        gravity.stop()
    print(f'final model time: {gravity.model_time}')
    return particle_set_list, collision_table


# def to_table(debris, iapetus, iapetus_prefix: str = 'iapetus_'):
#     debris_table = to_astropy_table(debris)
#     iapetus_table = to_astropy_table(iapetus)
    
#     for colname in iapetus_table.colnames:
#         iapetus_table.rename_column(colname, iapetus_prefix + colname)
    
#     stakced_iapetus = vstack([iapetus_table] * len(debris_table))
    
#     return hstack((debris_table, stakced_iapetus))


# def get_colnames_dtypes(particle_set):
#     colnames = particle_set.get_attribute_names_defined_in_store()
#     dtypes = [float if isinstance(
#         particle_set.get_value_in_store(0, colname), ScalarQuantity
#     ) else str for colname in colnames]
#     # key uint64
#     # colnames.insert(0, 'key')
#     # dtypes.insert(0, np.uint64)
#     return colnames, dtypes
