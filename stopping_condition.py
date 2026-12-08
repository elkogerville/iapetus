"""
Stopping condition-related utility functions.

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

# %%
import logging
from pathlib import Path

import numpy as np
from astropy.table import hstack, vstack, QTable, Table

from amuse.community.interface.stopping_conditions import StoppingCondition
from amuse.community.ph4 import Ph4
from amuse.datamodel import Particle, Particles
from amuse.units import units
from amuse.units.quantities import ScalarQuantity

from deps import safe_warn
from initialization import (
    add_particles_centered_on,
    make_debris_disk,
    make_solver_and_channel,
    make_system_anki
)
from utils import CHANNEL_OR_TUPLE_TYPE, get_particle_in_set, to_astropy_table


__all__ = [
    'get_collider_matrix',
    'process_matrix',
    'detect_infall'
]

logger = logging.getLogger(__name__)


# %%
# TODO rename to get_stopping_matrix?
def get_collider_matrix(detector, particle_set, verbosity=0) -> np.ndarray:
    """generic. assumes detector.is_set() == True"""
    logger.debug(
        f'{repr(get_collider_matrix)}: '
        f'Called with detector={repr(detector)}, '
        f'particle_set={repr(particle_set)}'
    )

    collider_set_list = []
    for i in range(len(particle_set)):
        logger.debug(
            f'{repr(get_collider_matrix)}: '
            f'Calling detector for particle set i={i}'
        )
        collider_particles = detector.particles(i)
        if collider_particles.is_empty():
            logger.debug(
                f'{repr(get_collider_matrix)}: '
                f'Colliding particle set i={i} is empty. Exiting for-loop'
            )
            break
        collider_set_list.append(collider_particles)
    
    logger.debug(
        f'{repr(get_collider_matrix)}: '
        f'Length of `collider_set_list` is {len(collider_set_list)}'
    )
    
    collider_matrix = [[] for _ in collider_set_list]
    for i_set, collider_set in enumerate(collider_set_list):
        logger.log(
            15,
            f'{repr(get_collider_matrix)}: '
            f'Colliding particle set i={i_set} has {len(collider_set)} particle(s)'
        )
        for particle in collider_set:
            logger.info(
                f'{repr(get_collider_matrix)}: '
                f'Colliding particle is {particle.key}'
            )
            collider_matrix[i_set].append(get_particle_in_set(particle, particle_set))
    
    return np.array(collider_matrix)


# %%
def process_matrix(
    collider_matrix: np.ndarray,
    main_collider_name: str = 'iapetus',
    iapetus_prefix: str = 'iapetus_',
    verbosity: int = 0
) -> tuple[QTable, Particles]:
    logger.log(
        15,
        f'{repr(process_matrix)}: '
        f'Shape of collider matrix is {collider_matrix.shape}'
    )

    stacked_tables = []
    collided_debris = Particles()

    # "Group" is another word for pair in case it's a 3-way (or more) collision
    # This should loop N times, where N is the number of collisions caught in a single stop
    for i_group in range(collider_matrix.shape[1]):
        iapetus_table = None  # TODO replace Iapetus with main collider in this function
        debris_tables = []

        # If collisions are in pairs, this should loop twice
        for i_particle, particle in enumerate(collider_matrix[:, i_group]):
            logger.debug(
                f'{repr(process_matrix)}: '
                f'Working on particle i_particle={i_particle} in group i={i_group}'
            )

            if particle.name == main_collider_name:
                logger.log(
                    15,
                    f'{repr(process_matrix)}: '
                    f'Found main collider, key is {particle.key}'
                )

                if iapetus_table is not None:
                    raise ValueError('A second main collider is found. What is going on?')

                # TODO switch to to_astropy_row
                iapetus_particle_set = Particles()
                iapetus_particle_set.add_particle(particle)
                iapetus_table = to_astropy_table(iapetus_particle_set)
                for colname in iapetus_table.colnames:
                    iapetus_table.rename_column(colname, iapetus_prefix + colname)

            else:
                logger.log(
                    15,
                    f'{repr(process_matrix)}: '
                    f'Found secondary collider, key is {particle.key}'
                )
                collided_debris.add_particle(particle)

                # TODO switch to to_astropy_row
                debris_particle_set = Particles()
                debris_particle_set.add_particle(particle)
                debris_table = to_astropy_table(debris_particle_set)
                debris_tables.append(debris_table)

        # Skip collisions that don't involve Iapetus
        if iapetus_table is None: continue

        stacked_tables.append(
            hstack([
                vstack(debris_tables, 'exact', 'error'),
                vstack([iapetus_table] * len(debris_tables), 'exact', 'error')
            ])
        )

    return vstack(stacked_tables, 'exact', 'error'), collided_debris


# %%
def detect_infall_old(
    evolvable,
    evolve_to: ScalarQuantity,
    particle_set: Particles,
    stopping_condition: StoppingCondition,  # TODO rename to detector?
    channels_to_code,
    channels_to_framework,
    table: Table = QTable(),
    save_dir: Path | str = '',
    metadata_conflicts: str = 'warn',
    verbosity: int = 0
) -> QTable:
    """
    Keep evolving, calling this function, until `stopping_condition` is set.
    If `stopping_condition` is set, save the particles, remove them from `particle_set`, 
    copy each `channel_to_code`, then call this function again to continue evolving.

    Parameters
    ----------
    evolvable : code
        Code
    evolve_to : ScalarQuantity
    particle_set : Particles
    stopping_condition : StoppingCondition
    channels_to_code : list[CodeChannel]
    channels_to_framework : list[FrameworkChannel]
    table : astropy.table.QTable, optional
        Table of collided particles.
    table_save_path : Path | str, optional
        CAUTION: OVERWRITES WITHOUT CHECKING. Path to save the table.
    metadata_conflicts : str, optional
        Metadata conflicts strategy.
    verbosity : int, optional
        Verbosity level.
    
    Returns
    -------
    table : astropy.table.QTable
        The table of collided particles.
    """
    logger.debug(
        f'{repr(detect_infall)}: '
        f'Called at model_time={evolvable.model_time}, evolve_to={evolve_to}'
    )
    
    if save_dir:
        save_dir = Path(save_dir)
        table_path = save_dir / 'infall_table.ecsv'
        matrix_dir = save_dir / 'collider_matrices'
        matrix_dir.mkdir(parents=True, exist_ok=True)

    if stopping_condition.is_set():
        logger.info(
            f'{repr(detect_infall)}: '
            f'Collision detected at model_time={evolvable.model_time}'
        )

        m = get_collider_matrix(stopping_condition, particle_set, verbosity=verbosity)
        if save_dir:
            filename = str(evolvable.model_time).replace(' ', '_') + '.npy'
            logger.debug(
                f'{repr(detect_infall)}: '
                f'Saving collider matrix to {matrix_dir / filename}'
            )
            np.save(matrix_dir / filename, m, allow_pickle=True)
        
        # TODO for now, skip illegal m
        if len(m.shape) != 2:
            logger.info(
                f'{repr(detect_infall)}: '
                f'Illegal collider matrix shape {m.shape}. Skipping.'
            )
            return table

            evolvable.evolve_model(evolve_to)
            for c in channels_to_framework: c.copy()
            table = detect_infall(
                evolvable=evolvable,
                evolve_to=evolve_to,
                particle_set=particle_set,
                stopping_condition=stopping_condition,
                channels_to_code=channels_to_code,
                channels_to_framework=channels_to_framework,
                table=table,
                save_dir=save_dir,
                metadata_conflicts=metadata_conflicts,
                verbosity=verbosity
            )

        t, collided_particles = process_matrix(m, verbosity=verbosity)

        t['model_time'] = evolvable.model_time.as_astropy_quantity()
        table = vstack([table, t], 'outer', metadata_conflicts)
        if save_dir:
            table.write(table_path, overwrite=True)

        logger.log(
            15,
            f'{repr(detect_infall)}: '
            f'Removing {len(collided_particles)} collided debris and copying channel'
        )
        
        evolvable.particles.remove_particles(collided_particles)
        particle_set.remove_particles(collided_particles)
        for c in channels_to_code: c.copy()

        logger.debug(
            f'{repr(detect_infall)}: '
            f'Length of framework particle set is {len(particle_set)}'
        )
        logger.debug(
            f'{repr(detect_infall)}: '
            f'Length of code particle set is {len(evolvable.particles)}'
        )
        logger.debug(
            f'{repr(detect_infall)}: '
            f'Length of infall table is {len(table)}'
        )

        # time.sleep(1)
        logger.debug(f'{repr(detect_infall)}: Evolving to {evolve_to}')

        evolvable.evolve_model(evolve_to)
        for c in channels_to_framework: c.copy()
        table = detect_infall(
            evolvable=evolvable,
            evolve_to=evolve_to,
            particle_set=particle_set,
            stopping_condition=stopping_condition,
            channels_to_code=channels_to_code,
            channels_to_framework=channels_to_framework,
            table=table,
            save_dir=save_dir,
            metadata_conflicts=metadata_conflicts,
            verbosity=verbosity
        )

    return table


# %%
def detect_infall(
    evolvable,
    evolve_to: ScalarQuantity,
    particle_set: Particles,
    stopping_condition: StoppingCondition,  # TODO rename to detector?
    # channels_to_code,
    channels_to_framework,
    table: Table,
    save_dir: Path | str = '',
    metadata_conflicts: str = 'warn',
    accretor_name: str = 'iapetus',
    accretor_prefix: str = 'iapetus_',
    evolvable_for_particles=None
) -> QTable:
    """
    While-loop version. Does not recurse.

    Parameters
    ----------
    evolvable : code
        Code
    evolve_to : ScalarQuantity
    particle_set : Particles
    stopping_condition : StoppingCondition
    <-- channels_to_code : CHANNEL_OR_TUPLE_TYPE -->
    channels_to_framework : CHANNEL_OR_TUPLE_TYPE
    table : astropy.table.Table
        Table of collided particles.
    save_dir : Path | str, default=''
        CAUTION: OVERWRITES WITHOUT CHECKING. Path to save the table.
    metadata_conflicts : str, default='warn'
        Metadata conflicts strategy.
    accretor_name : str, default='iapetus'
        Name of the central object.
    accretor_prefix : str, default='iapetus_'
        Prefix of the central object's name.
    
    Returns
    -------
    table : astropy.table.QTable
        The table of collided particles.
    """
    logger.debug(
        f'{detect_infall.__qualname__}: '
        f'Called at model_time={evolvable.model_time}, evolve_to={evolve_to}'
    )

    if not isinstance(channels_to_framework, (list, tuple)):
        channels_to_framework = (channels_to_framework,)
    # if not isinstance(channels_to_code, (list, tuple)):
    #     channels_to_code = (channels_to_code,)
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        table_path = save_dir / 'infall_table.ecsv'

    model_time = evolvable.model_time
    while True:
        if stopping_condition.is_set():
            logger.info(
                f'{detect_infall.__qualname__}: '
                f'Collision detected at model_time={model_time}'
            )

            _has_warned_empty = False
            if len(stopping_condition.particles(0)) < 1:
                logger.warning(
                    f'{detect_infall.__qualname__}: Collision detection is '
                    'set but the collision particle set is empty; skipping'
                )
                safe_warn(
                    f'{detect_infall.__qualname__}: Collision detection is '
                    f'set at model_time={model_time} but the collision '
                    'particle set is empty.',
                    skip_file_prefixes=('stop')
                )
                _has_warned_empty = True

            accretor_table = None
            pebble_particle_set = Particles()

            # Loop over colliding pairs
            for i in range(len(stopping_condition.particles(0))):
                p0_in_framework = get_particle_in_set(
                    stopping_condition.particles(0)[i], particle_set
                )
                p1_in_framework = get_particle_in_set(
                    stopping_condition.particles(1)[i], particle_set
                )

                _has_found_accretor = False  # Is this necessary?

                # Loop over the two particles in the pair
                for p_in_framework in [p0_in_framework, p1_in_framework]:
                    p_name = p_in_framework.name

                    # If the particle is the accretor
                    if p_name.casefold() == accretor_name.casefold():
                        logger.log(
                            15,
                            f'{detect_infall.__qualname__}: Found accretor '
                            f"'{p_name}', key is {p_in_framework.key}"
                        )
                        if _has_found_accretor:
                            raise ValueError(
                                'A second accretor is found in a colliding '
                                'pair. What is going on?'
                            )
                        _has_found_accretor = True
                        if accretor_table is None:
                            accretor_particle_set = Particles()
                            accretor_particle_set.add_particle(p_in_framework)
                            accretor_table = to_astropy_table(
                                accretor_particle_set
                            )
                            for colname in accretor_table.colnames:
                                accretor_table.rename_column(
                                    colname, accretor_prefix + colname
                                )
                    
                    # If the particle is a pebble
                    else:
                        logger.log(
                            15,
                            f'{detect_infall.__qualname__}: Found pebble '
                            f"'{p_in_framework.name}', key is "
                            f'{p_in_framework.key}'
                        )
                        pebble_particle_set.add_particle(p_in_framework)

                # Skip collisions that do not involve the accretor
                if not _has_found_accretor: continue

            if accretor_table and pebble_particle_set:
                pebble_table = to_astropy_table(pebble_particle_set)
                t = hstack([pebble_table, vstack(
                    [accretor_table] * len(pebble_table),
                    'exact',
                    metadata_conflicts
                )])
                t['model_time'] = model_time.as_astropy_quantity()
                table = vstack([table, t], 'outer', metadata_conflicts)
                if save_dir:
                    table.write(table_path, overwrite=True)

                logger.log(
                    15,
                    f'{detect_infall.__qualname__}: Removing '
                    f'{len(pebble_particle_set)} collided pebbles'
                )
                if evolvable_for_particles:
                    evolvable_for_particles.particles.remove_particles(
                        pebble_particle_set
                    )
                else:
                    evolvable.particles.remove_particles(pebble_particle_set)
                particle_set.remove_particles(pebble_particle_set)
                # for c in channels_to_code: c.copy()

                logger.debug(
                    f'{detect_infall.__qualname__}: Length of framework '
                    f'particle set is {len(particle_set)}'
                )
                logger.debug(
                    f'{detect_infall.__qualname__}: Length of code particle '
                    f'set is {len(evolvable.particles)}'
                )
                logger.debug(
                    f'{detect_infall.__qualname__}: Length of infall table '
                    f'is {len(table)}'
                )

            elif not _has_warned_empty:
                logger.warning(
                    f'{detect_infall.__qualname__}: Collision detection is '
                    f'set at model_time={model_time}; the collision particle '
                    f'set has length {len(stopping_condition.particles(0))} '
                    f'and {len(stopping_condition.particles(0))} but no '
                    'particles were extracted or removed.'
                )
                safe_warn(
                    f'{detect_infall.__qualname__}: Collision detection is '
                    f'set at model_time={model_time}; the collision particle '
                    f'set has length {len(stopping_condition.particles(0))} '
                    f'and {len(stopping_condition.particles(0))} but no '
                    'particles were extracted or removed.',
                    skip_file_prefixes=('stop')
                )
                _has_warned_empty = True
        
        # Exit or keep going regardless of stopping_condition
        if model_time >= evolve_to:
            logger.debug(
                f'{detect_infall.__qualname__}: model time reached '
                f'evolved_to, {model_time} >= {evolve_to}; breaking loop'
            )
            break
        logger.debug(f'{detect_infall.__qualname__}: Evolving to {evolve_to}')
        evolvable.evolve_model(evolve_to)
        for c in channels_to_framework: c.copy()
        new_model_time = evolvable.model_time
        if new_model_time == model_time:
            logger.log(
                15,
                f'{detect_infall.__qualname__}: Model time has not advanced; '
                f'model_time={new_model_time}, evolve_to={evolve_to}; '
                'breaking loop'
            )
            break
        model_time = new_model_time

    return table

# %%
if __name__ == '__main__':
    # %%
    logging.basicConfig(filename='output/stopping_condition_test/log.log', level=0)
    logger = logging.getLogger(__name__)

    # %%
    system = make_system_anki()
    add_particles_centered_on(system, 'iapetus', make_debris_disk(500, velocity_factor=0.93))
    system.remove_particles_from_store((0, 1))
    print(system, end='\n\n')

    # %%
    gravity, converter, channels = make_solver_and_channel(Ph4, system, channel_name='gravity', number_of_workers=2)
    collision_detection = gravity.stopping_conditions.collision_detection
    collision_detection.enable()
    # collision_detection.is_set()

    # %%
    EVOLVE_TO = 3 | units.yr

    gravity.evolve_model(EVOLVE_TO)
    channels['gravity_to_particles'].copy()

    try:
        global collision_table
        collision_table = detect_infall(
            gravity,
            EVOLVE_TO,
            system,
            collision_detection,
            # channels_to_code=(channels['particles_to_gravity'],),
            channels_to_framework=(channels['gravity_to_particles'],),
            table=QTable(),
            save_dir='output/stopping_condition_test',
            metadata_conflicts='error',
        )
    finally:
        print(gravity.model_time, gravity.model_time.in_(units.day))
        # gravity.stop()
    print(collision_table)
