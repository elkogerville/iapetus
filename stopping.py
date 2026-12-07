"""
Stopping condition-related utility functions.

Authors: Qiushi Chris Tian
Updated: 2026-12-07
"""

# %%
from pathlib import Path

import numpy as np
from astropy.table import hstack, vstack, QTable

from amuse.community.ph4 import Ph4
from amuse.datamodel import Particle, Particles
from amuse.units import units
from amuse.units.quantities import ScalarQuantity

from initialization import add_particles_centered_on, make_debris_disk, make_solver_and_channel, make_system_anki
from utils import get_particle_in_set, to_astropy_table


__all__ = [
    'get_collider_matrix',
    'process_matrix',
    'detect_infall'
]


# %%
# TODO rename to get_stopping_matrix?
def get_collider_matrix(detector, particle_set, verbosity=0) -> np.ndarray:
    """generic. assumes detector.is_set() == True"""
    if verbosity > 2:
        print(
            f'{repr(get_collider_matrix)}: '
            f'Called with detector={repr(detector)}, '
            f'particle_set={repr(particle_set)}'
        )

    collider_set_list = []
    for i in range(len(particle_set)):
        if verbosity > 2:
            print(
                f'{repr(get_collider_matrix)}: '
                f'Calling detector for particle set i={i}'
            )
        collider_particles = detector.particles(i)
        if collider_particles.is_empty():
            if verbosity > 2:
                print(
                    f'{repr(get_collider_matrix)}: '
                    f'Colliding particle set i={i} is empty. Exiting for-loop'
                )
            break
        collider_set_list.append(collider_particles)
    
    if verbosity > 2:
        print(
            f'{repr(get_collider_matrix)}: '
            f'Length of `collider_set_list` is {len(collider_set_list)}'
        )
    
    collider_matrix = [[] for _ in collider_set_list]
    for i_set, collider_set in enumerate(collider_set_list):
        if verbosity > 1:
            print(
                f'{repr(get_collider_matrix)}: '
                f'Colliding particle set i={i_set} has {len(collider_set)} particle(s)'
            )
        for particle in collider_set:
            if verbosity > 0:
                print(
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
    if verbosity > 1:
        print(
            f'{repr(process_matrix)}: '
            f'Shape of collider matrix is {collider_matrix.shape}'
        )
    
    if len(collider_matrix.shape) != 2:
        raise RuntimeError(collider_matrix.shape)

    stacked_tables = []
    collided_debris = Particles()

    # "Group" is another word for pair in case it's a 3-way (or more) collision
    # This should loop N times, where N is the number of collisions caught in a single stop
    for i_group in range(collider_matrix.shape[1]):
        iapetus_table = None  # TODO replace Iapetus with main collider in this function
        debris_tables = []

        # If collisions are in pairs, this should loop twice
        for i_particle, particle in enumerate(collider_matrix[:, i_group]):
            if verbosity > 2:
                print(
                    f'{repr(process_matrix)}: '
                    f'Working on particle i_particle={i_particle} in group i={i_group}'
                )

            if particle.name == main_collider_name:
                if verbosity > 1:
                    print(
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
                if verbosity > 1:
                    print(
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
def detect_infall(
    evolvable,
    evolve_to: ScalarQuantity,
    particle_set: Particles,
    stopping_condition: StoppingCondition,  # TODO rename to detector?
    channels_to_code,
    channels_to_framework,
    table: Table = QTable(),
    table_save_path: Path | str = '',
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
    if verbosity > 1:
        print(
            f'{repr(detect_infall)}: '
            f'Called at model_time={evolvable.model_time}, evolve_to={evolve_to}'
        )

    if stopping_condition.is_set():
        if verbosity > 0:
            print(
                f'{repr(detect_infall)}: '
                f'Collision detected at model_time={evolvable.model_time}'
            )

        m = get_collider_matrix(stopping_condition, particle_set, verbosity=verbosity)
        try:
            t, collided_particles = process_matrix(m, verbosity=verbosity)
        except RuntimeError as e:
            print()
            print(e)
            print('Continuing with recursion...', end='\n\n')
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
                table_save_path=table_save_path,
                metadata_conflicts=metadata_conflicts,
                verbosity=verbosity
            )

        t['model_time'] = evolvable.model_time.as_astropy_quantity()
        table = vstack([table, t], 'outer', metadata_conflicts)
        if table_save_path:
            table.write(table_save_path, overwrite=True)

        if verbosity > 1:
            print(f'{repr(detect_infall)}: Removing {len(collided_particles)} collided debris and copying channel')
        
        evolvable.particles.remove_particles(collided_particles)
        particle_set.remove_particles(collided_particles)
        for c in channels_to_code: c.copy()

        if verbosity > 2:
            print(f'{repr(detect_infall)}: Length of framework particle set is {len(particle_set)}')
            print(f'{repr(detect_infall)}: Length of code particle set is {len(evolvable.particles)}')
            print(f'{repr(detect_infall)}: Length of infall table is {len(table)}')

        if verbosity > 2:
            # time.sleep(1)
            print(f'{repr(detect_infall)}: Evolving to {evolve_to}')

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
            table_save_path=table_save_path,
            metadata_conflicts=metadata_conflicts,
            verbosity=verbosity
        )

    return table

# %%
if __name__ == '__main__':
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
            channels_to_code=(channels['particles_to_gravity'],),
            channels_to_framework=(channels['gravity_to_particles'],),
            metadata_conflicts='error',
            verbosity=1
        )
    finally:
        print(gravity.model_time, gravity.model_time.in_(units.day))
        # gravity.stop()
        print(collision_table)
