"""
The single file you need to run to make all outputs.

Authors: Qiushi Chris Tian, Audrey Whitmer
Updated: 2026-12-07
"""

from pathlib import Path
import sys
import time

# import astropy
import numpy as np
import matplotlib

import amuse
# from amuse.community.huayno import Huayno
from amuse.community.ph4 import Ph4
from amuse.support.exceptions import CodeException
from amuse.units import units

from evolution import evolve_gravity, evolve_with_stopping_condition
from initialization import (
    add_particles_centered_on,
    make_bridge,
    make_debris_disk,
    make_solver_and_channel,
    make_system_anki
)
from plotting import tripane_celluloid, tripane_frame
from utils import (
    get_index_from_name,
    handle_exist_mkdir,
    print_cyan,
    print_green,
    spinner
)


SAVE_DIR = Path('output/')

N_DEBRIS = 2000
INCLINATION = 45
DURATION = 50 | units.yr
N_FRAMES = 200
N_WORKERS = 16  # Only affects the Iapetian solver
INFALL_DETECTION = True
USE_BRIDGE = True
BRIDGE_TIMESTEP = 2 | units.day
TEST_PARTICLES = True
GPU = False
GPU_ID = -1
VERBOSITY = 3

bridge_timestep_str = \
    f'_bt{round(BRIDGE_TIMESTEP.number)}{BRIDGE_TIMESTEP.unit}' \
    if USE_BRIDGE else ''

SAVE_NAME = f'{'tstp' if TEST_PARTICLES else 'mass'}' \
    f'_{round(N_DEBRIS/1000)}k' \
    f'_{round(DURATION.number)}{DURATION.unit}' \
    f'_{round(INCLINATION)}deg' \
    f'_{N_FRAMES}f' \
    + ('_infall-handled' if INFALL_DETECTION else '') \
    + ('_ph4ph4' if USE_BRIDGE else '_1ph4') \
    + bridge_timestep_str \
    + ('_gpu' if GPU else '') \
    + f'_{N_WORKERS}worker'


if __name__ == '__main__':
    print(
        f'Python {sys.version.split(' | ')[0]}, AMUSE {amuse.__version__}, '
        # f'Astropy {astropy.__version__}, '
        f'Matplotlib {matplotlib.__version__}, Numpy {np.__version__}',
        end='\n\n'
    )

    print_cyan(
        "Iapetus AMUSE Planetary Evolution and "
        "Terrestrial Uniqueness Simulation (IAPETUS)"
    )
    print('  by Ankita Dasgupta, Audrey Whitmer, and Qiushi Chris Tian', end='\n\n')

    print_green('----- Simulation Parameters -----')
    print(f'Number of Iapetian solver workers: {N_WORKERS}')
    print(f'Number of debris particles: {N_DEBRIS}')
    print(f'Debris disk inclination: {INCLINATION} degrees')
    print(f'Simulation duration: {DURATION}')
    print(f'Number of frames: {N_FRAMES}')
    print(f'Debris infall handling: {INFALL_DETECTION}')
    print(f'Bridge timestep: {BRIDGE_TIMESTEP}')
    if TEST_PARTICLES:
        print("Particles: test particles without mass")
    else:
        print("Particles: real particles with mass")
    print(f'Attempt to save to: {SAVE_DIR / SAVE_NAME}')
    print(f'Verbosity: {VERBOSITY}')

    print_green('\n----- Initialization -----')

    with spinner('Creating Iapetus system'):
        system = make_system_anki(
            sun_mass = 1 | units.MSun,
            saturn_mass = 5.683e26 | units.kg,
            iapetus_mass = 1.81e21 | units.kg,
            sun_saturn_distance = 9.5 | units.au,
            saturn_iapetus_distance = 3.56e6 | units.km
        )
        debris_disk = make_debris_disk(
            N_DEBRIS,
            inclination=np.deg2rad(INCLINATION),
            test_particles=TEST_PARTICLES
        )
        add_particles_centered_on(system, 'iapetus', debris_disk)
    
    if USE_BRIDGE:
        iapetus_index = get_index_from_name(system, 'iapetus')

        with spinner('Initializing solar system solver'):
            solar_solver, solar_converter, channels = make_solver_and_channel(
                Ph4,
                system[: iapetus_index],
                channel_name='solar',
            )

        kwargs = {}
        if GPU:
            kwargs['mode'] = 'gpu'
        if N_WORKERS:
            kwargs['number_of_workers'] = N_WORKERS
        with spinner('Initializing Iapetian system solver'):
            iapetian_solver, iapetian_converter = make_solver_and_channel(
                Ph4,
                system[iapetus_index :],
                channel_dict=channels,
                channel_name='iapetian',
                **kwargs
            )
            if GPU_ID is not None:
                iapetian_solver.parameters.gpu_id = GPU_ID
            if INFALL_DETECTION:
                detector = iapetian_solver.stopping_conditions.collision_detection
                detector.enable()
        
        print('solar solver parameters')
        print('-----------------------')
        print(solar_solver.parameters)
        print()
        print('iapetian solver parameters')
        print('--------------------------')
        print(iapetian_solver.parameters)

        bridged_gravity = make_bridge(solar_solver, iapetian_solver, BRIDGE_TIMESTEP)

    else:
        with spinner('Initializing (the only) solver'):
            solver, converter, channels = make_solver_and_channel(
                Ph4, system, channel_name='gravity',
                **({'mode': 'gpu'} if GPU else {})
            )
            # solver.parameters.timestep = BRIDGE_TIMESTEP
            if GPU_ID is not None:
                solver.parameters.gpu_id = GPU_ID
            if INFALL_DETECTION:
                detector = solver.stopping_conditions.collision_detection
                detector.enable()

        print()
        print('the only solver parameters')
        print('-----------------------')
        print(solver.parameters)

    print_green('\n----- Evolving -----')

    save_dir = handle_exist_mkdir(
        SAVE_DIR / SAVE_NAME,
        'particle set saving dir',
        remove_for_overwrite=True
    )
    print(f'Saving particle set files to: {save_dir}')

    if INFALL_DETECTION:
        table_path = handle_exist_mkdir(
            save_dir / 'collision_table.ecsv',
            'collision table saving path'
        )
        print(f'Saving collision table to: {table_path}')

    if USE_BRIDGE:
        if INFALL_DETECTION:
            particle_set_list, collision_table = evolve_with_stopping_condition(
                bridged_gravity,
                system,
                (channels['solar_to_particles'], channels['iapetian_to_particles']),
                (channels['particles_to_iapetian'], channels['particles_to_solar']),
                duration=DURATION,
                n_frames=N_FRAMES,
                stopping_condition=detector,
                save_dir=save_dir,
                collision_table_path=table_path,
                verbosity=VERBOSITY
            )
        else:
            particle_set_list = evolve_gravity(
                bridged_gravity,
                system,
                (channels['solar_to_particles'], channels['iapetian_to_particles']),
                [],
                duration=DURATION,
                n_frames=N_FRAMES,
                detect_collision=False,
                save_dir=save_dir,
                # nonstop=True  ### TODO dev
            )
    else:
        if INFALL_DETECTION:
            particle_set_list, collision_table = evolve_with_stopping_condition(
                solver,
                system,
                [channels['gravity_to_particles']],
                [channels['particles_to_gravity']],
                duration=DURATION,
                n_frames=N_FRAMES,
                stopping_condition=detector,
                save_dir=save_dir,
                collision_table_path=table_path,
                verbosity=VERBOSITY
            )
        else:
            particle_set_list = evolve_gravity(
                solver,
                system,
                [channels['gravity_to_particles']],
                [],
                duration=DURATION,
                n_frames=N_FRAMES,
                detect_collision=False,
                save_dir=save_dir,
                # nonstop=True  ### TODO dev
            )
    
    if INFALL_DETECTION:
        collision_table.write(table_path, overwrite=True)

    print_green('\n----- Visualization -----')

    movie_path = handle_exist_mkdir(
        save_dir / 'tripane.mp4',
        'movie saving path'
    )

    # animate_3d(
    #     particle_set_list,
    #     get_particle_by_name(system, 'iapetus').radius.value_in(units.km)
    # ).save(movie_path)
    # print(f'Movie saved to: {movie_path}')

    tripane_celluloid(
        particle_set_list,
        movie_path,
        fps=18
    )

    # try:
    #     bridged_gravity.stop()
    # except CodeException:
    #     print('AMUSE code threw an exception. Waiting for 5 seconds before retrying...')
    #     time.sleep(5)
    #     bridged_gravity.stop()
