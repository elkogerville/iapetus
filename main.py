"""
The single file you need to run to make all outputs.

Authors: Qiushi Chris Tian, Audrey Whitmer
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

import logging
from pathlib import Path
import sys
import time

import astropy
import numpy as np
import matplotlib

import amuse
from amuse.community.huayno import Huayno
from amuse.community.ph4 import Ph4
from amuse.community.symple import Symple
# from amuse.ext.composition_methods import SPLIT_4TH_S_M4
from amuse.support.exceptions import CodeException
from amuse.units import units, constants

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
    get_orbit,
    handle_exist_mkdir,
    print_cyan,
    print_green,
    spinner
)


SAVE_DIR = Path('output/')
SOLVER_DICT = {'Ph4': Ph4, 'Symple': Symple, 'Huayno': Huayno}

SOLAR_SOLVER_NAME, IAPETIAN_SOLVER_NAME = 'Ph4', 'Symple'
N_DEBRIS = 500
INCLINATION = 135
DURATION = 200 | units.yr
N_FRAMES = 1000
N_WORKERS = None  # Only affects the Iapetian solver
INFALL_DETECTION = True
USE_BRIDGE = True
BRIDGE_TIMESTEP = 2 | units.day
BRIDGE_THREADING = None
BRIDGE_METHOD = None  # SPLIT_4TH_S_M4
IAPETIAN_TIMESTEP_FRACTION = None  # 50  # symple
IAPETIAN_TIMESTEP_PARAM = None  # 0.05  # ph4
TEST_PARTICLES = True
EXPLICIT_SYNC = False
GPU = False
GPU_ID = None  # -1
NONSTOP = True

bridge_timestep_str = \
    f'_bt{round(BRIDGE_TIMESTEP.number)}{BRIDGE_TIMESTEP.unit}' \
    if USE_BRIDGE else ''

SAVE_NAME = f'{'tstp' if TEST_PARTICLES else 'mass'}' \
    f'_{round(N_DEBRIS/1000)}k' \
    f'_{round(DURATION.number)}{DURATION.unit}' \
    f'_{round(INCLINATION)}deg' \
    f'_{N_FRAMES}f' \
    f'_nworker{N_WORKERS}' \
    + ('_infall-handled' if INFALL_DETECTION else '') \
    + (f'_{SOLAR_SOLVER_NAME}{IAPETIAN_SOLVER_NAME}' if USE_BRIDGE else f'_{IAPETIAN_SOLVER_NAME}') \
    + bridge_timestep_str \
    + (f'_bdgThr{BRIDGE_THREADING}' if BRIDGE_THREADING is not None else '') \
    + (f'_{BRIDGE_METHOD.__qualname__}' if BRIDGE_METHOD is not None else '') \
    + (f'_iap-tsf{IAPETIAN_TIMESTEP_FRACTION}' if IAPETIAN_TIMESTEP_FRACTION is not None else '') \
    + (f'_iap-tsp{str(IAPETIAN_TIMESTEP_PARAM).replace('.', 'p')}' if IAPETIAN_TIMESTEP_PARAM is not None else '') \
    + ('_explicit-sync' if EXPLICIT_SYNC else '') \
    + ('_gpu' if GPU else '')


if __name__ == '__main__':
    save_dir = handle_exist_mkdir(
        SAVE_DIR / SAVE_NAME,
        'Saving dir',
        remove_for_overwrite=True
    )

    logging.basicConfig(
        filename=save_dir / 'iapetus.log',
        format='%(asctime)s\t%(levelname)s\t%(name)s\t%(message)s',
        level=0
    )  # TODO split into amuse.log and iapetus.log
    logger = logging.getLogger(__name__)

    ver_info = f'Python {sys.version.split(' | ')[0]}, ' \
        f'AMUSE {amuse.__version__}, ' \
        f'Astropy {astropy.__version__}, ' \
        f'Matplotlib {matplotlib.__version__}, ' \
        f'Numpy {np.__version__}'

    print(ver_info, end='\n\n')
    for line in ver_info.splitlines(): logger.info(line)

    proj_title = "Iapetus AMUSE Planetary Evolution and " \
        "Terrestrial Uniqueness Simulation (IAPETUS)"
    authors = '  by Ankita Dasgupta, Audrey Whitmer, and Qiushi Chris Tian'
    print_cyan(proj_title)
    print(authors, end='\n\n')
    logger.info(proj_title)
    logger.info(authors)

    print_green('----- Simulation Parameters -----')

    simu_params = f'Number of debris particles: {N_DEBRIS}\n' \
        f'Debris disk inclination: {INCLINATION} degrees\n' \
        f'Simulation duration: {DURATION}\n' \
        f'Number of frames: {N_FRAMES}\n' \
        f'Debris infall handling: {INFALL_DETECTION}\n' \
        f'Solver(s): {(SOLAR_SOLVER_NAME + " and " if USE_BRIDGE else "")}{IAPETIAN_SOLVER_NAME}\n' \
        f'Bridge timestep: {BRIDGE_TIMESTEP}\n' \
        f'Bridge threading: {BRIDGE_THREADING}\n' \
        f'Bridge method: {BRIDGE_METHOD}\n' \
        f'Iapetian timestep (fraction of orbital period): {IAPETIAN_TIMESTEP_FRACTION}\n' \
        f'Iapetian timestep_parameter: {IAPETIAN_TIMESTEP_PARAM}\n' \
        f'Explicit sync: {EXPLICIT_SYNC}\n' \
        f'Test particles: {TEST_PARTICLES}\n' \
        f'GPU: {GPU}\n' \
        f'GPU ID: {GPU_ID}\n' \
        f'Saving to: {save_dir}\n' \
        f'Number of Iapetian solver workers: {N_WORKERS}\n'
    print(simu_params)
    for line in simu_params.splitlines(): logger.info(line)

    print_green('\n----- Initialization -----')

    rotate_x = np.deg2rad(INCLINATION)
    rotate_y = np.deg2rad(0)
    rotate_z = np.deg2rad(0)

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
            rotate_x = rotate_x,
            rotate_y = rotate_y,
            rotate_z = rotate_z,
            test_particles=TEST_PARTICLES
        )
        add_particles_centered_on(system, 'iapetus', debris_disk)

        iapetus_orbit_dict = get_orbit(system, 'iapetus')
        iapetus_orbital_period = (
            2 * np.pi * (
                iapetus_orbit_dict['semi_major_axis'] ** 3 / (
                    constants.G * (system[1].mass + system[2].mass)
                )
            ).sqrt()
        )
    
    if USE_BRIDGE:
        iapetus_index = get_index_from_name(system, 'iapetus')

        with spinner('Initializing solar system solver'):
            solar_solver, solar_converter, channels = make_solver_and_channel(
                SOLVER_DICT[SOLAR_SOLVER_NAME],
                system[: iapetus_index],
                channel_name='solar',
            )

        kwargs = {}
        if GPU:
            kwargs['mode'] = 'gpu'
        if N_WORKERS:
            kwargs['number_of_workers'] = N_WORKERS

        solver_params = {}
        if IAPETIAN_TIMESTEP_FRACTION is not None:
            solver_params['timestep'] = iapetus_orbital_period / IAPETIAN_TIMESTEP_FRACTION  # Symple
        if IAPETIAN_TIMESTEP_PARAM is not None:
            solver_params['timestep_parameter'] = IAPETIAN_TIMESTEP_PARAM

        with spinner('Initializing Iapetian system solver'):
            iapetian_solver, iapetian_converter = make_solver_and_channel(
                SOLVER_DICT[IAPETIAN_SOLVER_NAME],
                system[iapetus_index :],
                channel_dict=channels,
                channel_name='iapetian',
                params=solver_params,
                **kwargs
            )
            if GPU_ID is not None:
                iapetian_solver.parameters.gpu_id = GPU_ID
            if INFALL_DETECTION:
                detector = iapetian_solver.stopping_conditions.collision_detection
                detector.enable()

        bridge_kws = {}
        if BRIDGE_THREADING is not None:
            bridge_kws['use_threading'] = BRIDGE_THREADING
        if BRIDGE_METHOD is not None:
            bridge_kws['method'] = BRIDGE_METHOD
        bridged_gravity = make_bridge(
            solar_solver, iapetian_solver, BRIDGE_TIMESTEP, **bridge_kws
        )

    else:
        with spinner('Initializing (the only) solver'):
            solver, converter, channels = make_solver_and_channel(
                SOLVER_DICT[IAPETIAN_SOLVER_NAME],
                system,
                channel_name='gravity',
                params=solver_params,
                **({'mode': 'gpu'} if GPU else {})
            )
            if GPU_ID is not None:
                solver.parameters.gpu_id = GPU_ID
            if INFALL_DETECTION:
                detector = solver.stopping_conditions.collision_detection
                detector.enable()

    print_green('\n----- Evolving -----')

    print(f'Saving outputs to: {save_dir}')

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
                code_dict={'solar': solar_solver, 'iapetian': iapetian_solver},
                explicit_sync=EXPLICIT_SYNC,
                nonstop=NONSTOP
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
                nonstop=NONSTOP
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
                code_dict={'only': solver},
                explicit_sync=EXPLICIT_SYNC,
                nonstop=NONSTOP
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
                nonstop=NONSTOP
            )
    
    if INFALL_DETECTION:
        collision_table.meta['rotate_x'] = rotate_x * astropy.units.rad
        collision_table.meta['rotate_y'] = rotate_y * astropy.units.rad
        collision_table.meta['rotate_z'] = rotate_z * astropy.units.rad
        collision_table.meta['config_dict'] = dict(
            N_DEBRIS=N_DEBRIS,
            INCLINATION=INCLINATION,
            DURATION=DURATION.as_astropy_quantity() if DURATION is not None else DURATION,
            N_FRAMES=N_FRAMES,
            INFALL_DETECTION=INFALL_DETECTION,
            SOLAR_SOLVER_NAME=SOLAR_SOLVER_NAME,
            IAPETIAN_SOLVER_NAME=IAPETIAN_SOLVER_NAME,
            BRIDGE_TIMESTEP=BRIDGE_TIMESTEP.as_astropy_quantity() if BRIDGE_TIMESTEP is not None else BRIDGE_TIMESTEP,
            BRIDGE_THREADING=BRIDGE_THREADING,
            BRIDGE_METHOD=BRIDGE_METHOD,
            IAPETIAN_TIMESTEP_FRACTION=IAPETIAN_TIMESTEP_FRACTION,
            IAPETIAN_TIMESTEP_PARAM=IAPETIAN_TIMESTEP_PARAM,
            EXPLICIT_SYNC=EXPLICIT_SYNC,
            TEST_PARTICLES=TEST_PARTICLES,
            GPU=GPU,
            GPU_ID=GPU_ID,
            N_WORKERS=N_WORKERS,
        )
        collision_table.write(save_dir / 'infall_table.ecsv', overwrite=True)
        print(f'Infall table saved to: {save_dir / "infall_table.ecsv"}')
    
    logger.info('----- End of simulation reached -----')
    logger.info(f'Saving directory: {save_dir}')

    print_green('\n----- Visualization -----')

    # animate_3d(
    #     particle_set_list,
    #     get_particle_by_name(system, 'iapetus').radius.value_in(units.km)
    # ).save(movie_path)
    # print(f'Movie saved to: {movie_path}')

    tripane_celluloid(
        particle_set_list,
        save_dir / 'tripane.mp4',
        skip=max(1, N_FRAMES // 200),
        fps=18
    )
    print(f'Tripane animation saved to: {save_dir / "tripane.mp4"}')

    # try:
    #     bridged_gravity.stop()
    # except CodeException:
    #     print('AMUSE code threw an exception. Waiting for 5 seconds before retrying...')
    #     time.sleep(5)
    #     bridged_gravity.stop()

    logger.info('End of `main.py` reached')
    print_green('\nDone!')
