"""
The single file you need to run to make all outputs.

Authors: Qiushi Chris Tian, Audrey Whitmer
Updated: 2026-11-30
"""

from pathlib import Path
import sys
import time

# import astropy
import numpy as np
import matplotlib

import amuse
from amuse.community.ph4 import Ph4
from amuse.support.exceptions import CodeException
from amuse.units import units

from evolution import evolve_gravity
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
    get_particle,
    print_cyan,
    print_green,
    spinner
)


SAVE_DIR = Path('output/')

N_DEBRIS = 3000
INCLINATION = 45
DURATION = 20/365 | units.yr
N_FRAMES = 20
SAVE_NAME = f'pp-bridge_{INCLINATION}deg_{DURATION.number}yr_{N_FRAMES}f'


if __name__ == '__main__':
    SAVE_DIR.mkdir(exist_ok=True)

    print(f'Python {sys.version}')
    print(
        f'AMUSE {amuse.__version__}, '
        # f'Astropy {astropy.__version__}, '
        f'Matplotlib {matplotlib.__version__}, Numpy {np.__version__}\n'
    )

    print_cyan(
        "Iapetus AMUSE Planetary Evolution and "
        "Terrestrial Uniqueness Simulation (IAPETUS)"
    )
    print('  by Ankita Dasgupta, Audrey Whitmer, and Qiushi Chris Tian')

    # print(
    #     "Note:\tIt's normal that the progress spinner will appear dead\n"
    #     '\tfor a few minutes. It is still running.'
    # )
    # print()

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
            inclination=np.deg2rad(INCLINATION)
        )
        add_particles_centered_on(system, 'iapetus', debris_disk)

    iapetus_index = get_index_from_name(system, 'iapetus')

    with spinner('Initializing solar system solver'):
        solar_solver, channels = make_solver_and_channel(
            Ph4, system[: iapetus_index],
            channel_name='solar', n_workers=24
        )

    with spinner('Initializing Iapetian system solver'):
        iapetian_solver = make_solver_and_channel(
            Ph4, system[iapetus_index :],
            channel_dict=channels, channel_name='iapetian', n_workers=24
        )

    with spinner('Initializing bridge'):
        bridged_gravity = make_bridge(solar_solver, iapetian_solver)

    print_green('\n----- Evolving -----')

    # start_time = time.perf_counter()
    particle_set_list = evolve_gravity(
        bridged_gravity,
        system,
        (channels['solar_to_particles'], channels['iapetian_to_particles']),
        (channels['particles_to_iapetian'], channels['particles_to_solar']),
        duration=DURATION,
        n_frames=N_FRAMES,
        detect_collision=False,
        save_dir=SAVE_DIR / SAVE_NAME
    )
    # print(
    #     f'Evolved ph4 in wall time: '
    #     f'{(time.perf_counter() - start_time) / 60:.1f} min'
    # )

    print_green('\n----- Visualization -----')

    # movie_save_path = SAVE_DIR / '0deg_3yr_500f.mp4'
    # animate_3d(
    #     particle_set_list,
    #     get_particle(system, 'iapetus').radius.value_in(units.km)
    # ).save(movie_save_path)
    # print(f'Movie saved to: {movie_save_path}')

    tripane_celluloid(
        particle_set_list,
        (SAVE_DIR / SAVE_NAME).with_suffix('.mp4'),
        # skip=10,
        fps=18
    )

    try:
        bridged_gravity.stop()
    except CodeException:
        print('AMUSE code threw an exception. Waiting for 5 seconds before retrying...')
        time.sleep(5)
        bridged_gravity.stop()
