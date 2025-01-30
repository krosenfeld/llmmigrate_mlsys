"""
Refactored Parcels code, ensuring compatibility with the Parcels library while
maintaining the original structure and functionality.
"""

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Create a ParticleSet with 100 particles at longitude=0, latitude=0.75,
    and time=0. Positions and time are stored as float64.
    """
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    A Kernel for Smagorinsky diffusion. Uses a local central difference
    approach to compute velocity gradients and calculates the diffusion
    step in both longitude and latitude directions.
    """
    dx = 0.01

    # Gradients are computed by using a local central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)

    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Compute local cell area in m^2 (approximated from deg^2).
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Smagorinsky coefficient
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Brownian motion in lat/lon
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    # Update particle position
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Particle deletion Kernel to be used as a recovery behavior if a
    particle is identified to be out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example function showcasing how to set up a simulation with Smagorinsky
    diffusion using GlobCurrent data, releasing new particles every 12 hours.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Use GlobCurrent data files for velocity fields
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Create and add a Field of cell areas if the data files contain this method
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_data = fieldset.U.cell_areas()
    cell_areas_field = parcels.Field(name="cell_areas", data=cell_areas_data, lon=x, lat=y)
    fieldset.add_field(cell_areas_field)
    # Add a Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Release particles at a single location every 12 hours
    lon_release = 29
    lat_release = -33
    repeatdt = timedelta(hours=12)

    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # Combine advection with the smagdiff kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute the simulation (5 days) with 5-min timesteps
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function showing a basic diffusion setup in a 1D (y-direction)
    field, illustrating the difference between the AdvectionDiffusionM1 and
    AdvectionDiffusionEM kernels in Parcels.
    """
    K_bar = 0.5  # Average diffusivity
    alpha = 1.0  # Profile steepness
    L = 1.0      # Basin scale
    Ny = 103     # Number of grid cells in y-direction

    # y-coordinates for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * np.power(L - 2 * y_K[yi], 1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * np.power(2 * y_K[yi] - L, 1 / alpha)

    # Construct a meridional diffusivity array
    Kh_meridional = (
        0.1
        * (2.0 * (1.0 + alpha) * (1.0 + 2.0 * alpha))
        / (alpha**2 * np.power(L, 1.0 + 1.0 / alpha))
        * beta
    )
    # Add boundary points
    Kh_meridional = np.concatenate(([0], Kh_meridional, [0]))

    # Create a flat fieldset for 1xNy grid
    _, ydim = 1, Ny
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)  # resolution scaling for random walk

    # Create particles and run a simulation with the AdvectionDiffusionM1 kernel
    dt = 0.001
    pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # For reproducibility
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Repeat with the AdvectionDiffusionEM kernel
    pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Run the basic_diffusion_example and smagdiff_example in sequence.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()