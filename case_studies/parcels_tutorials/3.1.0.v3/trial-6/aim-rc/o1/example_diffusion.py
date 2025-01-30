"""
Refactored version of the code snippet, ensuring compatibility with Parcels.
The overall functionality, style, and structure have been maintained.
"""

import math
import numpy as np
from datetime import timedelta

# Import Parcels and its random-number generator
import parcels
from parcels.tools import random as ParcelsRandom


def get_test_particles(fieldset):
    """
    Create and return a ParticleSet for testing purposes.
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
    Smagorinsky-like diffusion kernel. Adds random increments
    in particle longitude/latitude proportional to local shear.
    """
    dx = 0.01

    # Local central-difference gradients
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert from square degrees to square meters, correcting for Earth curvature
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random increments in lat/lon
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Simple recovery kernel to delete particles that go out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstration of Smagorinsky-like diffusion, combined with advection
    using data from the GlobCurrent example dataset.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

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

    # Create a parcels.Field for cell areas
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Create a ParticleSet releasing at one location every 12 hours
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

    # Combine advection with Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, with 5-minute time steps
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstration of a simpler diffusion process using an artificial
    one-dimensional (in latitude) FieldSet. Two different diffusion 
    integrators (M1 and EM) are shown.
    """
    # Constant-average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # Create array for y-coordinates
    y_K = np.linspace(0.0, 1.0, 101)

    # Setup the piecewise expression for Kh_meridional
    beta = np.zeros(y_K.shape)
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * ((L - 2 * y_K[yi]) ** (1 / alpha))
        else:
            beta[yi] = (L - y_K[yi]) * ((2 * y_K[yi] - L) ** (1 / alpha))

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat FieldSet
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {
        "lon": 1,
        "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32),
    }
    fieldset = parcels.FieldSet.from_data(
        data,
        dims,
        mesh="flat",
        allow_time_extrapolation=True,
    )
    fieldset.add_constant("dres", 0.00005)

    # First run: AdvectionDiffusionM1
    dt_sim = 0.001
    test_particles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    test_particles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sim),
        verbose_progress=True,
    )

    # Second run: AdvectionDiffusionEM
    test_particles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    test_particles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sim),
        verbose_progress=True,
    )


def main():
    """Run the two example setups."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()