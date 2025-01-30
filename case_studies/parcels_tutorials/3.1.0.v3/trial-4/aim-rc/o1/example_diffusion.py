"""
Below is a refactored version of the provided code to ensure compatibility
with the Parcels library. The refactored code retains the original
functionality, style, and structure. Added imports include the `math`
module and the ParcelsRandom object from `parcels.tools.random`.
"""

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import FieldSet, ParticleSet, JITParticle, Field
from parcels import AdvectionRK4, AdvectionDiffusionM1, AdvectionDiffusionEM
from parcels import ErrorCode  # for the recovery dictionary
from parcels.tools.random import random as ParcelsRandom


def get_test_particles(fieldset):
    """
    Return a ParticleSet for testing, with 100 particles initially placed
    at longitude = 0 and latitude = 0.75. Time array is all zeros.
    """
    return ParticleSet.from_list(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


# Kernel for Smagorinsky diffusion method
def smagdiff(particle, fieldset, time):
    dx = 0.01

    # Gradients computed with local central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area, converting from degrees^2 to meters^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute local (Smagorinsky) diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    # Update particle position (using direct assignment is acceptable for ad-hoc approaches;
    # but be mindful of how Parcels handles kernel loops)
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel to delete a particle when it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    # Download some example GlobCurrent data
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
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Create a Field for cell areas, used in Smagorinsky. Here we assume
    # that .cell_areas() is a valid method returning 2D array areas.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = Field(name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y)
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles from one location, repeating each 12 hours
    lon = 29
    lat = -33
    repeatdt = timedelta(hours=12)
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Combine standard Advection with our Smagorinsky diffusion
    kernels = pset.Kernel(AdvectionRK4) + pset.Kernel(smagdiff)

    # Run simulation for 5 days, advecting + diffusing
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    # Construct a synthetic 1D scenario with y explicit, x=1 (dummy dimension)
    K_bar = 0.5  # Average diffusivity
    alpha = 1.0  # Profile steepness
    L = 1.0      # Basin scale
    Ny = 103     # Number of y-grid cells

    # y-coordinates for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)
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
    # Add boundary points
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
        "lon": 1,  # single point in x dimension
        "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32),
    }
    fieldset = FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Simulate particle advection/diffusion with the M1 scheme
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)  # for reproducibility
    testParticles.execute(
        AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Then execute the simulation with the Euler-Maruyama scheme
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    testParticles.execute(
        AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    # First the 1D synthetic diffusion example
    basic_diffusion_example()
    # Then the Smagorinsky diffusion example on GlobCurrent data
    smagdiff_example()


if __name__ == "__main__":
    main()