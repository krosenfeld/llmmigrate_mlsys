#!/usr/bin/env python3

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4
# In Parcels >= 3.0, we can import the random number generator as below:
from parcels import rng as ParcelsRandom


def get_test_particles(fieldset):
    """
    Return a ParticleSet from lists of lon/lat/time, with double precision.
    """
    return ParticleSet.from_list(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,  # or dtype=np.float64
    )


# Kernel for Smagorinsky diffusion method;
# in Parcels >= 3.0, we must also include "dt" in the signature.
def smagdiff(particle, fieldset, time, dt):
    dx = 0.01

    # Gradients are computed using a local central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert cell area from degrees^2 to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Calculate eddy diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Apply 2D random walk with the Smagorinsky coefficient
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(dt) * Kh)

    particle.lat += dlat
    particle.lon += dlon


# Recovery kernel must also include dt in Parcels >= 3.0
def DeleteParticle(particle, fieldset, time, dt):
    particle.delete()


def smagdiff_example():
    example_dataset_folder = parcels.download_example_dataset(
        "GlobCurrent_example_data"
    )
    # Read velocity fields from netCDF files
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

    # Create a Field containing areas of computational cells
    # and add the Smagorinsky constant
    x = fieldset.U.lon
    y = fieldset.U.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles at one location every 12 hours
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

    # Combine standard advection with the smagdiff kernel
    kernels = pset.Kernel(AdvectionRK4) + pset.Kernel(smagdiff)

    # Run 5-day simulation, stepping 5 minutes, removing OOB particles
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    # Sample parameters
    K_bar = 0.5
    alpha = 1.0
    L = 1.0
    Ny = 103
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * np.power(L - 2 * y_K[yi], 1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * np.power(2 * y_K[yi] - L, 1 / alpha)

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * np.power(L, 1 + 1 / alpha))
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
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}

    fieldset = FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # Simulate with AdvectionDiffusionM1
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,  # updated parameter for progress display
    )

    # Then repeat with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,
    )


def main():
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()