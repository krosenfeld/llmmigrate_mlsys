#!/usr/bin/env python3

import math
import numpy as np
from datetime import timedelta

import parcels
# Use parcels.rng for random draws, as ParcelsRandom has changed in newer versions
from parcels.rng import rng as ParcelsRandom


def get_test_particles(fieldset):
    """Generate a ParticleSet of 100 particles at (lon=0, lat=0.75)."""
    return parcels.ParticleSet.from_list(
        fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        # Keep float64 precision if desired
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """Kernel implementing Smagorinsky diffusion."""
    dx = 0.01
    # gradients are computed by using a local central difference.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]

    # Convert from degree^2 to m^2 using approximate conversion.
    # lat in degrees => multiply by cos(lat*pi/180) to scale lon distances at that latitude
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Smagorinsky random step is a standard normal draw scaled by sqrt(2|dt|Kh)
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    # Update particle location
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Recovery kernel for out-of-bounds errors."""
    particle.delete()


def smagdiff_example():
    """Demonstration of Smagorinsky diffusion on GlobCurrent data."""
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

    # Create and add a field for computational cell areas
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y)
    fieldset.add_field(cell_areas)
    # Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Release particles at one location every 12 hours
    lon = 29
    lat = -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Create combined kernel from advection + diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run for 5 days
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """Demonstration of a basic diffusion profile with AdvectionDiffusion kernels."""
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # y-coordinates used for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    # Build a symmetrical K(y) profile
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * np.power(L - 2 * y_K[yi], 1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * np.power(2 * y_K[yi] - L, 1 / alpha)
    Kh_meridional = 0.1 * (2 * (1 + alpha) * (1 + 2 * alpha)) / (alpha**2 * L ** (1 + 1 / alpha)) * beta
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat fieldset with 1D lat dimension
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Create test particles and run two different integration schemes
    dt = 0.001
    testParticles = get_test_particles(fieldset)

    # Seed the random generator for reproducibility
    ParcelsRandom.seed(1636)

    # First run with AdvectionDiffusionM1 kernel
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Then run with AdvectionDiffusionEM kernel
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)

    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """Main function to run the basic_diffusion_example and smagdiff_example."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()