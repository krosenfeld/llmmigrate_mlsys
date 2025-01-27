"""
Refactored code for Parcels Library examples:
"""

import math
import numpy as np
from datetime import timedelta
import parcels


def get_test_particles(fieldset):
    """
    Returns a ParticleSet of 100 particles for testing, with:
      - longitudes = 0
      - latitudes = 0.75
      - times = 0
    """
    return parcels.ParticleSet.from_list(
        fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel implementing Smagorinsky-type diffusion.

    Computes local velocity gradients by central differencing over
    a small dx around the particle location, then calculates
    diffusivity based on these gradients and a user-defined constant
    Cs. The resulting lat/lon increments are drawn from a normal
    distribution and scaled by √(2 κ dt).
    """
    dx = 0.01
    # Velocity on +dx
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    # Velocity on -dx
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    # Velocity on +dy
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    # Velocity on -dy
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert user-stored cell area from degrees^2 to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Local diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random steps
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    # Update particle location
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Delete any particle that leaves the domain or encounters an out-of-bounds error.
    """
    particle.delete()


def smagdiff_example():
    """
    Example showing how to combine Advection with a Smagorinsky-type
    diffusion kernel. It uses the GlobCurrent data from the Parcels
    example datasets, downloads them if needed, and releases new
    particles every 12 hours at a specific point.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    # Read velocity files from netcdf files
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

    # Construct a field of cell-areas, needed for the Smagorinsky kernel,
    # and add a Smagorinsky constant to the fieldset.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles from a single point every 12 hours
    lon = 29.0
    lat = -33.0
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Combine AdvectionRK4 and the Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run the simulation for 5 days with 5-minute time steps,
    # deleting any particles that exit the domain.
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Illustrates a 1D (lat) diffusion profile with a constant K in longitude
    and a variable K in the lat direction. Demonstrates the use of
    Parcels' built-in Advection+Diffusion kernels (M1 and EM).
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y_direction
    Ny = 103
    # y-coordinates used for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    # Placeholder for fraction term in K(y) formula
    beta = np.zeros(y_K.shape)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * (L - 2 * y_K[yi]) ** (1.0 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * (2 * y_K[yi] - L) ** (1.0 / alpha)

    # Construct the varying diffusivity in lat
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * L ** (1 + 1 / alpha))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a 1D fieldset in lat only (plus a dummy lon=1 cell)
    _, ydim = (1, Ny)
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
    fieldset.add_constant("dres", 0.00005)

    # Create test Particles
    dt = 0.001
    testParticles = get_test_particles(fieldset)

    # Run M1 kernel
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Run EM kernel
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Runs two examples:
      - basic_diffusion_example: 1D lat-only diffusion example
      - smagdiff_example: using Smagorinsky-type diffusion on GlobCurrent data
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()