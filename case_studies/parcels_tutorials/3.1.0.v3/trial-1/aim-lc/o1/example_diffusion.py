###############################################################################
# Refactored code for Parcels compatibility, maintaining the same style and structure
###############################################################################

import math
import numpy as np
import parcels
from datetime import timedelta
from parcels.tools import random as ParcelsRandom


def get_test_particles(fieldset):
    """Create and return a ParticleSet of 100 particles at a single (lon, lat) location."""
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """Example Kernel implementing a Smagorinsky-like diffusion term.

    Note: This kernel uses local velocity gradients (computed via central finite
    differences) to determine an approximate eddy diffusivity (Kh), which is
    then applied stochastically along lat/lon directions.
    """
    dx = 0.01

    # Sample velocities for gradient approximation around the particle.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve area from fieldset and convert to square meters.
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute local eddy diffusivity based on local velocity gradients.
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk step in lat/lon based on calculated diffusivity.
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    # Update particle location directly (note: this is an exception to
    # the recommended pattern of using particle_dlat/lon, but we keep
    # the original method for demonstration as requested).
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Delete any particle that goes out-of-bounds or triggers a recovery call."""
    particle.delete()


def smagdiff_example():
    """Example using GlobCurrent data and the smagdiff kernel to illustrate
    advection + diffusion with a Smagorinsky-like approach.
    """
    # Load GlobCurrent data
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {"U": f"{example_dataset_folder}/20*.nc", "V": f"{example_dataset_folder}/20*.nc"}
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Construct FieldSet
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Create a Field containing cell areas (if needed for Smagorinsky).
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)

    # Create ParticleSet at a single location, repeated every 12h
    lon, lat = 29, -33
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=timedelta(hours=12),
    )

    # Combine advection and diffusion kernels
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run simulation for 5 days, with 5-min internal time-steps
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """Example of 1D (lat-only) diffusion with an artificial K-profile,
    then run with AdvectionDiffusion kernels from Parcels.
    """
    # Basic parameters
    K_bar = 0.5  # average diffusivity
    alpha = 1.0  # profile steepness
    L = 1.0      # basin scale
    Ny = 103     # number of grid points in y-direction
    y_K = np.linspace(0.0, L, 101)
    beta = np.zeros(y_K.shape)

    # Build a symmetrical K(y) profile
    for i, val in enumerate(y_K):
        if val < L / 2:
            beta[i] = val * (L - 2 * val) ** (1 / alpha)
        else:
            beta[i] = (L - val) * (2 * val - L) ** (1 / alpha)

    # Example scaling on that K(y) distribution
    Kh_meridional = (
        0.1
        * (2.0 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0.0]), Kh_meridional, np.array([0.0])))

    # Construct a simple 1D fieldset in lat dimension
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}

    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # Create a set of 100 test particles
    dt = 0.001
    pset = get_test_particles(fieldset)

    # Run with the M1 diffusion kernel
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Run again with the EM diffusion kernel
    pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """Run the two examples: a basic 1D diffusion test and a Smagorinsky example."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()