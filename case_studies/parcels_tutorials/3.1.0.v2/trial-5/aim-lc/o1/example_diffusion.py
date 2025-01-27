"""
Refactored code for compatibility with current Parcels versions,
maintaining the same style, functionality, and structure as the original.
"""

import math
import numpy as np
import parcels
from datetime import timedelta


def get_test_particles(fieldset):
    """
    Creates and returns a ParticleSet with 100 particles, where all are initialized
    at longitude = 0 and latitude = 0.75, time = 0. This function uses 64-bit floats
    for lon/lat/depth.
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
    Kernel function implementing a Smagorinsky-like diffusion. It calculates
    gradients of the flow using finite differences, then computes a space-
    dependent diffusivity. It finally applies a random displacement in lat/lon
    based on that diffusivity.
    """
    dx = 0.01

    # Local central difference to compute velocity gradients
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert area in degrees^2 to m^2 (approx), taking into account lat
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Smagorinsky diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Apply random walk
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel that deletes a particle if it goes out-of-bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example function that sets up and runs a Smagorinsky-like diffusion
    on the GlobCurrent dataset, combined with RK4 advection.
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

    # Add a field for cell areas and a Smagorinsky constant
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release new particles at (lon=29, lat=-33) every 12 hours
    lon_release = 29.0
    lat_release = -33.0
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # Run advection + diffusion for 5 days (with 5-minute time steps)
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function that sets up and runs a basic 1D diffusion across
    a domain in the 'lat' direction (no 2D domain variation in 'lon').
    It demonstrates two different diffusion approaches (M1 and EM).
    """
    # Average diffusivity
    K_bar = 0.5
    # Steepness factor
    alpha = 1.0
    # Basin scale
    L = 1.0
    # y-coordinates for adjusting K(y)
    Ny = 103
    y_K = np.linspace(0.0, L, 101)

    beta = np.zeros_like(y_K)

    # Construct a symmetrical K profile across the domain
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2.0:
            beta[yi] = y_K[yi] * (L - 2.0 * y_K[yi]) ** (1.0 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * (2.0 * y_K[yi] - L) ** (1.0 / alpha)

    # Meridional K shape
    Kh_meridional = (
        0.1
        * (2.0 * (1.0 + alpha) * (1.0 + 2.0 * alpha))
        / (alpha**2 * (L ** (1.0 + 1.0 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate(([0.0], Kh_meridional, [0.0]))

    # Construct field data
    ydim = Ny
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim, dtype=np.float32),
        "Kh_meridional": Kh_meridional.astype(np.float32),
    }
    dims = {
        "lon": 1,
        "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32),
    }

    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # Set time step for Euler-Maruyama or Milstein integration
    dt_val = 0.001

    # First example: AdvectionDiffusionM1
    pset1 = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # reproducible random seed
    pset1.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_val),
        verbose_progress=True,
    )

    # Second example: AdvectionDiffusionEM
    pset2 = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # reproducible random seed
    pset2.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_val),
        verbose_progress=True,
    )


def main():
    """
    Main driver function to run:

    1) A 1D basic diffusion example with two diffusion kernels.
    2) A 2D Smagorinsky-like diffusion example on GlobCurrent data.

    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
