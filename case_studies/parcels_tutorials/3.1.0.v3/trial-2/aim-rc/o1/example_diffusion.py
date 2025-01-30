#!/usr/bin/env python3

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Utility function creating and returning a ParticleSet of 100 particles
    with doubles precision (float64). Particles are placed around (lon=0, lat=0.75).
    """
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100, dtype=np.float64),
        lat=np.full(100, 0.75, dtype=np.float64),
        time=np.zeros(100, dtype=np.float64),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel implementing Smagorinsky diffusion. This computes local velocity gradients
    by finite differences in the zonal and meridional directions (±dx),
    and uses them to compute a spatially varying diffusivity (Kh).
    """
    dx = 0.01

    # Gradients computed using local central differences
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Read precomputed grid-cell area from the fieldset and convert from degrees^2 to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute local diffusivity (Kh) from the velocity gradients
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk step in lat/lon
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2.0 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2.0 * abs(particle.dt) * Kh)

    # Update particle position
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel to delete particles that go out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example showing advection and diffusion using a Smagorinsky-like approach,
    with the GlobCurrent dataset as the base velocity field.
    """
    # Download and load the example dataset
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

    # Build and add the cell_areas field
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_area_data = fieldset.U.cell_areas()
    cell_areas = parcels.Field(
        name="cell_areas", data=cell_area_data, lon=x, lat=y
    )
    fieldset.add_field(cell_areas)

    # Add constant Smagorinsky coefficient
    fieldset.add_constant("Cs", 0.1)

    # Create a repeating ParticleSet release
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

    # Combine advection RK4 and our Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example for a basin with an along-latitude average diffusivity (K_bar)
    and a meridional-varying Kh_meridional. Demonstrates more basic Diffusion kernels.
    """
    # Setup parameters for the diffusivity profile
    K_bar = 0.5
    alpha = 1.0
    L = 1.0
    Ny = 103

    # Build the custom meridional profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)
    for i, y_val in enumerate(y_K):
        if y_val < L / 2.0:
            beta[i] = y_val * ((L - 2.0 * y_val) ** (1.0 / alpha))
        else:
            beta[i] = (L - y_val) * ((2.0 * y_val - L) ** (1.0 / alpha))

    Kh_meridional = 0.1 * ((2 * (1 + alpha) * (1 + 2 * alpha)) / (alpha**2 * (L ** (1 + 1 / alpha)))) * beta
    # Extend array at both ends with zeros
    Kh_meridional = np.concatenate(([0], Kh_meridional, [0]))

    # Create a simple (1D-by-lat) field
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dim_lon = 1
    dim_lat = np.linspace(-0.01, 1.01, ydim, dtype=np.float32)
    dims = {"lon": dim_lon, "lat": dim_lat}
    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Use M1 (Milstein) diffusion kernel
    dt_sim = 0.001
    pset_m1 = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)  # for reproducibility
    pset_m1.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sim),
        verbose_progress=True,
    )

    # Use EM (Euler-Maruyama) diffusion kernel
    pset_em = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    pset_em.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sim),
        verbose_progress=True,
    )


def main():
    """Main entry point, runs two diffusion examples in sequence."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()