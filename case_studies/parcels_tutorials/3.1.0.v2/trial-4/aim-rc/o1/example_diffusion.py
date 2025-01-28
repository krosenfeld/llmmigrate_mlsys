import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Returns a ParticleSet of 100 particles placed horizontally at (lon=0, lat=0.75).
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
    Kernel for Smagorinsky diffusion.

    Computes local velocity gradients using central differences, estimates
    an effective diffusivity using the Smagorinsky parameterization, and
    applies random displacements in both lat and lon directions.
    """
    dx = 0.01

    # Local central-difference approximations
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area (in degrees^2) and convert to square meters
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A_m2 = A / sq_deg_to_sq_m

    # Smagorinsky constant times local velocity-gradient-based scale
    Kh = fieldset.Cs * A_m2 * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Stochastic displacements based on local Kh
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel to delete a Particle if it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates Smagorinsky diffusion for particles in a GlobCurrent example dataset.
    """
    # Download GlobCurrent files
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

    # Create the FieldSet
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Build a field for the cell areas (in deg^2), plus a constant for Smagorinsky coefficient
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    # Here we use the Field method 'cell_areas()' from the velocity field
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)  # Smagorinsky constant

    # Release a single particle with repeated release every 12 hours
    lon, lat = 29, -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Combine advection and Smagorinsky diffusion kernels
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run particles for 5 days
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstrates advection-diffusion in a 1D meridional domain with a designed
    K(y) profile. Particles are advected and diffused for a short runtime using
    the M1 and EM diffusion schemes.
    """
    # Mean diffusivity and domain parameters
    K_bar = 0.5
    alpha = 1.0  # Profile steepness
    L = 1.0      # Basin scale
    Ny = 103     # Grid resolution in y-direction
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    # Construct K(y) with a piecewise formula
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * (L - 2 * y_K[yi]) ** (1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * (2 * y_K[yi] - L) ** (1 / alpha)

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * L ** (1 + 1 / alpha))
        * beta
    )
    # Add zero-value boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat FieldSet: a single x-cell, with y in [ -0.01, 1.01 ]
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

    # A small resolution constant for the diffusion
    fieldset.add_constant("dres", 0.00005)

    # Run with the AdvectionDiffusionM1 kernel
    dt_val = 0.001
    test_particles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    test_particles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_val),
        verbose_progress=True,
    )

    # Then run with the AdvectionDiffusionEM kernel
    test_particles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    test_particles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_val),
        verbose_progress=True,
    )


def main():
    """
    Main function that calls two example setups:
    1. A basic 1D diffusion demonstration.
    2. A Smagorinsky diffusion demonstration over GlobCurrent data.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()