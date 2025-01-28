"""
Refactored code to maintain compatibility with the Parcels library,
preserving the same style, functionality, and structure as the original.
"""

import math
import numpy as np
from datetime import timedelta
import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Returns a ParticleSet of 100 particles placed at lon=0, lat=0.75, time=0.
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
    Kernel for Smagorinsky-type diffusion, using local velocity gradients
    based on a central difference scheme.

    This kernel calculates subgrid diffusivity Kh as:
       Kh = Cs * cell_area * sqrt( (dudx)^2 + 0.5*(dudy+dvdx)^2 + (dvdy)^2 )
    and then applies a random displacement in lat/lon proportional to sqrt(2*Kh*dt).
    """
    dx = 0.01

    # Evaluate local velocities on a small grid around the particle
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    # Compute velocity derivatives
    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve the local cell area, convert from square degrees to square meters
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Compute Smagorinsky diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk displacement
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )

    # Update particle location
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel that deletes a particle from the simulation.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates the use of a Smagorinsky-like diffusion kernel with
    GlobCurrent data. Particles are advected and diffused for five days.
    """
    # Download and load the example GlobCurrent data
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

    # Add the cell_areas field and constant for the Smagorinsky parameter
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

    # Combine Advection + Smagorinsky diffusion kernels
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute the kernel chain for 5 days
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstrates the usage of variable horizontal diffusion
    with two different diffusion kernels (M1 and EM).
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # Create a K(y) profile for the meridional diffusion coefficient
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
    # Add zeros at boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create the field data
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
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # First, use the AdvectionDiffusionM1 kernel
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Then, use the AdvectionDiffusionEM kernel
    dt = 0.001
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
    Main function that runs two demonstration examples:
      1) basic_diffusion_example()
      2) smagdiff_example()
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
