"""
Refactored code to maintain compatibility with the modern Parcels library.
The structure, functionality, and style from the original code have been preserved.
"""

import math
import numpy as np
import parcels

from datetime import timedelta


def get_test_particles(fieldset):
    """
    Return a ParticleSet of 100 particles on a line in lat with 0.75, all at lon=0 and time=0.
    Uses double precision for the particle lon/lat/depth coordinates.
    """
    return parcels.ParticleSet.from_list(
        fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,  # Use double precision
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel implementing Smagorinsky diffusion:
    - Local velocity gradients in U,V are computed by finite differences
    - Kh is computed as Cs * cell_area * sqrt( (dU/dx)^2 + (0.5*(dU/dy + dV/dx))^2 + (dV/dy)^2 )
    - Particle positions are then updated randomly based on Kh
    """
    dx = 0.01
    # Evaluate velocity at delta +/- dx in direction of x
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]

    # Evaluate velocity at delta +/- dx in direction of y
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # cell area from the field (in deg^2) -> convert to m^2
    A_deg2 = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # convert from deg^2 to m^2, adjusting for latitude
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(math.radians(particle.lat))
    A_m2 = A_deg2 * sq_deg_to_sq_m

    # Smagorinsky formula for Kh
    Kh = fieldset.Cs * A_m2 * math.sqrt(
        dudx * dudx + 0.5 * (dudy + dvdx) * 0.5 * (dudy + dvdx) + dvdy * dvdy
    )

    # Add random motion
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel that deletes particles which go out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example of a GlobCurrent-based run with a Smagorinsky-diffusion kernel.
    """
    # Download and prepare sample GlobCurrent data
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

    # Construct a field for cell_areas and add a Smagorinsky constant Cs
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y)
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Releasing from a single location every 12 hours
    lon = 29
    lat = -33
    repeatdt = timedelta(hours=12)

    # Create ParticleSet
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Combine Advection + Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run for 5 days with 5 min timestep, with out-of-bounds recovery
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Two runs of a diffusion kernel on a 1D lat slice with a variable diffusivity profile.
    Demonstrates usage of different diffusion integrators (M1, EM).
    """
    # Average diffusivity
    K_bar = 0.5
    # Steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid points in the y-direction
    Ny = 103

    # Construct 1D array for lat and variable Kh_meridional
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    # Fill array for constructing meridional diffusivity
    for i, val in enumerate(y_K):
        if val < L / 2:
            beta[i] = val * (L - 2 * val) ** (1.0 / alpha)
        else:
            beta[i] = (L - val) * (2 * val - L) ** (1.0 / alpha)
    Kh_meridional = 0.1 * (2 * (1 + alpha) * (1 + 2 * alpha)) / (
        alpha**2 * (L ** (1 + 1 / alpha))
    ) * beta
    # Pad zeros at boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a 1D FieldSet (flat mesh)
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Create logic for the diffusion runs
    dt_secs = 0.001

    # First, with AdvectionDiffusionM1
    pset_m1 = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset_m1.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_secs),
        verbose_progress=True,
    )

    # Second, with AdvectionDiffusionEM
    pset_em = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset_em.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_secs),
        verbose_progress=True,
    )


def main():
    """
    Run the basic (1D lat-slice) diffusion example,
    followed by the GlobCurrent-based Smagorinsky diffusion example.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
