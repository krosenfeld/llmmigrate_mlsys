###############################################################################
# Refactored code for compatibility with the Parcels library.
# Maintains the same style, functionality, and structure as the original code.
###############################################################################

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Return a ParticleSet with 100 particles, all placed at longitude=0 and latitude=0.75.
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
    Kernel to perform Smagorinsky diffusion on a particle.

    Parameters
    ----------
    particle: parcels.JITParticle
        The individual particle object.
    fieldset: parcels.FieldSet
        The FieldSet that holds the flow and additional fields (e.g., Cs).
    time: float
        Current time of the simulation (in seconds).
    """
    dx = 0.01

    # Use central differencing to estimate local velocity gradients
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve the cell area and convert from degrees^2 to m^2
    A_deg2 = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A_m2 = A_deg2 / sq_deg_to_sq_m

    # Smagorinsky parameterization
    Kh = fieldset.Cs * A_m2 * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk in lat/lon space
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
    Recovery kernel to delete particles that go out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example function demonstrating the Smagorinsky diffusion method
    in combination with advection from GlobCurrent data.
    """
    # Download sample GlobCurrent data
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # File paths for eastward and northward velocities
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
    fieldset = parcels.FieldSet.from_netcdf(
        filenames, variables, dimensions
    )

    # Compute a cell-areas field and add it to the fieldset
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),  # Some flows provide .cell_areas()
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas)

    # Add Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Create a ParticleSet, releasing a single particle every 12 hours
    lon, lat = 29, -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Combine Smagorinsky diffusion kernel with the classic RK4 Advection kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, with a 5-minute timestep
    # Delete particles that go out of domain
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function demonstrating diffusion in a 1D domain
    (with constant and variable diffusivity), using the M1 and EM
    methods from the Parcels library.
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

    # Compute the variable part of K(y)
    beta = np.zeros_like(y_K)
    for i, val in enumerate(y_K):
        if val < L / 2.0:
            beta[i] = val * pow(L - 2.0 * val, 1.0 / alpha)
        else:
            beta[i] = (L - val) * pow(2.0 * val - L, 1.0 / alpha)
    Kh_meridional = 0.1 * (
        (2 * (1 + alpha) * (1 + 2 * alpha)) / (alpha**2 * L ** (1 + 1 / alpha))
    ) * beta

    # Enforce zero-diffusion boundary conditions
    Kh_meridional = np.concatenate(
        (np.array([0]), Kh_meridional, np.array([0]))
    )

    # We have 1 grid cell in x-direction and Ny cells in y-direction
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {
        "lon": 1,
        "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32),
    }

    # Create a flat FieldSet with no time dimension
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # Define time step
    dt = 0.001

    # First run using AdvectionDiffusionM1
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # for reproducibility
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Then run again using AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # for reproducibility
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Main function to run examples:
      1) A basic 1D diffusion example
      2) Advection + Smagorinsky diffusion example on GlobCurrent data
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()