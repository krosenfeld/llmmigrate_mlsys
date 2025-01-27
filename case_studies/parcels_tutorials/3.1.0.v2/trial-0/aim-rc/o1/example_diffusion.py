###############################################################################
# Refactored code, maintaining the same style, functionality, and structure. #
###############################################################################

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import Field, FieldSet, ParticleSet, JITParticle, ErrorCode, ParcelsRandom


def get_test_particles(fieldset):
    """
    Return a ParticleSet of 100 particles, all placed along latitude = 0.75
    at longitude = 0, and time = 0. Use float64 for lon/lat/depth.
    """
    return ParticleSet.from_list(
        fieldset,
        pclass=JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel for Smagorinsky diffusion method, combining local velocity gradients
    with a user-defined mixing length to compute a variable diffusivity. 
    """
    dx = 0.01

    # Gradients are computed by using a local central difference.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area in degrees squared, then convert to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A_m2 = A / sq_deg_to_sq_m

    # Compute local diffusivity
    # Cs is a dimensionless Smagorinsky constant
    Kh = fieldset.Cs * A_m2 * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Deterministic random increments in lat/lon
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
    Recovery kernel for out-of-bounds or other errors:
    Delete the particle from the simulation.
    """
    particle.delete()


def smagdiff_example():
    """
    Example that demonstrates Smagorinsky diffusion combined with
    an advection (AdvectionRK4) kernel on GlobCurrent data.
    """
    # Download example data if not present locally
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Construct the filenames, variables, and dimensions for GlobCurrent data
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Create the FieldSet from netCDF
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Add an extra field with cell areas, computed here from the velocity field
    cell_areas = Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),  # A convenience function that some older Parcels versions provided
        lon=fieldset.U.lon,
        lat=fieldset.U.lat,
    )
    fieldset.add_field(cell_areas)

    # Add a Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Release particles at (lon=29, lat=-33), repeating every 12 hours
    lon_release, lat_release = 29, -33
    repeatdt = timedelta(hours=12)
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # The kernels: advection plus the Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute simulation for 5 days with a step of 5 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example for a 1D (lat) domain with user-defined diffusivity Kh(y).
    Demonstrates two diffusion kernels: AdvectionDiffusionM1 and AdvectionDiffusionEM.
    """

    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Domain scale
    L = 1.0
    # Number of grid cells in the y direction
    Ny = 103

    # y-coordinates for the user-defined diffusivity
    y_K = np.linspace(0.0, L, 101)
    beta = np.zeros(len(y_K))

    # Construct a symmetrical profile around L/2
    for yi, val in enumerate(y_K):
        if val < L / 2:
            beta[yi] = val * ((L - 2 * val) ** (1 / alpha))
        else:
            beta[yi] = (L - val) * (2 * val - L) ** (1 / alpha)

    # Extend the array with boundary points
    Kh_meridional = 0.1 * (2 * (1 + alpha) * (1 + 2 * alpha)) / (
        alpha**2 * (L ** (1 + 1 / alpha))
    ) * beta
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat, 1D domain for the example
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}
    fieldset = FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )

    # Add a small resolution scale for the diffusion (used in M1/EM)
    fieldset.add_constant("dres", 0.00005)

    # Create a new ParticleSet for each test run to compare results
    test_pset_M1 = get_test_particles(fieldset)
    test_pset_EM = get_test_particles(fieldset)

    # Use a small dt for stable diffusion
    dt = 0.001

    # Random seed for reproducibility
    ParcelsRandom.seed(1636)
    test_pset_M1.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        # 'verbose_progress' is legacy; can be set to 'print_progress=True' in more recent Parcels versions.
        verbose_progress=True,
    )

    # Re-initialize random seed for second run
    ParcelsRandom.seed(1636)
    test_pset_EM.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Main function to run the two examples:
     1. A basic diffusion setup in one dimension.
     2. A Smagorinsky-diffusion example using GlobCurrent data.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()