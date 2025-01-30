###############################################################################
# Refactored code compatible with the modern Parcels library,
# preserving the style, functionality, and structure of the original code.
###############################################################################

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Create a ParticleSet with 100 particles at lat=0.75, lon=0.0.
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
    Kernel implementing a Smagorinsky-type diffusion for 2D flows.
    """
    dx = 0.01

    # Accessing combined velocity field as a 2D vector (U, V)
    # Note: fieldset must define a vector field 'UV' via add_vector_field('UV', ('U','V'))
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    # Local velocity gradients (central difference)
    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area field from FieldSet
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]

    # Convert from degrees^2 to meters^2
    # using approximate conversion factor for latitude
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A /= sq_deg_to_sq_m

    # Compute local Smagorinsky diffusion coefficient
    strain_sq = dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2
    Kh = fieldset.Cs * A * math.sqrt(strain_sq)

    # Random walk increments
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    # Update the particle position
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel to delete particles that move out-of-bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example demonstrating how to add Smagorinsky-type diffusion
    to an existing GlobCurrent FieldSet.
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

    # Build the base FieldSet for GlobCurrent
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Combine fields into a 2D vector field called 'UV'
    fieldset.add_vector_field("UV", ("U", "V"))

    # Add a cell-area Field and a constant Smagorinsky parameter 'Cs'
    # Note: Replace "fieldset.U.grid.cell_areas()" if "fieldset.U.cell_areas()" is invalid
    cell_areas_data = fieldset.U.grid.cell_areas()
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_field = parcels.Field("cell_areas", data=cell_areas_data, lon=x, lat=y)
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)

    # Release new particles every 12 hours at (lon=29, lat=-33)
    lon_release, lat_release = 29, -33
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=timedelta(hours=12),
    )

    # Advection + Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, with a 5-minute timestep, deleting out-of-bounds particles
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example showing how to create a (1 x Ny) FieldSet with a variable
    meridional diffusion coefficient, then run an Advection-Diffusion test.
    """

    # Configure a simple 1D domain for diffusion
    K_bar = 0.5    # average diffusivity
    alpha = 1.0    # profile steepness
    L = 1.0        # domain length in 'y'
    Ny = 103       # number of grid cells in y-direction

    # Define y-grid points for constructing the meridional K profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * np.power(L - 2 * y_K[yi], 1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * np.power(2 * y_K[yi] - L, 1 / alpha)

    # Construct an example meridional K profile, with a small multiplier (0.1)
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * np.power(L, 1 + 1 / alpha))
        * beta
    )
    # Add zero values (padding) at domain extremities
    Kh_meridional = np.concatenate([np.array([0]), Kh_meridional, np.array([0])])

    # For a 1xNy FieldSet, define zero velocity and the K fields
    _, ydim = (1, Ny)
    field_data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    field_dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}

    # Create the FieldSet
    fieldset = parcels.FieldSet.from_data(
        data=field_data,
        dimensions=field_dims,
        mesh="flat",
        allow_time_extrapolation=True,
    )
    # Add a resolution constant
    fieldset.add_constant("dres", 0.00005)

    # Create Particles
    testParticles = get_test_particles(fieldset)

    # First run with AdvectionDiffusionM1
    dt = 0.001
    parcels.ParcelsRandom.seed(1636)  # for reproducibility
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Then run with AdvectionDiffusionEM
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
    Execute both the basic diffusion example and the Smagorinsky diffusion example.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()