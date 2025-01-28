##############################################################################
# Refactored code to maintain compatibility with the Parcels library.
# The overall structure, style, and functionality are kept the same.
##############################################################################

import math
import numpy as np
import parcels
from datetime import timedelta


def get_test_particles(fieldset):
    """
    Create and return a ParticleSet with latitudes at 0.75, longitudes at 0
    (100 particles in total), and float64 for lon/lat/depth.

    Parameters
    ----------
    fieldset: parcels.FieldSet
        The fieldset in which the particles will be advected.

    Returns
    -------
    pset: parcels.ParticleSet
        A particle set with 100 particles and JITParticle class.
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
    A kernel that implements a Smagorinsky-like diffusion, based on velocity gradients
    computed by finite-differencing in the local region around each particle.

    Parameters
    ----------
    particle: parcels.JITParticle
        A particle object to be updated.
    fieldset: parcels.FieldSet
        The fieldset that contains the relevant fields (U, V, cell_areas, Cs).
    time: float
        The current time of the simulation (in seconds).
    """
    # small spatial step for central differencing
    dx = 0.01

    # central differencing in x-direction
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]

    # central differencing in y-direction
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve the cell area from the fieldset
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert cell area from deg^2 to m^2, factoring in Earth geometry near lat
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(math.radians(particle.lat))
    A = A / sq_deg_to_sq_m

    # Compute local diffusivity using a Smagorinsky parameterization
    # Cs is a dimensionless Smagorinsky constant
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * ((dudy + dvdx) ** 2) + dvdy**2)

    # Random increments for lat/lon positions
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * math.fabs(particle.dt) * Kh
    )
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * math.fabs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel to delete a particle when it goes out of domain bounds or
    triggers a recovery error.
    """
    particle.delete()


def smagdiff_example():
    """
    An example demonstrating how to combine an advection kernel (AdvectionRK4)
    with a Smagorinsky gyro-viscosity diffusion model (smagdiff) in a GlobCurrent field.
    """
    # Download and load GlobCurrent example data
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

    # Manually build and add a Field of cell areas (mimicking area size in degrees -> m2)
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_data = fieldset.U.cell_areas()  # If available in new Parcels
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=cell_areas_data,
        lon=x,
        lat=y,
        mesh="spherical" if fieldset.U.grid.mesh == "spherical" else "flat",
    )
    fieldset.add_field(cell_areas_field)

    # Add a Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Release repeated particles at this location every 12 hours
    lon_release = 29
    lat_release = -33
    repeat_interval = timedelta(hours=12)

    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeat_interval,
    )

    # Combine AdvectionRK4 with smagdiff kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run the particle set with combined advection-diffusion
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    A simplified example that sets up a 1D diffusion problem
    with a variable meridional diffusivity, demonstrating two
    different diffusion kernels in Parcels: AdvectionDiffusionM1
    and AdvectionDiffusionEM.
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin size in dimensionless units
    L = 1.0
    # Resolution in y-direction
    Ny = 103

    # Linspace for building a variable K profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * ((L - 2 * y_K[yi]) ** (1.0 / alpha))
        else:
            beta[yi] = (L - y_K[yi]) * ((2 * y_K[yi] - L) ** (1.0 / alpha))

    # Construct a meridional K profile with boundary conditions
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + (1.0 / alpha))))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Build a data dictionary storing U=0, V=0, Kh_zonal=K_bar, Kh_meridional=variable
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}

    # Build the fieldset from data
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )

    # Add a resolution parameter for the diffusion kernels
    fieldset.add_constant("dres", 0.00005)

    # Kernel time step
    dt = 0.001

    # Create initial set of test particles
    pset = get_test_particles(fieldset)
    # Fixing random seed for consistent runs
    parcels.ParcelsRandom.seed(1636)

    # Run with AdvectionDiffusionM1
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Reset new particles and re-run with AdvectionDiffusionEM
    pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    A main function that runs two examples:
      1) A basic diffusion example in a 1D domain with variable diffusivity
      2) A 2D GlobCurrent-based Smagorinsky diffusion example
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
