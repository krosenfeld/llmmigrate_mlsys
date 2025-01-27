################################################################################
# Refactored code compatible with the modern Parcels library
################################################################################

import math
import numpy as np
import parcels
from datetime import timedelta
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Create and return a test ParticleSet with the following configuration:
    - 100 JITParticles
    - All particles initialized at longitude = 0, latitude = 0.75
    - Initial time = 0
    - Use double precision for lon, lat, depth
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
    Kernel for Smagorinsky diffusion method.

    :param particle: the particle instance
    :param fieldset: the parcels.FieldSet containing the field data
    :param time: the current integration time
    """
    dx = 0.01  # small distance for finite-difference gradient approximation

    # We retrieve local velocity at four offset points for local central differences:
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area, convert from deg^2 to m^2 if necessary
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert deg^2 to m^2 (roughly) for near-lat usage
    sq_deg_to_sq_m = (1852 * 60.0) ** 2.0 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Diagnostic Smagorinsky coefficient
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk increments
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel to delete a particle if it goes out of domain or hits an error.
    """
    particle.delete()


def smagdiff_example():
    """
    Example demonstration of Smagorinsky diffusion on GlobCurrent data,
    combining basic advection (RK4) with the 'smagdiff' diffusion kernel.
    """
    # Download and define GlobCurrent data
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

    # Compute cell_areas as a new Field
    x_grid = fieldset.U.grid.lon
    y_grid = fieldset.U.grid.lat
    cell_areas_field = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x_grid, lat=y_grid
    )
    fieldset.add_field(cell_areas_field)

    # Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Set up repeated particle release (one particle every 12 hours)
    lon_release = 29
    lat_release = -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # Build kernel chain: advection + smagdiff
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, with a 5-minute timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstrates simple Advection-Diffusion with a lat-dependent
    diffusivity profile and zero velocity.
    """
    # Define average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells
    Ny = 103

    # y-coordinates for K(y) formula
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)

    for yi, val in enumerate(y_K):
        if val < L / 2.0:
            beta[yi] = val * ((L - 2 * val) ** (1 / alpha))
        else:
            beta[yi] = (L - val) * ((2 * val - L) ** (1 / alpha))

    # Meridional diffusivity profile
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # Add boundary zeros
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat fieldset
    ydim = Ny
    data = {
        "U": np.zeros(ydim, dtype=np.float32),
        "V": np.zeros(ydim, dtype=np.float32),
        "Kh_zonal": K_bar * np.ones(ydim, dtype=np.float32),
        "Kh_meridional": Kh_meridional.astype(np.float32),
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )

    # A parameter for the resolution of random motion
    fieldset.add_constant("dres", 0.00005)

    # Initialize test particles
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # for reproducibility

    # Run AdvectionDiffusionM1
    dt_val_sec = 0.001
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_val_sec),
        verbose_progress=True,
    )

    # Re-run with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # reset for reproducibility
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_val_sec),
        verbose_progress=True,
    )


def main():
    """
    Main function to run the two example simulations:
     1. basic_diffusion_example
     2. smagdiff_example
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()