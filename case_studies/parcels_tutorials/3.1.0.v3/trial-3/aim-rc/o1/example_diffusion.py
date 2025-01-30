import math
import numpy as np
from datetime import timedelta

# Parcels imports
import parcels
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    AdvectionRK4,
    AdvectionDiffusionM1,
    AdvectionDiffusionEM,
    ErrorCode,
    rng as ParcelsRandom,      # "rng" can be aliased as ParcelsRandom
    download_example_dataset
)


def get_test_particles(fieldset):
    """
    Create and return a ParticleSet of 100 particles with a specific
    longitude, latitude, and time initialization.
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
    Kernel implementing the Smagorinsky diffusion method.
    """
    dx = 0.01

    # Sample velocities in x-direction at +/- dx
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]

    # Sample velocities in y-direction at +/- dx
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    # Compute local velocity gradients
    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Cell area (in degrees^2), then convert from degrees^2 to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute diffusivity from Smagorinsky formula
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )

    # Update particle position directly
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Simple recovery kernel to delete a particle if it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example function that sets up and runs a Smagorinsky diffusion test using
    GlobCurrent data, with a repeated particle release every 12 hours.
    """
    # Download (if needed) and load example dataset
    example_dataset_folder = download_example_dataset("GlobCurrent_example_data")
    # Filenames pointing to netCDF data
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Example of how to define cell areas if supported by underlying data:
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Set up a ParticleSet with repeated release
    lon = 29
    lat = -33
    repeatdt = timedelta(hours=12)
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Define combined kernel (Advection + Smagorinsky diffusion)
    kernels = pset.Kernel(AdvectionRK4) + pset.Kernel(smagdiff)

    # Run the combined kernel for 5 days
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function that sets up a simple 1D domain in y with a spatially
    varying diffusivity profile, then runs AdvectionDiffusionM1 and
    AdvectionDiffusionEM kernels.
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # y-coordinates used for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    # Construct a symmetrical diffusivity shape around L/2
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * ((L - 2 * y_K[yi]) ** (1 / alpha))
        else:
            beta[yi] = (L - y_K[yi]) * ((2 * y_K[yi] - L) ** (1 / alpha))

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # Pad with zeros at the ends
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat FieldSet
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)

    # Set resolution constant (used e.g. by M1 or EM kernels)
    fieldset.add_constant("dres", 0.00005)

    # Run with AdvectionDiffusionM1
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)  # for reproducibility
    testParticles.execute(
        AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Run again with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    testParticles.execute(
        AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()