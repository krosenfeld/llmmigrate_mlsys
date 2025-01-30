import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom, ErrorCode


def get_test_particles(fieldset):
    """
    Returns a ParticleSet with 100 particles, all starting at lon=0, lat=0.75, time=0.
    Demonstrates use of double-precision floats (lonlatdepth_dtype=np.float64).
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
    A kernel that applies Smagorinsky-like diffusion to each particle,
    based on local velocity gradients and an estimate of cell area.

    This example uses a local central difference in x and y
    (with a small 'dx' in degrees) to compute velocity gradients, and then
    sets a scale-dependent Kh that depends on these gradients.
    """
    dx = 0.01

    # Gradients are computed using local central differences:
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve local cell area. If you are on a spherical grid, you may need
    # additional logic to convert degrees^2 -> m^2, or rely on 1D/2D area arrays.
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]

    # Convert degrees^2 to m^2 (simple formula, ignoring more complex geodesy):
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute Smagorinsky-like horizontal diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Apply random diffusion increments
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    # Update particle positions
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel that deletes the particle if it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates downloading some GlobCurrent data, building a fieldset,
    adding a Smagorinsky diffusion parameter, and running a 5 day simulation
    with combined advection and diffusion kernels.
    """
    # Download and read velocity from example data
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

    # Obtain grid cell areas. If the built-in '.cell_areas()' is not available,
    # you can define your own or skip.
    # Example approach that uses the Field's underlying grid property:
    cell_areas_array = fieldset.U.grid.cell_areas()

    # Create a new Field for cell areas
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_field = parcels.Field(
        name="cell_areas", data=cell_areas_array, lon=x, lat=y
    )
    fieldset.add_field(cell_areas_field)

    # Add a Smagorinsky constant 'Cs'
    fieldset.add_constant("Cs", 0.1)

    # Release new particles every 12 hours at a single location:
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

    # Combine advection kernel with Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Advect 5 days with RK4 + smagdiff
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Builds a 1D lat-only test fieldset with a position-dependent
    diffusion coefficient. Runs two short simulations with different
    built-in advection-diffusion kernels.
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # y-coordinates used for constructing a profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * ((L - 2 * y_K[yi]) ** (1 / alpha))
        else:
            beta[yi] = (L - y_K[yi]) * ((2 * y_K[yi] - L) ** (1 / alpha))

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * np.power(L, 1 + 1 / alpha))
        * beta
    )
    # Add zeros at both ends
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
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    # Extra constant for resolution
    fieldset.add_constant("dres", 0.00005)

    # First scenario: using AdvectionDiffusionM1
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    # Random seed for reproducibility
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Second scenario: using AdvectionDiffusionEM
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
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()