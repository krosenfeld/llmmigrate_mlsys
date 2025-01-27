import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import JITParticle, ParticleSet, ParcelsRandom, ErrorCode


def get_test_particles(fieldset):
    """
    Create a ParticleSet of 100 particles, all starting at (lon=0, lat=0.75).
    """
    return ParticleSet.from_list(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel that implements a Smagorinsky-type diffusion,
    using local velocity gradients computed via central differences.
    """
    dx = 0.01

    # Gradients computed by local central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Get local cell area and convert from (deg x deg) to (m x m)
    A_2D = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A_2D /= sq_deg_to_sq_m

    # Compute local diffusion coefficient
    Kh = fieldset.Cs * A_2D * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random isotropic increments in lat/lon
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel that deletes a particle if it goes out-of-bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example function that demonstrates reading GlobCurrent data,
    adding a Smagorinsky diffusion term, and advecting for 5 days.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Files for eastward (U) and northward (V) currents
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Create FieldSet
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)
    fieldset.add_vector_field("UV", ("U", "V"))

    # Attach cell area and Smagorinsky constant 'Cs'
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y)
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles at one location every 12 hours
    lon_release = 29
    lat_release = -33
    repeatdt = timedelta(hours=12)

    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # Combine Advection + Smagorinsky kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run for 5 days, stepping 5 minutes each time
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example that sets up a 1D lat-range with variable diffusivity,
    initialises a set of test particles, and runs two different
    advection-diffusion kernels (M1 and EM).
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # y-coords for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)

    # Fill array 'beta' for piecewise definition
    for i, yv in enumerate(y_K):
        if yv < L / 2:
            beta[i] = yv * (L - 2 * yv) ** (1 / alpha)
        else:
            beta[i] = (L - yv) * (2 * yv - L) ** (1 / alpha)

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # Add zero values at the boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat FieldSet: only one lon cell, multiple lat cells
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}

    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)  # resolution scale

    # Simulation using M1 integrator
    dt = 0.001
    pset_m1 = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset_m1.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Simulation using EM integrator
    dt = 0.001
    pset_em = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset_em.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Runs two example functions:
      1) basic_diffusion_example: showcases variable diffusivity in 1D
      2) smagdiff_example: demonstrates a Smagorinsky-type diffusion over GlobCurrent data
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
