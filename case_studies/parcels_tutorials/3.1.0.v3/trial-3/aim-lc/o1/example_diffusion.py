"""
Refactored Parcels code to maintain compatibility with the modern Parcels
kernel-loop approach. The main change is to assign changes in longitude
and latitude using the local 'particle_dlon' and 'particle_dlat' variables,
rather than updating 'particle.lon' and 'particle.lat' directly inside a Kernel.
"""

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Create a ParticleSet of 100 particles, all initialized at lon=0, lat=0.75.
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
    Kernel implementing a Smagorinsky-like diffusion. It samples velocities
    at offset positions (±dx in lon or ±dx in lat) to compute velocity gradients,
    then calculates a local diffusivity Kh. The random walk step is assigned to
    'particle_dlon'/'particle_dlat' instead of 'particle.lon'/'particle.lat'.
    """
    dx = 0.01

    # Sample velocities at ±dx to approximate gradients
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)

    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert from degrees^2 to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute local Smagorinsky-type diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk step. Note the local increments are assigned to
    # particle_dlon and particle_dlat rather than particle.lon/lat.
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    particle_dlat += dlat
    particle_dlon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel that deletes a particle if it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example usage of smagdiff in combination with advective flow from
    the GlobCurrent example data. The diffusion is computed using a
    Smagorinsky-like approach, and out-of-bounds particles are deleted.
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
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Create and add the cell_areas field and a Smagorinsky constant Cs to fieldset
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

    # Particle release at (lon, lat) = (29, -33) every 12 hours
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

    # Combine AdvectionRK4 with the smagdiff kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Let the particles move for 5 days. If they go out of bounds, call DeleteParticle.
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstrates a simple Advection+Diffusion setup in a 1D domain in the y-direction.
    Uses built-in kernels AdvectionDiffusionM1 and AdvectionDiffusionEM for demonstration.
    """
    # A reference diffusivity factor
    K_bar = 0.5
    alpha = 1.0  # Profile steepness
    L = 1.0      # Basin scale
    Ny = 103     # Number of grid cells in y-direction

    # Construct meridional diffusivity profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * (L - 2 * y_K[yi]) ** (1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * (2 * y_K[yi] - L) ** (1 / alpha)
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat FieldSet with velocities=0, but with horizontally varying diffusivity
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

    # Short-time simulation with two built-in advection+diffusion kernels
    dt_seconds = 0.001
    run_time = 0.3  # seconds

    # First, run with AdvectionDiffusionM1
    test_particles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # For reproducibility
    test_particles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=run_time),
        dt=timedelta(seconds=dt_seconds),
        verbose_progress=True,
    )

    # Then, run with AdvectionDiffusionEM
    test_particles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # For reproducibility
    test_particles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=run_time),
        dt=timedelta(seconds=dt_seconds),
        verbose_progress=True,
    )


def main():
    # Run both examples
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()