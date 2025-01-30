import math
import numpy as np
import parcels
from datetime import timedelta

# For stochastic kernel draws, use parcels' shared random generator
from parcels import rng as random


def get_test_particles(fieldset):
    """Generate a ParticleSet of 100 Particles for diffusion tests."""
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """Kernel for Smagorinsky diffusion. Demonstrates how to handle diffusion
    in velocity fields, including local gradient calculations."""
    dx = 0.01

    # Gradients computed using a local central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Local area (in square degrees, converted into approximate square meters)
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert area from deg^2 to m^2, roughly adjusting for latitude
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Smagorinsky coefficient (Cs * area * shear_strength)
    shear_str = math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)
    Kh = fieldset.Cs * A * shear_str

    # Use parcels' random generator for consistent diffusion draws
    # Update local shifts in lon/lat using particle_dlon/dlat
    dlat = random.normalvariate(0.0, 1.0) * math.sqrt(2 * math.fabs(particle.dt) * Kh)
    dlon = random.normalvariate(0.0, 1.0) * math.sqrt(2 * math.fabs(particle.dt) * Kh)

    # In new Parcels versions, use particle_dlon/particle_dlat for kernel logic
    particle_dlat += dlat
    particle_dlon += dlon


def DeleteParticle(particle, fieldset, time):
    """Recovery kernel to delete particles that move out of domain."""
    particle.delete()


def smagdiff_example():
    """Example of adding Smagorinsky diffusion to GlobCurrent data."""
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {"U": f"{example_dataset_folder}/20*.nc", "V": f"{example_dataset_folder}/20*.nc"}
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)
    # Construct an auxiliary field that represents cell areas, then add a Smagorinsky constant
    x = fieldset.U.lon
    y = fieldset.U.lat
    cell_areas = parcels.Field(name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y)
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles from a single location repeatedly, every 12 hours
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

    # Combine standard Advection with the Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """Example of advection-diffusion using two different diffusion kernels (M1, EM)."""
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y_direction
    Ny = 103
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    # Construct a meridional distribution of diffusivity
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
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat FieldSet with an artificial meridional K-profile
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Run with the M1 kernel
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Run with the EM kernel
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