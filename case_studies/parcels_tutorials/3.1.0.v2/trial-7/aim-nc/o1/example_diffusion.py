###############################################################################
# Refactored code for Parcels v3.1.0
###############################################################################
import math
import numpy as np
import parcels
from datetime import timedelta
# In Parcels v3.x, the recommended approach for random number generation is
# to import Random (or rng) from parcels directly, rather than using ParcelsRandom.
from parcels import Random as ParcelsRandom


def get_test_particles(fieldset):
    """Create a ParticleSet of 100 particles."""
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """Kernel for Smagorinsky diffusion method."""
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

    # Compute local cell area in the particle's location
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Smagorinsky-based Kh
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk step
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """DeleteParticle recovery kernel."""
    particle.delete()


def smagdiff_example():
    """Example demonstrating advection + Smagorinsky diffusion with GlobCurrent data."""
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Read velocity files from NetCDF files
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

    # Compute cell-area field (2D). In Parcels v3.x, this is done via computeCellAreas()
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    area_array = fieldset.U.computeCellAreas()
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=area_array,
        lon=x,
        lat=y,
        mesh="spherical",
    )
    fieldset.add_field(cell_areas_field)

    # Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Release particles at one location every 12 hours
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

    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)
    # Modeling the particles moving for 5 days (Advection + Smagorinsky diffusion)
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """Example demonstrating basic 1D diffusion with two built-in diffusion kernels."""
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # Construct a meridional diffusivity profile
    y_K = np.linspace(0.0, L, 101)
    beta = np.zeros(y_K.shape)
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * np.power(L - 2 * y_K[yi], 1 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * np.power(2 * y_K[yi] - L, 1 / alpha)

    # Kh(y)
    Kh_meridional = 0.1 * (2 * (1 + alpha) * (1 + 2 * alpha)) / (
        alpha**2 * np.power(L, 1 + 1 / alpha)
    ) * beta
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Build a flat FieldSet
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # Simulate advection + diffusion using the M1 kernel
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,  # updated naming
    )

    # Simulate advection + diffusion using the EM kernel
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,  # updated naming
    )


def main():
    """Main entry point for the examples."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()