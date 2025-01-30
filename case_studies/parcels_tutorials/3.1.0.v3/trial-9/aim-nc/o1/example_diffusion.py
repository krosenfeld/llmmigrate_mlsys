import math
import numpy as np
from datetime import timedelta

# For Parcels v3.x
import parcels
from parcels import rng as ParcelsRandom


def get_test_particles(fieldset):
    """
    Create a ParticleSet from a list of positions (here we simply
    create 100 particles at the same lon/lat/time with float64 precision).
    """
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


# Kernel for Smagorinsky diffusion
def smagdiff(particle, fieldset, time):
    dx = 0.01
    # gradients are computed by using a local central difference.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)

    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel to delete a particle if it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    # Acquire example dataset for demonstration
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    # Read velocity files from NetCDF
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

    # Add parameters needed for smagdiff kernel
    x = fieldset.U.lon
    y = fieldset.U.lat
    cell_areas = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),  # May require fieldset.U.grid.cell_areas() in some setups
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas)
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
    # Run for 5 days using combined advection + diffusion kernels
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y direction
    Ny = 103
    # y-coordinates used for setting diffusivity
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2.0:
            beta[yi] = y_K[yi] * ((L - 2 * y_K[yi]) ** (1 / alpha))
        else:
            beta[yi] = (L - y_K[yi]) * ((2 * y_K[yi] - L) ** (1 / alpha))

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + (1 / alpha))))
        * beta
    )
    # Pad with zeros as boundary conditions
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat fieldset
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

    # Example using AdvectionDiffusionM1
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,
    )

    # Example using AdvectionDiffusionEM
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,
    )


def main():
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
