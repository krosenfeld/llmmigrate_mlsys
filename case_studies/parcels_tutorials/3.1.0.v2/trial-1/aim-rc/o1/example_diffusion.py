
import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Create a set of test particles, placed at longitude = 0
    and latitude = 0.75, using double-precision for lon/lat.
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
    Kernel for Smagorinsky-type diffusion. Computes local velocity
    gradients using central differences, then computes an effective
    diffusivity and applies random displacement in both lat/lon directions.
    """
    dx = 0.01

    # Evaluate vector field at +/- dx around (lon, lat)
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Fetch cell area from additional field, then convert from deg^2 to m^2.
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # simple approximate conversion for deg -> m
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(math.radians(particle.lat))
    A = A / sq_deg_to_sq_m

    # Effective Smagorinsky diffusivity
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk step in lat/lon
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel to delete a particle if it goes out of domain or hits an error.
    """
    particle.delete()


def smagdiff_example():
    """
    Example showing how to combine an advection kernel with a Smagorinsky
    diffusion kernel (smagdiff). Particles are released every 12 hours
    from a single point, and advected/diffused for 5 days.
    """
    # Download and load GlobCurrent data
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

    # Create and add a cell_areas field and a constant Smagorinsky coefficient
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Create a ParticleSet with repeated releases at a single location
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=29,
        lat=-33,
        repeatdt=timedelta(hours=12),
    )

    # Define the multi-kernel for advection + Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Basic demonstration of different diffusion kernels in Parcels:
    AdvectionDiffusionM1 and AdvectionDiffusionEM. Diffusivity is
    set in a non-uniform profile in the lat direction, plus a
    constant baseline zonal diffusivity.
    """
    # Average diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Total domain size
    L = 1.0
    # Number of vertical grid points
    Ny = 103

    # Construct non-uniform meridional diffusivity profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)
    for i, val in enumerate(y_K):
        if val < L / 2:
            beta[i] = val * (L - 2 * val) ** (1.0 / alpha)
        else:
            beta[i] = (L - val) * (2 * val - L) ** (1.0 / alpha)

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * L ** (1 + 1.0 / alpha))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create Fields for a flat domain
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

    # Prepare ParticleSet for diffusion
    testParticles = get_test_particles(fieldset)
    dt = 0.001

    # 1) Run simulation with AdvectionDiffusionM1
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,
    )

    # 2) Run simulation with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        show_progress=True,
    )


def main():
    # Example 1: Basic diffusion with different kernels
    basic_diffusion_example()

    # Example 2: Combining a Smagorinsky diffusion kernel with advection
    smagdiff_example()


if __name__ == "__main__":
    main()
