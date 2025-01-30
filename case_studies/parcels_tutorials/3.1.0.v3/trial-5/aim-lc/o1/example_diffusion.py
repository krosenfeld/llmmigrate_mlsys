import math
import numpy as np
import parcels
from parcels import ParcelsRandom
from datetime import timedelta


def get_test_particles(fieldset):
    """
    Create a ParticleSet with 100 particles, all released at the same
    location (lon=0, lat=0.75).

    Returns:
        (ParticleSet): ParticleSet object with 100 test particles.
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
    Kernel implementing a Smagorinsky-like diffusion scheme, using local
    velocity gradients to calculate a variable diffusivity Kh.

    NOTE: The direct updates to particle.lon and particle.lat are replaced
    with increments to particle_dlon and particle_dlat to maintain compatibility
    with the updated Parcels Kernel loop.
    """
    dx = 0.01

    # Compute local velocity gradients using a small central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert fieldset.cell_areas into m^2 if needed
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Smagorinsky constant
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk increments based on variable diffusivity
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    # Instead of updating particle.lat/lon directly, accumulate on the Kernel loop variables
    particle_dlat += dlat
    particle_dlon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Simple recovery kernel that deletes a particle if it goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Example function that downloads a sample GlobCurrent dataset,
    sets up a FieldSet with cell_areas and a Smagorinsky constant,
    then releases a set of particles and executes an advective + diffusive run.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Prepare netCDF filenames and variable/dimension mappings
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Construct the fieldset
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Build a new Field for cell areas if needed
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)

    # Release particles at one location every 12 hours
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=29,   # single release location
        lat=-33,
        repeatdt=repeatdt,
    )

    # Build a combined kernel of Advection + Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run for 5 days, output if a particle goes out of range
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function showing how to create a simple 1D FieldSet with variable
    diffusivity profile, then run two different diffusion kernels (M1 and EM).
    """
    # Set parameters for the 1D profile
    K_bar = 0.5
    alpha = 1.0  # Profile steepness
    L = 1.0      # Basin scale
    Ny = 103     # number of grid cells in the y-direction

    # Define the y-coordinates for the K(y) profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)
    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * ((L - 2 * y_K[yi]) ** (1 / alpha))
        else:
            beta[yi] = (L - y_K[yi]) * ((2 * y_K[yi] - L) ** (1 / alpha))

    # Example K(y) profile
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # Pad with zeros at the boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a 'flat' 1D FieldSet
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

    # First, run with the AdvectionDiffusionM1 Kernel
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Next, run with the AdvectionDiffusionEM Kernel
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