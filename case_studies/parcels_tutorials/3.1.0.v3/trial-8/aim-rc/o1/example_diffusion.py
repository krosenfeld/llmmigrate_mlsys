import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom, FieldSet, Field, ParticleSet, JITParticle, ErrorCode
from parcels import AdvectionRK4, AdvectionDiffusionM1, AdvectionDiffusionEM


def get_test_particles(fieldset):
    """
    Return a ParticleSet of 100 particles at lon=0 and lat=0.75, with time=0.
    Using 64-bit floats for location.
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
    Smagorinsky-type diffusion kernel.
    Computes local velocity gradients and uses them to compute a local diffusion coefficient.
    Then applies random steps in lon/lat accordingly.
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

    # Example approach to cell area. Assuming fieldset.cell_areas is defined
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]

    # Convert degrees^2 to m^2, with an approximate cos(latitude) factor for
    # the zonal dimension
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(math.radians(particle.lat))
    A = A / sq_deg_to_sq_m

    # Smagorinsky formula
    Kh = fieldset.Cs * A * math.sqrt(
        dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2
    )

    # Random walk steps in lat/lon
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    # Update the particle position
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Kernel to delete a particle if it goes out of bounds."""
    particle.delete()


def smagdiff_example():
    """
    Example function showing how to set up a FieldSet from the GlobCurrent dataset,
    add a custom field for Smagorinsky, and run a kernel that includes both Advection and Smagorinsky Diffusion.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Build fieldset from NetCDF files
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

    # Example approach: define a 'cell_areas' field. 
    # For demonstration, use the built-in grid method if available
    # or a placeholder if needed.
    # Replace with a custom approach if your version of Parcels does not have U.grid.cell_areas().
    try:
        area_data = fieldset.U.grid.cell_areas()
    except AttributeError:
        # If cell_areas() is not available, define a dummy approach (all ones)
        # or your own custom approach to define actual cell areas
        lon_vals = fieldset.U.grid.lon
        lat_vals = fieldset.U.grid.lat
        # Just use a shape-based approach for demonstration
        area_data = np.ones((lat_vals.size, lon_vals.size), dtype=np.float32)

    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = Field(name="cell_areas", data=area_data, lon=x, lat=y)
    fieldset.add_field(cell_areas)

    # Add Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Release particles at (lon, lat) = (29, -33) every 12 hours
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

    # Combine Advection + SmagDiff
    kernels = pset.Kernel(AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, with 5-minute timesteps,
    # Deleting particles that go out of bounds
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function showing how to build a flat 1D fieldset to test
    advection + diffusion with two different diffusion kernels.
    """
    # Average diffusivity
    K_bar = 0.5
    # Steepness in K(y) formula
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in y-direction
    Ny = 103

    # y-coordinates for the K(y) profile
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
        / (alpha**2 * L ** (1 + 1 / alpha))
        * beta
    )
    # Add zeros at the boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat fieldset in y only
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

    fieldset = FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Set up a time step
    dt = 0.001

    # Create a test ParticleSet
    testParticles = get_test_particles(fieldset)

    # For reproducibility
    ParcelsRandom.seed(1636)

    # Execute run with AdvectionDiffusionM1
    testParticles.execute(
        AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Execute run with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)

    testParticles.execute(
        AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """Runs two diffusion examples: a basic 1D test and a Smagorinsky-type example."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()