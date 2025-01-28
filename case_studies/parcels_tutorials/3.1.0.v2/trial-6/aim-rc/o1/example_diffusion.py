import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import (
    FieldSet,
    Field,
    ParticleSet,
    JITParticle,
    ParcelsRandom,
    ErrorCode,
    AdvectionRK4,
    AdvectionDiffusionM1,
    AdvectionDiffusionEM,
)


def get_test_particles(fieldset):
    """Return a ParticleSet for testing diffusion kernels."""
    return ParticleSet.from_list(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """Kernel for Smagorinsky diffusion method."""
    dx = 0.01
    # Gradients are computed using a local central difference in each coordinate.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve area and apply geographic correction for degrees → meters
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert from deg^2 to m^2 using approximate formula
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Calculate Smagorinsky coefficient
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random steps based on the diffusion coefficient
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Recovery kernel to delete particles that go out of domain bounds."""
    particle.delete()


def smagdiff_example():
    """Demonstration of combining advection (RK4) and Smagorinsky diffusion."""
    # Download and read a sample GlobCurrent dataset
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

    # Build a FieldSet from sampled NetCDF files
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Create a field for cell areas (for calculating local Smagorinsky coefficient),
    # and add a constant Cs (Smagorinsky constant) to the FieldSet
    x, y = fieldset.U.grid.lon, fieldset.U.grid.lat
    cell_areas_field = Field("cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y)
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)

    # Create particles at a single geographic location, releasing new ones every 12 hours
    lon_release, lat_release = 29, -33
    repeatdt = timedelta(hours=12)
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # Define the combined kernel: Advection + Smagorinsky diffusion
    kernels = pset.Kernel(AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days with a 5-minute timestep,
    # and delete particles if they move out of bounds
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
        print_progress=True,
    )


def basic_diffusion_example():
    """
    Demonstration of vertical/horizontal diffusion with constant (K_bar)
    and spatially varying (Kh_meridional) coefficients. We'll test two
    diffusion schemes: AdvectionDiffusionM1 and AdvectionDiffusionEM.
    """
    K_bar = 0.5
    alpha = 1.0  # Profile steepness
    L = 1.0
    Ny = 103
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros_like(y_K)

    for i, yv in enumerate(y_K):
        if yv < L / 2:
            beta[i] = yv * (L - 2 * yv) ** (1 / alpha)
        else:
            beta[i] = (L - yv) * (2 * yv - L) ** (1 / alpha)

    # Example meridional K profile
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * L ** (1 + 1 / alpha))
        * beta
    )
    # Add boundary condition zero-values at lat min/max
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create fields for a 1D domain in lat
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}
    fieldset = FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    # A small resolution constant for demonstration
    fieldset.add_constant("dres", 0.00005)

    # Prepare ParticleSet for testing the diffusion kernels
    test_particles = get_test_particles(fieldset)
    dt_in_sec = 0.001

    # First, try the M1 diffusion scheme
    ParcelsRandom.seed(1636)  # for reproducibility
    test_particles.execute(
        AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_in_sec),
        print_progress=True,
    )

    # Then, try the EM diffusion scheme
    test_particles = get_test_particles(fieldset)
    ParcelsRandom.seed(1636)
    test_particles.execute(
        AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_in_sec),
        print_progress=True,
    )


def main():
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
