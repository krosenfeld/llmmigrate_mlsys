"""Refactored code ensuring compatibility with newer versions of Parcels, while preserving
the original structure, functionality, and style.
"""

import math
import numpy as np
import parcels
from datetime import timedelta


def get_test_particles(fieldset):
    """
    Creates a ParticleSet with JITParticle and 100 particles lined at lon=0 and lat=0.75.
    Uses float64 for lon, lat, depth, time for higher precision.
    """
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.full(100, 0.75),
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel that applies a Smagorinsky-type diffusion. It computes local velocity
    gradients using a central difference and calculates a local eddy viscosity (Kh).
    Stochastic increments in lat, lon are drawn from a normal distribution with variance = 2*K*dt.
    """
    dx = 0.01
    # velocity at +dx
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    # velocity at -dx
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    # velocity at +dy
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    # velocity at -dy
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    # Compute velocity gradients
    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area (in degrees) and convert to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A_m2 = A / sq_deg_to_sq_m

    # Compute local Smagorinsky-like diffusivity
    Kh = fieldset.Cs * A_m2 * math.sqrt(
        dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2
    )

    # Perform random walk steps
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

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
    Example function demonstrating a Smagorinsky-diffusion approach on a GlobCurrent dataset.
    Particles combine advection (AdvectionRK4) and diffusion (smagdiff).
    """

    # Download an example GlobCurrent dataset
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Filenames for eastward/northward velocity components
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Create FieldSet from data
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Construct a field for cell area (in degrees^2),
    # then convert on the fly to m^2 for computing local diffusivity.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    # cell_areas() is a utility to approximate grid cell areas from field shapes
    # in Parcels. Alternatively, a user-supplied array could be used.
    area_deg2 = fieldset.U.cell_areas()
    cell_areas_field = parcels.Field("cell_areas", data=area_deg2, lon=x, lat=y)
    fieldset.add_field(cell_areas_field)

    # Add a Smagorinsky coefficient Cs
    fieldset.add_constant("Cs", 0.1)

    # Create a ParticleSet. We place them at a fixed location and
    # set repeatdt=12h so new particles are added every 12h.
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=29,
        lat=-33,
        repeatdt=timedelta(hours=12),
    )

    # Define the combined kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, stepping at a 5-minute interval
    # We delete any particles that exit the domain
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example function demonstrating diffusion fields with inhomogeneous profiles.
    Runs two versions of AdvectionDiffusion: M1 and EM, on a simple 1D domain in lat.
    """

    # Average diffusivity (zonal)
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Domain scale
    L = 1.0
    # Discretization in the lat dimension
    Ny = 103
    # Equally spaced y-coordinates (in [0,1])
    y_coords = np.linspace(0.0, 1.0, 101)

    # Construct an inhomogeneous meridional diffusivity profile
    beta = np.zeros_like(y_coords)
    for i, yval in enumerate(y_coords):
        if yval < L / 2:
            beta[i] = yval * ((L - 2 * yval) ** (1 / alpha))
        else:
            beta[i] = (L - yval) * ((2 * yval - L) ** (1 / alpha))

    # Scale factor for meridional diffusivity
    Kh_meridional_array = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1.0 / alpha)))
        * beta
    )
    # Adding boundary points
    Kh_meridional_array = np.concatenate(
        (np.array([0]), Kh_meridional_array, np.array([0]))
    )

    # Create 1D fields for velocity=0 and K
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional_array,
    }
    dims = {
        "lon": np.array([0]),  # Single longitude point
        "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32),
    }

    # Build the FieldSet
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    # A small spatial resolution factor for diffusion steps
    fieldset.add_constant("dres", 0.00005)

    # Create ParticleSet with 100 particles
    pset = get_test_particles(fieldset)

    # Run the first diffusion approach (M1)
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=0.001),
        verbose_progress=True,
    )

    # Rerun using the second approach (EM)
    pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=0.001),
        verbose_progress=True,
    )


def main():
    """Main function running two separate diffusion examples."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()