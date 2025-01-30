###############################################################################
# Refactored code, updated for modern Parcels usage and ensuring compatibility.
# Preserves the original style, functionality, and structure.
###############################################################################

import math
import numpy as np
from datetime import timedelta
import parcels
from parcels import random as ParcelsRandom


def get_test_particles(fieldset):
    """Create and return a ParticleSet with 100 particles at fixed lon/lat/time."""
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """Kernel implementing a Smagorinsky-type diffusivity."""
    dx = 0.01

    # Gradients computed via a central difference approach
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert from degrees^2 to m^2
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(math.radians(particle.lat))
    A = A / sq_deg_to_sq_m

    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Use random walk with standard normal draws
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    # Update the particle location (in-place)
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Recovery Kernel to delete a particle upon out-of-bounds error."""
    particle.delete()


def smagdiff_example():
    """
    Example that demonstrates particle advection + a Smagorinsky-type diffusion
    using an ocean current dataset.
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

    # Build area field for diffusive step; user-defined method cell_areas()
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)  # Smagorinsky constant

    # Release new particles at one location every 12 hours
    lon, lat = 29, -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Advection + Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Example for demonstrating diffusion profiles, using built-in AdvectionDiffusionM1
    and AdvectionDiffusionEM kernels in a flat FieldSet.
    """
    # Average diffusivity
    K_bar = 0.5
    # Steepness for the diffusion profile
    alpha = 1.0
    # Domain scale
    L = 1.0
    # Number of points in the y dimension
    Ny = 103

    # Define the y-coordinates from 0 to 1
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    for i, val in enumerate(y_K):
        if val < L / 2:
            beta[i] = val * ((L - 2 * val) ** (1 / alpha))
        else:
            beta[i] = (L - val) * ((2 * val - L) ** (1 / alpha))

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # zero at boundaries
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Build a flat fieldset
    _, ydim = (1, Ny)
    data = {
        "U": np.zeros(ydim),
        "V": np.zeros(ydim),
        "Kh_zonal": K_bar * np.ones(ydim),
        "Kh_meridional": Kh_meridional,
    }
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    # Testing the built-in AdvectionDiffusionM1 kernel
    dt = 0.001
    pset_m1 = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset_m1.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Testing the built-in AdvectionDiffusionEM kernel
    pset_em = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset_em.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """Run both the basic diffusion example and the Smagorinsky diffusion example."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()