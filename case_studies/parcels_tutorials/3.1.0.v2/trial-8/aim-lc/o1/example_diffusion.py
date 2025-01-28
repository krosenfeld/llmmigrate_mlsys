import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import (
    FieldSet,
    JITParticle,
    ParticleSet,
    AdvectionRK4,
    ErrorCode,
    ParcelsRandom,
    download_example_dataset,
)

# If you have the AdvectionDiffusionM1 and AdvectionDiffusionEM kernels
# in your installation (e.g., via the Parcels "contributed examples"
# or the "parcels.kernels" submodule), you can import them directly:
#
# from parcels.kernels import AdvectionDiffusionM1, AdvectionDiffusionEM
#
# Otherwise, ensure that your Parcels setup includes or has definitions
# for these specialized kernels.


def get_test_particles(fieldset):
    """
    Returns a ParticleSet with 100 particles, each located at (lon=0, lat=0.75).
    Used for sampling different diffusion kernels.
    """
    return ParticleSet.from_list(
        fieldset,
        pclass=JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    A kernel to model Smagorinsky diffusion. Computes local velocity gradients
    and calculates subgrid K as a function of a Smagorinsky coefficient and cell area.
    """
    dx = 0.01
    # Gradients via central difference
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Cell area in deg^2, convert to m^2 using cos(lat).
    A_deg2 = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A_deg2 / sq_deg_to_sq_m

    # Smagorinsky relation
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Diffusion increments
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel to delete particles when they go out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates usage of the smagdiff kernel on a global ocean dataset
    (GlobCurrent). Releasing one particle every 12 hours at a location,
    and letting them advect/diffuse over 5 days.
    """
    # Download and load the example dataset
    example_dataset_folder = download_example_dataset("GlobCurrent_example_data")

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

    # Create a field for cell areas, needed by the smagdiff kernel
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat

    # If the Parcels version you have does not provide `cell_areas()` directly,
    # define your own routine here. For demonstration, we assume:
    cell_areas_data = fieldset.U.cell_areas()  # or your custom function
    cell_areas_field = parcels.Field(
        name="cell_areas", data=cell_areas_data, lon=x, lat=y
    )
    fieldset.add_field(cell_areas_field)

    # Add a Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Define the ParticleSet
    # Release one new particle at (lon=29, lat=-33) every 12 hours
    lon_release, lat_release = 29.0, -33.0
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=timedelta(hours=12),
    )

    # Define kernels
    kernels = pset.Kernel(AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, with a 5-minute timestep, removing out of bound particles
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstrates usage of built-in AdvectionDiffusion kernels (M1 and EM).
    This sets up a 1D cross-shore field with a variable diffusivity profile.
    """
    # Average diffusivity
    K_bar = 0.5
    alpha = 1.0
    L = 1.0
    Ny = 103

    # Points in y, for building the profile Kh_meridional
    y_K = np.linspace(0.0, L, 101)
    beta = np.zeros(y_K.shape)

    for yi in range(len(y_K)):
        if y_K[yi] < L / 2:
            beta[yi] = y_K[yi] * (L - 2 * y_K[yi]) ** (1.0 / alpha)
        else:
            beta[yi] = (L - y_K[yi]) * (2 * y_K[yi] - L) ** (1.0 / alpha)

    # A shaped meridional profile for Kh
    Kh_meridional = (
        0.1
        * (2.0 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat fieldset with U=V=0, plus zonal/meridional K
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

    # Add resolution factor for the built-in diffusion kernels
    fieldset.add_constant("dres", 0.00005)

    # Create ParticleSet
    test_pset = get_test_particles(fieldset)

    # Example 1: Using AdvectionDiffusionM1 kernel
    # If your Parcels installation includes AdvectionDiffusionM1:
    # from parcels.kernels import AdvectionDiffusionM1
    dt = 0.001
    parcels.ParcelsRandom.seed(1636)
    test_pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Example 2: Using AdvectionDiffusionEM kernel
    # If your Parcels installation includes AdvectionDiffusionEM:
    # from parcels.kernels import AdvectionDiffusionEM
    test_pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    test_pset.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Main entry point running two demonstrations:
      1) basic_diffusion_example: demonstration of built-in Advection-Diffusion
         kernels (M1 and EM) on a sample 1D domain with variable K(y).
      2) smagdiff_example: demonstration of a custom Smagorinsky diffusion
         kernel in a real flow (GlobCurrent dataset).
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()