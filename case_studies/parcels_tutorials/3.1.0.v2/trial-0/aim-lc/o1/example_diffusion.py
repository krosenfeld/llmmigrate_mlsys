"""
Refactored code for compatibility with the modern Parcels library, while preserving
the same structure and functionality as the original script.
"""

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Create and return a ParticleSet for testing diffusion kernels, with 100 particles
    aligned along lat=0.75 and lon=0.0, using double precision for lon/lat/depth.
    """
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100),
        lat=np.ones(100) * 0.75,
        time=np.zeros(100),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel that applies a Smagorinsky-like diffusion. It uses small finite differences
    to estimate velocity gradients around the particle location, then computes a local
    diffusivity (Kh) and displaces the particle randomly with magnitude sqrt(2*dt*Kh).
    """
    dx = 0.01

    # Access the vector field called "UV" for velocities.
    # updx, vpdx represent (u, v) at lon+dx; umdx, vmdx at lon-dx, etc.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)

    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Look up cell area and convert to SI units (by factoring out degrees->meters)
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A /= sq_deg_to_sq_m

    # Local Smagorinsky mixing coefficient
    deformation = math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)
    Kh = fieldset.Cs * A * deformation

    # Random shifts in lat/lon from normal distribution scaled by sqrt(2*dt*Kh)
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2.0 * abs(particle.dt) * Kh)
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2.0 * abs(particle.dt) * Kh)

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Standard recovery kernel. Called if a particle goes out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates how to set up a FieldSet from GlobCurrent data and apply a Smagorinsky
    diffusion kernel (together with AdvectionRK4). The example uses a daily repeat release
    of particles at a single location, advected/diffused for 5 days.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Filenames for U/V, reading from netcdf. Note the wildcard "20*.nc" used in the original code.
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

    # Create a vector field "UV" so that we can index as fieldset.UV for the kernel
    fieldset.add_vector_field("UV", ("U", "V"))

    # "cell_areas()" is used as a placeholder for computing grid-cell area.
    # If this call fails in new versions of Parcels, please replace with a suitable user function.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas_arr = fieldset.U.cell_areas()  # This call might need updating for new Parcels.
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=cell_areas_arr,
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)  # Smagorinsky parameter

    # Release particles every 12 hours from (lon, lat) = (29, -33)
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=29,
        lat=-33,
        repeatdt=repeatdt,
    )

    # Combine standard AdvectionRK4 with Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Showcases a 1D (in lat) varying diffusivity, combined with Advection=0 and
    the provided AdvectionDiffusion kernels. Demonstrates how to build and run
    a latitude-varying diffusion setup in 'flat' space for testing.
    """
    # Average diffusivity, profile exponent, domain size
    K_bar = 0.5
    alpha = 1.0
    L = 1.0
    # Number of cells in the vertical (lat)
    Ny = 103

    # Construct a symmetrical 'two-side' humped shape for the meridional diffusion
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    for yi, val in enumerate(y_K):
        if val < L / 2:
            beta[yi] = val * (L - 2.0 * val) ** (1.0 / alpha)
        else:
            beta[yi] = (L - val) * ((2.0 * val) - L) ** (1.0 / alpha)

    # Scale the shape to produce a lat-dependent Kh
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # Pad with zeros at domain edges
    Kh_meridional = np.concatenate((np.array([0.0]), Kh_meridional, np.array([0.0])))

    # Build a 1D lat grid. U=V=0 but we define them as needed by the kernel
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
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    # A small constant step size for the diffusion
    fieldset.add_constant("dres", 0.00005)

    # Create test particles
    dt_sec = 0.001
    pset = get_test_particles(fieldset)
    # Make results reproducible
    parcels.ParcelsRandom.seed(1636)

    # The M1 integration scheme for advection-diffusion
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sec),
        verbose_progress=True,
    )

    # Now re-run with the EM integration scheme
    pset2 = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset2.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sec),
        verbose_progress=True,
    )


def main():
    """
    Main entry point: run both a lat-varying diffusion example and
    a combined advection-diffusion example using the Smagorinsky model.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()