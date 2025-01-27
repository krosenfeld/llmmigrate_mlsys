"""Refactored code to maintain compatibility with the Parcels library, while preserving
the original style, structure, and functionality."""

import math
import numpy as np
import parcels
from parcels import ParcelsRandom
from datetime import timedelta


def get_test_particles(fieldset):
    """
    Create a ParticleSet for testing diffusion kernels, using double-precision floats for lon/lat/depth.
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
    Kernel for a Smagorinsky-style anisotropic viscosity/diffusion approach using
    local velocity gradients. Demonstrates how to compute local derivatives from
    the velocity field and derive a position increment based on the local
    diffusivity (Kh).

    This is a custom diffusion approach and does not rely on built-in Parcels kernels.
    """
    dx = 0.01

    # Central differences for velocity gradients in x and y
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Example usage of a precomputed cell_areas field plus a dimensionless Cs constant
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]

    # Convert from degrees^2 to m^2. This is an example of how to do so via spherical geometry.
    # (1852 * 60) is the length of 1 degree in meters near the Equator, approximate factor for lat variations
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180)
    A = A / sq_deg_to_sq_m

    # Smagorinsky constant Cs is stored in the fieldset
    # Kh is derived from local velocity gradients:
    Kh = fieldset.Cs * A * math.sqrt(
        dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2
    )

    # Standard 2D diffusion random increments with local Kh
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Recovery kernel to delete particles that leave the domain, or trigger any other error handling."""
    particle.delete()


def smagdiff_example():
    """
    Example that downloads, sets up, and runs a Smagorinsky-like diffusion approach
    on velocity data from a "GlobCurrent" example dataset.
    """
    folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{folder}/20*.nc",
        "V": f"{folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Example approach generating a 'cell_areas' field, here simply calling
    # 'fieldset.U.cell_areas()' placeholder. Real usage depends on the dataset's structure.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas",
        data=fieldset.U.cell_areas(),
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)  # Smagorinsky constant

    # Release new particles every 12 hours
    lon0, lat0 = 29, -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon0,
        lat=lat0,
        repeatdt=repeatdt,
    )

    # Combine standard 4th order advection kernel + custom smagdiff kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Simple demonstration of varying meridional diffusivity. It sets up a 1D (in lat)
    flow with no velocity but with a position-dependent Kh. Then it runs two standard
    Parcels diffusion kernels (M1 and EM) in sequence.
    """
    # Mean zonal diffusivity
    K_bar = 0.5
    # Profile shape exponent
    alpha = 1.0
    # Domain size in "latitude" sense
    L = 1.0
    # 1D grid dimension in the meridional direction
    Ny = 103

    # Create an array that defines a meridional profile of Kh
    y_K = np.linspace(0.0, L, 101, dtype=np.float32)
    beta = np.zeros_like(y_K)

    for i, yv in enumerate(y_K):
        # a piecewise approach to shaping:
        if yv < L / 2:
            beta[i] = yv * (L - 2 * yv) ** (1 / alpha)
        else:
            beta[i] = (L - yv) * (2 * yv - L) ** (1 / alpha)
    # Extend boundary points
    Kh_meridional = 0.1 * (2 * (1 + alpha) * (1 + 2 * alpha)) / (
        alpha**2 * L ** (1 + 1 / alpha)
    ) * beta
    Kh_meridional = np.concatenate(
        (np.array([0.0]), Kh_meridional, np.array([0.0]))
    )

    # Build a flat 1D field in lat, with zero velocity
    # (just focusing on diffusion)
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.add_constant("dres", 0.00005)

    dt_seconds = 0.001

    # Create and run ParticleSet with the M1 diffusion scheme
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_seconds),
        verbose_progress=True,
    )

    # Re-run from initial condition with the EM diffusion scheme
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_seconds),
        verbose_progress=True,
    )


def main():
    """
    Run two demonstration examples:
      1) A basic diffusion demo with a custom 1D meridional Kh profile
      2) A more advanced 'Smagorinsky-like' kernel example on a 2D velocity field
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()