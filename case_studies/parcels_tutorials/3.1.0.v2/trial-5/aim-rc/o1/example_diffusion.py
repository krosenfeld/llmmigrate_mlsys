##############################################################################
# Refactored code for use with the Parcels library while maintaining structure
##############################################################################

import math
from datetime import timedelta

import numpy as np
import parcels
from parcels import ParcelsRandom


def get_test_particles(fieldset):
    """
    Returns a ParticleSet containing 100 particles, initialized with:
      lon = 0.0
      lat = 0.75
      time = 0.0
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
    Kernel implementing Smagorinsky diffusion.
    Uses local velocity gradients for dynamic (Smagorinsky-type) diffusivity.
    """
    dx = 0.01

    # Sample velocities at small offsets around particle to estimate gradients
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Retrieve cell area (in degrees^2) and convert to m^2
    A_deg2 = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(
        particle.lat * math.pi / 180.0
    )  # approximate conversion
    A_m2 = A_deg2 * sq_deg_to_sq_m

    # Compute local eddy viscosity/diffusivity (Smagorinsky formula)
    Cs = fieldset.Cs
    local_shear = math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)
    Kh = Cs * A_m2 * local_shear

    # Random displacement for diffusion
    # Note that particle.dt can be positive or negative, so we take absolute value
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )

    # Update particle position
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Kernel to delete a particle from the simulation.
    Used here when particle goes out of bounds or any other error must remove the particle.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates how to combine Smagorinsky diffusion with advection kernels
    using GlobCurrent example data.
    """
    # Download example data if not present
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    # Construct file dictionary for U and V currents
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    # Create the FieldSet from netCDF files
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # This next step uses a hypothetical cell_areas method or property;
    # in actual usage, you'd compute or define these cell areas as needed.
    # For example, if fieldset.U has a 2D grid, you could do something like
    # a uniform area or a more appropriate grid-based area.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    # Hypothetical: fieldset.U.cell_areas() is not part of standard Parcels by default.
    # Replace this call with your own routine to provide cell areas if needed.
    cell_areas_custom = fieldset.U.cell_areas()  # This might be a custom extension
    cell_areas = parcels.Field(
        name="cell_areas", data=cell_areas_custom, lon=x, lat=y, mesh="spherical"
    )
    fieldset.add_field(cell_areas)

    # Add the Smagorinsky constant
    fieldset.add_constant("Cs", 0.1)

    # Create a repeating ParticleSet: this will release a new particle every 12 hours
    lon_release = 29
    lat_release = -33
    repeatdt = timedelta(hours=12)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_release,
        lat=lat_release,
        repeatdt=repeatdt,
    )

    # Build the combined kernel (advection + Smag. diffusion)
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute for 5 days, stepping every 5 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Shows how to run a basic diffusion example with variable diffusivity
    profiles in the meridional direction, using either M1 or EM methods.
    """
    # Average/constant (zonal) diffusivity
    K_bar = 0.5
    # Profile steepness
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid points in y direction
    Ny = 103
    # 1D array for y in [0,1]
    y_K = np.linspace(0.0, 1.0, 101)
    beta = np.zeros(y_K.shape)

    # Build the meridional K profile
    for i, yv in enumerate(y_K):
        if yv < L / 2.0:
            beta[i] = yv * ((L - 2 * yv) ** (1.0 / alpha))
        else:
            beta[i] = (L - yv) * ((2 * yv - L) ** (1.0 / alpha))

    # The 'Kh_meridional' array extends to a size 2 bigger than y_K
    # to facilitate boundary conditions at the extremes
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate(
        (np.array([0]), Kh_meridional, np.array([0])), axis=0
    )

    # Generate a flat FieldSet for 1 x Ny domain
    data = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    # lat from -0.01 to 1.01 helps define boundary around [0,1]
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, Ny, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=True
    )
    # A small step size for position increments
    fieldset.add_constant("dres", 0.00005)

    # Obtain a set of test particles
    pset = get_test_particles(fieldset)

    # Run a short simulation with AdvectionDiffusionM1
    # (M1 is a first-order Milstein scheme for diffusion).
    dt_sec = 0.001
    parcels.ParcelsRandom.seed(1636)  # For reproducibility
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sec),
        verbose_progress=True,
    )

    # Then run a short simulation with AdvectionDiffusionEM
    # (EM is the Euler-Maruyama scheme).
    pset = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    pset.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_sec),
        verbose_progress=True,
    )


def main():
    """
    Main function to run both the basic diffusion example
    and the Smagorinsky diffusion (smagdiff) example.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()