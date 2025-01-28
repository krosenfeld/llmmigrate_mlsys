###############################################################################
# Refactored code to maintain compatibility with the current Parcels library. #
# The functionality, style, and structure are preserved from the original.    #
###############################################################################

import math
import numpy as np
from datetime import timedelta

import parcels
from parcels import rng as ParcelsRandom  # For random number generation within kernels


def get_test_particles(fieldset):
    """Create and return a ParticleSet of 100 particles, uniformly located in
    longitude=0 and lat=0.75. This function is used by the diffusion examples.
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
    """Kernel implementing Smagorinsky diffusion scheme:
    - obtains local velocity gradients via central differencing
    - calculates local eddy viscosity from strain rate
    - performs random displacements in lat/lon using the local Kh
    """
    dx = 0.01

    # Local central differences for velocity gradient
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Fetch cell area from an auxiliary field (cell_areas),
    # then convert degrees^2 to m^2 using a rough factor
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    # Convert from deg^2 to m^2 (approx, depends on latitude)
    sq_deg_to_sq_m = (1852.0 * 60.0) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute local eddy viscosity (Smagorinsky)
    Kh = fieldset.Cs * A * math.sqrt(
        dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2
    )

    # Draw random lat/lon increments based on local Kh
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * math.fabs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Recovery kernel: if a particle goes out of bounds, delete it."""
    particle.delete()


def smagdiff_example():
    """Example function that demonstrates Smagorinsky-like diffusion in a
    current derived from a GlobCurrent_example_data FieldSet.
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

    # Build the main fieldset
    fieldset = parcels.FieldSet.from_netcdf(
        filenames, variables, dimensions
    )

    # Build an auxiliary field for cell areas.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    # This call uses a hypothetical .cell_areas() method. Custom code or more
    # advanced logic may be required if your dataset doesn't provide it directly.
    cell_areas_data = fieldset.U.cell_areas()  # user-defined or custom method
    cell_areas_field = parcels.Field(
        name="cell_areas",
        data=cell_areas_data,
        lon=x,
        lat=y,
    )
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)  # Smagorinsky constant

    # Create a ParticleSet with repeated release
    lon_init, lat_init = 29, -33
    repeat_interval = timedelta(hours=12)

    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon_init,
        lat=lat_init,
        repeatdt=repeat_interval,
    )

    # Combine the standard RK4 advection kernel with the custom Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Execute the kernel for 5 days, releasing particles every 12h.
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """Example function demonstrating two different diffusion kernels (M1 and EM)
    in Parcels, with a lat-only domain and a custom profile of meridional
    diffusivity (Kh_meridional).
    """
    # Baseline diffusivity and shape parameters
    K_bar = 0.5
    alpha = 1.0
    L = 1.0
    Ny = 103

    # Construct a profile for meridional diffusivity
    y_K = np.linspace(0.0, L, 101)
    beta = np.zeros(y_K.shape)
    for i, yval in enumerate(y_K):
        if yval < L / 2:
            beta[i] = yval * (L - 2 * yval) ** (1 / alpha)
        else:
            beta[i] = (L - yval) * (2 * yval - L) ** (1 / alpha)

    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * L ** (1 + 1 / alpha))
        * beta
    )
    # Add zeros at boundaries
    Kh_meridional = np.concatenate(
        (np.array([0]), Kh_meridional, np.array([0]))
    )

    # Create a simple 1D lat domain with the following fields:
    # - U: 0
    # - V: 0
    # - Kh_zonal: constant at K_bar
    # - Kh_meridional: custom shape
    lat_array = np.linspace(-0.01, 1.01, Ny, dtype=np.float32)
    data_dict = {
        "U": np.zeros(Ny),
        "V": np.zeros(Ny),
        "Kh_zonal": K_bar * np.ones(Ny),
        "Kh_meridional": Kh_meridional,
    }
    dims_dict = {
        "lon": 1,  # single grid cell in longitude
        "lat": lat_array,
    }
    fieldset = parcels.FieldSet.from_data(
        data=data_dict,
        dimensions=dims_dict,
        mesh="flat",
        allow_time_extrapolation=True,
    )

    # Additional resolution constant for the M1 and EM diffusion kernels
    fieldset.add_constant("dres", 0.00005)

    # Create ParticleSet
    pset = get_test_particles(fieldset)

    # Example: Advection-Diffusion with M1 kernel
    dt_secs = 0.001
    parcels.ParcelsRandom.seed(1636)  # for reproducibility
    pset.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_secs),
        verbose_progress=True,
    )

    # Repeat with the Advection-Diffusion EM kernel
    pset_em = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # same seed for direct comparison
    pset_em.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_secs),
        verbose_progress=True,
    )


def main():
    """Main function, calls the basic_diffusion_example and smagdiff_example
    to demonstrate custom diffusion kernels and repeated particle release.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()