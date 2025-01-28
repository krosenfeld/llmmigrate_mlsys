import math
import numpy as np
import parcels
from datetime import timedelta


def get_test_particles(fieldset):
    """
    Utility function to create a ParticleSet with 100 particles
    at (lon=0, lat=0.75). All times are initialized to 0.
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
    Kernel implementing Smagorinsky diffusion.
    The local velocity gradient is estimated via central differences,
    then the eddy viscosity is computed, and random-walk steps are applied.
    """
    dx = 0.01
    # Compute local velocity gradients using central differences.
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert from degrees^2 to m^2, scale area accordingly.
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Compute Smagorinsky mixing coefficient.
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random walk in latitude and longitude direction.
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2 * abs(particle.dt) * Kh
    )

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel (deletes particle when an error or out-of-bounds occurs).
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates how to combine advection (RK4) with the Smagorinsky
    diffusion kernel. Releasing particles every 12 hours near lat=-33, lon=29.
    """
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    # Read velocity files from netCDF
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

    # Add cell_areas field and Smagorinsky constant Cs to the fieldset.
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles at one location every 12 hours.
    lon = 29
    lat = -33
    repeatdt = timedelta(hours=12)

    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        repeatdt=repeatdt,
    )

    # Combine advection kernel with Smagorinsky diffusion kernel
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)

    # Run for 5 days with a 5-minute timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """
    Demonstrates 1D-like diffusion where the diffusivity varies in y.
    Uses two different Diffusion kernels (AdvectionDiffusionM1 and
    AdvectionDiffusionEM) for demonstration.
    """
    K_bar = 0.5         # mean diffusivity
    alpha = 1.0         # profile steepness
    L = 1.0             # domain scale
    Ny = 103            # number of grid cells in y_direction

    # y-coordinates for the diffusivity profile
    y_K = np.linspace(0.0, L, 101)
    beta = np.zeros(len(y_K))

    for i, yv in enumerate(y_K):
        if yv < L / 2:
            beta[i] = yv * ((L - 2 * yv) ** (1.0 / alpha))
        else:
            beta[i] = (L - yv) * ((2 * yv - L) ** (1.0 / alpha))

    # Construct the meridional profile for K
    Kh_meridional = (
        0.1
        * (2 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1 + 1 / alpha)))
        * beta
    )
    # Add zeros at both ends
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a flat fieldset with 1 horizontal point (lon=1) and
    # Ny vertical points in 'lat'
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
    fieldset.add_constant("dres", 0.00005)

    # Create a particle set
    dt = 0.001
    testParticles = get_test_particles(fieldset)

    # Use a fixed random seed for reproducibility
    parcels.ParcelsRandom.seed(1636)

    # Execute the simulation using the AdvectionDiffusionM1 kernel
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Now re-run with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """
    Main function that runs two examples:
    1. A basic 1D-like diffusion profile.
    2. Smagorinsky diffusion combined with advection in a 2D flow.
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
