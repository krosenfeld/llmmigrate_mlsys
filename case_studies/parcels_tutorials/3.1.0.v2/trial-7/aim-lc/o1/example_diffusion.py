import math
import numpy as np
import parcels
from datetime import timedelta


# A small helper function to define cell areas. In a real workflow,
# you'd compute these from the lat/lon arrays. Here, we use a simple
# placeholder for demonstration purposes.
def compute_cell_areas(U_field):
    lat = U_field.grid.lat
    lon = U_field.grid.lon
    # Return an array of ones, same shape as [lat.size, lon.size].
    # Replace this placeholder with a proper calculation if needed.
    return np.ones((lat.size, lon.size), dtype=np.float32)


def get_test_particles(fieldset):
    """
    Creates a ParticleSet with 100 particles using double precision
    for the position variables (lon, lat, depth).
    """
    return parcels.ParticleSet.from_list(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=np.zeros(100, dtype=float),
        lat=np.ones(100, dtype=float) * 0.75,
        time=np.zeros(100, dtype=float),
        lonlatdepth_dtype=np.float64,
    )


def smagdiff(particle, fieldset, time):
    """
    Kernel for a Smagorinsky-type diffusion, using local velocity derivatives
    to compute an effective diffusivity Kh.
    """
    dx = 0.01

    # Evaluate velocities at +/- dx in lon and lat directions
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Grab the cell area from the new "cell_areas" field
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]

    # Convert deg^2 -> m^2 using a crude formula
    # (here, a small correction with cos(lat) for a rough approach)
    sq_deg_to_sq_m = ((1852.0 * 60.0) ** 2) * math.cos(particle.lat * math.pi / 180.0)
    A_m2 = A / sq_deg_to_sq_m

    # Smagorinsky coefficient
    Kh = fieldset.Cs * A_m2 * math.sqrt(dudx * dudx + 0.5 * (dudy + dvdx) ** 2 + dvdy * dvdy)

    # Random increments with variance = 2*Kh*dt
    dlat = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)
    dlon = parcels.ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(2 * abs(particle.dt) * Kh)

    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """
    Recovery kernel to delete particles that go out of bounds.
    """
    particle.delete()


def smagdiff_example():
    """
    Demonstrates how to use a custom diffusion kernel (smagdiff) in tandem
    with an advection kernel on a GlobCurrent example dataset.
    """
    data_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Construct the FieldSet from NetCDF files
    filenames = {
        "U": f"{data_folder}/20*.nc",
        "V": f"{data_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Build a cell-areas field for the sake of the smagdiff kernel
    arr_areas = compute_cell_areas(fieldset.U)
    cell_areas_field = parcels.Field("cell_areas", arr_areas, lon=fieldset.U.grid.lon, lat=fieldset.U.grid.lat)
    fieldset.add_field(cell_areas_field)
    fieldset.add_constant("Cs", 0.1)

    # Release a ParticleSet at one location, repeated every 12 hours
    lon0, lat0 = 29, -33
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon0,
        lat=lat0,
        repeatdt=timedelta(hours=12),
    )

    # Combine a standard advection kernel (RK4) with our custom 'smagdiff' kernel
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
    Demonstrates how to set up a field with horizontally varying diffusivity
    and run built-in diffusion kernels AdvectionDiffusionM1 and AdvectionDiffusionEM.
    """
    # Average diffusivity in x direction
    K_bar = 0.5
    # Profile steepness in y direction
    alpha = 1.0
    # Basin scale
    L = 1.0
    # Number of grid cells in the y-direction
    Ny = 103

    # Specifying a y range [0..1], set up the varying K profile
    y_K = np.linspace(0.0, 1.0, 101)
    beta_ = np.zeros(y_K.shape, dtype=np.float32)
    for i, val in enumerate(y_K):
        if val < L / 2.0:
            beta_[i] = val * ((L - 2.0 * val) ** (1.0 / alpha))
        else:
            beta_[i] = (L - val) * ((2.0 * val - L) ** (1.0 / alpha))

    # Form final meridional diffusivity array
    Kh_meridional = 0.1 * (2.0 * (1.0 + alpha) * (1.0 + 2.0 * alpha)) / (alpha**2 * (L ** (1.0 + 1.0 / alpha))) * beta_
    # Add zero-boundary
    Kh_meridional = np.concatenate((np.array([0]), Kh_meridional, np.array([0])))

    # Create a small, flat fieldset with zonal and meridional velocities=0
    # plus local diffusivities that vary in y
    (_, ydim) = (1, Ny)
    data = {
        "U": np.zeros(ydim, dtype=np.float32),
        "V": np.zeros(ydim, dtype=np.float32),
        "Kh_zonal": K_bar * np.ones(ydim, dtype=np.float32),
        "Kh_meridional": Kh_meridional.astype(np.float32),
    }
    # lat from -0.01..1.01
    dims = {"lon": 1, "lat": np.linspace(-0.01, 1.01, ydim, dtype=np.float32)}
    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat", allow_time_extrapolation=True)
    fieldset.add_constant("dres", 0.00005)

    # Use built-in diffusion kernels: AdvectionDiffusionM1 and AdvectionDiffusionEM
    # For demonstration, we create a set of particles at y=0.75
    dt_ = 0.001

    # 1) Using AdvectionDiffusionM1
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # for reproducibility
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_),
        verbose_progress=True,
    )

    # 2) Using AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)  # reset
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt_),
        verbose_progress=True,
    )


def main():
    """
    Entry point demonstrating two diffusion-related examples:
      1) basic_diffusion_example: AdvectionDiffusion with a radial profile in y
      2) smagdiff_example: Advection + Smagorinsky-like diffusion in a real dataset
    """
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()
