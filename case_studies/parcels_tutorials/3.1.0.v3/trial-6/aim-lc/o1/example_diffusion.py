import math
import numpy as np
import parcels
from parcels import ParcelsRandom
from datetime import timedelta


def get_test_particles(fieldset):
    """Returns a ParticleSet of 100 particles (JITParticle) at lon=0, lat=0.75."""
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
    Kernel for Smagorinsky diffusion.
    Computes local velocity gradients using a centered scheme,
    calculates a diffusivity coefficient, then applies random displacements.
    """
    dx = 0.01
    # Central differences for velocity gradient
    updx, vpdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon + dx]
    umdx, vmdx = fieldset.UV[time, particle.depth, particle.lat, particle.lon - dx]
    updy, vpdy = fieldset.UV[time, particle.depth, particle.lat + dx, particle.lon]
    umdy, vmdy = fieldset.UV[time, particle.depth, particle.lat - dx, particle.lon]

    dudx = (updx - umdx) / (2 * dx)
    dudy = (updy - umdy) / (2 * dx)
    dvdx = (vpdx - vmdx) / (2 * dx)
    dvdy = (vpdy - vmdy) / (2 * dx)

    # Convert cell area from degrees^2 to m^2
    A = fieldset.cell_areas[time, 0, particle.lat, particle.lon]
    sq_deg_to_sq_m = (1852 * 60) ** 2 * math.cos(particle.lat * math.pi / 180.0)
    A = A / sq_deg_to_sq_m

    # Smagorinsky coefficient
    Kh = fieldset.Cs * A * math.sqrt(dudx**2 + 0.5 * (dudy + dvdx) ** 2 + dvdy**2)

    # Random displacements for diffusion
    dlat = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )
    dlon = ParcelsRandom.normalvariate(0.0, 1.0) * math.sqrt(
        2.0 * abs(particle.dt) * Kh
    )
    # Update particle locations directly
    particle.lat += dlat
    particle.lon += dlon


def DeleteParticle(particle, fieldset, time):
    """Kernel to delete a particle if it goes out of bounds."""
    particle.delete()


def smagdiff_example():
    """Example showing Smagorinsky diffusion with GlobCurrent data."""
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lon": "lon", "lat": "lat", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Build cell_areas field for the Smagorinsky factor Cs
    x = fieldset.U.grid.lon
    y = fieldset.U.grid.lat
    cell_areas = parcels.Field(
        name="cell_areas", data=fieldset.U.cell_areas(), lon=x, lat=y
    )
    fieldset.add_field(cell_areas)
    fieldset.add_constant("Cs", 0.1)

    # Release particles at set intervals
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

    # Combine kernels: advection + Smagorinsky diffusion
    kernels = pset.Kernel(parcels.AdvectionRK4) + pset.Kernel(smagdiff)
    pset.execute(
        kernels,
        runtime=timedelta(days=5),
        dt=timedelta(minutes=5),
        recovery={parcels.ErrorCode.ErrorOutOfBounds: DeleteParticle},
    )


def basic_diffusion_example():
    """Example showing basic diffusion using AdvectionDiffusionM1 and AdvectionDiffusionEM kernels."""
    # Average diffusivity
    K_bar = 0.5
    # Steepness for the y-profile
    alpha = 1.0
    L = 1.0
    Ny = 103
    y_K = np.linspace(0.0, 1.0, 101)

    beta = np.zeros_like(y_K)
    for yi, val in enumerate(y_K):
        if val < L / 2.0:
            beta[yi] = val * ((L - 2.0 * val) ** (1.0 / alpha))
        else:
            beta[yi] = (L - val) * ((2.0 * val - L) ** (1.0 / alpha))

    # Construct vertical profile of Kh
    Kh_meridional = (
        0.1
        * (2.0 * (1 + alpha) * (1 + 2 * alpha))
        / (alpha**2 * (L ** (1.0 + 1.0 / alpha)))
        * beta
    )
    Kh_meridional = np.concatenate(([0.0], Kh_meridional, [0.0]))

    # Create a flat fieldset for testing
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

    # First, run with AdvectionDiffusionM1
    dt = 0.001
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionM1,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )

    # Then, run with AdvectionDiffusionEM
    testParticles = get_test_particles(fieldset)
    parcels.ParcelsRandom.seed(1636)
    testParticles.execute(
        parcels.AdvectionDiffusionEM,
        runtime=timedelta(seconds=0.3),
        dt=timedelta(seconds=dt),
        verbose_progress=True,
    )


def main():
    """Run examples of Smagorinsky and basic diffusion."""
    basic_diffusion_example()
    smagdiff_example()


if __name__ == "__main__":
    main()