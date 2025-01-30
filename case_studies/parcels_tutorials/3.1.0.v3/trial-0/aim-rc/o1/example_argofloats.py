import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import parcels
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    AdvectionRK4,
    ErrorCode,     # Only needed if you also want to handle ErrorCode statuses
    StatusCode,    # For checking .state == StatusCode.Evaluate, etc.
    Field,
    ParticleFile,
)
from datetime import timedelta


# Define the Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum dive depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising to surface
        particle.depth -= vertical_speed * particle.dt
        # If the fieldset had temperature, you could sample it here:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = 0./0.  # reset temperature to NaN if desired
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only increment cycle_age if the particle is being evaluated (i.e. not in error state)
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """Argo-style particle that cycles through different phases of a profiling float."""
    # Defining extra Variables for the cycle phases
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.)


def main():
    # Download and load example GlobCurrent data in the Agulhas region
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

    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    # Store the shallowest depth in the fieldset as the 'surface' (mindepth)
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a single Argo float at the surface
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the Argo vertical movement kernel with the built-in AdvectionRK4
    kernels = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile to write out our trajectory data
    # Using Zarr so we can open it with xr.open_zarr() afterwards
    output_file = ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30), fileformat="zarr")

    # Execute our combined kernels for 30 days, with a 5-minute timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now read the trajectory data from the Zarr file and make a 3D plot
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # 'z' in Parcels is the vertical dimension (depth)
    ds.close()

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, cmap="viridis", marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), z.min())  # flip the z-axis so surface is on top
    plt.title("Simulated Argo float trajectory")
    plt.colorbar(sc, ax=ax, label="Depth (m)")
    plt.show()


if __name__ == "__main__":
    main()