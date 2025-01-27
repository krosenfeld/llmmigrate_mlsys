"""
Refactored code for maintaining Parcels library compatibility, preserving the original
structure, functionality, and style of the example. This script defines a custom kernel,
ArgoVerticalMovement, that simulates an Argo float profile cycle and uses built-in Parcels
advection for horizontal movement. Trajectories are saved in Zarr format and then plotted.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels
from parcels import ErrorCode  # Needed to reference parcels.ErrorCode states


def ArgoVerticalMovement(particle, fieldset, time):
    """Kernel that simulates an Argo profiling float cycle in the vertical dimension."""
    driftdepth = 1000  # maximum depth (m) for shallow float drift
    maxdepth = 2000  # maximum depth (m) for deep profile
    vertical_speed = 0.10  # sink/rise speed (m/s)
    cycletime = 10 * 86400  # total cycle time (seconds)
    drifttime = 9 * 86400  # time spent drifting at shallow depth (seconds)

    # Phase 0: Descent to drift depth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drifting at driftdepth for drifttime seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0
            particle.cycle_phase = 2

    # Phase 2: Further sinking to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rising to the surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        # If float has temperature data, e.g.:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = float('nan')  # optional reset
            particle.cycle_phase = 4

    # Phase 4: Transmitting at surface until cycletime completed
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

    # Accumulate cycle_age if still evaluating
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    Custom Parcels Particle for Argo float cycles.
    cycle_phase describes float cycle state:
      0 = initial descent,
      1 = drift at intermediate depth,
      2 = descent to max depth,
      3 = ascent to surface,
      4 = transmit at surface
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # 1. Download and load GlobCurrent data for the Agulhas region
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

    # Store reference to the shallowest layer depth (for surface boundary)
    fieldset.mindepth = fieldset.U.depth[0]

    # 2. Create a ParticleSet with a single ArgoParticle
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],  # start at surface
    )

    # 3. Compose the kernel: vertical Argo profile + horizontal advection
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # 4. Create ParticleFile and run for 30 days with outputs every 30 minutes
    pfile = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=pfile,
    )

    # 5. Visualize trajectory data from the Zarr output
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(12, 9))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), z.min())  # deeper (max) is at bottom
    plt.title("Argo Float 3D Trajectory")
    plt.show()


if __name__ == "__main__":
    main()
