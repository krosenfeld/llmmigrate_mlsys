
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
# from parcels import ErrorCode  # Not needed unless custom error handling is re-introduced.


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel that implements the multi-phase Argo drifting cycle:
      - initial descent to drift depth,
      - drifting at depth,
      - deeper descent,
      - ascending to surface,
      - and waiting at the surface before repeating.
    """

    # -------------------
    # User-defined cycle parameters:
    driftdepth = 1000       # maximum (shallow) drift depth [m]
    maxdepth = 2000         # deepest profiling depth [m]
    vertical_speed = 0.10   # sinking/rising speed [m/s]
    cycletime = 10 * 86400  # total cycle time [s]
    drifttime = 9 * 86400   # drifting time at driftdepth [s]
    # -------------------

    # Phase transitions:
    if particle.cycle_phase == 0:
        # Phase 0: Sink from surface to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drift at driftdepth for drifttime
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sink from driftdepth to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Ascend to surface
        particle.depth -= vertical_speed * particle.dt
        # If you have a temperature field: e.g. particle.temp = fieldset.temp[...]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # e.g. particle.temp = np.nan  # reset if desired
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmit on surface
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Always update cycle age if kernel runs successfully:
    particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """Defines a custom particle class for Argo-like drifting."""
    # Phase of cycle: {0: initial descent, 1: drift, 2: deeper descent, 3: ascent, 4: surface transmit}
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # 1) Create the FieldSet from GlobCurrent example data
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

    # 2) Record the top layer as mindepth for the Argo float's surface reference
    fieldset.mindepth = fieldset.U.depth[0]

    # 3) Create a ParticleSet with one ArgoParticle in the Agulhas region
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0]
    )

    # 4) Combine vertical movement kernel with Parcels' built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # 5) Create a ParticleFile for output and run the simulation for 30 days
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))
    pset.execute(kernels,
                 runtime=timedelta(days=30),
                 dt=timedelta(minutes=5),
                 output_file=output_file)

    # 6) Visualize the trajectory from the Zarr output
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # 7) Create a 3D scatter plot of the float's path
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.colorbar(sc, ax=ax, label="Depth [m]")
    plt.title("Argo Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()

