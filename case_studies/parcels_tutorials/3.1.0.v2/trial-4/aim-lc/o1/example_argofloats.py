import parcels
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel that mimics the vertical movement of an Argo float through different
    phases: descending, drifting at depth, descending further, ascending, and
    waiting at the surface to transmit.

    cycle_phase legend (int):
      0 -> Initial descent to drift depth
      1 -> Drifting at drift depth
      2 -> Descending further to max depth
      3 -> Ascending to surface
      4 -> Transmitting at surface before next cycle

    cycle_age  : Timer for entire cycle
    drift_age  : Timer for drifting at depth only
    """

    # These could be set as fieldset constants or as kernel arguments
    driftdepth = 1000.0     # depth at which the float drifts for a while (m)
    maxdepth = 2000.0       # maximum profiling depth (m)
    vertical_speed = 0.10   # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of the cycle in seconds
    drifttime = 9 * 86400   # drifting time at driftdepth (seconds)

    if particle.cycle_phase == 0:
        # Phase 0: Sinking from surface to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting for 'drifttime' seconds at driftdepth
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking from driftdepth to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Ascending from maxdepth to surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            # Clamp to surface
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Stay at surface for the remaining cycle time
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update total cycle time on every timestep
    particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    Particle class for an Argo-like float with variables to track
    the phase and timing of its cycle.
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load GlobCurrent data for the Agulhas region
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

    # The topmost layer in this data is near-surface; store as mindepth for the float’s surface
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one Argo-like float
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],
    )

    # Combine Argo vertical kernel with a horizontal advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create output file and run for 30 days, storing data every 30 minutes
    output_file = pset.ParticleFile("argo_float", outputdt=timedelta(minutes=30))
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Plotting the final results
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
    ax.set_zlim(np.max(z), 0)  # flip Z-axis so surface is at top
    plt.title("Argo-like float trajectory in 3D")
    plt.show()


if __name__ == "__main__":
    main()
