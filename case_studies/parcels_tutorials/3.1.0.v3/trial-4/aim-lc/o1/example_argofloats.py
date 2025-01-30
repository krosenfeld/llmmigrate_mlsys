"""Refactored Parcels code example for Argo‐type float cycles, using the updated API and style."""

import parcels
from parcels import StatusCode  # for particle status handling
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """Kernel that mimics a simplified Argo-float cycle of descending, drifting, and ascending."""

    # Define a small placeholder for per‐loop depth update
    particle_ddepth = 0.0

    driftdepth = 1000.0       # target drift depth in meters
    maxdepth = 2000.0         # maximum depth in meters
    vertical_speed = 0.10     # sink and rise speed in m/s
    cycletime = 10 * 86400.0  # total time of cycle in seconds
    drifttime = 9 * 86400.0   # time of deep drift in seconds

    # PHASE 0: Descend to drift depth
    if particle.cycle_phase == 0:
        newdepth = particle.depth + vertical_speed * particle.dt
        # If we surpass drift depth, clamp and move to next phase
        if newdepth >= driftdepth:
            newdepth = driftdepth
            particle.cycle_phase = 1
        # Compute the partial change
        particle_ddepth = newdepth - particle.depth

    # PHASE 1: Drifting at drift depth
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        # Once drifting complete, go to final deep descend
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0
            particle.cycle_phase = 2

    # PHASE 2: Descend further to max depth
    elif particle.cycle_phase == 2:
        newdepth = particle.depth + vertical_speed * particle.dt
        if newdepth >= maxdepth:
            newdepth = maxdepth
            particle.cycle_phase = 3
        particle_ddepth = newdepth - particle.depth

    # PHASE 3: Ascend back to surface
    elif particle.cycle_phase == 3:
        newdepth = particle.depth - vertical_speed * particle.dt
        # Clamp to surface (fieldset.mindepth) if we cross it
        if newdepth <= fieldset.mindepth:
            newdepth = fieldset.mindepth
            particle.cycle_phase = 4
        particle_ddepth = newdepth - particle.depth

    # PHASE 4: Transmit at surface until cycle is done
    elif particle.cycle_phase == 4:
        # If total cycle time is exceeded, reset cycle
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

    # Apply depth change at the end of the Kernel
    particle.depth += particle_ddepth

    # If Parcels is only evaluating (i.e., hasn’t thrown an error),
    # increment the cycle_age
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


# Define a custom Particle class that tracks the phases and ages of the Argo float cycle
class ArgoParticle(parcels.JITParticle):
    # Phase of cycle:
    #   0 = initial descend, 1 = drift, 2 = deeper descend, 3 = ascend, 4 = surface transmit
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load the GlobCurrent data in the Agulhas region
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {"U": f"{example_dataset_folder}/20*.nc", "V": f"{example_dataset_folder}/20*.nc"}
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Set the uppermost layer as mindepth
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one Argo float
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32.0],
        lat=[-31.0],
        depth=[0.0],
    )

    # Combine our Argo vertical-movement kernel with built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create an output file (zarr) to store the results
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the combined kernels for 30 days, stepping every 5 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now open the zarr file for a simple 3D scatter plot
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # Plot the Argo float trajectory in 3D
    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0.0)
    plt.colorbar(sc, label="Depth (m)", shrink=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()