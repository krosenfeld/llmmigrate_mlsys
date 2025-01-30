###############################################################################
# Refactored code to ensure compatibility with Parcels, while preserving the
# original functionality, style, and structure.

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

# Import Parcels objects and constants
import parcels
from parcels import ErrorCode


def ArgoVerticalMovement(particle, fieldset, time):
    """
    A Kernel that models the vertical cycling of an Argo-like float.  
    The float goes through several phases, each tracked via particle.cycle_phase:

    Phase 0: Sinking from surface to driftdepth.
    Phase 1: Drifting at driftdepth for drifttime.
    Phase 2: Sinking further to maxdepth.
    Phase 3: Rising back to the surface.
    Phase 4: Transmitting at surface until cycletime is reached.
    """
    # Model parameters
    driftdepth = 1000        # intermediate drift depth (m)
    maxdepth = 2000          # maximum depth (m)
    vertical_speed = 0.10    # sink/rise speed (m/s)
    cycletime = 10 * 86400   # total cycle time (seconds)
    drifttime = 9 * 86400    # drift time at driftdepth (seconds)

    # Phase 0: Sinking with vertical_speed until reaching driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drifting at driftdepth for drifttime seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    # Phase 2: Continue sinking to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Ascending back to surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Surface transmission until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # If Parcels tries to re-evaluate the Kernel (e.g. time-splitting), we update cycle_age
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    A custom Particle class for an Argo-like float, adding integer and float
    variables to track the current 'phase' of the cycle and timing.
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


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

    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # The top layer in the data (used for resetting float to surface)
    fieldset.mindepth = float(fieldset.U.depth[0])

    # Create a ParticleSet with one Argo-like particle at the surface
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the custom vertical kernel with the built-in AdvectionRK4 kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile for storing output, saving data every 30 minutes
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Run for 30 days, advancing in 5-minute steps
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Read the resulting data from Zarr
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # Simple 3D scatter plot of the trajectory
    plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    plt.colorbar(sc, shrink=0.5, label="Depth (m)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.nanmax(z), 0)  # Flip z-axis so that surface is at top
    plt.title("Argo-Float-like Trajectory")
    plt.show()


if __name__ == "__main__":
    main()