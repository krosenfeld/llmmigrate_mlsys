"""Example script of an Argo-like float that repeatedly dives, drifts, and surfaces
in the GlobCurrent flow field. Compatible with recent Parcels versions.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels
from parcels import ErrorCode


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel function that simulates an Argo-like cycle. The float:
    - Descends to a specified drift depth,
    - Drifts for a set duration,
    - Descends further to a maximum depth,
    - Ascends back to the surface,
    - Remains at the surface until the full cycle time completes.
    """

    # Argo cycle parameters (in seconds or meters)
    driftdepth = 1000      # Depth where the float drifts for part of the cycle
    maxdepth = 2000        # Maximum depth reached before ascending
    vertical_speed = 0.10  # Sink/rise velocity in m/s
    cycletime = 10 * 86400 # Total cycle duration in seconds (10 days)
    drifttime = 9 * 86400  # Time spent drifting at driftdepth (9 days)

    if particle.cycle_phase == 0:
        # Phase 0: Descend from surface to 'driftdepth'
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drift at 'driftdepth' for 'drifttime' seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Descend to 'maxdepth'
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Ascend back to the surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Surface/transmit until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update cycle_age on successful kernel evaluations
    if particle.state == ErrorCode.Success:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    Particle class for an Argo-like float.
    cycle_phase: int specifying the phase of the Argo cycle (0..4)
    cycle_age:  how long (in seconds) the float has been in the current cycle
    drift_age:  how long the float has been at the drift depth
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age   = parcels.Variable("cycle_age",   dtype=np.float32, initial=0.0)
    drift_age   = parcels.Variable("drift_age",   dtype=np.float32, initial=0.0)


def main():
    # Example flow field: GlobCurrent in the Agulhas region from example data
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

    # We define the shallowest depth in our field as 'mindepth' (the top layer).
    fieldset.mindepth = fieldset.U.depth[0]

    # Create one ArgoParticle starting near the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0]
    )

    # Combine the Argo descent/ascent kernel with the built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile for exporting results
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute for 30 days: each step is 5 minutes, saving output every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Once run, we can plot the trajectory from the Zarr output
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(10, 7))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, label="Depth (m)")
    plt.title("Argo-like Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()
