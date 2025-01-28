###############################################################################
# Refactored code to ensure compatibility with the latest Parcels API
# while preserving the original structure and functionality.
###############################################################################

import parcels
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

from datetime import timedelta


def ArgoVerticalMovement(particle, fieldset, time):
    """Kernel defining an Argo-like profiling cycle:
    0 -> descend to drift depth
    1 -> drift for a set duration
    2 -> descend to max depth
    3 -> ascend to surface
    4 -> transmit at surface (before restarting cycle).
    """
    driftdepth = 1000      # The 'float' drift depth (m)
    maxdepth = 2000        # The maximum profiling depth (m)
    vertical_speed = 0.10  # Vertical speed in m/s (positive = deeper)
    cycletime = 10 * 86400 # Total time of one cycle (seconds)
    drifttime = 9 * 86400  # Drifting duration (seconds)

    # Phase 0: Descend to drift depth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drift at driftdepth
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    # Phase 2: Sink further to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Ascend to the surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Transmit at surface until cycletime is exceeded
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Increment total cycle_age each timestep
    particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """Particle class for Argo-like trajectories."""
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age   = parcels.Variable("cycle_age",   dtype=np.float32, initial=0.0)
    drift_age   = parcels.Variable("drift_age",   dtype=np.float32, initial=0.0)


def main():
    # Download sample GlobCurrent data (Agulhas region).
    data_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{data_folder}/20*.nc",
        "V": f"{data_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Create the FieldSet
    fieldset = parcels.FieldSet.from_netcdf(
        filenames=filenames, variables=variables, dimensions=dimensions
    )
    # Topmost layer in the hydrodynamic data as minimum depth
    fieldset.mindepth = fieldset.U.grid.depth[0]

    # Create a single ArgoParticle
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32], lat=[-31], depth=[fieldset.mindepth],
    )

    # Combine the custom Argo kernel with standard RK4 advection
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile for output; saving every 30 minutes
    outfile = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Run for 30 days, stepping every 5 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=outfile,
    )

    # Load the trajectory data from the produced zarr file
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"].values.squeeze()
    y = ds["lat"].values.squeeze()
    z = ds["z"].values.squeeze()
    ds.close()

    # Simple 3D scatter plot of the path
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.title("Argo-like Particle Trajectory")
    plt.show()


if __name__ == "__main__":
    main()