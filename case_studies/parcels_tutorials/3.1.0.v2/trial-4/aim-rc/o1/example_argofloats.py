import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import parcels
from parcels import ErrorCode
from datetime import timedelta


def ArgoVerticalMovement(particle, fieldset, time, dt):
    """Kernel that mimics Argo-like vertical movement in cycles."""
    driftdepth = 1000      # Nominal parking depth in meters
    maxdepth = 2000        # Maximum depth in meters
    vertical_speed = 0.10  # Sink/rise speed in m/s
    cycletime = 10 * 86400 # Total cycle time in seconds (10 days)
    drifttime = 9 * 86400  # Time spent drifting at park depth (9 days)

    if particle.cycle_phase == 0:
        # Phase 0: Sinking to driftdepth
        particle.depth += vertical_speed * dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth
        particle.drift_age += dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0  # reset drift counter
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising to the surface
        particle.depth -= vertical_speed * dt
        # Example if you'd like to sample temperature:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = np.nan
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmit at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

    # Update cycle_age at each kernel sub-step, but only if parcel hasn't failed
    if particle.state in [ErrorCode.Success, ErrorCode.Evaluate]:
        particle.cycle_age += dt


class ArgoParticle(parcels.JITParticle):
    """
    Particle class for an Argo-style float with cycle states.
    cycle_phase in {0,1,2,3,4}: 
       0 -> init sink  => drift
       1 -> drifting at driftdepth
       2 -> sinking to deeper depth
       3 -> rising to surface
       4 -> transmit at surface
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age   = parcels.Variable("cycle_age",   dtype=np.float32, initial=0.0)
    drift_age   = parcels.Variable("drift_age",   dtype=np.float32, initial=0.0)


def main():
    # Download and set up the GlobCurrent data for the Agulhas region
    dataset_path = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{dataset_path}/20*.nc",
        "V": f"{dataset_path}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Store the shallowest depth level from the FieldSet
    fieldset.mindepth = fieldset.U.depth[0]

    # Initialize a ParticleSet with one Argo-like float
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32], lat=[-31],
        depth=[fieldset.mindepth]
    )

    # Build the coupled kernel: vertical motion + horizontal advection
    # AdvectionRK4 is the default 2D advection scheme
    kernel = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(parcels.AdvectionRK4)

    # Create an output file to store the float trajectories
    pfile = pset.ParticleFile("argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernel for 30 days at a 5-minute timestep
    pset.execute(
        kernel,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=pfile
    )

    # Visualize the result in 3D from the zarr file
    ds = xr.open_zarr("argo_float.zarr")
    # "lon", "lat", and "z" are standard variable names in the output
    x = ds["lon"].values.squeeze()
    y = ds["lat"].values.squeeze()
    z = ds["z"].values.squeeze()
    ds.close()

    # Plotting in 3D: color by depth
    fig = plt.figure(figsize=(12, 9))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), z.min())  # deeper => bigger z value
    cb = plt.colorbar(sc, ax=ax, pad=0.15, label="Depth (m)")
    plt.title("Argo Float Trajectory in the Agulhas Current")
    plt.show()


if __name__ == "__main__":
    main()