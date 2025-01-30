import parcels
from parcels import StatusCode
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """Kernel to mimic an Argo-like profiling float with a multi-phase cycle:
    phase=0: Descend to drift depth
    phase=1: Drift at depth for some time
    phase=2: Descend to max depth
    phase=3: Ascend to surface
    phase=4: Transmit at surface until total cycle time is reached
    
    The vertical movement is achieved by incrementing particle_ddepth.
    We cannot directly assign to particle.depth in a Kernel, as that
    can interfere with the overall Parcels Kernel loop.
    """

    # Basic parameters for vertical movement
    driftdepth = 1000      # m
    maxdepth = 2000        # m
    vertical_speed = 0.10  # m/s (sink and rise speed)
    cycletime = 10 * 86400 # total cycle time in seconds
    drifttime = 9 * 86400  # time drifting at depth in seconds

    # Always work with particle_ddepth for vertical motion
    # The final assignment to particle.depth is handled internally by Parcels
    # after each Kernel loop.
    if particle.cycle_phase == 0:
        # Phase 0: Descending to driftdepth
        particle_ddepth = vertical_speed * particle.dt
        if (particle.depth + particle_ddepth) >= driftdepth:
            # Clamp the increment so that final depth == driftdepth
            particle_ddepth = driftdepth - particle.depth
            particle.cycle_phase = 1
        particle.depth += particle_ddepth

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Descending further to maxdepth
        particle_ddepth = vertical_speed * particle.dt
        if (particle.depth + particle_ddepth) >= maxdepth:
            particle_ddepth = maxdepth - particle.depth
            particle.cycle_phase = 3
        particle.depth += particle_ddepth

    elif particle.cycle_phase == 3:
        # Phase 3: Ascending to surface
        particle_ddepth = -vertical_speed * particle.dt
        if (particle.depth + particle_ddepth) <= fieldset.mindepth:
            # Clamp to surface
            particle_ddepth = fieldset.mindepth - particle.depth
            particle.cycle_phase = 4
        particle.depth += particle_ddepth

    elif particle.cycle_phase == 4:
        # Phase 4: Remain at surface until cycletime is reached
        # (no vertical movement here)
        if particle.cycle_age > cycletime:
            # Reset the full cycle
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Example: check if we should increment cycle_age
    # This replaces the old ErrorCode.Evaluate logic with StatusCode.Evaluate
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """Particle class for an Argo-like float, storing state for a multi-phase cycle."""
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and set up data in the Agulhas region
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

    # Uppermost layer in the hydrodynamic data
    fieldset.mindepth = fieldset.U.depth[0]

    # Create the ArgoParticleSet
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],
    )

    # Combine custom kernel with built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Set up the output file
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernels for 30 days, writing output every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Simple 3D plot of the resulting trajectory
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()