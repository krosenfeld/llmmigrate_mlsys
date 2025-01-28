import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel that mimics a multi-phase Argo float cycle:
    - Phase 0: Sinking from surface to a drift depth.
    - Phase 1: Drifting at that depth for a certain period.
    - Phase 2: Sinking further to a maximum depth.
    - Phase 3: Rising back to surface.
    - Phase 4: Transmitting at surface until the cycle time is reached.
    """
    driftdepth = 1000  # in meters
    maxdepth = 2000  # in meters
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total cycle time (10 days) in seconds
    drifttime = 9 * 86400  # time of deep drift (9 days) in seconds

    # Phase 0: Sink from surface to driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drift at driftdepth for 'drifttime'
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    # Phase 2: Sink further from driftdepth to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rise from maxdepth to surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        # if we had temperature fields, we could sample here
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Transmit at surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Accumulate time within the overall cycle
    particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    A custom Argo float Particle class with extra Variables:
    - cycle_phase: which phase of the float cycle it is in
    - cycle_age:  how long this float has been in the current cycle
    - drift_age:  how long this float has been in the deep-drift phase
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    """
    Main function setting up a Parcels FieldSet (using GlobCurrent data),
    defining an ArgoParticle set, running a combined vertical-motion and
    horizontal-advection kernel, and finally plotting the resulting trajectory.
    """
    # Load the GlobCurrent data in the Agulhas region from the example_data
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

    # The uppermost layer in these data is at index 0; store that as mindepth
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float at the surface in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0]
    )

    # Combine the custom Argo vertical movement kernel with the built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile to store the output
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernel for 30 days, storing the data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now we can plot the trajectory of the Argo float from the produced Zarr file
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)  # invert z-axis so surface is at top
    plt.colorbar(sc, label="Depth (m)", pad=0.1)
    plt.title("Argo Float Trajectory in 3D")
    plt.show()


if __name__ == "__main__":
    main()