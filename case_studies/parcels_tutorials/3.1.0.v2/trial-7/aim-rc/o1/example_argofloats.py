import parcels
from parcels import JITParticle
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# Define the Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum profile depth in m
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds (10 days)
    drifttime = 9 * 86400   # time of deep drift in seconds (9 days)

    if particle.cycle_phase == 0:
        # Phase 0: Sinking from surface to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising from maxdepth back to surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

    # Always increment the cycle age each time step
    particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """
    Custom particle class for Argo-like floats.

    cycle_phase: integer indicating the current phase of the Argo cycle:
                 0 = initial descend,
                 1 = drift,
                 2 = profile descend,
                 3 = profile ascend,
                 4 = transmit at surface
    cycle_age:   time counter for how long the current cycle has proceeded
    drift_age:   time counter for how long the float has been drifting at depth
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Load the GlobCurrent data in the Agulhas region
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

    # Create the FieldSet
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # For demonstration, assume the top-most depth layer is the "surface"
    fieldset.mindepth = fieldset.U.depth[0]

    # Initialize one Argo float in the Agulhas Current region
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0]
    )

    # Combine Argo vertical-movement kernel with built-in Advection RK4 kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create an output file storing every 30 minutes
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Execute kernels for 30 days, stepping 5 minutes each
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now open the resulting .zarr file and plot trajectories
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # Plot in 3D: longitude, latitude, and depth
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(projection="3d")
    scatter = ax.scatter(x, y, z, c=z, cmap="viridis", s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    plt.colorbar(scatter, label="Depth (m)")
    plt.title("Argo-like Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()