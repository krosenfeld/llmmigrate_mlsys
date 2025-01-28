import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import parcels
from datetime import timedelta

# Define a specialized Particle class that has additional variables for the Argo-like float cycle
class ArgoParticle(parcels.JITParticle):
    """Specialized Particle class for mimicking an Argo float behavior."""
    # Phase of cycle: 0=initial descent, 1=drift at mid-depth, 2=descent to max depth,
    # 3=ascent to surface, 4=surface transmission
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)

def ArgoVerticalMovement(particle, fieldset, time):
    """Kernel that mimics vertical Argo float cycling behavior."""
    # Some user-set constants
    driftdepth = 1000.0       # intermediate float drift depth (m)
    maxdepth = 2000.0         # maximum depth (m)
    vertical_speed = 0.10     # sink/rise speed (m/s)
    cycletime = 10 * 86400.0  # total time of one full cycle (seconds)
    drifttime = 9 * 86400.0   # time spent drifting at mid-depth (seconds)

    # Update the cycle_age in every timestep
    particle.cycle_age += particle.dt

    # Phase 0: descending from surface to the drift depth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: drifting at driftdepth for drifttime
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0
            particle.cycle_phase = 2

    # Phase 2: descending further to max depth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: ascending back to surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: surface transmission until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age >= cycletime:
            # Start new cycle
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

def main():
    # Download and load the GlobCurrent data from the example dataset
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

    # Create a FieldSet from these data
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # We define mindepth to be the first layer of this dataset
    # (assuming the velocity data have only a single layer)
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with a single ArgoParticle
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],   # Starting longitude (e.g. near the Agulhas)
        lat=[-31],  # Starting latitude
        depth=[0],  # Start at the surface
    )

    # Build a custom kernel that combines ArgoVerticalMovement with horizontal circulation
    # from the built-in AdvectionRK4 kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile to store the simulation output
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernels over 30 days, with a 5-minute timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now read the data from the output file and plot a 3D trajectory
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"].squeeze()
    y = ds["lat"].squeeze()
    z = ds["z"].squeeze()
    ds.close()

    # Create a 3D scatter plot of the Argo float's path
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    plt.title("Argo Float Trajectory (3D)")
    plt.colorbar(sc, label="Depth (m)")
    plt.show()

if __name__ == "__main__":
    main()