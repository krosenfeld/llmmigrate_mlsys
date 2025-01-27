import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels
from parcels import ErrorCode

# Define a custom Kernel that mimics Argo-style vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    """
    Simulates vertical movements typical of Argo floats:
      - Descend from surface to driftdepth
      - Drift at that depth for a period
      - Descend further to profile depth
      - Ascend back to the surface
      - Transmit data on surface
    """
    driftdepth = 1000          # maximum drift depth in meters
    maxdepth = 2000           # maximum profile depth in meters
    vertical_speed = 0.10     # sink/rise speed in m/s
    cycletime = 10 * 86400    # total time of one full cycle (seconds)
    drifttime = 9 * 86400     # time of deep drift before profiling (seconds)

    if particle.cycle_phase == 0:
        # Phase 0: sink from surface to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: drift at driftdepth for drifttime
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: descend further from driftdepth to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: ascend from maxdepth to surface
        particle.depth -= vertical_speed * particle.dt
        # e.g., if you want to sample temperature during ascent:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            # Reached the surface
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: remain at surface, transmitting
        if particle.cycle_age > cycletime:
            # Once the full cycletime has passed, restart
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # If the particle is being evaluated (e.g., stepped in time), update the cycle_age
    if hasattr(particle, 'state') and particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


# Define a custom Particle class for Argo floats
class ArgoParticle(parcels.JITParticle):
    """
    Class for Argo-style floats, with variables for vertical cycle state.
    """
    # cycle_phase: 0=initial_descent, 1=drift, 2=profile_descent,
    #              3=profile_ascent, 4=on_surface
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)
    # Optionally: temp = parcels.Variable("temp", dtype=np.float32, initial=np.nan)


def main():
    """
    Main function that:
      1. Downloads and loads the GlobCurrent example data
      2. Creates a custom FieldSet with a 'mindepth' attribute
      3. Spawns an 'ArgoParticle' set at the surface in the Agulhas Current
      4. Runs a combined kernel of ArgoVerticalMovement + AdvectionRK4
      5. Saves data to file and then plots the trajectory in 3D
    """
    # 1. Download example data and construct a minimal FieldSet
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

    # We define 'mindepth' as the shallowest layer in the dataset
    fieldset.mindepth = fieldset.U.depth[0]

    # 2. Create a ParticleSet with our ArgoParticle class
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0.0]   # at surface
    )

    # 3. Combine the custom vertical movement kernel with the standard advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # 4. Set up an output file to store float data every 30 minutes
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # 5. Execute for 30 days total, stepping every 5 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file
    )

    # 6. Load trajectory data from file and plot in a 3D scatter plot
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, cmap="viridis", s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)  # invert z-axis for typical ocean-plot orientation

    cbar = plt.colorbar(sc, ax=ax, pad=0.1)
    cbar.set_label("Depth (m)")
    plt.title("Argo Float 3D Trajectory")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()