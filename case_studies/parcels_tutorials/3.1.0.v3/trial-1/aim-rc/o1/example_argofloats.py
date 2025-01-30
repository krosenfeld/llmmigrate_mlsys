################################################################################
# Refactored code to be compatible with recent versions of Parcels
################################################################################

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Needed for 3D plotting
from datetime import timedelta

import parcels
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode


# Define the Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum final depth in m
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle, in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking from surface to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for drifttime
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further from driftdepth to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising from maxdepth back to surface
        particle.depth -= vertical_speed * particle.dt
        # Example of sampling temperature if needed:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = np.nan  # reset temperature to NaN
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only accumulate cycle age after Evaluate (i.e., standard forward time steps)
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


# Define a custom Particle class with extra variables for cycle state
class ArgoParticle(JITParticle):
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.)


def main():
    # Load GlobCurrent data (example_data). Adapt paths/filenames as needed.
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

    # Create a FieldSet from the netCDF files
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Store the uppermost layer (surface) depth in fieldset
    fieldset.mindepth = fieldset.U.depth[0]

    # Initialize one Argo float near the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine our Argo vertical-movement kernel with built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile (Zarr) for storing output
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Execute the kernels for 30 days
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Open the resulting Zarr file and plot the 3D trajectory
    ds = xr.open_zarr("argo_float.zarr")

    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # By default, Parcels saves depth to 'z'
    ds.close()

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)  # Flip z-axis so that the surface is on top
    plt.colorbar(sc, label="Depth (m)")
    plt.title("Argo Float 3D Trajectory")
    plt.show()


if __name__ == "__main__":
    main()