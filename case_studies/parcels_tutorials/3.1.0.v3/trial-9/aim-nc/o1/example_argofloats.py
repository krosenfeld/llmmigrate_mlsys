import parcels
from parcels import OperationCode, FileFormat
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time, dt):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum profiling depth in m
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds
    drifttime = 9 * 86400   # time spent drifting at depth

    if particle.cycle_phase == 0:
        # Phase 0: Sinking until reaching 'driftdepth'
        particle.depth += vertical_speed * dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for 'drifttime' seconds
        particle.drift_age += dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to 'maxdepth'
        particle.depth += vertical_speed * dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising to surface
        particle.depth -= vertical_speed * dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Surface time until 'cycletime' is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update cycle_age on normal advancing timesteps
    if particle.state == OperationCode.Advance:
        particle.cycle_age += dt


class ArgoParticle(parcels.JITParticle):
    # phase of cycle: 0=initial descend, 1=drift, 2=descend further, 3=ascend, 4=surface
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load the example GlobCurrent data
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

    # Get the uppermost depth level from the hydrodynamic data
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine Argo vertical movement kernel with the built-in Advection kernel
    kernels = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile in Zarr format to store the output
    output_file = pset.ParticleFile(
        name="argo_float.zarr",
        outputdt=timedelta(minutes=30),
        fileformat=FileFormat.Zarr
    )

    # Run the kernels for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Plot the trajectory of the Argo float from the Zarr output
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()