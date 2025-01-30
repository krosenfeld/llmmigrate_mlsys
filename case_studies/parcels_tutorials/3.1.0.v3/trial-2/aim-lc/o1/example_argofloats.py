import parcels
from parcels import StatusCode  # Use StatusCode instead of the older ErrorCode
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel that cycles a particle through phases of Argo-like float behavior.
    """

    # Define vertical movement parameters
    driftdepth = 1000      # maximum drift depth (m)
    maxdepth = 2000        # absolute max depth (m)
    vertical_speed = 0.10  # sink and rise speed (m/s)
    cycletime = 10 * 86400 # total cycle duration (s)
    drifttime = 9 * 86400  # time spent drifting at intermediate depth (s)

    # Phase 0: Sinking to driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drifting for 'drifttime' seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age
            particle.cycle_phase = 2

    # Phase 2: Continuing to sink past 'driftdepth' to 'maxdepth'
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rising back towards the surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        # Example line if you'd like to sample temperature:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = 0./0.  # reset temperature if desired
            particle.cycle_phase = 4

    # Phase 4: Transmitting at the surface until total cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Increment cycle_age each timestep if the kernel is in normal evaluation
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


# Define a custom Particle class to hold extra variables
class ArgoParticle(parcels.JITParticle):
    """
    cycle_phase:   0=initial descend, 1=drift, 2=descend more, 3=ascend, 4=surface
    cycle_age:     how far along we are in that cycle, in seconds
    drift_age:     how long drifting in mid-depth
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load the GlobCurrent example data from Parcels
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {
        "lat": "lat",
        "lon": "lon",
        "time": "time",
    }

    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)
    fieldset.mindepth = fieldset.U.depth[0]  # top layer

    # Create a ParticleSet containing one ArgoFloat-like particle
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine our Argo vertical movement kernel with Parcels' builtin Advection kernel
    kernels = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(parcels.AdvectionRK4)

    # Write data to an output Zarr file every 30 minutes
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Execute the kernel combination for 30 days
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Open the resulting Zarr file with xarray
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # Create a 3D scatter-plot of the float's path
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_title("Argo-like float trajectory")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()