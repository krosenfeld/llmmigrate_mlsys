################################################################################
# Refactored code for compatibility with the latest Parcels library.
# Maintains the same style, functionality, and structure as the original script.
################################################################################

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels


# Define a Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drifting depth in m
    maxdepth = 2000  # maximum depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400  # time of deep drift in seconds

    # Phase 0: Sinking with vertical_speed until depth is driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drifting at depth for drifttime seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    # Phase 2: Sinking further to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rising with vertical_speed until at surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        # If you want to sample temperature at this stage, uncomment line below
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = 0./0.  # reset temperature to NaN at cycle end
            particle.cycle_phase = 4

    # Phase 4: Transmitting at surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only update the cycle_age if evaluation is successful
    if particle.state == parcels.StatusCode.Evaluate:
        particle.cycle_age += particle.dt


# Define a custom Particle type that includes variables for drifting and cycle phases
class ArgoParticle(parcels.JITParticle):
    # Phase of cycle: init_descend=0, drift=1, profile_descend=2, profile_ascend=3, transmit=4
    cycle_phase = parcels.Variable('cycle_phase', dtype=np.int32, initial=0)
    cycle_age = parcels.Variable('cycle_age', dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable('drift_age', dtype=np.float32, initial=0.0)
    # To sample temperature, you could add another variable, e.g.:
    # temp = parcels.Variable("temp", dtype=np.float32, initial=np.nan)


def main():
    # Load the sample GlobCurrent data from the example dataset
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

    # Create the FieldSet for the flow
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Store the shallowest depth in the dataset (used to keep Argo near surface)
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one Argo float in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the Argo vertical movement kernel with a built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Output file to store the results
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Run the simulation for 30 days, outputting every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Load the output data to plot the 3D trajectory
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    # The Parcels output stores the vertical dimension as 'z' by default
    z = ds["z"][:].squeeze()
    ds.close()

    # Create a 3D scatter plot of the trajectory
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)  # Flip z-axis so surface is top
    plt.title("3D Trajectory of an Argo-like Float")
    plt.show()


if __name__ == "__main__":
    main()