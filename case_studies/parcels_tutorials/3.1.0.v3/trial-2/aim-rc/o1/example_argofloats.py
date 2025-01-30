##############################################################################
# Refactored code compatible with Parcels library
##############################################################################

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
from parcels import (
    FieldSet,
    ParticleSet,
    AdvectionRK4,
    JITParticle,
    ErrorCode  # to detect and handle particle errors
)


# Define the custom Kernel for an Argo-like vertical movement cycle
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum depth in m
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds
    drifttime = 9 * 86400   # deep-drift time in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking until depth == driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Further sinking until depth == maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising toward the surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            # Surface reached; go to transmit phase
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime ends
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only update the cycle_age if the particle is being evaluated (i.e., no error)
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """Custom Particle class that includes variables 
    for Argo-like profiling cycle phases and timers."""
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load GlobCurrent data in the Agulhas region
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

    # Create the FieldSet from the downloaded data
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    fieldset.mindepth = fieldset.U.depth[0]

    # Initialize a particle set with one ArgoParticle at the surface
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine our custom Kernel with built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create output file (zarr) to store the data
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute for 30 days with a 5-minute integration timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Load data from the zarr file and plot the trajectory in 3D
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()