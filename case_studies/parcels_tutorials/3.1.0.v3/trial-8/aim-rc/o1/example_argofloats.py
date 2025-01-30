###############################################################################
# Refactored code for Parcels compatibility, retaining the original structure #
###############################################################################

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Import Parcels objects and classes
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    AdvectionRK4,
    StatusCode,  # Use StatusCode in modern Parcels instead of ErrorCode
    download_example_dataset,
)

from datetime import timedelta


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum profile depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of a full cycle in seconds
    drifttime = 9 * 86400   # time spent at deep drift depth in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking until reaching 'driftdepth'
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at 'driftdepth' for 'drifttime' seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further down to 'maxdepth'
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising from 'maxdepth' to surface
        particle.depth -= vertical_speed * particle.dt
        # (Optional: sample temperature from field, if present)
        # if fieldset.have_temp:
        #     particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            # If the particle is at the surface, finish ascending
            particle.depth = fieldset.mindepth
            # (Optional: reset temperature to NaN at surface)
            # particle.temp = np.nan
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: At surface, transmitting until 'cycletime' is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update the cycle age only during active kernel evaluation
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


# Custom Particle class for Argo-like drifting floats
class ArgoParticle(JITParticle):
    # Phase of cycle: 0=init_descend, 1=drift, 2=descend, 3=ascend, 4=transmit
    cycle_phase = np.int32(0)
    cycle_age = np.float32(0)
    drift_age = np.float32(0)


def main():
    # Download GlobCurrent data in the Agulhas region from the example_data
    example_dataset_folder = download_example_dataset("GlobCurrent_example_data")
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

    # Create a FieldSet from the GlobCurrent data
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    # Store the uppermost layer as the reference 'mindepth'
    fieldset.mindepth = fieldset.U.depth[0]

    # Instantiate one Argo-like particle in the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the Argo vertical movement kernel with the built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile object to store the output, with half-hourly output
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now load the output and plot the trajectory in 3D
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    # In oceanography, depth is positive downward, so invert z-axis
    ax.set_zlim(z.max(), 0)
    plt.title("Argo-Float-like Trajectory")
    plt.show()


if __name__ == "__main__":
    main()