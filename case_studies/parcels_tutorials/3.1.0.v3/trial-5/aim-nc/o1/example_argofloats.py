#!/usr/bin/env python3

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
from mpl_toolkits.mplot3d import Axes3D  # Ensures a 3D projection for matplotlib

# Parcels imports for v3.1.0
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    AdvectionRK4,
    ParticleFile,
    ErrorCode,
    Kernel,
    download_example_dataset,
)


def ArgoVerticalMovement(particle, fieldset, time):
    """
    A custom Kernel to mimic Argo float vertical cycles.
    """
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum descent depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking until depth is driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Continue sinking to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising back to surface
        particle.depth -= vertical_speed * particle.dt
        # e.g., if you had temperature data available:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = np.nan
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update the age within the cycle if the particle is still active
    if particle.state in [ErrorCode.Success, ErrorCode.Repeat]:
        particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """
    Particle class that tracks phases of the Argo cycle:
    0: initial descent
    1: drift at depth
    2: deeper descent
    3: ascent
    4: surface transmit
    """
    cycle_phase = None
    cycle_age = None
    drift_age = None

    # Define extra Particle Variables
    cycle_phase = JITParticle.Variable('cycle_phase', dtype=np.int32, initial=0)
    cycle_age = JITParticle.Variable('cycle_age', dtype=np.float32, initial=0.0)
    drift_age = JITParticle.Variable('drift_age', dtype=np.float32, initial=0.0)


def main():
    # Load the GlobCurrent data in the Agulhas region from Parcels example data
    example_dataset_folder = download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # The uppermost layer in the hydrodynamic data
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float in the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the new Argo vertical movement Kernel with built-in RK4 Advection
    argo_kernel = Kernel(ArgoVerticalMovement) + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile object to store the output in Zarr format
    output_file = ParticleFile(
        name="argo_float.zarr",
        outputdt=timedelta(minutes=30),
        format="zarr",
    )

    # Execute the kernels for 30 days, saving data every 30 minutes
    pset.execute(
        argo_kernel,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now we can plot the trajectory of the Argo float with xarray and matplotlib
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()