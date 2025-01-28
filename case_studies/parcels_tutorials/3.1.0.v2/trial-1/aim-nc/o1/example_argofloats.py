
#!/usr/bin/env python3

import parcels
from parcels import ErrorCode
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum shallow drift depth in m
    maxdepth = 2000    # maximum deep profile depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds
    drifttime = 9 * 86400   # time spent drifting at driftdepth in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising to surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update cycle_age once per successful kernel iteration
    if particle.state == ErrorCode.Success:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    # cycle_phase: 0=init_descend, 1=drift, 2=profile_descend,
    #              3=profile_ascend, 4=transmit
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download sample GlobCurrent data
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

    # Store the shallowest depth in the FieldSet for our surface reference
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one Argo particle
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],
    )

    # Combine Argo vertical movement kernel with RK4 advection
    kernels = parcels.Kernel(ArgoVerticalMovement) + parcels.AdvectionRK4

    # Create a ParticleFile for Zarr output
    output_file = pset.ParticleFile(
        name="argo_float.zarr",
        outputdt=timedelta(minutes=30),
        format="zarr"
    )

    # Execute the kernels for 30 days with a 5-minute timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file
    )

    # Open the Zarr output using xarray
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # 3D scatter plot of the trajectory
    plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()
