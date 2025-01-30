import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
from parcels import JITParticle, Variable, ErrorCode, StateCode


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time, dt):
    driftdepth = 1000  # maximum depth in m
    maxdepth = 2000    # maximum depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    # Phase 0: Sinking to driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drifting at depth for drifttime seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    # Phase 2: Sinking further to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rising until surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Transmitting at surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update cycle_age only if we are in normal Evaluate state
    if particle.state == StateCode.Evaluate:
        particle.cycle_age += dt


class ArgoParticle(JITParticle):
    # Phase of cycle: init_descend=0, drift=1, profile_descend=2, profile_ascend=3, transmit=4
    cycle_phase = Variable("cycle_phase", dtype=np.int32, initial=0.0)
    cycle_age = Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Load the GlobCurrent data in the Agulhas region from the example_data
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
    fieldset = parcels.FieldSet.from_netcdf(
        filenames, variables, dimensions
    )
    # uppermost layer in the hydrodynamic data
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0]
    )

    # Combine Argo vertical movement kernel with built-in Advection kernel
    kernels = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile object to store the output (in Zarr format)
    output_file = pset.ParticleFile(
        name="argo_float.zarr", outputdt=timedelta(minutes=30), fileformat="zarr"
    )

    # Now execute the kernels for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Read the resulting data using xarray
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