
import parcels
from parcels import ErrorCode
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in meters
    maxdepth = 2000    # maximum depth in meters
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking with vertical_speed until depth is driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for drifttime seconds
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
        # Phase 3: Rising with vertical_speed until at surface
        particle.depth -= vertical_speed * particle.dt
        # For example, if the fieldset has temperature: 
        #   particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # Optionally reset temperature here
            #   particle.temp = float('nan')
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # In modern Parcels versions, there's no “Evaluate” error code, so we check
    # for general successful or repeated kernel evaluations before incrementing cycle_age.
    if particle.state in [ErrorCode.Success, ErrorCode.Repeat]:
        particle.cycle_age += particle.dt  # update cycle_age


class ArgoParticle(parcels.JITParticle):
    """
    phase of cycle: 
       init_descend=0, drift=1, profile_descend=2,
       profile_ascend=3, transmit=4
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age   = parcels.Variable("cycle_age",   dtype=np.float32, initial=0.0)
    drift_age   = parcels.Variable("drift_age",   dtype=np.float32, initial=0.0)


def main():
    # Load the GlobCurrent data in the Agulhas region from the example_data
    example_dataset_folder = parcels.download_example_dataset(
        "GlobCurrent_example_data"
    )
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
    # In this dataset, the top layer is at index 0:
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float in the Agulhas Current at surface
    pset = parcels.ParticleSet(
        fieldset=fieldset, 
        pclass=ArgoParticle, 
        lon=[32], 
        lat=[-31], 
        depth=[0]
    )

    # Combine your Argo vertical movement kernel with the built-in AdvectionRK4 kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile object to store output every 30 minutes
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Now execute kernels for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Simple trajectory visualization using xarray + matplotlib
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()

