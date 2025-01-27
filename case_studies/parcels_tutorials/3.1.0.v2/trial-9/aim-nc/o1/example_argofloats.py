import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
from parcels import FieldSet, ParticleSet, JITParticle, Variable, AdvectionRK4
from parcels import download_example_dataset, ErrorCode


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds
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
        # If you have temperature fields, you could sample here, e.g.:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = np.nan  # reset temperature to NaN at end of sampling cycle
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # In Parcels v3.x, the kernel runs for each time step unless an error occurs,
    # so if the particle has not been flagged for deletion or error, we increment cycle_age.
    if particle.state == ErrorCode.Success:
        particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    # Phase of cycle: init_descend=0, drift=1, profile_descend=2, profile_ascend=3, transmit=4
    cycle_phase = Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = Variable("drift_age", dtype=np.float32, initial=0.0)
    # If you'd like to store temperature:
    # temp = Variable("temp", dtype=np.float32, initial=np.nan)


def main():
    # Load the example GlobCurrent data in the Agulhas region
    example_dataset_folder = download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    # Add 'depth' if your data has an actual 'depth' dimension
    dimensions = {"time": "time", "lat": "lat", "lon": "lon", "depth": "depth"}

    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    # Store the shallowest model depth as mindepth
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float at the surface in the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],
    )

    # Combine Argo vertical movement kernel with builtin Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile for Zarr output
    output_file = pset.ParticleFile(
        name="argo_float.zarr",
        outputdt=timedelta(minutes=30),
        output_format="zarr",
    )

    # Execute the kernels for 30 days, with a 5-minute integration time step
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Load the Zarr file with xarray and parse the trajectory
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # Plot the 3D trajectory
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)  # Invert z-axis so depth is downward
    plt.show()


if __name__ == "__main__":
    main()
