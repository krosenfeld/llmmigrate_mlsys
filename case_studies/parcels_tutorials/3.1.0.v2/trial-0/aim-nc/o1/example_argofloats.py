import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

# Import the relevant Parcels objects
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    StateCode,            # For checking if particle is in "Evaluate" state
    AdvectionRK4,
    ErrorCode
)


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum "drift" depth in m
    maxdepth = 2000    # maximum depth in m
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
        # If you had to sample a temperature field:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # Reset temperature or other variables if needed:
            # particle.temp = 0./0.
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update cycle_age only when the particle is in normal Evaluate mode
    if particle.state == StateCode.Evaluate:
        particle.cycle_age += particle.dt


# Custom Argo particle class
class ArgoParticle(JITParticle):
    # Phase of cycle:
    #   0 = initial descend, 1 = drift, 2 = profile descend,
    #   3 = profile ascend, 4 = transmit
    cycle_phase = None   # Will be defined as int32
    cycle_age = None     # Will be defined as float32
    drift_age = None     # Will be defined as float32


def main():
    # Define the variables in the Particle class with initial values
    ArgoParticle.define_variable("cycle_phase", np.int32, initial=0)
    ArgoParticle.define_variable("cycle_age", np.float32, initial=0.0)
    ArgoParticle.define_variable("drift_age", np.float32, initial=0.0)

    # Download and load the GlobCurrent data from example_data (Agulhas region)
    example_dataset_folder = FieldSet.download_example_dataset(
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
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # uppermost layer in the hydrodynamic data
    fieldset.mindepth = fieldset.U.depth[0]

    # Initiate one Argo float in the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0]
    )

    # Combine Argo vertical movement kernel with built-in Advection kernel
    # First, wrap ArgoVerticalMovement in a Parcels Kernel object
    argo_kernel = pset.Kernel(ArgoVerticalMovement)
    kernels = argo_kernel + AdvectionRK4

    # Create a ParticleFile object to store the output in zarr format
    output_file = pset.ParticleFile(
        name="argo_float.zarr",
        outputdt=timedelta(minutes=30),
        output_format="zarr"
    )

    # Now execute the kernels for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Plot the trajectory of the Argo float with netCDF4/xarray + matplotlib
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
    plt.colorbar(sc, ax=ax, label="Depth (m)")
    plt.show()


if __name__ == "__main__":
    main()