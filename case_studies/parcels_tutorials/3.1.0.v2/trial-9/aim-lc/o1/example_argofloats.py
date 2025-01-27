import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import parcels
from parcels import ErrorCode
from datetime import timedelta


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum depth (m) at which the float drifts
    maxdepth = 2000    # maximum depth (m) to descend for a deeper profile
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking until depth == driftdepth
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
        # Phase 3: Rising to surface
        particle.depth -= vertical_speed * particle.dt
        # If you'd like, you could sample temperature here, e.g.:
        #   particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = float('nan')
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only update cycle_age if the particle is in "Evaluate" mode (i.e. no error).
    # If you need a different error-recovery strategy, adapt this condition accordingly.
    if particle.exception == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    Custom Particle class for Argo-like floats.
    
    cycle_phase: 0 -> initial descend
                 1 -> drift at driftdepth
                 2 -> deeper descend
                 3 -> ascend
                 4 -> surface/transmit
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age   = parcels.Variable("cycle_age",   dtype=np.float32, initial=0.0)
    drift_age   = parcels.Variable("drift_age",   dtype=np.float32, initial=0.0)
    # If you'd like to store temperature, you could add:
    # temp = parcels.Variable("temp", dtype=np.float32, initial=np.nan)


def main():
    # Example dataset folder from Parcels: GlobCurrent data in the Agulhas region
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Filenames for U and V components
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

    # Create the FieldSet from the GlobCurrent NetCDF files
    fieldset = parcels.FieldSet.from_netcdf(
        filenames, variables, dimensions
    )

    # mindepth is the first (shallowest) layer in the FieldSet data
    fieldset.mindepth = fieldset.U.depth[0]

    # Initialize a single ArgoParticle in the Agulhas Current at the surface
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],   # example longitude
        lat=[-31],  # example latitude
        depth=[0]
    )

    # Combine the vertical-movement kernel with a standard advection kernel
    # For multiple advection timesteps, you might also chain other kernels here.
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create an output file (Zarr) for storing the float trajectory
    output_file = pset.ParticleFile(
        name="argo_float",
        outputdt=timedelta(minutes=30)
    )

    # Run the model for 30 days, stepping 5 minutes at a time,
    # and writing output every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file
    )

    # Read the resulting trajectory data from the output and plot it
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    plt.figure(figsize=(12, 8))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, cmap="viridis", s=20)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    plt.title("Simulated Argo Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()
