###############################################################################
# Refactored Parcels code for Argo-style floats, maintaining original structure
###############################################################################

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Import Parcels library objects
import parcels
from parcels import ErrorCode
from datetime import timedelta


# Define the Kernel that mimics Argo-like vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # in meters
    maxdepth = 2000    # in meters
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    # Phase 0: descend to drift depth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: drift at depth for drifttime seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age
            particle.cycle_phase = 2

    # Phase 2: descend further to max depth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: ascend to surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: transmit at surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update cycle_age if the particle is in a state that still evaluates the kernel
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


# Define an ArgoParticle class with extra variables for cycle phase and timing
class ArgoParticle(parcels.JITParticle):
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load the GlobCurrent data (example dataset) for the Agulhas region
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filepattern = str(example_dataset_folder / "20*.nc")
    filenames = {"U": filepattern, "V": filepattern}
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Create a FieldSet from the netCDF data
    fieldset = parcels.FieldSet.from_netcdf(
        filenames, variables, dimensions, allow_time_extrapolation=True
    )

    # We assume the shallowest depth in the data is the "mindepth"
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one ArgoParticle in the Agulhas region
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],  # start longitude
        lat=[-31],  # start latitude
        depth=[0],  # surface
    )

    # Combine the Argo vertical movement kernel with the built-in RK4 advection
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Set up a ParticleFile to write output
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Run the kernels for 30 days, writing data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Visualize the trajectory from the Zarr output
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # depth is saved as 'z' in the Parcels output file

    ds.close()

    # Basic 3D plot of the float trajectory
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)  # invert z-axis for typical oceanographic perspective
    plt.title("Argo Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()