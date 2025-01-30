import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import parcels
from parcels import FieldSet, ParticleSet, JITParticle, StatusCode, AdvectionRK4
from datetime import timedelta


# Define the Kernel that mimics Argo float vertical cycling
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum 'intermediate' drift depth in m
    maxdepth = 2000    # maximum submergence depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking from surface to drift depth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth for drifttime
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising back to the surface
        particle.depth -= vertical_speed * particle.dt
        # If you want to sample temperature at this point, uncomment below:
        # particle.temp = fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # particle.temp = 0./0.  # Example: reset temperature to NaN at cycle end
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime completes
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only accumulate cycle_age if the Kernel has not reported an irrecoverable error
    # In updated Parcels versions, 'Evaluate' is now in StatusCode
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


# Create a custom Particle class with relevant cycle variables
class ArgoParticle(JITParticle):
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)
    # Optionally, track temperature if your fieldset has a temp field:
    # temp = parcels.Variable("temp", dtype=np.float32, initial=np.nan)


def main():
    # Load the example GlobCurrent data (in the Agulhas region)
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

    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    # Set a 'surface' or minimal depth reference
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one ArgoParticle at the ocean surface
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the custom Argo vertical-movement kernel with built-in Advection
    kernels = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(AdvectionRK4)

    # Create output file, here stored in Zarr format
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute for 30 days, writing data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Once done, open trajectory data and do a 3D plot
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # 'depth' is saved under 'z' in Parcels output
    ds.close()

    # Quick 3D scatter plot using matplotlib
    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    plt.show()


if __name__ == "__main__":
    main()