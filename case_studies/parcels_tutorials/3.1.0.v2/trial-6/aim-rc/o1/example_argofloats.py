import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from datetime import timedelta
from mpl_toolkits.mplot3d import Axes3D  # noqa
import parcels


# Custom Argo-like Kernel: cycles a particle from the surface to 2000 m, drifts at depth,
# then returns it to the surface, mimicking an Argo float cycle.
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000       # depth at which main drift occurs (in m)
    maxdepth = 2000         # deepest profiling depth (in m)
    vertical_speed = 0.10   # sink/rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds (e.g., 10 days)
    drifttime = 9 * 86400   # drift time in seconds (e.g., 9 days at driftdepth)

    # Phase 0: Sink from surface to driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drift at driftdepth for 'drifttime' seconds
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift clock
            particle.cycle_phase = 2

    # Phase 2: Sink from driftdepth to maxdepth (starts a profile)
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rise from maxdepth to the surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth or particle.depth < 0:
            # Ensure the particle cannot go above surface
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Surface transmission, remain at surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Accumulate overall cycle time
    particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    Simple Argo Particle with four extra Variables:
      1) cycle_phase: int storing which of the 5 phases the float is in.
      2) cycle_age:   float that accumulates total cycle time.
      3) drift_age:   float that accumulates drift time at driftdepth.
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.)


def main():
    # Download and load example GlobCurrent data in the Agulhas region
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

    # Create the FieldSet from the NetCDF files
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)
    # We define mindepth as the shallowest available layer in the data
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a single ArgoFloat near the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],
    )

    # Combine Argo vertical movement kernel with the built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Output file will store the trajectory data at 30-min intervals
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute for 30 days, with a 5-minute timestep
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now open the output data (argo_float.zarr) with xarray
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()   # "z" in Parcels is typically positive downward
    ds.close()

    # Quick 3D scatter plot of the float over time
    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    plt.title("Argo Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()