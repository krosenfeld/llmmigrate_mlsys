
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import parcels
# If you want to use any specific ErrorCode actions, import them explicitly:
# from parcels import ErrorCode

# Define a Kernel that mimics an Argo-like vertical movement cycle
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000      # target intermediate drift depth (m)
    maxdepth = 2000        # deepest profiling depth (m)
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400 # total cycle length in seconds
    drifttime = 9 * 86400  # time spent drifting at driftdepth
    
    # Phase 0: Sinking to drift depth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drifting at that depth
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift timer
            particle.cycle_phase = 2

    # Phase 2: Sinking further to the maximum depth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rising back to the surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Transmitting at surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # During any kernel evaluation, particles get older in their cycle
    particle.cycle_age += particle.dt


# Define a custom Particle class to store extra variables    
class ArgoParticle(parcels.JITParticle):
    # cycle_phase: 0=descend to driftdepth, 1=drift, 2=descend deeper, 
    #              3=ascend, 4=surface/transmit
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Load GlobCurrent example data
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
    
    # Create the FieldSet from NetCDF data
    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)

    # Save the shallowest model depth as the 'surface' for reference
    fieldset.mindepth = fieldset.U.depth[0]
    
    # Initialize one particle in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )
    
    # Combine the Argo vertical-movement kernel with the built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)
    
    # Create a ParticleFile with Zarr format for storing trajectories
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))
    
    # Execute the kernel for 30 days, writing output every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )
    
    # Load the output data via xarray/open_zarr
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()
    
    # Now plot in 3D: the trajectory with color = depth
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.title("Argo-like float trajectory")
    plt.show()


if __name__ == "__main__":
    main()
