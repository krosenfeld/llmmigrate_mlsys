import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    ErrorCode,
    AdvectionRK4,
)

# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000.0       # maximum drift depth in meters
    maxdepth = 2000.0         # maximum profile depth in meters
    vertical_speed = 0.10     # sinking/rising speed in m/s
    cycletime = 10 * 86400    # total time of cycle (seconds)
    drifttime = 9 * 86400     # time spent drifting at driftdepth (seconds)

    # Phase 0: Sinking to driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Stay drifting at driftdepth for drifttime
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0
            particle.cycle_phase = 2

    # Phase 2: Sink further to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Rise back to surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Transmit at surface until cycletime reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

    # Always accumulate cycle time
    particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """Custom Particle for Argo-like floats with cycling condition."""
    # cycle_phase: 0=init_descend, 1=drift, 2=profile_descend, 3=profile_ascend, 4=transmit
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download and load the GlobCurrent data in the Agulhas region from example_data
    data_folder = parcels.download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{data_folder}/20*.nc",
        "V": f"{data_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Define a reference shallow depth (surface) for the field
    # Since GlobCurrent is 2D, just set mindepth to 0
    fieldset.mindepth = 0.0

    # Initialize one Argo float in the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine Argo vertical movement kernel with built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile object to store the output (Zarr format for xarray)
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Run the simulation for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Now open and plot the resulting Zarr file using xarray and matplotlib
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_title("Argo Float Trajectory")
    # Flip the z-axis to have the surface on top
    ax.set_zlim(np.nanmax(z), np.nanmin(z))
    plt.colorbar(sc, label="Depth (m)", pad=0.1)
    plt.show()


if __name__ == "__main__":
    main()