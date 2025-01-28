##############################################################################
# Refactored code maintaining compatibility with the updated Parcels library #
##############################################################################

import parcels
from parcels import ErrorCode  # Added for reference to ErrorCode.Evaluate
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    """
    A custom kernel to mimic an Argo float cycle:
      - Phase 0: Sinking from surface to a drift depth.
      - Phase 1: Drifting at depth for a given duration.
      - Phase 2: Sinking further to deepest depth for profiling.
      - Phase 3: Rising to the surface.
      - Phase 4: Transmitting at the surface until the next cycle.

    The kernel transitions through these phases based on 'cycle_phase' and
    tracks timing of each phase using 'cycle_age' and 'drift_age'.
    """

    # Configuration parameters
    driftdepth = 1000     # intermediate drift depth in meters
    maxdepth = 2000       # maximum depth in meters
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total time of a full cycle in seconds
    drifttime = 9 * 86400   # deep-drift portion in seconds

    # Phase 0: Descend from surface to driftdepth
    if particle.cycle_phase == 0:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    # Phase 1: Drift at constant depth for 'drifttime'
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    # Phase 2: Descend further from driftdepth to maxdepth
    elif particle.cycle_phase == 2:
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    # Phase 3: Ascend from maxdepth to surface
    elif particle.cycle_phase == 3:
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            # clamp the depth at the surface
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    # Phase 4: Transmit at the surface until cycletime is reached
    elif particle.cycle_phase == 4:
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Update the 'cycle_age' if the kernel is actively evaluating the particle
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    Custom Parcels Particle class for Argo floats,
    adding variables to track cyclical movement and timing.
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    """
    Main execution to demonstrate the Argo float-like cycle:
      1) Download or load example GlobCurrent data.
      2) Create a FieldSet from the data.
      3) Create a ParticleSet with a single ArgoParticle at the surface.
      4) Define kernels for vertical movement + advection.
      5) Execute the kernels for 30 days.
      6) Plot the 3D trajectory of the float from the saved zarr file.
    """

    # Load the GlobCurrent data (Agulhas region) from included example data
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

    fieldset = parcels.FieldSet.from_netcdf(filenames, variables, dimensions)
    # Record the shallowest model depth for the 'surface'
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a single Argo-like float at the surface in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0.0],
    )

    # Construct a combined kernel: vertical movement + built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Define a ParticleFile to store output, with half-hourly sampling
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernel for 30 days, outputting particle data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Reading back the trajectory from the zarr output for plotting
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # Plot the trajectory in 3D
    fig = plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.nanmax(z), 0)  # Depth typically goes down from surface
    plt.colorbar(sc, label="Depth (m)")
    plt.title("Argo-like float trajectory in 3D")
    plt.show()


if __name__ == "__main__":
    main()