"""
Refactored code for compatibility with modern Parcels versions,
while maintaining original structure and functionality.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import parcels
from parcels import FieldSet, ParticleSet, JITParticle, ErrorCode
from datetime import timedelta


def ArgoVerticalMovement(particle, fieldset, time):
    """
    A Kernel that mimics the vertical movement cycle of an Argo float.

    Parameters
    ----------
    particle : parcels.Particle
        The particle for which the kernel is evaluated.
    fieldset : parcels.FieldSet
        The fieldset containing any fields required by this kernel.
    time : float
        The current time of the model run (in seconds).
    """
    driftdepth = 1000  # maximum depth for drifting, in meters
    maxdepth = 2000  # maximum depth, in meters
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400  # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth for drifttime
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising back to surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Loiter at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only increase cycle_age when Parcels sets state to Evaluate
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """
    Particle class for an Argo float, with additional Variables to track
    its cyclical vertical movement.
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Download example GlobCurrent data
    example_dataset_folder = parcels.download_example_dataset("GlobCurrent_example_data")

    # Setup file paths, variables, and dimensions
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}

    # Create a FieldSet for the region
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Use the uppermost layer in the hydrodynamic data as mindepth
    fieldset.mindepth = fieldset.U.depth[0]

    # Create an Argo float ParticleSet at the surface (depth=0)
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the custom vertical movement kernel with built-in Advection
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create an output file for storing the results
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernels for 30 days
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Open the resulting zarr file and read in data for visualization
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # Parcels outputs depth in a var named 'z'
    ds.close()

    # Plotting the 3D trajectory
    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)
    plt.colorbar(sc, label="Depth (m)", shrink=0.5)
    plt.title("Argo float 3D trajectory")
    plt.show()


if __name__ == "__main__":
    main()
