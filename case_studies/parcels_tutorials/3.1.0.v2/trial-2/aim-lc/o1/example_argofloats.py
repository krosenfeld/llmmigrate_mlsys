"""
Refactored Argo-float-style Parcels script, compatible with recent versions of Parcels.
Maintains the overall structure, style, and functionality of the original code.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import parcels
from parcels import JITParticle, FieldSet, ParticleSet, AdvectionRK4, ErrorCode
from datetime import timedelta


# Define the new Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel that simulates a simplified Argo-like float cycle:
      - Sinking to a drifting depth
      - Drifting at constant depth for a set time
      - Sinking further to a maximum depth
      - Rising to the surface
      - Transmitting data for the remainder of cycle
    """

    # Some parameters for the simplified Argo cycle
    driftdepth = 1000       # Drifting depth in meters
    maxdepth = 2000         # Maximum profiling depth in meters
    vertical_speed = 0.10   # Speed (m/s) for both sinking and rising
    cycletime = 10 * 86400  # Total time of one full cycle in seconds
    drifttime = 9 * 86400   # Time spent at drifting depth in seconds

    # Cycle phases:
    #   0: Sinking to driftdepth
    #   1: Drifting at driftdepth
    #   2: Sinking further to maxdepth
    #   3: Rising to the surface
    #   4: Transmitting at surface
    if particle.cycle_phase == 0:
        # Phase 0: Sinking to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth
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
        # Phase 3: Rising to surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Always update the cycle_age if the particle is still active
    # This example increments cycle_age whenever the particle is in a normal (successful) state
    # If a particle left the domain or triggered an error, parcels would set an ErrorCode.
    if particle.state in [ErrorCode.Success, ErrorCode.Evaluate, ErrorCode.Repeat]:
        particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """
    Particle class for an Argo-like float.
    cycle_phase: The current phase of the cycle (0 -> 4)
    cycle_age:   The time spent (in seconds) in the current cycle.
    drift_age:   The time spent (in seconds) drifting at driftdepth.
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    """
    Main function that:
      1) Downloads and loads a subset of the GlobCurrent data.
      2) Creates an Argo-like float.
      3) Runs a kernel that combines the ArgoVerticalMovement with AdvectionRK4.
      4) Saves output and plots the 3D trajectory of the float.
    """

    # ------------------------------------------------------------------------
    # 1) Load the GlobCurrent data from parcels example data
    # ------------------------------------------------------------------------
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

    fieldset = FieldSet.from_netcdf(
        filenames,
        variables,
        dimensions,
    )

    # For this example, we assume the uppermost layer is at index depth[0].
    # We store that value in a FieldSet constant "mindepth" so that we can
    # reference it in the kernel. This is typically 0 or near-surface in many datasets.
    fieldset.mindepth = fieldset.U.depth[0]

    # ------------------------------------------------------------------------
    # 2) Create a single Argo-like float (ArgoParticle) in the Agulhas region
    # ------------------------------------------------------------------------
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # ------------------------------------------------------------------------
    # 3) Combine the Argo vertical kernel with standard advection
    # ------------------------------------------------------------------------
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile for output, writing every 30 minutes
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Run for 30 days, with 5-minute timesteps
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # ------------------------------------------------------------------------
    # 4) Plot the results in 3D (lon, lat, depth)
    # ------------------------------------------------------------------------
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    # Color points by depth
    p = ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    # Flip the z-axis to show ocean surface at top
    ax.set_zlim(z.max(), z.min())
    plt.colorbar(p, label="Depth (m)")
    plt.title("Argo-style Float Trajectory")
    plt.show()


if __name__ == "__main__":
    main()