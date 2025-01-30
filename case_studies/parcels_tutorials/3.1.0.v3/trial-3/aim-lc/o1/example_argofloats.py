"""Refactored code to follow current Parcels best practices for updating particle positions
and maintaining library compatibility, while preserving the same overall structure,
style, and functionality.
"""

import parcels
from parcels import ErrorCode  # To reference custom status codes, e.g. ErrorCode.Evaluate
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """Kernel that mimics Argo-style vertical cycling.

    Uses a 5-phase cycle:
    0: initial descent to driftdepth
    1: drift at that depth for drifttime
    2: further descent to maxdepth
    3: ascent to surface
    4: transmit at surface until cycletime complete

    This refactor avoids directly reassigning to particle.depth, and instead uses
    particle_ddepth to ensure consistency with the Parcels built-in kernel loop.
    """
    driftdepth = 1000.0  # maximum \"drift\" depth (m)
    maxdepth = 2000.0    # deepest depth (m)
    vertical_speed = 0.10  # sink/rise speed (m/s)
    cycletime = 10 * 86400  # total cycle time
    drifttime = 9 * 86400   # deep-drift time

    # For convenience in checking thresholds
    proposed_depth = particle.depth + particle_ddepth

    if particle.cycle_phase == 0:
        # Phase 0: Sinking from surface to driftdepth
        newdepth = proposed_depth + vertical_speed * particle.dt
        if newdepth >= driftdepth:
            # Snap exactly to driftdepth and advance phase
            particle_ddepth += (driftdepth - proposed_depth)
            particle.cycle_phase = 1
        else:
            particle_ddepth += vertical_speed * particle.dt

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at driftdepth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further from driftdepth to maxdepth
        newdepth = proposed_depth + vertical_speed * particle.dt
        if newdepth >= maxdepth:
            # Snap exactly to maxdepth and advance phase
            particle_ddepth += (maxdepth - proposed_depth)
            particle.cycle_phase = 3
        else:
            particle_ddepth += vertical_speed * particle.dt

    elif particle.cycle_phase == 3:
        # Phase 3: Rising from maxdepth to surface
        newdepth = proposed_depth - vertical_speed * particle.dt
        if newdepth <= fieldset.mindepth:
            # Snap exactly to surface and advance phase
            particle_ddepth += (fieldset.mindepth - proposed_depth)
            particle.cycle_phase = 4
        else:
            particle_ddepth -= vertical_speed * particle.dt

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        # Here, no depth changes. Just wait out the cycle_time.
        pass

    # If the kernel is running normally, we still add to cycle_age
    # but only if the kernel hasn't encountered a fatal error
    # (e.g. an interpolation error that sets state >= 50).
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt
        # Once cycletime is exceeded, reset to phase 0
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0


class ArgoParticle(parcels.JITParticle):
    """Custom Particle class for an Argo float cycling pattern."""
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    """Main function to set up and run the Parcels simulation."""
    # Load example global current data from the built-in Parcels sample dataset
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
    # Define the uppermost layer's depth
    fieldset.mindepth = fieldset.U.depth[0]

    # Initialize one Argo float at the surface in the Agulhas region
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0]
    )

    # Combine our custom Argo vertical movement kernel with built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create an output file for storing the trajectory data
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # Execute the kernels for 30 days, stepping every 5 minutes
    pset.execute(kernels, runtime=timedelta(days=30), dt=timedelta(minutes=5), output_file=output_file)

    # Load the output from zarr and make a simple 3D plot of the path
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
    plt.show()


if __name__ == "__main__":
    main()
