###############################################################################
# Note: This refactored code is meant to run with the modern Parcels library. #
# It preserves the same overall structure and functionality as the original,  #
# including variable names and logic.                                         #
###############################################################################

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta
from mpl_toolkits.mplot3d import Axes3D  # Needed for 3D plotting
import parcels
from parcels import (FieldSet, ParticleSet, ErrorCode, AdvectionRK4,
                     JITParticle)  # Importing essentials

# ----------------------------------------------------------------------------
# Define the Kernel that handles Argo-like vertical movement
# ----------------------------------------------------------------------------
def ArgoVerticalMovement(particle, fieldset, time):
    """
    Mimics an Argo float: 
      - sinking, then drifting at depth, then a deeper sink, 
      then rising to the surface, and finally transmitting. 
    """
    # Key cycle parameters
    driftdepth = 1000     # Drift depth in meters
    maxdepth   = 2000     # Max depth in meters
    vertical_speed = 0.10 # Sink/rise speed in m/s
    cycletime  = 10 * 86400  # Total time of cycle (seconds)
    drifttime  = 9 * 86400   # Drifting time at driftdepth (seconds)

    if particle.cycle_phase == 0:
        # Phase 0: Sink until reaching driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drift at driftdepth for drifttime
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sink further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rise to the surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Remain at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only increase cycle_age if the Particle is being evaluated (i.e., not errored out).
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


# ----------------------------------------------------------------------------
# Define a custom Particle class to store extra variables
# ----------------------------------------------------------------------------
class ArgoParticle(JITParticle):
    """
    A custom Particle to hold states:
      - cycle_phase: 0..4
      - cycle_age: time (sec) in the current cycle
      - drift_age: time (sec) drifting at specified depth
    """
    cycle_phase = parcels.Variable('cycle_phase', dtype=np.int32, initial=0)
    cycle_age   = parcels.Variable('cycle_age',   dtype=np.float32, initial=0.)
    drift_age   = parcels.Variable('drift_age',   dtype=np.float32, initial=0.)


# ----------------------------------------------------------------------------
# Main execution routine
# ----------------------------------------------------------------------------
def main():
    # Load example hydrodynamic data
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
    
    # Create the FieldSet
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    
    # Record the topmost available depth (to ensure we don't go above the surface)
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one ArgoParticle
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],  # Start longitude
        lat=[-31], # Start latitude
        depth=[0], # Start at surface
    )

    # Combine custom Kernel with built-in Advection
    kernels = pset.Kernel(ArgoVerticalMovement) + pset.Kernel(AdvectionRK4)
    
    # Create output file to store results
    ofile = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))
    
    # Execute for 30 days, storing output every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=ofile,
    )

    # Plot results from the zarr output
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # In Parcels, 'z' corresponds to depth
    ds.close()

    # 3D Plot of the trajectory
    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(z.max(), 0)      # Depth axis from deeper to shallower
    plt.colorbar(sc, label="Depth (m)")
    plt.title("Argo Float Trajectory")
    plt.show()


# ----------------------------------------------------------------------------
# Standard Python idiom for calling main.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    main()