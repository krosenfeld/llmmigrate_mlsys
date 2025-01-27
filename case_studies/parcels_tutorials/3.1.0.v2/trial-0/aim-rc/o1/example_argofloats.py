from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    Variable,
    ErrorCode,
    AdvectionRK4,
    download_example_dataset,
)


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel mimicking an Argo float's vertical cycling:
      - Sinking to a drift depth,
      - Drifting at depth,
      - Sinking further to maximum depth,
      - Rising to the surface,
      - Transmitting at the surface,
      - Then repeating.
    """
    # User-configurable parameters
    driftdepth = 1000.0       # Intermediate drift depth in meters
    maxdepth = 2000.0        # Maximum profiling depth in meters
    vertical_speed = 0.10     # Vertical rise/sink speed in m/s
    cycletime = 10 * 86400.0  # Total cycle time in seconds (10 days)
    drifttime = 9 * 86400.0   # Time spent drifting at driftdepth

    # Phase-based logic
    if particle.cycle_phase == 0:
        # Phase 0: sink to driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: remain at driftdepth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0.0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: sink further from driftdepth to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: ascend from maxdepth to surface
        particle.depth -= vertical_speed * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: stay at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0.0

    # Only increment cycle_age if the particle is evaluated (i.e. not out-of-bounds)
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(JITParticle):
    """
    ArgoParticle extends JITParticle with additional variables to track
    the cycling phase, time spent at drift depth, etc.
    """
    # cycle_phase legend:
    #  0: initial descent to driftdepth
    #  1: drifting at driftdepth
    #  2: sinking further to maximum depth
    #  3: rising to surface
    #  4: transmitting at surface
    cycle_phase = Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # 1) Download and create the FieldSet
    data_folder = download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{data_folder}/20*.nc",
        "V": f"{data_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lon": "lon", "lat": "lat", "time": "time"}

    # Load the velocity field
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)
    # The shallowest depth in these data is:
    fieldset.mindepth = fieldset.U.depth[0]

    # 2) Create a ParticleSet with one ArgoParticle
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],    # in degrees
        lat=[-31],   # in degrees
        depth=[0],   # at surface
    )

    # 3) Combine Argo kernel with AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # 4) Execute kernel for 30 days, saving output every 30 minutes
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # 5) Plot results from the zarr output with xarray + matplotlib
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    # 6) 3D scatter plot of the float trajectory
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim([float(np.max(z)), 0.0])  # invert depth axis
    plt.colorbar(sc, ax=ax, label="Depth (m)")
    plt.title("Argo Float Trajectory in 3D")
    plt.show()


if __name__ == "__main__":
    main()