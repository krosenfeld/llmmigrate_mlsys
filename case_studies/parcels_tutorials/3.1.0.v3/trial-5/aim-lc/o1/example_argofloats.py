import parcels
from parcels import ErrorCode
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel for Argo-like vertical movement using a 5-phase cycle:

    cycle_phase:
      0: sinking from surface to driftdepth
      1: drifting at driftdepth for drifttime
      2: sinking from driftdepth down to maxdepth
      3: rising from maxdepth to surface
      4: staying at surface until cycletime is reached

    The code uses particle_ddepth instead of directly assigning to particle.depth.
    """
    driftdepth = 1000  # maximum depth in m for drifting
    maxdepth = 2000    # maximum depth in m for deep profile
    vertical_speed = 0.10  # sink/rise speed in m/s
    cycletime = 10 * 86400  # total cycle time in seconds
    drifttime = 9 * 86400   # drift time in seconds at driftdepth

    # Read the current particle depth for logic checks
    # but do not assign to particle.depth directly in this kernel
    current_depth = particle.depth

    # PHASE 0: sink from surface to driftdepth
    if particle.cycle_phase == 0:
        particle_ddepth -= vertical_speed * particle.dt  # going down is negative ddepth
        next_depth = current_depth + particle_ddepth
        if next_depth <= driftdepth:
            # Recompute so that final depth = driftdepth
            overshoot = driftdepth - next_depth
            particle_ddepth += overshoot
            particle.cycle_phase = 1

    # PHASE 1: drift at driftdepth for drifttime
    elif particle.cycle_phase == 1:
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0
            particle.cycle_phase = 2

    # PHASE 2: sink from driftdepth to maxdepth
    elif particle.cycle_phase == 2:
        particle_ddepth -= vertical_speed * particle.dt  # sinking still negative
        next_depth = current_depth + particle_ddepth
        if next_depth <= maxdepth:
            overshoot = maxdepth - next_depth
            particle_ddepth += overshoot
            particle.cycle_phase = 3

    # PHASE 3: rise from maxdepth to surface
    elif particle.cycle_phase == 3:
        particle_ddepth += vertical_speed * particle.dt  # rising => positive
        next_depth = current_depth + particle_ddepth
        if next_depth >= fieldset.mindepth:  # mindepth is presumably 0 (surface)
            overshoot = next_depth - fieldset.mindepth
            particle_ddepth -= overshoot
            particle.cycle_phase = 4

    # PHASE 4: remain at surface until cycletime has elapsed
    elif particle.cycle_phase == 4:
        # No change in ddepth because we remain at surface
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only update cycle_age if the kernel is actually evaluated (i.e. no error)
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    A custom Particle class with variables to track phase, cycle age, and drift age:
      cycle_phase:  0..4 for each stage of the cycle
      cycle_age:    how long we have been in the cycle
      drift_age:    how long we have been drifting at driftdepth
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # 1) Load example GlobCurrent data in the Agulhas region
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

    # Store the uppermost layer depth in mindepth
    fieldset.mindepth = fieldset.U.depth[0]

    # 2) Create one ArgoParticle in the Agulhas Current
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[fieldset.mindepth],
    )

    # 3) Combine the Argo vertical movement with built-in AdvectionRK4
    #    The plus-operator merges these kernels into a single function
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # 4) Create ParticleFile for saving output
    output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

    # 5) Execute for 30 days, using 5-minute timesteps, saving every 30 min
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # 6) Plot the resulting float path in 3D
    ds = xr.open_zarr("argo_float.zarr")
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()  # depth is stored as 'z'
    ds.close()

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(x, y, z, c=z, s=20, marker="o")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)
    plt.show()


if __name__ == "__main__":
    main()