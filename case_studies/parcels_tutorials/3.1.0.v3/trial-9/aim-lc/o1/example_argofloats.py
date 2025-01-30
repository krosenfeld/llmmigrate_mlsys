import parcels
from parcels import StatusCode  # For checking/using StatusCodes
from datetime import timedelta
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def ArgoVerticalMovement(particle, fieldset, time):
    """
    Kernel to mimic Argo-float-like vertical cycles through the water column.
    """
    driftdepth = 1000     # maximum drift depth (m)
    maxdepth = 2000       # deepest depth (m)
    vertical_speed = 0.10 # sink/rise speed (m/s)
    cycletime = 10 * 86400  # total duration of cycle (s)
    drifttime = 9 * 86400   # time the float drifts at driftdepth (s)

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
        # Phase 3: Rising toward surface
        particle.depth -= vertical_speed * particle.dt
        # e.g., sample temperature:  # fieldset.temp[time, particle.depth, particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # e.g., reset temperature: # particle.temp = np.nan
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting data at surface
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # Only update cycle_age if we haven't encountered a fatal error
    if particle.state == StatusCode.Evaluate:
        particle.cycle_age += particle.dt


class ArgoParticle(parcels.JITParticle):
    """
    A Particle class for Argo-like floats.
    cycle_phase: 0=initial descent, 1=drift, 2=descent to profile, 3=ascent, 4=surface
    cycle_age: time spent in the entire cycle
    drift_age: time spent drifting at 'driftdepth'
    """
    cycle_phase = parcels.Variable("cycle_phase", dtype=np.int32, initial=0)
    cycle_age = parcels.Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = parcels.Variable("drift_age", dtype=np.float32, initial=0.0)


def main():
    # Load the GlobCurrent data from the Parcels example dataset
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

    # The top layer in the hydrodynamic data (used as the 'surface')
    fieldset.mindepth = fieldset.U.depth[0]

    # Create a ParticleSet with one ArgoParticle at the surface in the Agulhas region
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine the ArgoVerticalMovement kernel with built-in AdvectionRK4
    kernels = ArgoVerticalMovement + pset.Kernel(parcels.AdvectionRK4)

    # Create a ParticleFile (in zarr format) to store output
    output_file = pset.ParticleFile(name="argo_float.zarr", outputdt=timedelta(minutes=30))

    # Run kernels for 30 days, writing output every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Read in the data using xarray and plot in 3D
    ds = xr.open_zarr("argo_float.zarr")
    # In Parcels output, the depth dimension is typically stored as 'z'
    x = ds["lon"][:].squeeze()
    y = ds["lat"][:].squeeze()
    z = ds["z"][:].squeeze()
    ds.close()

    plt.figure(figsize=(13, 10))
    ax = plt.axes(projection="3d")
    sc = ax.scatter(x, y, z, c=z, s=20, marker="o", cmap="viridis")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Depth (m)")
    ax.set_zlim(np.max(z), 0)  # Flip depth axis since ocean depth is negative downward
    plt.colorbar(sc, label="Depth (m)", shrink=0.65)
    plt.show()


if __name__ == "__main__":
    main()