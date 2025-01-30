import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import timedelta

# For Parcels >= 3.1.0, import these objects from parcels
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    StateCode,
    AdvectionRK4,
    download_example_dataset,
)

# Define the Kernel that mimics Argo vertical movement
def ArgoVerticalMovement(particle, fieldset, time):
    driftdepth = 1000  # maximum drift depth in m
    maxdepth = 2000    # maximum profile depth in m
    vertical_speed = 0.10  # sink and rise speed in m/s
    cycletime = 10 * 86400  # total time of cycle in seconds
    drifttime = 9 * 86400   # time of deep drift in seconds

    if particle.cycle_phase == 0:
        # Phase 0: Sinking with vertical_speed until depth is driftdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= driftdepth:
            particle.cycle_phase = 1

    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for drifttime seconds
        particle.drift_age += particle.dt
        if particle.drift_age >= drifttime:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += vertical_speed * particle.dt
        if particle.depth >= maxdepth:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:
        # Phase 3: Rising with vertical_speed until at surface
        particle.depth -= vertical_speed * particle.dt
        # If you had a temperature field: 
        #   particle.temp = fieldset.temp[time, particle.depth, 
        #                                 particle.lat, particle.lon]
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            # Reset temperature to NaN at end of sampling cycle, e.g.:
            #   particle.temp = 0./0.
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > cycletime:
            particle.cycle_phase = 0
            particle.cycle_age = 0

    # In newer Parcels, the “Evaluate” state code is stored in StateCode
    if particle.state == StateCode.Evaluate:
        particle.cycle_age += particle.dt  # update cycle_age


class ArgoParticle(JITParticle):
    # cycle_phase: 0=init_descend, 1=drift, 2=profile_descend, 3=profile_ascend, 4=transmit
    cycle_phase = None
    cycle_age = None
    drift_age = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cycle_phase = 0
        self.cycle_age = 0.0
        self.drift_age = 0.0


def main():
    # Download and load the GlobCurrent data in the Agulhas region
    example_dataset_folder = download_example_dataset("GlobCurrent_example_data")
    filenames = {
        "U": f"{example_dataset_folder}/20*.nc",
        "V": f"{example_dataset_folder}/20*.nc",
    }
    variables = {
        "U": "eastward_eulerian_current_velocity",
        "V": "northward_eulerian_current_velocity",
    }
    dimensions = {"lat": "lat", "lon": "lon", "time": "time"}
    fieldset = FieldSet.from_netcdf(filenames, variables, dimensions)

    # Set the uppermost layer in the hydrodynamic data as “mindepth”
    fieldset.mindepth = fieldset.U.grid.depth[0]

    # Create one Argo float in the Agulhas Current
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=ArgoParticle,
        lon=[32],
        lat=[-31],
        depth=[0],
    )

    # Combine Argo vertical movement kernel with the built-in Advection kernel
    kernels = ArgoVerticalMovement + pset.Kernel(AdvectionRK4)

    # Create a ParticleFile object for Zarr output
    output_file = pset.ParticleFile(
        name="argo_float.zarr",
        outputdt=timedelta(minutes=30),
    )

    # Run the kernels for 30 days, saving data every 30 minutes
    pset.execute(
        kernels,
        runtime=timedelta(days=30),
        dt=timedelta(minutes=5),
        output_file=output_file,
    )

    # Plot the resulting trajectory of the Argo float in 3D
    ds = xr.open_zarr("argo_float.zarr")  # Open the Zarr store created above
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
    plt.colorbar(sc, label="Depth (m)", shrink=0.5, pad=0.1)
    plt.show()


if __name__ == "__main__":
    main()