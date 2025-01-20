
import numpy as np
from parcels import FieldSet, ParticleSet, JITParticle, Kernel, AdvectionRK4
from datetime import timedelta
import matplotlib.pyplot as plt
import xarray as xr

# Load the GlobCurrent data in the Agulhas region from the example_data
example_dataset_folder = "path/to/example/data"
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
fieldset.mindepth = fieldset.U.depth[0]  # uppermost layer in the hydrodynamic data

# Define a new Particle type including extra Variables
class ArgoParticle(JITParticle):
    cycle_phase = Variable("cycle_phase", dtype=np.int32, initial=0.0)
    cycle_age = Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = Variable("drift_age", dtype=np.float32, initial=0.0)

# Define the Argo vertical movement kernel
def ArgoVerticalMovement(particle, fieldset):
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt  # update cycle_age

    if particle.cycle_phase == 0:
        # Phase 0: Initial descent
        particle.depth += 1 * particle.dt
        if particle.depth >= 100:
            particle.cycle_phase = 1
    elif particle.cycle_phase == 1:
        # Phase 1: Drifting at depth for some time
        particle.drift_age += particle.dt
        if particle.drift_age >= 3600:
            particle.drift_age = 0  # reset drift_age for next cycle
            particle.cycle_phase = 2
    elif particle.cycle_phase == 2:
        # Phase 2: Sinking further to maxdepth
        particle.depth += 1 * particle.dt
        if particle.depth >= 200:
            particle.cycle_phase = 3
    elif particle.cycle_phase == 3:
        # Phase 3: Rising with vertical_speed until at surface
        particle.depth -= 1 * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4
    elif particle.cycle_phase == 4:
        # Phase 4: Transmitting at surface until cycletime is reached
        if particle.cycle_age > 86400:
            particle.cycle_phase = 0
            particle.cycle_age = 0

# Initiate one Argo float in the Agulhas Current
pset = ParticleSet(fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0])

# Combine Argo vertical movement kernel with built-in Advection kernel
kernels = Kernel(ArgbVerticalMovement) + pset.Kernel(AdvectionRK4)

# Create a ParticleFile object to store the output
output_file = pset.ParticleFile(name="argo_float", outputdt=timedelta(minutes=30))

# Now execute the kernels for 30 days, saving data every 30 minutes
pset.execute(
    kernels,
    runtime=timedelta(days=30),
    dt=timedelta(minutes=5),
    output_file=output_file,
)

# Now we can plot the trajectory of the Argo float with some simple calls to netCDF4 and matplotlib

ds = xr.open_zarr("argo_float.zarr")
x = ds["lon"][:].squeeze()
y = ds["lat"][:].squeeze()
z = ds["z"][:].squeeze()
ds.close()

fig = plt.figure(figsize=(13, 10))
ax = plt.axes(projection="3d")
cb = ax.scatter(x, y, z, c=z, s=20, marker="o")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_zlabel("Depth (m)")
ax.set_zlim(np.max(z), 0)
plt.savefig("../figures/ArgoFloat.png")
