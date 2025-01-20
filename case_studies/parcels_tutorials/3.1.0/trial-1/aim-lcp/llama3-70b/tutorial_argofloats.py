
import numpy as np
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode
from parcels.tools.converters import convert_fillvalue_to_nan
from datetime import timedelta

# Load the GlobCurrent data in the Agulhas region from the example_data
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
fieldset.mindepth = fieldset.U.depth[0]  # uppermost layer in the hydrodynamic data


# Define a new Particle type including extra Variables
class ArgoParticle(JITParticle):
    # Phase of cycle: init_descend=0, drift=1, profile_descend=2, profile_ascend=3, transmit=4
    cycle_phase = Variable("cycle_phase", dtype=np.int32, initial=0.0)
    cycle_age = Variable("cycle_age", dtype=np.float32, initial=0.0)
    drift_age = Variable("drift_age", dtype=np.float32, initial=0.0)


# Initiate one Argo float in the Agulhas Current
pset = ParticleSet(
    fieldset=fieldset, pclass=ArgoParticle, lon=[32], lat=[-31], depth=[0]
)

def ArgoVerticalMovement(particle, fieldset, time):
    if particle.state == ErrorCode.Evaluate:
        particle.cycle_age += particle.dt  # update cycle_age

    if particle.depth < fieldset.mindepth:
        particle.depth = fieldset.mindepth

    if particle.cycle_phase == 0:  # init_descend
        particle.depth += 0.1 * particle.dt
        if particle.depth >= 100:
            particle.cycle_phase = 1
            particle.drift_age = 0

    elif particle.cycle_phase == 1:  # drift
        particle.drift_age += particle.dt
        if particle.drift_age >= 3600 * 24 * 10:  # 10 days
            particle.drift_age = 0
            particle.cycle_phase = 2

    elif particle.cycle_phase == 2:  # profile_descend
        particle.depth += 0.1 * particle.dt
        if particle.depth >= 2000:
            particle.cycle_phase = 3

    elif particle.cycle_phase == 3:  # profile_ascend
        particle.depth -= 0.1 * particle.dt
        if particle.depth <= fieldset.mindepth:
            particle.depth = fieldset.mindepth
            particle.cycle_phase = 4

    elif particle.cycle_phase == 4:  # transmit
        if particle.cycle_age > 3600 * 24 * 30:  # 30 days
            particle.cycle_phase = 0
            particle.cycle_age = 0


# combine Argo vertical movement kernel with built-in Advection kernel
kernels = pset.Kernel(AdvectionRK4) + ArgoVerticalMovement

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
