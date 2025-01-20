
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode
import numpy as np

def create_double_gyre_fieldset(times, lon, lat):
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - 0.5
            x2 = lat[j] - 0.5
            for t in range(len(times)):
                time = times[t]

                U[t, j, i] = np.sin(np.pi * x1) * np.cos(np.pi * x2)
                V[t, j, i] = -np.cos(np.pi * x1) * np.sin(np.pi * x2)

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat")
    return fieldset

times = np.arange(0, 10, 1)
lon = np.linspace(-2, 2, 100)
lat = np.linspace(-2, 2, 100)

fieldset = create_double_gyre_fieldset(times, lon, lat)

pset = ParticleSet(fieldset, JITParticle, lon=lon[::5], lat=lat[::5])
output_file = pset.ParticleFile("double_gyre.par", outputdt=1)
pset.execute(AdvectionRK4, dt=0.01, runtime=10, output_file=output_file)
