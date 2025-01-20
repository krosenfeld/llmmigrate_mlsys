
import numpy as np
from parcels import FieldSet, ParticleSet, AdvectionRK4, AdvectionAnalytical

def create_double_gyre_fieldset(times):
    """
    Create a FieldSet for the Double Gyre example.
    
    Parameters:
    times (numpy array): Time array in seconds
    
    Returns:
    FieldSet: The created FieldSet
    """
    U = np.zeros((times.size, 100, 200), dtype=np.float32)
    V = np.zeros((times.size, 100, 200), dtype=np.float32)
    
    for i in range(200):
        for j in range(100):
            x1 = i - 0.5
            x2 = j - 0.5
            for t in range(len(times)):
                time = times[t]
                U[t, j, i] = np.sin(np.pi * (x1 + time)) * np.cos(np.pi * x2)
                V[t, j, i] = -np.cos(np.pi * (x1 + time)) * np.sin(np.pi * x2)
    
    data = {"U": U, "V": V}
    dimensions = {"lon": np.arange(0, 200), "lat": np.arange(0, 100), "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def create_bickley_jet_fieldset(times):
    """
    Create a FieldSet for the Bickley Jet example.
    
    Parameters:
    times (numpy array): Time array in seconds
    
    Returns:
    FieldSet: The created FieldSet
    """
    U = np.zeros((times.size, 100, 200), dtype=np.float32)
    V = np.zeros((times.size, 100, 200), dtype=np.float32)
    
    for i in range(200):
        for j in range(100):
            x1 = i - 0.5
            x2 = j - 0.5
            for t in range(len(times)):
                time = times[t]
                f1 = np.exp(-1j * 2 * np.pi * 0.1 * time)
                f2 = np.exp(-1j * 2 * np.pi * 0.2 * time)
                f3 = np.exp(-1j * 2 * np.pi * 0.3 * time)
                F1 = f1 * np.exp(1j * 2 * np.pi * 0.1 * x1)
                F2 = f2 * np.exp(1j * 2 * np.pi * 0.2 * x1)
                F3 = f3 * np.exp(1j * 2 * np.pi * 0.3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * 2 * np.pi * 0.1 * F1, 1j * 2 * np.pi * 0.2 * F2, 1j * 2 * np.pi * 0.3 * F3]))
                U[t, j, i] = 1 / (np.cosh(x2) ** 2) + 2 * np.sinh(x2) / (np.cosh(x2) ** 3) * G
                V[t, j, i] = L * (1.0 / np.cosh(x2)) ** 2 * G_x
    
    data = {"U": U, "V": V}
    dimensions = {"lon": np.arange(0, 200), "lat": np.arange(0, 100), "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def run_double_gyre_example():
    """
    Run the Double Gyre example.
    """
    times = np.arange(0, 10, 1)
    fieldset = create_double_gyre_fieldset(times)
    
    pset = ParticleSet(fieldset=fieldset, pclass=None)
    pset.add_particles(x=[0.5], y=[0.5], time=times[0])
    
    kernel = AdvectionRK4
    pset.execute(kernel, endtime=times[-1], dt=1)

def run_bickley_jet_example():
    """
    Run the Bickley Jet example.
    """
    times = np.arange(0, 10, 1)
    fieldset = create_bickley_jet_fieldset(times)
    
    pset = ParticleSet(fieldset=fieldset, pclass=None)
    pset.add_particles(x=[0.5], y=[0.5], time=times[0])
    
    kernel = AdvectionAnalytical
    pset.execute(kernel, endtime=times[-1], dt=1)

if __name__ == "__main__":
    run_double_gyre_example()
    run_bickley_jet_example()
