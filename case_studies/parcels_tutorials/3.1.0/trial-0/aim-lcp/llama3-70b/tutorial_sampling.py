
# ... (rest of the code remains the same)

def sample_kernel(particle, fieldset, time):
    try:
        particle.temperature = fieldset.T[time, particle.depth_level, particle.lon, particle.lat]
    except (ValueError, IndexError, RuntimeError):
        # Handle exceptions raised by Parcels
        pass

# ... (rest of the code remains the same)

def SampleVel_correct(particle, fieldset, time):
    try:
        u, v = fieldset.UV[time, particle.depth_level, particle.lon, particle.lat]
    except (ValueError, IndexError, RuntimeError):
        # Handle exceptions raised by Parcels
        pass

# ... (rest of the code remains the same)
