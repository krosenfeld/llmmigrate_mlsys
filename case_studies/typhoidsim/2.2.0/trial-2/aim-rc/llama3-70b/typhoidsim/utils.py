
import numpy as np

def attrgetter(sim, attr):
    """Get an attribute from a sim object."""
    return getattr(sim, attr)

def generate_age_bin_labels(age_bins, inclusive_range=False):
    """Generate consistent age bin labels."""
    if inclusive_range:
        offset = 1
    else:
        offset = 0
    labels = [f"{age_bins[i]:.0f}-{age_bins[i + 1] - offset:.0f}" for i in range(len(age_bins) - 1)]
    return labels[0] if len(labels) == 1 else labels

def generate_unique_filename(root_str="typhoidsim"):
    """Generate a unique filename."""
    now = sc.now(dateformat="%Y-%m-%d_%H-%M-%s")
    u_id = sc.uuid(which="hex")  # Creates a length-6 hex string
    return f"{root_str}_{now}{u_id}"
