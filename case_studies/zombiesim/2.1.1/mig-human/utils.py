import numpy as np

__all__ = ["choose_degree"]


def choose_degree(self, sim, uids):
    mean_degree = np.full(fill_value=4, shape=len(uids))  # Default value is 4
    zombie = sim.diseases["zombie"]
    is_fast = zombie.infected[uids] & zombie.fast[uids]
    mean_degree[is_fast] = 50  # Fast zombies get 50
    return mean_degree
