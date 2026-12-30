"""Tests that draw from NumPy's global random state draw the same numbers every time.

Importing FastEMRIWaveforms used to see to that by accident.
"""

import numpy as np

np.random.seed(5)
