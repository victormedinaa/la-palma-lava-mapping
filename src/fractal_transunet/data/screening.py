"""Cloud and plume screening from the Sentinel-2 scene classification (SCL)."""

import numpy as np
from numpy.typing import NDArray

SCL_NO_DATA = 0
SCL_SATURATED = 1
SCL_CLOUD_MEDIUM = 8
SCL_CLOUD_HIGH = 9
INVALID_SCL_CLASSES = (SCL_NO_DATA, SCL_SATURATED, SCL_CLOUD_MEDIUM, SCL_CLOUD_HIGH)


def valid_mask(scl: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """True where the SCL class is not no-data, saturated, or medium or high cloud.

    Thin cirrus (10) is kept on purpose: on 2021-09-30, 45.0 % of the EMS
    lava pixels are class 10 against 0.17 % elsewhere (`lava scl-census`), so
    masking cirrus would remove the active flow from training and scoring.
    Cloud shadow (3) is kept too, because dark fresh lava is easily confused
    with shadow. Sen2Cor has no plume class; a dense plume tends to be
    labelled cloud and is masked, a thin plume is not.
    """
    return ~np.isin(scl, INVALID_SCL_CLASSES)


def invalid_fraction(scl: NDArray[np.uint8]) -> float:
    """Fraction of pixels that `valid_mask` rejects."""
    return float(1.0 - valid_mask(scl).mean())
