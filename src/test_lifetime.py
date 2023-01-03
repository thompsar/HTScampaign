from src.lifetime import lifetime
from src.legacy_lifetime import legacy_lifetime
import numpy as np

irf_path = 'data/raw/irf/IRF_example.mvm'
lt_path = 'data/raw/lifetime/20min_plate1_lifetime_example.mvm'

legacy = legacy_lifetime(lt_path).fit(irf_path)
current = lifetime(lt_path).fit(irf_path, fit_qshift=True)


def test_peak():
    assert np.allclose(legacy.peak, current.peak)


def test_params():
    assert np.all(legacy.params == current.params)


def test_ordinate():
    assert np.all(legacy.ordinate == current.ordinate)


def test_lifetime():
    # absolute values are not the same between legacy convolution and new,
    # but new has been validated using standard samples
    # delta lifetime values are consistent between new and old methods
    # with the exception of some outliers
    delta_legacy = legacy.lifetime-np.median(legacy.lifetime)
    delta_current = current.lifetime-np.median(current.lifetime)
    median_difference = np.median(np.abs(delta_legacy-delta_current))
    assert median_difference < .0005
