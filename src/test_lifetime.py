from src.lifetime import lifetime
import numpy as np

irf_path = 'data/raw/irf/IRF_example.mvm'
lt_path = 'data/raw/lifetime/20min_plate1_lifetime_example.mvm'

# Create Backup
# from src.legacy_lifetime import legacy_lifetime
# import pickle
# legacy = legacy_lifetime(lt_path).fit(irf_path)
# with open('data/raw/lifetime/20min_plate1_lifetime_example_legacy.dat', 'wb') as outfile:
#     pickle.dump(legacy.__dict__, outfile, protocol=pickle.HIGHEST_PROTOCOL)

# lifetime_deployed = lifetime(lt_path).fit(irf_path, qshift=False)
# with open('data/raw/lifetime/20min_plate1_lifetime_example_deployed.dat', 'wb') as outfile:
#     pickle.dump(lifetime_deployed.__dict__, outfile, protocol=pickle.HIGHEST_PROTOCOL)

# Load Backup
legacy_archive = np.load(
    'data/raw/lifetime/20min_plate1_lifetime_example_legacy.dat', allow_pickle=True)
legacy = lifetime(legacy_archive['path'])
for attr, value in legacy_archive.items():
    legacy.__setattr__(attr, value)

deployed_archive = np.load(
    'data/raw/lifetime/20min_plate1_lifetime_example_deployed.dat', allow_pickle=True)
deployed = lifetime(deployed_archive['path'])
for attr, value in deployed_archive.items():
    deployed.__setattr__(attr, value)


current = lifetime(lt_path).fit(irf_path, qshift=False)


def test_arrays():
    attr_list = ['raw_data', 'abscissa', 'ordinate', 'peak', 'intensity',
                 'moment', 'ratio', 'fit_range', 'raw_moment']

    for attr in attr_list:
        # NOTE: previously used object.__getattribute__(attr) but this
        # resulted in issues with the current way that lifetime handles
        # coniditonal inheritance. e.g. things that originate in mvmclass would not
        # be accessible via current.__getattribute__(attr) but would be accessible
        # via current.__getattr__(attr) and visa versa for things that originate
        # in lifetime. Below solves this issue.
        assert np.allclose(getattr(legacy, attr), getattr(current, attr))


def test_irf():
    assert np.allclose((legacy.irf/legacy.irf.max())
                       [legacy.fit_range], current.irf)


def test_lifetime():
    # absolute values are not the same between legacy convolution and new,
    # but new has been validated using standard samples
    # delta lifetime values are consistent between new and old methods
    # with the exception of some outliers
    delta_legacy = legacy.lifetime-np.median(legacy.lifetime)
    delta_current = current.lifetime-np.median(current.lifetime)
    median_difference = np.median(np.abs(delta_legacy-delta_current))
    assert median_difference < .0005


def test_deployed():
    assert np.allclose(current.lifetime, deployed.lifetime)
