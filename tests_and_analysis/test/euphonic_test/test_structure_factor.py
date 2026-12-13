import json
import warnings

import numpy as np
import numpy.testing as npt
from pint import DimensionalityError
import pytest
from pytest_lazy_fixtures import lf as lazy_fixture

from euphonic import Crystal, StructureFactor, ureg
from tests_and_analysis.test.euphonic_test.test_crystal import (
    ExpectedCrystal,
    check_crystal,
    get_crystal,
)
from tests_and_analysis.test.euphonic_test.test_qpoint_frequencies import (
    check_qpt_freqs,
    get_expected_qpt_freqs,
)
from tests_and_analysis.test.euphonic_test.test_spectrum1d import (
    check_spectrum1d,
    get_expected_spectrum1d,
)
from tests_and_analysis.test.euphonic_test.test_spectrum1dcollection import (
    check_spectrum1dcollection,
    get_expected_spectrum1dcollection,
)
from tests_and_analysis.test.euphonic_test.test_spectrum2d import (
    check_spectrum2d,
    get_expected_spectrum2d,
)
from tests_and_analysis.test.utils import (
    check_frequencies_at_qpts,
    check_json_metadata,
    check_property_setters,
    check_structure_factors_at_qpts,
    check_unit_conversion,
    get_data_path,
    sum_at_degenerate_modes,
)

FLOAT64_EPS = np.finfo(np.float64).eps


class ExpectedStructureFactor:

    def __init__(self, structure_factor_json_file: str):
        with open(structure_factor_json_file) as fd:
            self.data = json.load(fd)

    @property
    def crystal(self):
        return ExpectedCrystal(self.data['crystal'])

    @property
    def qpts(self):
        return np.array(self.data['qpts'])

    @property
    def structure_factors(self):
        return np.array(self.data['structure_factors'])*ureg(
            self.data['structure_factors_unit'])

    @property
    def frequencies(self):
        return np.array(self.data['frequencies'])*ureg(
            self.data['frequencies_unit'])

    @property
    def weights(self):
        # Weights are optional, so if they are not found in .json
        # file, assign equal weights, simulating expected behaviour
        if 'weights' in self.data:
            return np.array(self.data['weights'])
        return np.full(len(self.qpts), 1/len(self.qpts))

    @property
    def temperature(self):
        if 'temperature' in self.data:
            return np.array(self.data['temperature'])*ureg(
                self.data['temperature_unit'])
        return None

    def to_dict(self):
        d = {
            'crystal': self.crystal.to_dict(),
            'qpts': self.qpts,
            'frequencies': self.frequencies.magnitude,
            'frequencies_unit': str(self.frequencies.units),
            'structure_factors': self.structure_factors.magnitude,
            'structure_factors_unit': str(self.structure_factors.units),
            'weights': self.weights}
        if self.temperature is not None:
            d['temperature'] = self.temperature.magnitude
            d['temperature_unit'] = str(self.temperature.units)
        return d

    def to_constructor_args(self, crystal=None, qpts=None, frequencies=None,
                            structure_factors=None, weights=None, temperature=None):
        if crystal is None:
            crystal = Crystal(*self.crystal.to_constructor_args())
        if qpts is None:
            qpts = self.qpts
        if frequencies is None:
            frequencies = self.frequencies
        if structure_factors is None:
            structure_factors = self.structure_factors
        if weights is None:
            weights = self.weights
        if temperature is None:
            temperature = self.temperature

        kwargs = {}
        # Allow setting weights=False to not include weights in kwargs, to test
        # object creation when weights is not supplied
        if weights is not False:
            kwargs['weights'] = weights
        if temperature is not None:
            kwargs['temperature'] = temperature

        return (crystal, qpts, frequencies, structure_factors), kwargs


def get_sf_path(*subpaths):
    return get_data_path('structure_factor', *subpaths)


def get_sf(material, json_file):
    return StructureFactor.from_json_file(get_sf_path(material, json_file))


def get_expected_sf(material, json_file):
    return ExpectedStructureFactor(get_sf_path(material, json_file))


def check_structure_factor(
        sf, expected_sf,
        *,
        freq_atol=FLOAT64_EPS,
        freq_rtol=1e-7,
        freq_gamma_atol=None,
        sf_atol=FLOAT64_EPS,
        sf_rtol=1e-7,
        sf_gamma_atol=None,
        sum_sf=True):

    check_crystal(sf.crystal,
                  expected_sf.crystal)

    npt.assert_allclose(
        sf.qpts,
        sf.qpts,
        atol=np.finfo(np.float64).eps)

    npt.assert_allclose(
        sf.weights,
        expected_sf.weights,
        atol=np.finfo(np.float64).eps)

    if expected_sf.temperature is None:
        assert sf.temperature is None
    else:
        assert (str(sf.temperature.units)
                == str(expected_sf.temperature.units))
        npt.assert_almost_equal(
            sf.temperature.magnitude,
            expected_sf.temperature.magnitude)

    assert sf.frequencies.units == expected_sf.frequencies.units
    # Check frequencies
    check_frequencies_at_qpts(
        sf.qpts,
        sf.frequencies.magnitude,
        expected_sf.frequencies.magnitude,
        atol=freq_atol,
        rtol=freq_rtol,
        gamma_atol=freq_gamma_atol)

    assert sf.structure_factors.units == expected_sf.structure_factors.units
    # Sum structure factors over degenerate modes and check
    if sum_sf:
        sf_sum = sum_at_degenerate_modes(
            sf.structure_factors.magnitude,
            expected_sf.frequencies.magnitude)
        expected_sf_sum = sum_at_degenerate_modes(
            expected_sf.structure_factors.magnitude,
            expected_sf.frequencies.magnitude)
    else:
        sf_sum = sf.structure_factors.magnitude
        expected_sf_sum = expected_sf.structure_factors.magnitude
    check_structure_factors_at_qpts(
        sf.qpts,
        sf_sum,
        expected_sf_sum,
        atol=sf_atol,
        rtol=sf_rtol,
        gamma_atol=sf_gamma_atol)


class TestStructureFactorCreation:

    @pytest.fixture(params=[
        get_expected_sf('quartz', 'quartz_0K_structure_factor.json'),
        get_expected_sf('CaHgO2', 'CaHgO2_300K_structure_factor.json')])
    def create_from_constructor(self, request):
        expected_sf = request.param
        args, kwargs = expected_sf.to_constructor_args()
        sf = StructureFactor(*args, **kwargs)
        return sf, expected_sf

    @pytest.fixture(params=[
        get_expected_sf('quartz', 'quartz_0K_structure_factor.json'),
        get_expected_sf('CaHgO2', 'CaHgO2_300K_structure_factor.json')])
    def create_from_constructor_without_weights(self, request):
        expected_sf = request.param
        args, kwargs = expected_sf.to_constructor_args(weights=False)
        sf = StructureFactor(*args, **kwargs)
        return sf, expected_sf

    @pytest.fixture(params=[
        get_expected_sf('quartz', 'quartz_0K_structure_factor.json'),
        get_expected_sf('CaHgO2', 'CaHgO2_300K_structure_factor.json')])
    def create_from_dict(self, request):
        expected_sf = request.param
        d = expected_sf.to_dict()
        sf = StructureFactor.from_dict(d)
        return sf, expected_sf

    @pytest.fixture(params=[
        ('quartz', 'quartz_0K_structure_factor.json'),
        ('CaHgO2', 'CaHgO2_300K_structure_factor.json')])
    def create_from_json_file(self, request):
        material, json_file = request.param
        sf = get_sf(material, json_file)
        expected_sf = get_expected_sf(material, json_file)
        return sf, expected_sf

    @pytest.mark.parametrize('sf_creator', [
        lazy_fixture('create_from_constructor'),
        lazy_fixture('create_from_json_file'),
        lazy_fixture('create_from_dict')])
    def test_create(self, sf_creator):
        sf, expected_sf = sf_creator
        check_structure_factor(sf, expected_sf, sum_sf=False)
        assert len(sf) == len(expected_sf.qpts)
        assert sf

    def test_create_empty(self):
        crystal = get_crystal('quartz')
        shape = (0, 3*crystal.n_atoms)
        sf = StructureFactor(
            crystal, np.empty((0, 3)), np.empty(shape)*ureg.meV,
            np.empty(shape)*ureg.fm**2,
        )

        assert len(sf) == 0
        assert not sf
        npt.assert_array_equal(sf.weights, np.empty(0), strict=True)

    faulty_elements = [
        ('crystal', get_crystal('LZO'), ValueError),
        ('frequencies',
         get_expected_sf(
             'quartz',
             'quartz_0K_structure_factor.json').frequencies.magnitude,
         TypeError),
        ('frequencies',
         get_expected_sf(
             'quartz',
             'quartz_0K_structure_factor.json').frequencies[:3],
         ValueError),
        ('frequencies', (
         get_expected_sf(
             'quartz',
             'quartz_0K_structure_factor.json').frequencies.magnitude
         *ureg('kg')),
         DimensionalityError),
        ('structure_factors',
         get_expected_sf(
             'quartz',
             'quartz_0K_structure_factor.json').structure_factors.magnitude,
         TypeError),
        ('structure_factors',
         get_expected_sf(
             'quartz',
             'quartz_0K_structure_factor.json').structure_factors[:5],
         ValueError),
        ('structure_factors', (
         get_expected_sf(
             'quartz',
             'quartz_0K_structure_factor.json').structure_factors.magnitude
         *ureg('angstrom')),
         DimensionalityError),
        ('temperature',
         300*ureg('kg'),
         DimensionalityError),
        ('temperature',
         300,
         TypeError)]

    @pytest.fixture(params=faulty_elements)
    def inject_faulty_elements(self, request):
        faulty_arg, faulty_value, expected_exception = request.param
        expected_sf = get_expected_sf(
            'quartz', 'quartz_0K_structure_factor.json')
        # Inject the faulty value and get a tuple of constructor arguments
        args, kwargs = expected_sf.to_constructor_args(
            **{faulty_arg: faulty_value})
        return args, kwargs, expected_exception

    def test_faulty_creation(self, inject_faulty_elements):
        faulty_args, faulty_kwargs, expected_exception = inject_faulty_elements
        with pytest.raises(expected_exception):
            StructureFactor(*faulty_args, **faulty_kwargs)


class TestStructureFactorSerialisation:

    @pytest.mark.parametrize('sf', [
        get_sf('quartz', 'quartz_0K_structure_factor.json'),
        get_sf('CaHgO2', 'CaHgO2_300K_structure_factor.json')])
    def test_serialise_to_json_file(self, sf, tmp_path):
        output_file = tmp_path / 'tmp.test'
        sf.to_json_file(output_file)
        check_json_metadata(output_file, 'StructureFactor')
        deserialised_sf = StructureFactor.from_json_file(output_file)
        check_structure_factor(sf, deserialised_sf)

    @pytest.fixture(params=[
        ('quartz', 'quartz_0K_structure_factor.json'),
        ('CaHgO2', 'CaHgO2_300K_structure_factor.json')])
    def serialise_to_dict(self, request):
        material, json_file = request.param
        sf = get_sf(material, json_file)
        expected_sf = get_expected_sf(material, json_file)
        # Convert to dict, then back to object to test
        sf_dict = sf.to_dict()
        sf_from_dict = StructureFactor.from_dict(sf_dict)
        return sf_from_dict, expected_sf

    def test_serialise_to_dict(self, serialise_to_dict):
        sf, expected_sf = serialise_to_dict
        check_structure_factor(sf, expected_sf, sum_sf=False)

    @pytest.mark.parametrize('material, sf_json, qpt_freqs_json', [
        ('quartz',
         'quartz_666_300K_structure_factor.json',
         'quartz_666_qpoint_frequencies.json'),
        ('CaHgO2',
         'CaHgO2_300K_structure_factor.json',
         'CaHgO2_from_phonopy_qpoint_frequencies.json')])
    def test_to_qpoint_frequencies(
            self, material, sf_json, qpt_freqs_json):
        sf = get_sf(material, sf_json)
        qpt_freqs = sf.to_qpoint_frequencies()
        expected_qpt_freqs = get_expected_qpt_freqs(material, qpt_freqs_json)
        check_qpt_freqs(qpt_freqs, expected_qpt_freqs)


class TestStructureFactorUnitConversion:

    @pytest.mark.parametrize('material, json_file, attr, unit_val', [
        ('quartz', 'quartz_0K_structure_factor.json',
         'frequencies', '1/cm'),
        ('quartz', 'quartz_0K_structure_factor.json',
         'structure_factors', 'bohr**2'),
        ('quartz', 'quartz_0K_structure_factor.json',
         'temperature', 'celsius')])
    def test_correct_unit_conversion(self, material, json_file, attr,
                                     unit_val):
        sf = get_sf(material, json_file)
        check_unit_conversion(sf, attr, unit_val)

    @pytest.mark.parametrize('material, json_file, unit_attr, unit_val, err', [
        ('quartz', 'quartz_0K_structure_factor.json',
         'frequencies_unit', '1/cm**2', ValueError),
        ('quartz', 'quartz_0K_structure_factor.json',
         'structure_factors_unit', '1/bohr', ValueError),
        ('quartz', 'quartz_0K_structure_factor.json',
         'temperature_unit', 'kg', ValueError)])
    def test_incorrect_unit_conversion(self, material, json_file, unit_attr,
                                       unit_val, err):
        sf = get_sf(material, json_file)
        with pytest.raises(err):
            setattr(sf, unit_attr, unit_val)


class TestStructureFactorSetters:

    @pytest.mark.parametrize('material, json_file, attr, unit, scale', [
        ('quartz', 'quartz_0K_structure_factor.json',
         'frequencies', '1/cm', 2.),
        ('quartz', 'quartz_0K_structure_factor.json',
         'frequencies', 'meV', 3.),
        ('quartz', 'quartz_0K_structure_factor.json',
         'structure_factors', 'bohr**2', 2.),
        ('quartz', 'quartz_0K_structure_factor.json',
         'structure_factors', 'mbarn', 3.),
        ('quartz', 'quartz_0K_structure_factor.json',
         'temperature', 'K', 2.),
        ])
    def test_setter_correct_units(self, material, json_file, attr,
                                  unit, scale):
        sf = get_sf(material, json_file)
        check_property_setters(sf, attr, unit, scale)

    @pytest.mark.parametrize('material, json_file, attr, unit, err', [
        ('quartz', 'quartz_0K_structure_factor.json',
         'frequencies', '1/cm**2', ValueError),
        ('quartz', 'quartz_0K_structure_factor.json',
         'structure_factors', '1/cm', ValueError),
        ('quartz', 'quartz_0K_structure_factor.json',
         'temperature', 'kg', ValueError)])
    def test_incorrect_unit_conversion(self, material, json_file, attr,
                                       unit, err):
        sf = get_sf(material, json_file)
        new_attr = getattr(sf, attr).magnitude*ureg(unit)
        with pytest.raises(err):
            setattr(sf, attr, new_attr)


class TestStructureFactorCalculateSqwMap:

    @pytest.mark.parametrize(
        'material, sf_json, expected_sqw_json, ebins, kwargs', [
            ('quartz', 'quartz_bandstructure_structure_factor.json',
             'quartz_bandstructure_sqw.json',
             np.arange(0,1250,8)*ureg('1/cm'), {'calc_bose': False}),
            ('quartz', 'quartz_bandstructure_structure_factor.json',
             'quartz_bandstructure_100K_bose_no_dw_sqw.json',
             np.arange(0,155)*ureg('meV'),
             {'calc_bose': True, 'temperature': 100*ureg('K')}),
            ('CaHgO2', 'CaHgO2_300K_structure_factor.json',
             'CaHgO2_300K_bose_sqw.json',
             np.arange(0,23,0.1)*ureg('THz'), {'calc_bose': True}),
            ('CaHgO2', 'CaHgO2_300K_structure_factor.json',
             'CaHgO2_300K_bose_negative_e_sqw.json',
             np.arange(-95,95,0.4)*ureg('meV'), {'calc_bose': True}),
            ('LZO', 'La2Zr2O7_cut_structure_factor.json',
             'La2Zr2O7_cut_sqw_uneven_bins.json',
             np.concatenate((np.arange(0, 50),
                             np.arange(50, 95, 2)))*ureg('meV'),
             {'calc_bose': 'False'})])
    def test_calculate_sqw_map(self, material, sf_json, expected_sqw_json,
                               ebins, kwargs):
        sf = get_sf(material, sf_json)
        sqw = sf.calculate_sqw_map(ebins, **kwargs)
        expected_sqw = get_expected_spectrum2d(expected_sqw_json)
        check_spectrum2d(sqw, expected_sqw)

    def test_calculate_sqw_map_with_0_inv_cm_bin_doesnt_emit_runtime_warn(self):
        sf = get_sf('CaHgO2', 'CaHgO2_300K_fc_structure_factor.json')
        ebins = np.array([0, 50, 100, 150, 200, 250, 300])*ureg('1/cm')
        with warnings.catch_warnings(record=True) as warn_record:
             sf.calculate_sqw_map(ebins)
        if warn_record:
            raise AssertionError([record.message for record in warn_record])

    @pytest.mark.parametrize(
        'material, sf_json, ebins, kwargs, err', [
            ('CaHgO2', 'CaHgO2_300K_structure_factor.json',
             np.arange(0,95,0.4)*ureg('meV'),
             {'calc_bose': True, 'temperature': 100*ureg('K')}, ValueError)])
    def test_inconsistent_temperatures_raises_error(
            self, material, sf_json, ebins, kwargs, err):
        sf = get_sf(material, sf_json)
        with pytest.raises(err):
            sf.calculate_sqw_map(ebins, **kwargs)

class TestStructureFactorCalculate1dAverage:

    @pytest.mark.parametrize(
        'material, sf_json, expected_1d_json, ebins, kwargs', [
            ('quartz', 'quartz_666_300K_structure_factor.json',
             'quartz_666_300K_sf_1d_average_with_weights.json',
             np.arange(0,156)*ureg('meV'), {}),
            ('quartz', 'quartz_666_300K_structure_factor_noweights.json',
             'quartz_666_300K_sf_1d_average_with_weights.json',
             np.arange(0,156)*ureg('meV'),
             {'weights': np.load(
                 get_sf_path('quartz', 'quartz_666_weights.npy'))}),
            ('quartz', 'quartz_666_300K_structure_factor_noweights.json',
             'quartz_666_300K_sf_1d_average_noweights.json',
             np.arange(0,1250,8)*ureg('1/cm'), {})])
    def test_calculate_1d_average(self, material, sf_json, expected_1d_json,
                                  ebins, kwargs):
        sf = get_sf(material, sf_json)
        sw = sf.calculate_1d_average(ebins, **kwargs)
        expected_sw = get_expected_spectrum1d(expected_1d_json)
        check_spectrum1d(sw, expected_sw)

class TestStructureFactorGetDispersion:

    @pytest.mark.parametrize(
        'material, sf_json, expected_dispersion_json', [
            ('quartz', 'quartz_bandstructure_structure_factor.json',
             'quartz_bandstructure_dispersion.json'),
            ('LZO', 'La2Zr2O7_cut_structure_factor.json',
             'LZO_cut_dispersion.json'),
        ])
    def test_get_dispersion(
            self, material, sf_json, expected_dispersion_json):
        sf = get_sf(material, sf_json)
        disp = sf.get_dispersion()
        expected_disp = get_expected_spectrum1dcollection(
            expected_dispersion_json)
        check_spectrum1dcollection(disp, expected_disp)

class TestStructureFactorCalculateDos:

    @pytest.mark.parametrize(
        'material, sf_json, expected_dos_json, ebins', [
            ('quartz', 'quartz_666_300K_structure_factor.json',
             'quartz_666_dos.json', np.arange(0, 155, 0.5)*ureg('meV'))])
    def test_calculate_dos(
            self, material, sf_json, expected_dos_json, ebins):
        sf = get_sf(material, sf_json)
        dos = sf.calculate_dos(ebins)
        expected_dos = get_expected_spectrum1d(expected_dos_json)
        check_spectrum1d(dos, expected_dos)

    def test_calculate_dos_with_0_inv_cm_bin_doesnt_raise_runtime_warn(self):
        sf = get_sf(
            'quartz', 'quartz_666_300K_structure_factor.json')
        ebins = np.arange(0, 1300, 4)*ureg('1/cm')
        with warnings.catch_warnings(record=True) as warn_record:
             sf.calculate_dos(ebins)
        assert not warn_record


@pytest.mark.parametrize(
    ('calculate', 'data_attribute'), [
        ('calculate_1d_average', 'y_data'),
        ('calculate_sqw_map', 'z_data'),
    ],
)
def test_bose_population_at_low_temperature(calculate, data_attribute):
    crystal = Crystal(
        np.eye(3)*ureg('angstrom'),
        np.zeros((1, 3)),
        np.array(['Si']),
        np.array([28.0])*ureg('amu'),
    )
    sf = StructureFactor(
        crystal,
        np.array([[0.1, 0, 0], [0.2, 0, 0]]),
        np.tile([400.0, 420.0, 425.0], (2, 1))*ureg('meV'),
        np.ones((2, 3))*ureg('bohr**2'),
    )
    energy_bins = np.linspace(-500, 500, 101)*ureg('meV')
    spectrum = getattr(sf, calculate)
    with np.errstate(over='raise'):
        low_temperature = spectrum(energy_bins, temperature=5*ureg.K)
    zero_temperature = spectrum(energy_bins, temperature=0*ureg.K)
    npt.assert_array_equal(
        getattr(low_temperature, data_attribute).magnitude,
        getattr(zero_temperature, data_attribute).magnitude,
    )
