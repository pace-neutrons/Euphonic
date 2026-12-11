import json

import numpy as np
import numpy.testing as npt
import pytest

from euphonic import (
    Crystal,
    ForceConstants,
    QpointPhononModes,
    StructureFactor,
    ureg,
)
from tests_and_analysis.test.euphonic_test.test_debye_waller import get_dw
from tests_and_analysis.test.euphonic_test.test_qpoint_phonon_modes import (
    get_qpt_ph_modes,
)
from tests_and_analysis.test.euphonic_test.test_structure_factor import (
    check_structure_factor,
    get_sf_path,
)
from tests_and_analysis.test.utils import (
    get_castep_path,
    get_phonopy_path,
    get_test_qpts,
)


def get_quartz_fc():
    return ForceConstants.from_castep(
        get_castep_path('quartz', 'quartz.castep_bin'))


def get_si2_fc():
    return ForceConstants.from_castep(
        get_castep_path('Si2-sc-skew', 'Si2-sc-skew.castep_bin'))


class TestCalculateStructureFactorFromForceConstants:


    @pytest.mark.parametrize(
        'material, fc, qpt_ph_modes_args, dw_file, expected_sf_file', [
            ('quartz', get_quartz_fc(), (get_test_qpts('split'), {}),
             'quartz_666_0K_debye_waller.json',
             'quartz_0K_fc_structure_factor.json'),
            ('quartz', get_quartz_fc(), (get_test_qpts('split'), {}),
             'quartz_666_300K_debye_waller.json',
             'quartz_300K_fc_structure_factor.json'),
            ('quartz', get_quartz_fc(), (get_test_qpts('split'), {}),
             None,
             'quartz_fc_structure_factor.json'),
            ('Si2-sc-skew', get_si2_fc(), (get_test_qpts(), {}),
             'Si2-sc-skew_666_300K_debye_waller.json',
             'Si2-sc-skew_300K_fc_structure_factor.json'),
            ('quartz', get_quartz_fc(),
             (get_test_qpts('split'), {'asr': 'reciprocal'}),
             'quartz_666_300K_debye_waller.json',
             'quartz_recip_asr_300K_fc_structure_factor.json')])
    @pytest.mark.parametrize('n_threads', [0, 1, 2])
    def test_calculate_structure_factor(self, material, fc, qpt_ph_modes_args,
                                        dw_file, expected_sf_file, n_threads):
        args, kwargs = qpt_ph_modes_args
        if n_threads == 0:
            kwargs['use_c'] = False
        else:
            kwargs['use_c'] = True
            kwargs['n_threads'] = n_threads
        qpt_ph_modes = fc.calculate_qpoint_phonon_modes(args, **kwargs)
        if dw_file is not None:
            sf = qpt_ph_modes.calculate_structure_factor(
                dw=get_dw(material, dw_file))
        else:
            sf = qpt_ph_modes.calculate_structure_factor()
        sf_file = get_sf_path(material, expected_sf_file)
        expected_sf = StructureFactor.from_json_file(sf_file)
        # Use larger tolerances with reciprocal ASR - formalism works
        # only at gamma but is applied to all q, so problem is less
        # well conditioned leading to larger f.p errors on different systems
        if 'recip' in expected_sf_file:
            tol_kwargs = {'sf_atol': 3e-3,
                          'sf_rtol': 3e-4,
                          'freq_atol': 1e-4,
                          'freq_rtol': 3e-4,
                          'freq_gamma_atol': 0.55,
                          'sf_gamma_atol': 3e2}
        else:
            tol_kwargs = {}
        check_structure_factor(sf, expected_sf, **tol_kwargs)

    @pytest.mark.phonopy_reader
    @pytest.mark.parametrize(
        'material, fc_kwargs, qpt_ph_modes_args, dw_file, expected_sf_file', [
            ('CaHgO2', {'path': get_phonopy_path('CaHgO2'),
                        'summary_name': 'mp-7041-20180417.yaml'},
             (get_test_qpts(), {}),
             'CaHgO2_666_300K_debye_waller.json',
             'CaHgO2_300K_fc_structure_factor.json')])
    @pytest.mark.parametrize('n_threads', [0, 1, 2])
    def test_calculate_structure_factor_from_phonopy(
            self, material, fc_kwargs, qpt_ph_modes_args, dw_file,
            expected_sf_file, n_threads):
        fc = ForceConstants.from_phonopy(**fc_kwargs)
        args, kwargs = qpt_ph_modes_args
        if n_threads == 0:
            kwargs['use_c'] = False
        else:
            kwargs['use_c'] = True
            kwargs['n_threads'] = n_threads
        qpt_ph_modes = fc.calculate_qpoint_phonon_modes(args, **kwargs)
        if dw_file is not None:
            sf = qpt_ph_modes.calculate_structure_factor(
                dw=get_dw(material, dw_file))
        else:
            sf = qpt_ph_modes.calculate_structure_factor()
        sf_file = get_sf_path(material, expected_sf_file)
        expected_sf = StructureFactor.from_json_file(sf_file)
        check_structure_factor(sf, expected_sf)


def get_quartz_qpt_ph_modes():
    return QpointPhononModes.from_castep(
        get_castep_path('quartz', 'quartz_nosplit.phonon'))


def get_si2_qpt_ph_modes():
    return QpointPhononModes.from_castep(
        get_castep_path('Si2-sc-skew', 'Si2-sc-skew.phonon'))


class TestCalculateStructureFactorFromQpointPhononModes:

    @pytest.mark.parametrize(
        'material, qpt_ph_modes, dw_file, expected_sf_file', [
            ('quartz', get_quartz_qpt_ph_modes(),
             'quartz_666_0K_debye_waller.json',
             'quartz_0K_structure_factor.json'),
            ('quartz', get_quartz_qpt_ph_modes(),
             'quartz_666_300K_debye_waller.json',
             'quartz_300K_structure_factor.json'),
            ('quartz', get_quartz_qpt_ph_modes(),
             None,
             'quartz_structure_factor.json'),
            ('Si2-sc-skew', get_si2_qpt_ph_modes(),
             'Si2-sc-skew_666_300K_debye_waller.json',
             'Si2-sc-skew_300K_structure_factor.json')])
    def test_calculate_structure_factor(self, material, qpt_ph_modes,
                                        dw_file, expected_sf_file):
        if dw_file is not None:
            sf = qpt_ph_modes.calculate_structure_factor(
                dw=get_dw(material, dw_file))
        else:
            sf = qpt_ph_modes.calculate_structure_factor()
        sf_file = get_sf_path(material, expected_sf_file)
        expected_sf = StructureFactor.from_json_file(sf_file)
        check_structure_factor(sf, expected_sf)

    @pytest.mark.phonopy_reader
    @pytest.mark.parametrize(
        'material, qpt_ph_modes_kwargs, dw_file, expected_sf_file', [
            ('CaHgO2', {'path': get_phonopy_path('CaHgO2'),
             'summary_name': 'mp-7041-20180417.yaml',
             'phonon_name': 'qpoints.yaml'},
             'CaHgO2_666_300K_debye_waller.json',
             'CaHgO2_300K_structure_factor.json')])
    def test_calculate_structure_factor_from_phonopy(
            self, material, qpt_ph_modes_kwargs, dw_file, expected_sf_file):
        qpt_ph_modes = QpointPhononModes.from_phonopy(**qpt_ph_modes_kwargs)
        if dw_file is not None:
            sf = qpt_ph_modes.calculate_structure_factor(
                dw=get_dw(material, dw_file))
        else:
            sf = qpt_ph_modes.calculate_structure_factor()
        sf_file = get_sf_path(material, expected_sf_file)
        expected_sf = StructureFactor.from_json_file(sf_file)
        check_structure_factor(sf, expected_sf)

    @pytest.mark.parametrize(
        'qpt_ph_modes, dw_material, dw_file', [
            (get_quartz_qpt_ph_modes(),
             'Si2-sc-skew', 'Si2-sc-skew_666_300K_debye_waller.json')])
    def test_incompatible_debye_waller_raises_valueerror(
            self, qpt_ph_modes, dw_material, dw_file):
        with pytest.raises(ValueError):
            qpt_ph_modes.calculate_structure_factor(
                dw=get_dw(dw_material, dw_file))

    def test_bad_scattering_length(self):
        modes = get_quartz_qpt_ph_modes()
        with pytest.raises(TypeError, match='Unexpected type'):
            modes.calculate_structure_factor(scattering_lengths=1.)


class TestCalculateStructureFactorUsingReferenceData:
    @pytest.fixture
    def quartz_modes(self):
        return get_qpt_ph_modes('quartz')

    @pytest.fixture
    def fake_quartz_data(self):
        return {
            'description': 'fake data for testing',
            'physical_property': {'coherent_scattering_length':
                                  {'__units__': 'fm',
                                   'Si': {'__complex__': True,
                                          'real': 4.0, 'imag': -0.70},
                                   'O': 5.803}}}

    @staticmethod
    def _dump_data(data, tmp_path, filename):
        filename = tmp_path / filename
        with open(filename, 'w') as fd:
            json.dump(data, fd)
        return str(filename)

    def test_structure_factor_with_named_ref(self, quartz_modes):
        fm = ureg('fm')
        sf_direct = quartz_modes.calculate_structure_factor(
            scattering_lengths={'Si': 4.1491*fm, 'O': 5.803*fm})
        sf_named = quartz_modes.calculate_structure_factor(
            scattering_lengths='Sears1992')

        aa2 = ureg('angstrom')**2
        npt.assert_allclose(sf_direct.structure_factors.to(aa2).magnitude,
                            sf_named.structure_factors.to(aa2).magnitude)

    def test_structure_factor_with_file_ref(self, quartz_modes,
                                            tmp_path, fake_quartz_data):
        fm = ureg('fm')

        filename = self._dump_data(fake_quartz_data, tmp_path, 'fake_data')

        sf_direct = quartz_modes.calculate_structure_factor(
            scattering_lengths={'Si': complex(4., -0.7)*fm, 'O': 5.803*fm})
        sf_from_file = quartz_modes.calculate_structure_factor(
            scattering_lengths=filename)

        aa2 = ureg('angstrom')**2
        npt.assert_allclose(sf_direct.structure_factors.to(aa2).magnitude,
                            sf_from_file.structure_factors.to(aa2).magnitude)


def test_structure_factor_frequency_cutoff():
    crystal = Crystal(
        np.eye(3)*3.0*ureg('angstrom'),
        np.zeros((1, 3)),
        np.array(['Fe']),
        np.array([55.845])*ureg('amu'),
    )
    qpts = np.array([[1.0, 1.0, 1.0], [1.1, 1.0, 1.0]])
    frequencies = np.array([[1e-6, -2e-6, 0.0], [0.01, -5.0, 8.0]])
    eigenvectors = np.tile(np.eye(3, dtype=complex)[None, :, None, :],
                          (2, 1, 1, 1))
    modes = QpointPhononModes(
        crystal, qpts, frequencies*ureg('meV'), eigenvectors)
    with np.errstate(divide='ignore'):
        reference = modes.calculate_structure_factor()
        zero_cutoff = modes.calculate_structure_factor(
            frequency_min=ureg.Quantity(0, 'hartree'))
    npt.assert_array_equal(zero_cutoff.structure_factors.magnitude,
                           reference.structure_factors.magnitude)
    with np.errstate(divide='raise', invalid='raise'):
        actual = modes.calculate_structure_factor(
            frequency_min=10*ureg('microelectron_volt'))

    assert reference.structure_factors[0, 0].magnitude > 1e8
    npt.assert_array_equal(actual.structure_factors[0].magnitude, np.zeros(3))
    npt.assert_array_equal(actual.structure_factors[1].magnitude,
                           reference.structure_factors[1].magnitude)
    npt.assert_array_equal(actual.frequencies.magnitude,
                           reference.frequencies.magnitude)

    energy_bins = np.linspace(-10, 10, 80)*ureg('meV')
    with np.errstate(divide='raise', invalid='raise'):
        sqw_map = actual.calculate_sqw_map(
            energy_bins, temperature=100*ureg('K'))
    npt.assert_array_equal(sqw_map.z_data.magnitude[0], np.zeros(79))
    assert np.isfinite(sqw_map.z_data.magnitude[1]).all()
    assert np.max(sqw_map.z_data.magnitude[1]) > 0


@pytest.mark.parametrize('cutoff', [-1, np.nan, np.inf, [0.01, 0.02]])
def test_structure_factor_rejects_invalid_frequency_cutoff(cutoff, monkeypatch):
    modes = get_qpt_ph_modes('quartz')

    def unexpected_isotope_lookup(*_args):
        pytest.fail('cutoff must be validated before loading isotope data')

    monkeypatch.setattr('euphonic.qpoint_phonon_modes._get_isotope_data',
                        unexpected_isotope_lookup)
    with pytest.raises(ValueError, match='finite non-negative scalar'):
        modes.calculate_structure_factor(
            frequency_min=ureg.Quantity(cutoff, 'meV'))
