import builtins
import json
import math
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from scipy.special import erfc

from euphonic import Crystal, ForceConstants, ureg
import euphonic.force_constants as fc_module
from euphonic.readers.phonopy import ImportPhonopyReaderError
from tests_and_analysis.test.euphonic_test.test_crystal import (
    ExpectedCrystal,
    check_crystal,
    get_crystal,
)
from tests_and_analysis.test.utils import (
    check_json_metadata,
    check_property_setters,
    check_unit_conversion,
    get_castep_path,
    get_data_path,
    get_phonopy_path,
)

FLOAT64_EPS = np.finfo(np.float64).eps


class ExpectedForceConstants:

    def __init__(self, force_constants_json_file: str):
        with open(force_constants_json_file) as fd:
            self.data = json.load(fd)

    @property
    def crystal(self):
        return ExpectedCrystal(self.data['crystal'])

    @property
    def sc_matrix(self):
        return np.array(self.data['sc_matrix'])

    @property
    def cell_origins(self):
        return np.array(self.data['cell_origins'])

    @property
    def born(self):
        if 'born' in self.data:
            return np.array(self.data['born'])*ureg(
                self.data['born_unit'])
        return None

    @property
    def force_constants(self):
        return np.array(self.data['force_constants'])*ureg(
            self.data['force_constants_unit'])

    @property
    def dielectric(self):
        if 'dielectric' in self.data:
            return np.array(self.data['dielectric'])*ureg(
                self.data['dielectric_unit'])
        return None

    @property
    def n_cells_in_sc(self):
        return self.data['n_cells_in_sc']

    def to_dict(self):
        d = {
            'crystal': self.crystal.to_dict(),
            'force_constants': self.force_constants.magnitude,
            'force_constants_unit': str(self.force_constants.units),
            'n_cells_in_sc': self.n_cells_in_sc,
            'sc_matrix': self.sc_matrix,
            'cell_origins': self.cell_origins}
        if self.born is not None:
            d['born'] = self.born.magnitude
            d['born_unit'] = str(self.born.units)
        if self.dielectric is not None:
            d['dielectric'] = self.dielectric.magnitude
            d['dielectric_unit'] = str(self.dielectric.units)
        return d

    def to_constructor_args(self, crystal=None, force_constants=None,
                            sc_matrix=None, cell_origins=None,
                            born=None, dielectric=None):
        if crystal is None:
            crystal = Crystal(*self.crystal.to_constructor_args())
        if force_constants is None:
            force_constants = self.force_constants
        if sc_matrix is None:
            sc_matrix = self.sc_matrix
        if cell_origins is None:
            cell_origins = self.cell_origins
        if born is None:
            born = self.born
        if dielectric is None:
            dielectric = self.dielectric

        kwargs = {}
        if born is not None:
            kwargs['born'] = born
        if dielectric is not None:
            kwargs['dielectric'] = dielectric

        return (crystal, force_constants, sc_matrix, cell_origins), kwargs


def get_fc_path(*subpaths):
    return get_data_path('force_constants', *subpaths)


def get_json_file(material):
    return get_fc_path(f'{material}_force_constants.json')


def get_expected_fc(material):
    return ExpectedForceConstants(get_json_file(material))


def get_fc_from_json_file(filepath):
    return ForceConstants.from_json_file(filepath)


def get_fc(material):
    return get_fc_from_json_file(get_json_file(material))


def check_force_constants(
        actual_force_constants, expected_force_constants,
        fc_atol=FLOAT64_EPS):
    check_crystal(actual_force_constants.crystal,
                  expected_force_constants.crystal)

    assert (actual_force_constants.n_cells_in_sc
            == expected_force_constants.n_cells_in_sc)

    npt.assert_array_equal(
        actual_force_constants.sc_matrix,
        expected_force_constants.sc_matrix)

    npt.assert_array_equal(
        actual_force_constants.cell_origins,
        expected_force_constants.cell_origins)

    if expected_force_constants.born is None:
        assert actual_force_constants.born is None
    else:
        npt.assert_allclose(
            actual_force_constants.born.magnitude,
            expected_force_constants.born.magnitude,
            atol=FLOAT64_EPS)
        assert (actual_force_constants.born.units
                == expected_force_constants.born.units)

    if expected_force_constants.dielectric is None:
        assert actual_force_constants.dielectric is None
    else:
        npt.assert_allclose(
            actual_force_constants.dielectric.magnitude,
            expected_force_constants.dielectric.magnitude)
        assert (actual_force_constants.dielectric.units
                == expected_force_constants.dielectric.units)

    npt.assert_allclose(
        actual_force_constants.force_constants.magnitude,
        expected_force_constants.force_constants.magnitude,
        atol=fc_atol)
    assert (actual_force_constants.force_constants.units
            == expected_force_constants.force_constants.units)


class TestForceConstantsCreation:

    @pytest.mark.parametrize('expected_fc', [
        get_expected_fc('quartz'),
        get_expected_fc('LZO'),
        get_expected_fc('NaCl')])
    def test_create_from_constructor(self, expected_fc):
        args, kwargs = expected_fc.to_constructor_args()
        fc = ForceConstants(*args, **kwargs)
        check_force_constants(fc, expected_fc)

    @pytest.mark.parametrize('material, castep_bin_file', [
        ('LZO', 'La2Zr2O7.castep_bin'),
        ('graphite', 'graphite.castep_bin'),
        ('Si2-sc-skew', 'Si2-sc-skew.castep_bin'),
        ('quartz', 'quartz.castep_bin'),
    ])
    def test_create_from_castep(self, material, castep_bin_file):
        expected_fc = get_expected_fc(material)
        castep_filepath = get_castep_path(material, castep_bin_file)
        fc = ForceConstants.from_castep(castep_filepath)
        check_force_constants(fc, expected_fc)

    @pytest.mark.parametrize(
        'material, castep_bin_file',
        [
            ('ZnS', 'zns-25-loadborn.castep_bin'),
            ('ZnS', 'zns-25-born-only.castep_bin'),
        ],
    )
    def test_create_from_castep25(self, material, castep_bin_file):
        expected_fc = ForceConstants.from_json_file(
            get_json_file(Path(castep_bin_file).stem),
        )
        castep_filepath = get_castep_path(material, castep_bin_file)
        fc = ForceConstants.from_castep(castep_filepath)
        check_force_constants(fc, expected_fc)

    @pytest.mark.parametrize('material',
        ['LZO', 'graphite', 'Si2-sc-skew', 'quartz', 'CaHgO2', 'NaCl'])
    def test_create_from_json(self, material):
        expected_fc = get_expected_fc(material)
        fc = ForceConstants.from_json_file(get_json_file(material))
        check_force_constants(fc, expected_fc)

    @pytest.mark.parametrize('material', ['LZO', 'graphite', 'quartz'])
    def test_create_from_dict(self, material):
        expected_fc = get_expected_fc(material)
        fc = ForceConstants.from_dict(expected_fc.to_dict())
        check_force_constants(fc, expected_fc)

    @pytest.mark.parametrize('total_fc_with_dipole_json, expected_fc_json',
                             [('NaCl_total_with_dipole', 'NaCl'),
                              ('MgO_dipole_unsubtracted', 'MgO_dipole_subtracted')])
    def test_create_from_total_fc_with_dipole(
            self, total_fc_with_dipole_json, expected_fc_json):
        expected_fc = get_expected_fc(expected_fc_json)
        fc = get_fc(total_fc_with_dipole_json)
        fc = ForceConstants.from_total_fc_with_dipole(
            fc.crystal, fc.force_constants, fc.sc_matrix, fc.cell_origins,
            fc.born, fc.dielectric)
        check_force_constants(fc, expected_fc, fc_atol=2e-7)

    @pytest.mark.phonopy_reader
    @pytest.mark.parametrize('material, phonopy_args', [
        # Test all combinations of reading from .yaml with/without force
        # constants/born and different file formats. Extra files (e.g.
        # FORCE_CONSTANTS) have been renamed from their defaults to
        # avoid a false positive
        ('NaCl', {'summary_name': 'phonopy_nacl.yaml'}),
        ('NaCl', {'summary_name': 'phonopy_nacl_no_units.yaml'}),
        ('NaCl', {'summary_name': 'phonopy_full_fc.yaml'}),
        ('NaCl', {'summary_name': 'phonopy_nofc.yaml',
                  'fc_name': 'FORCE_CONSTANTS_nacl'}),
        ('NaCl', {'summary_name': 'phonopy_nofc.yaml',
                  'fc_name': 'FULL_FORCE_CONSTANTS'}),
        ('NaCl', {'summary_name': 'phonopy_nofc.yaml',
                  'fc_name': 'FULL_FORCE_CONSTANTS_single_number'}),
        ('NaCl', {'summary_name': 'phonopy_nofc.yaml',
                  'fc_name': 'full_force_constants.hdf5'}),
        ('NaCl', {'summary_name': 'phonopy_nofc.yaml',
                  'fc_name': 'force_constants.hdf5'}),
        ('NaCl', {'summary_name': 'phonopy_nofc.yaml',
                  'fc_name': 'force_constants_hdf5.test',
                  'fc_format': 'hdf5'}),
        ('NaCl', {'summary_name': 'phonopy_nofc_noborn.yaml',
                  'fc_name': 'FORCE_CONSTANTS_nacl',
                  'born_name': 'BORN_nacl'}),
        ('NaCl', {'summary_name': 'phonopy_nofc_noborn.yaml',
                  'fc_name': 'FORCE_CONSTANTS_nacl',
                  'born_name': 'BORN_nacl_nofactor'}),
        # Test that NAC factor in BORN file takes priority
        ('NaCl', {'summary_name': 'phonopy_nofc_noborn_wrongfactor.yaml',
                  'fc_name': 'FORCE_CONSTANTS_nacl',
                  'born_name': 'BORN_nacl'}),
        # Explicitly test the default behaviour (if fcs aren't found
        # in phonopy.yaml they should be read from FORCE_CONSTANTS. BORN
        # is not read by default as it is not required, so it is difficult
        # to tell in that case whether the user intended to read a BORN file
        # or not, and could end up in silently not reading the file).
        # This must be done in a separate directory to the above tests,
        # again to avoid false positives
        ('NaCl_default', {}),
        ('NaCl_prim', {'summary_name': 'phonopy_nacl.yaml'}),
        # Test NaCl with different nac_factor (2.0 with QE)
        ('NaCl_QE', {}),
        # Check born charges from updated Phonopy (>2.18) yaml format
        ('NaCl_phonopy_2.19', {'summary_name': 'phonopy_2.19_nacl.yaml'}),
        ('CaHgO2', {'summary_name': 'phonopy_au_units.yaml'}),
        ('CaHgO2', {'summary_name': 'mp-7041-20180417.yaml'}),
        ('CaHgO2', {'summary_name': 'phonopy_fullfc.yaml'}),
        ('CaHgO2', {'summary_name': 'phonopy_nofc.yaml',
                    'fc_name': 'FULL_FORCE_CONSTANTS'}),
        ('CaHgO2', {'summary_name': 'phonopy_nofc.yaml',
                    'fc_name': 'full_force_constants.hdf5'})])
    def test_create_from_phonopy(self, material, phonopy_args):
        phonopy_args['path'] = get_phonopy_path(material)
        fc = ForceConstants.from_phonopy(**phonopy_args)
        expected_fc = get_expected_fc(material)
        check_force_constants(fc, expected_fc)

    @pytest.mark.parametrize('faulty_arg, faulty_value, expected_exception', [
        ('sc_matrix',
         get_expected_fc('quartz').sc_matrix[:2],
         ValueError),
        ('cell_origins',
         get_expected_fc('quartz').sc_matrix,
         ValueError),
        ('force_constants',
         get_expected_fc('quartz').force_constants[:2],
         ValueError),
        ('born',
         get_expected_fc('quartz').born[:2],
         ValueError),
        ('dielectric',
         get_expected_fc('quartz').dielectric[:2],
         ValueError),
        ('sc_matrix',
         list(get_expected_fc('quartz').sc_matrix),
         TypeError),
        ('cell_origins',
         get_expected_fc('quartz').sc_matrix*ureg.meter,
         TypeError),
        ('crystal',
         get_crystal('LZO'),
         ValueError),
        ('force_constants',
         get_expected_fc('quartz').force_constants.magnitude,
         TypeError),
        ('born',
         list(get_expected_fc('quartz').born.magnitude),
         TypeError),
        ('dielectric',
         get_expected_fc('quartz').dielectric.shape,
         TypeError)])
    def test_faulty_object_creation(
            self, faulty_arg, faulty_value, expected_exception):
        expected_fc = get_expected_fc('quartz')
        # Inject the faulty value and get a tuple of constructor arguments
        faulty_args, faulty_kwargs = expected_fc.to_constructor_args(
            **{faulty_arg: faulty_value})
        with pytest.raises(expected_exception):
            ForceConstants(*faulty_args, **faulty_kwargs)

    @pytest.mark.parametrize('phonopy_args', [
        ({'summary_name': 'phonopy_nofc.yaml',
          'fc_name': 'force_constants.hdf5',
          'path': get_phonopy_path('NaCl')})])
    def test_create_from_phonopy_without_installed_modules_raises_err(
            self, phonopy_args, mocker):
        # Mock import of yaml, h5py to raise ModuleNotFoundError
        real_import = builtins.__import__
        def mocked_import(name, *args, **kwargs):
            if name == 'h5py' or name == 'yaml':
                raise ModuleNotFoundError
            return real_import(name, *args, **kwargs)
        mocker.patch('builtins.__import__', side_effect=mocked_import)
        with pytest.raises(ImportPhonopyReaderError):
            ForceConstants.from_phonopy(**phonopy_args)

    @pytest.mark.phonopy_reader
    @pytest.mark.parametrize('phonopy_args, err', [
        ({'summary_name': 'phonopy_nofc.yaml',
          'fc_name': 'force_constants.hdf5',
          'path': get_phonopy_path('NaCl'),
          'fc_format': 'nonsense'},
         ValueError),
        ({'summary_name': '../CaHgO2/phonopy_nofc.yaml',
          'fc_name': 'force_constants.hdf5',
          'path': get_phonopy_path('NaCl')},
         ValueError)])
    def test_create_from_phonopy_with_bad_inputs_raises_err(
            self, phonopy_args, err):
        with pytest.raises(err):
            ForceConstants.from_phonopy(**phonopy_args)

    @pytest.mark.phonopy_reader
    @pytest.mark.parametrize('material, phonopy_args', [
        ('NaCl', {'summary_name': 'phonopy_nofc_noborn_nofactor.yaml',
                  'fc_name': 'FORCE_CONSTANTS_nacl',
                  'born_name': 'BORN_nacl_nofactor'})])
    def test_create_from_phonopy_with_no_factor_raises_err(
            self, material, phonopy_args):
        phonopy_args['path'] = get_phonopy_path(material)
        with pytest.raises(KeyError):
            ForceConstants.from_phonopy(**phonopy_args)

    def test_create_from_castep_with_no_fc_raises_runtime_error(self):
        with pytest.raises(RuntimeError):
            ForceConstants.from_castep(
                get_castep_path('h-BN', 'h-BN_no_force_constants.castep_bin'))

    @pytest.mark.phonopy_reader
    @pytest.mark.parametrize('material, phonopy_args', [
        ('CaHgO2', {'summary_name': 'mp-7041-20180417.yaml'})])
    def test_create_from_phonopy_without_cloader_is_ok(
            self, material, phonopy_args, mocker):
        # Mock 'from yaml import CLoader as Loader' to raise ImportError
        real_import = builtins.__import__
        def mocked_import(
                name, globals, locals, fromlist, level):  # noqa: A002
            if (name == 'yaml'
                and fromlist is not None
                and fromlist[0] == 'CSafeLoader'):
                    raise ImportError
            return real_import(name, globals, locals, fromlist, level)
        mocker.patch('builtins.__import__', side_effect=mocked_import)

        phonopy_args['path'] = get_phonopy_path(material)
        fc = ForceConstants.from_phonopy(**phonopy_args)
        expected_fc = get_expected_fc(material)
        check_force_constants(fc, expected_fc)

    @pytest.mark.phonopy_reader
    def test_create_from_phonopy_with_coordinate_of_one(self, tmp_path):
        # An atom at a fractional coordinate of 1 (e.g. from wrapping a
        # tiny negative rounding error into the cell) is equivalent to
        # one at 0, and must give the same frequencies
        summary = Path(get_phonopy_path('NaCl', 'phonopy_nacl.yaml'))
        old = ('  - symbol: Na # 2\n    coordinates: [  0.000000000000000,'
               '  0.500000000000000,  0.500000000000000 ]')
        new = old.replace('[  0.000000000000000,', '[  1.000000000000000,')
        text = summary.read_text()
        assert old in text  # in both the primitive and unit cell
        (tmp_path / summary.name).write_text(text.replace(old, new))
        qpts = np.array([[0.02, 0.0, 0.0], [0.01, 0.02, 0.03],
                         [0.25, 0.0, 0.1], [0.5, 0.5, 0.5]])
        freqs = [
            ForceConstants.from_phonopy(
                path=path, summary_name=summary.name,
            ).calculate_qpoint_phonon_modes(qpts).frequencies
            for path in (summary.parent, tmp_path)]
        npt.assert_allclose(freqs[1].to('meV').magnitude,
                            freqs[0].to('meV').magnitude, atol=1e-8)


class TestForceConstantsSerialisation:

    @pytest.mark.parametrize('fc', [
        get_fc('quartz'),
        get_fc('LZO'),
        get_fc('NaCl')])
    def test_serialise_to_json_file(self, fc, tmp_path):
        output_file = tmp_path / 'tmp.test'
        fc.to_json_file(output_file)
        check_json_metadata(output_file, 'ForceConstants')
        deserialised_fc = ForceConstants.from_json_file(output_file)
        check_force_constants(fc, deserialised_fc)

    @pytest.fixture(params=[
        (get_fc('quartz'), get_expected_fc('quartz')),
        (get_fc('LZO'), get_expected_fc('LZO')),
        (get_fc('NaCl'), get_expected_fc('NaCl'))])
    def serialise_to_dict(self, request):
        fc, expected_fc = request.param
        # Convert to dict, then back to object to test
        fc_dict = fc.to_dict()
        fc_from_dict = ForceConstants.from_dict(fc_dict)
        return fc_from_dict, expected_fc

    def test_serialise_to_dict(self, serialise_to_dict):
        fc, expected_fc = serialise_to_dict
        check_force_constants(fc, expected_fc)


class TestForceConstantsUnitConversion:

    @pytest.mark.parametrize('material, attr, unit_val', [
        ('quartz', 'force_constants', 'hartree/bohr**2'),
        ('quartz', 'dielectric', 'e**2/(angstrom*eV)'),
        ('quartz', 'born', 'C')])
    def test_correct_unit_conversion(self, material, attr, unit_val):
        fc = get_fc(material)
        check_unit_conversion(fc, attr, unit_val)

    @pytest.mark.parametrize('material, unit_attr, unit_val, err', [
        ('quartz', 'force_constants_unit', 'hartree', ValueError),
        ('quartz', 'dielectric_unit', 'angstrom', ValueError),
        ('quartz', 'born_unit', '1/cm', ValueError)])
    def test_incorrect_unit_conversion(self, material, unit_attr,
                                       unit_val, err):
        fc = get_fc(material)
        with pytest.raises(err):
            setattr(fc, unit_attr, unit_val)


class TestForceConstantsSetters:

    @pytest.mark.parametrize('material, attr, unit, scale', [
        ('quartz', 'force_constants', 'hartree/bohr**2', 2.),
        ('quartz', 'force_constants', 'meV/angstrom**2', 3.),
        ('quartz', 'dielectric', 'e**2/(angstrom*eV)', 5.),
        ('quartz', 'dielectric', 'e**2/(bohr*hartree)', 2.),
        ('quartz', 'born', 'e', 2.),
        ('quartz', 'born', 'C', 2.),
        ])
    def test_setter_correct_units(self, material, attr,
                                  unit, scale):
        fc = get_fc(material)
        check_property_setters(fc, attr, unit, scale)

    @pytest.mark.parametrize('material, attr, unit, err', [
        ('quartz', 'force_constants', 'hartree/bohr', ValueError),
        ('quartz', 'dielectric', 'e/meV', ValueError),
        ('quartz', 'born', 'kg', ValueError)])
    def test_incorrect_unit_conversion(self, material, attr,
                                       unit, err):
        fc = get_fc(material)
        new_attr = getattr(fc, attr).magnitude*ureg(unit)
        with pytest.raises(err):
            setattr(fc, attr, new_attr)


def _reference_dipole_init(
    crystal: Crystal,
    born: np.ndarray,
    dielectric: np.ndarray,
    dipole_parameter: float = 1.0,
) -> dict[str, float | np.ndarray]:
    """Direct pairwise Ewald reference (Gonze & Lee PRB 55, 10355)."""
    cell_vectors = crystal._cell_vectors
    recip = crystal.reciprocal_cell.to('1/bohr').magnitude
    n_atoms = crystal.n_atoms
    atom_r = crystal.atom_r
    inv_dielectric = np.linalg.inv(dielectric)
    sqrt_pi = math.sqrt(math.pi)
    abc_mag = np.linalg.norm(cell_vectors, axis=1)
    upper_lambda = (
        sqrt_pi
        / np.prod(abc_mag) ** (1.0 / 3)
        * n_atoms ** (1.0 / 6)
        * np.linalg.det(dielectric) ** (1.0 / 6)
        * dipole_parameter
    )
    lambda_2 = upper_lambda**2
    max_shells = 50
    frac_tol = 1e-15

    n_elems = n_atoms * (n_atoms + 1) // 2
    H_ab = np.zeros((0, n_elems, 3, 3))
    cells = np.zeros((0, 3))
    atom_r_cart = atom_r @ cell_vectors
    atom_r_e = atom_r_cart @ inv_dielectric
    r0_max = 0.0
    for n in range(max_shells):
        cells_tmp = ForceConstants._get_shell_origins(n)
        cells_cart = cells_tmp @ cell_vectors
        cells_e = cells_cart @ inv_dielectric
        h_tmp = np.zeros((len(cells_tmp), n_elems, 3, 3))
        idx = 0
        for i in range(n_atoms):
            for j in range(i, n_atoms):
                if not (n == 0 and i == j):
                    diffs = (atom_r_cart[i] - atom_r_cart[j]) - cells_cart
                    deltas = (atom_r_e[i] - atom_r_e[j]) - cells_e
                    norms_2 = np.einsum('ij,ij->i', deltas, diffs) * lambda_2
                    norms = np.sqrt(norms_2)
                    exp_t = 2 * np.exp(-norms_2) / (sqrt_pi * norms_2)
                    erfc_t = erfc(norms) / (norms * norms_2)
                    f1 = lambda_2 * (
                        3 * erfc_t / norms_2 + exp_t * (3 / norms_2 + 2)
                    )
                    f2 = erfc_t + exp_t
                    deltas_ab = np.einsum('ij,ik->ijk', deltas, deltas)
                    h_tmp[:, idx] = (
                        np.einsum('i,ijk->ijk', f1, deltas_ab)
                        - np.einsum('i,jk->ijk', f2, inv_dielectric)
                    )
                idx += 1
        if n == 0:
            r0_max = np.amax(np.abs(h_tmp))
        if np.amax(np.abs(h_tmp)) > frac_tol * r0_max:
            H_ab = np.concatenate((H_ab, h_tmp))
            cells = np.concatenate((cells, cells_tmp))
        else:
            break
    real_q0 = np.zeros((n_atoms, n_atoms, 3, 3))
    real_q0[np.triu_indices(n_atoms)] = np.sum(H_ab, axis=0)
    real_q0 *= upper_lambda**3 / math.sqrt(np.linalg.det(dielectric))

    recip_q0 = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.complex128)
    gvecs_cart = np.array([[0., 0., 0.]])
    gvec_phases = np.tile([1. + 0.j], (1, n_atoms))
    first_shell_max = 0.0
    for n in range(1, max_shells):
        gvecs = ForceConstants._get_shell_origins(n)
        gvecs_cart_tmp = gvecs @ recip
        gvec_phases_tmp = np.exp(2j * math.pi * (gvecs @ atom_r.T))
        gvecs_ab = np.einsum('ij,ik->ijk', gvecs_cart_tmp, gvecs_cart_tmp)
        k_len_2 = np.einsum('ijk,jk->i', gvecs_ab, dielectric) / (4 * lambda_2)
        recip_exp = np.exp(-k_len_2) / k_len_2
        rq_tmp = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.complex128)
        for i in range(n_atoms):
            for j in range(i, n_atoms):
                phase_exp = gvec_phases_tmp[:, i] / gvec_phases_tmp[:, j]
                rq_tmp[i, j] = np.einsum(
                    'ijk,i,i->jk', gvecs_ab, phase_exp, recip_exp
                )
        if n == 1:
            first_shell_max = np.amax(np.abs(rq_tmp))
        if np.amax(np.abs(rq_tmp)) > frac_tol * first_shell_max:
            gvecs_cart = np.concatenate((gvecs_cart, gvecs_cart_tmp))
            gvec_phases = np.concatenate((gvec_phases, gvec_phases_tmp))
            recip_q0 += rq_tmp
        else:
            break
    vol = crystal.cell_volume.to('bohr^3').magnitude
    recip_q0 *= math.pi / (vol * lambda_2)

    for i in range(1, n_atoms):
        for j in range(i):
            real_q0[i, j] = np.conj(real_q0[j, i])
            recip_q0[i, j] = np.conj(recip_q0[j, i])

    dipole_q0 = np.zeros((n_atoms, 3, 3), dtype=np.complex128)
    for i in range(n_atoms):
        for j in range(n_atoms):
            for a in range(3):
                for b in range(3):
                    dipole_q0[i, a, b] += np.sum(
                        np.einsum('i,j', born[i, a, :], born[j, b, :])
                        * (recip_q0[i, j] - real_q0[i, j])
                    )
        dipole_q0[i] = 0.5 * (dipole_q0[i] + np.transpose(dipole_q0[i]))

    return {
        'dipole_parameter': dipole_parameter,
        'lambda': upper_lambda,
        'H_ab': H_ab,
        'cells': cells,
        'gvecs_cart': gvecs_cart,
        'gvec_phases': gvec_phases,
        'dipole_q0': dipole_q0,
    }


class TestForceConstantsDipoleCorrection:

    @pytest.mark.parametrize('material', ['quartz', 'NaCl'])
    @pytest.mark.parametrize('dipole_parameter', [0.75, 1.0, 1.5])
    def test_dipole_correction_matches_pairwise_reference(
        self, material, dipole_parameter
    ):
        fc = get_fc(material)
        got = ForceConstants._dipole_correction_init(
            fc.crystal, fc._born, fc._dielectric, dipole_parameter
        )
        ref = _reference_dipole_init(
            fc.crystal, fc._born, fc._dielectric, dipole_parameter
        )

        assert got['dipole_parameter'] == ref['dipole_parameter']
        npt.assert_allclose(got['lambda'], ref['lambda'], rtol=1e-15, atol=0)
        for key in ('H_ab', 'cells', 'gvecs_cart', 'gvec_phases', 'dipole_q0'):
            assert got[key].shape == ref[key].shape
            assert got[key].dtype == ref[key].dtype
            assert got[key].flags['C_CONTIGUOUS']
            npt.assert_allclose(got[key], ref[key], rtol=1e-12, atol=1e-12)

        for q in (
            np.array([0.0, 0.0, 0.0]),
            np.array([0.1, 0.2, 0.3]),
            np.array([0.5, -0.25, 0.125]),
        ):
            corr = ForceConstants._calculate_dipole_correction(
                q, fc.crystal, fc._born, fc._dielectric, got
            )
            # Hermitian dynamical matrix correction and periodic in q + G
            npt.assert_allclose(corr, corr.conj().T, rtol=1e-12, atol=1e-12)
            corr_shifted = ForceConstants._calculate_dipole_correction(
                q + np.array([1.0, -2.0, 3.0]),
                fc.crystal,
                fc._born,
                fc._dielectric,
                got,
            )
            npt.assert_allclose(corr_shifted, corr, rtol=1e-12, atol=1e-12)

    def test_dipole_correction_chunked_batch_parity(self, monkeypatch):
        fc = get_fc('quartz')
        baseline = ForceConstants._dipole_correction_init(
            fc.crystal, fc._born, fc._dielectric, dipole_parameter=1.0
        )
        q_pts = (np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.2, 0.3]))
        baseline_corrs = [
            ForceConstants._calculate_dipole_correction(
                q, fc.crystal, fc._born, fc._dielectric, baseline
            )
            for q in q_pts
        ]
        # Force both per-cell contiguous and multi-batch pair/G-chunked paths
        monkeypatch.setattr(fc_module, '_REAL_SHELL_MAX_WORK', 16)
        monkeypatch.setattr(fc_module, '_RECIP_MAX_WORK', 64)
        chunked = ForceConstants._dipole_correction_init(
            fc.crystal, fc._born, fc._dielectric, dipole_parameter=1.0
        )
        for key in ('H_ab', 'cells', 'gvecs_cart', 'gvec_phases', 'dipole_q0'):
            npt.assert_allclose(
                chunked[key], baseline[key], rtol=1e-13, atol=1e-13
            )
        for q, expected in zip(q_pts, baseline_corrs, strict=True):
            got = ForceConstants._calculate_dipole_correction(
                q, fc.crystal, fc._born, fc._dielectric, chunked
            )
            npt.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)

    def test_dipole_correction_single_atom_and_non_spd_fallback(self):
        # Single-atom crystal produces empty real-space H_ab / cells
        crystal_1 = Crystal(
            np.eye(3) * 5.0 * ureg('bohr'),
            np.array([[0.0, 0.0, 0.0]]),
            np.array(['Si']),
            np.array([28.0]) * ureg('amu'),
        )
        born_1 = np.zeros((1, 3, 3))
        diel_1 = np.eye(3) * 2.0
        d1 = ForceConstants._dipole_correction_init(crystal_1, born_1, diel_1)
        assert d1['H_ab'].shape == (0, 1, 3, 3)
        assert d1['cells'].shape == (0, 3)
        for q in (np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.2, 0.3])):
            corr = ForceConstants._calculate_dipole_correction(
                q, crystal_1, born_1, diel_1, d1
            )
            npt.assert_allclose(corr, np.zeros((3, 3), dtype=np.complex128))

        # Slightly asymmetric dielectric exercises the non-SPD bound fallback
        fc = get_fc('NaCl')
        asym_diel = fc._dielectric.copy()
        asym_diel[0, 1] = 1e-4
        got = ForceConstants._dipole_correction_init(
            fc.crystal, fc._born, asym_diel, dipole_parameter=1.0
        )
        ref = _reference_dipole_init(
            fc.crystal, fc._born, asym_diel, dipole_parameter=1.0
        )
        for key in ('H_ab', 'cells', 'gvecs_cart', 'gvec_phases', 'dipole_q0'):
            npt.assert_allclose(got[key], ref[key], rtol=1e-12, atol=1e-12)

    @pytest.mark.c_extension
    def test_dipole_python_and_c_extension_parity(self):
        fc = get_fc('quartz')
        qpts = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [0.5, 0.0, 0.5]])
        py_modes = fc.calculate_qpoint_phonon_modes(
            qpts, dipole_parameter=0.75, use_c=False
        )
        c_modes = fc.calculate_qpoint_phonon_modes(
            qpts, dipole_parameter=0.75, use_c=True, n_threads=1
        )
        npt.assert_allclose(
            py_modes.frequencies.magnitude,
            c_modes.frequencies.magnitude,
            rtol=1e-10,
            atol=1e-10,
        )
