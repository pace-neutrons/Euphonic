from collections.abc import Sequence
import math
from multiprocessing import cpu_count
import os
from pathlib import Path
import re
from types import NoneType
from typing import (
    Any,
    Literal,
)
import warnings

import numpy as np
from pint import Quantity
from scipy.special import erfc
from threadpoolctl import threadpool_info, threadpool_limits
from typing_extensions import Self

from euphonic.crystal import Crystal
from euphonic.io import (
    _obj_from_json_file,
    _obj_to_dict,
    _obj_to_json_file,
    _process_dict,
)
from euphonic.qpoint_frequencies import QpointFrequencies
from euphonic.qpoint_phonon_modes import QpointPhononModes
from euphonic.readers import castep, phonopy, vasp
from euphonic.ureg import ureg
from euphonic.util import (
    _get_supercell_relative_idx,
    dedent_and_fill,
    format_error,
    get_all_origins,
    is_gamma,
)
from euphonic.validate import (
    InputCheck,
    _check_constructor_inputs,
    _check_unit_conversion,
    _ensure_contiguous_args,
    _ensure_contiguous_attrs,
)


class NotEnoughAcousticModesError(Exception): ...

class ImportCError(Exception):
    pass


class ForceConstants:
    """
    A class to read and store the data required for a phonon
    interpolation calculation from model (e.g. CASTEP) output,
    and calculate phonon frequencies/eigenvectors at arbitrary q-points
    via Fourier interpolation

    Attributes
    ----------
    crystal
        Lattice and atom information
    force_constants
        Shape (n_cells_in_sc, 3*n_atoms, 3*n_atoms) float Quantity in
        energy/length**2 units. The force constants matrix
    sc_matrix
        Shape (3, 3) int ndarray. The transformation matrix to convert
        from the unit cell vectors to the supercell vectors
    n_cells_in_sc
        Number of cells in the supercell
    cell_origins
        Shape (n_cells_in_sc, 3) int ndarray. The origin coordinates of
        each unit cell within the supercell, in units of the unit cell
        vectors
    born
        Shape (n_atoms, 3, 3) float Quantity in charge units or None.
        The Born charges for each atom
    dielectric
        Shape (3, 3) float Quantity in charge**2/(length*energy) units
        or None. The dielectric permittivity tensor
    """

    def __init__(self, crystal: Crystal, force_constants: Quantity,
                 sc_matrix: np.ndarray, cell_origins: np.ndarray,
                 born: Quantity | None = None,
                 dielectric: Quantity | None = None) -> None:
        """
        Parameters
        ----------
        crystal
            Lattice and atom information
        force_constants
            Shape (n_cells_in_sc, 3*n_atoms, 3*n_atoms) float Quantity
            in energy/length**2 units. The force constants matrix
        sc_matrix
            Shape (3, 3) int ndarray. The transformation matrix to
            convert from the unit cell vectors to the supercell vectors
        cell_origins
            Shape (n_cells_in_sc, 3) int ndarray. The origin
            coordinates of each unit cell within the supercell, in
            units of the unit cell vectors
        born
            Shape (n_atoms, 3, 3) float Quantity in charge units. The
            Born charges for each atom
        dielectric
            Shape (3, 3) float Quantity in charge**2/(length*energy)
            units. The dielectric permittivity tensor
        """
        # Check independent inputs first
        _check_constructor_inputs(
            InputCheck(crystal, (Crystal,), {}, 'crystal'),
            InputCheck(sc_matrix, (np.ndarray,), {(3, 3)}, 'sc_matrix'),
        )
        n_at = crystal.n_atoms
        n_sc = int(np.rint(np.absolute(np.linalg.det(sc_matrix))))
        # Now check other derived input shapes
        _check_constructor_inputs(
            InputCheck(force_constants, (Quantity,),
                       {(n_sc, 3*n_at, 3*n_at)}, 'force_constants'),
            InputCheck(cell_origins, (np.ndarray,),
                       {(n_sc, 3)}, 'cell_origins'),
            InputCheck(born, (Quantity, NoneType),
                       {(n_at, 3, 3)}, 'born'),
            InputCheck(dielectric, (Quantity, NoneType),
                       {(3, 3)}, 'dielectric'),
        )
        self.crystal = crystal
        self._force_constants = force_constants.to(
            'hartree/bohr**2').magnitude
        self.force_constants_unit = str(force_constants.units)
        self.sc_matrix = sc_matrix
        self.cell_origins = cell_origins
        self.n_cells_in_sc = n_sc

        if born is not None and dielectric is not None:
            self._born = born.to(ureg.e).magnitude
            self.born_unit = str(born.units)
            self._dielectric = dielectric.to(ureg(
                'e**2/(bohr*hartree)')).magnitude
            self.dielectric_unit = str(dielectric.units)
        else:
            self._born = None
            self.born_unit = str(ureg.e)
            self._dielectric = None
            self.dielectric_unit = str(ureg(
                'e**2/(bohr*hartree)'))

    @property
    def force_constants(self) -> Quantity:
        return self._force_constants*ureg(
            'hartree/bohr**2').to(
                self.force_constants_unit)

    @force_constants.setter
    def force_constants(self, value: Quantity) -> None:
        self.force_constants_unit = str(value.units)
        self._force_constants = value.to('hartree/bohr**2').magnitude

    @property
    def born(self) -> Quantity | None:
        if self._born is not None:
            return self._born*ureg('e').to(self.born_unit)
        return None

    @born.setter
    def born(self, value: Quantity) -> None:
        self.born_unit = str(value.units)
        self._born = value.to('e').magnitude

    @property
    def dielectric(self) -> Quantity | None:
        if self._dielectric is not None:
            return self._dielectric*ureg(
                'e**2/(bohr*hartree)').to(self.dielectric_unit)
        return None

    @dielectric.setter
    def dielectric(self, value: Quantity) -> None:
        self.dielectric_unit = str(value.units)
        self._dielectric = value.to('e**2/(bohr*hartree)').magnitude

    def __setattr__(self, name: str, value: Any) -> None:
        _check_unit_conversion(self, name, value,
                               ['force_constants_unit', 'born_unit',
                                'dielectric_unit'])
        super().__setattr__(name, value)

    def calculate_qpoint_phonon_modes(
            self,
            qpts: np.ndarray,
            *,
            weights: np.ndarray | None = None,
            asr: Literal['realspace', 'reciprocal'] | None = None,
            dipole: bool = True,
            dipole_parameter: float = 1.0,
            splitting: bool = True,
            insert_gamma: bool = False,
            reduce_qpts: bool = True,
            use_c: bool | None = None,
            n_threads: int | None = None,
            return_mode_gradients: bool = False,
            ) -> QpointPhononModes | tuple[QpointPhononModes, Quantity]:
        """
        Calculate phonon frequencies and eigenvectors at specified
        q-points from a force constants matrix via Fourier interpolation

        Parameters
        ----------
        qpts
            Shape (n_qpts, 3) float ndarray. The q-points to
            interpolate onto in reciprocal cell vector units
        weights
            Shape (n_qpts,) float ndarray. The weight for each q-point.
            If not given, equal weights are
            applied
        asr
            Which acoustic sum rule correction to apply. 'realspace' applies
            the correction to the force constant matrix in real
            space. 'reciprocal' applies the correction to the dynamical matrix
            at every q-point
        dipole
            Whether to calculate the dipole tail correction to the dynamical
            matrix at each q-point using the Ewald sum, if the Born
            charges and dielectric permitivitty tensor are present.
        dipole_parameter
            Changes the cutoff in real/reciprocal space for the dipole
            Ewald sum. A higher value uses more reciprocal terms. If tuned
            correctly this can result in performance improvements. See
            euphonic-optimise-dipole-parameter program for help on choosing
            a good dipole_parameter.
        splitting
            Whether to calculate the LO-TO splitting at the gamma
            points. Only applied if dipole is True and the Born charges
            and dielectric permitivitty tensor are present.
        insert_gamma
            If splitting is True, this will insert gamma points into
            qpts to store the extra split frequencies. Note this means
            that the length of qpts in the output QpointPhononModes
            object will not necessarily be the same as the input qpts.
            If qpts already contains double gamma points where you want
            split frequencies, leave this as False.
        reduce_qpts
            Whether to use periodicity to reduce all q-points and only
            calculate for unique q-points within the 1st BZ. This won't
            change the output but could increase performance.
        use_c
            Whether to use C instead of Python to calculate and
            diagonalise the dynamical matrix. By default this is None
            and will use the C extension if it is installed, and fall
            back to Python if not. If use_c=True, this will force use
            of the C extension and an error will be raised if it
            is not installed. If use_c=False, this will force use
            of Python, even if the C extension is installed
        n_threads
            The number of OpenMP threads to use when looping over
            q-points in C. By default this is None, in which case
            the environment variable EUPHONIC_NUM_THREADS will be used
            to determine number of threads, if this is not set then
            the value returned from multiprocessing.cpu_count() will be
            used
        return_mode_gradients
            Whether to also return the vector mode gradients (in
            Cartesian coordinates). These can be converted to mode
            widths and used in adaptive broadening for DOS. For details
            on how these are calculated see the Notes section

        Returns
        -------
        qpoint_phonon_modes
            A QpointPhononModes object containing the interpolated
            frequencies and eigenvectors at each q-point. Note that if
            there is LO-TO splitting, and insert_gamma=True, the number
            of input q-points may not be the same as in the output
            object
        mode_gradients
            Optional shape (n_qpts, n_branches, 3) float Quantity,
            the vector mode gradients dw/dq in Cartesian coordinates.
            Is only returned if return_mode_gradients is true


        Raises
        ------
        ImportCError
            If use_c=True but the C extension cannot be imported

        Notes
        -----

        **Phonon Frequencies/Eigenvectors Calculation**

        Phonon frequencies/eigenvectors are calculated at any q-point by
        Fourier interpolation of a force constants matrix. The force
        constants matrix is defined as [1]_:

        .. math::

          \\Phi_{\\alpha {\\alpha}^\\prime}^{\\kappa {\\kappa}^\\prime}(0,l) =
          \\frac{\\partial^{2}E}{{\\partial}u_{\\kappa\\alpha0}{\\partial}u_{{{\\kappa}^\\prime}{{\\alpha}^\\prime}l}}

        where the unit cell containing the displaced atom is labelled
        :math:`0` and :math:`l` runs over unit cells in the crystal,
        :math:`\\kappa` runs over atoms in the unit cell, :math:`\\alpha`
        runs over the Cartesian directions, and :math:`u_{\\kappa{\\alpha}l}`
        is the displacement of atom :math:`\\kappa` in cell :math:`l` in
        direction :math:`\\alpha` from its equilibrium position. This can be
        used to calculate the dynamical matrix
        :math:`D_{\\alpha {\\alpha}^\\prime}^{\\kappa {\\kappa}^\\prime}` at
        :math:`\\mathbf{q}`:

        .. math::

          D_{\\alpha {\\alpha^\\prime}}^{\\kappa {\\kappa^\\prime}}(\\mathbf{q}) =
          \\frac{1}{\\sqrt{M_\\kappa M_{\\kappa^\\prime}}}
          \\sum_{l}\\Phi_{\\alpha {\\alpha^\\prime}}^{\\kappa {\\kappa^\\prime}}\\exp\\left(-i\\mathbf{q}\\cdot \\mathbf{R}_l\\right)

        where :math:`M_\\kappa` is the mass of atom :math:`\\kappa`,
        :math:`\\mathbf{R}_l` is the vector from the origin to the
        :math:`l^\\textrm{th}` unit cell. The eigenvalue equation
        for the dynamical matrix is then:

        .. math::

          \\sum_{\\kappa^\\prime \\alpha^\\prime}D_{\\alpha {\\alpha}^\\prime}^{\\kappa {\\kappa}^\\prime}(\\mathbf{q}) {e}_{\\mathbf{q}\\nu{\\kappa^\\prime}{\\alpha^\\prime}} =
          {\\omega}_{\\mathbf{q}\\nu}^2 {e}_{\\mathbf{q}\\nu\\kappa\\alpha}

        where the eigenvalues :math:`{\\omega}_{\\mathbf{q}\\nu}^2` are the
        square of the phonon frequencies of mode :math:`\\nu` at
        :math:`\\mathbf{q}`, and the eigenvectors
        :math:`\\mathbf{e}_{\\mathbf{q}\\nu\\kappa}` are the phonon
        polarisation vectors at :math:`\\mathbf{q}` of mode :math:`\\nu`
        for atom :math:`\\kappa`. The produced eigenvectors are normalised
        such that:

        .. math::

          \\sum_{\\kappa}{|\\mathbf{e}_{\\mathbf{q}\\nu\\kappa}|^2} = 1

        In polar materials, there is an additional long-ranged
        correction to the force constants matrix (applied if
        dipole=True) and a non-analytical correction at the gamma point
        [2]_ (applied if splitting=True).

        .. [1] M. T. Dove, Introduction to Lattice Dynamics, Cambridge University Press, Cambridge, 1993, 83-87
        .. [2] X. Gonze, J. C. Charlier, D. C. Allan, M. P. Teter, Phys. Rev. B, 1994, 50, 13035-13038

        **Mode Gradients Calculation**

        The mode gradients can be used to calculate mode widths to be used
        in the adaptive broadening scheme [3]_ when computing a DOS - this
        broadens each mode contribution individually according to its mode
        width. The mode widths are proportional to the mode gradients and
        can be estimated using ``euphonic.util.mode_gradients_to_widths``

        The mode gradients :math:`\\frac{d\\omega_{\\mathbf{q}\\nu}}{d\\mathbf{q}}` at each :math:`\\mathbf{q}`
        are calculated at the same time as the phonon frequencies and
        eigenvectors as follows.

        Firstly, the eigenvalue equation above can be written in matrix
        form as:

        .. math::

          E(\\mathbf{q})\\Omega(\\mathbf{q}) = D(\\mathbf{q})E(\\mathbf{q})

        .. math::

          \\Omega(\\mathbf{q}) = E^{-1}(\\mathbf{q})D(\\mathbf{q})E(\\mathbf{q})

        Where :math:`\\Omega(\\mathbf{q})` is the diagonal matrix of phonon
        frequencies squared :math:`\\omega_{\\mathbf{q}\\nu}^{2}` and :math:`E(\\mathbf{q})`
        is the matrix containing eigenvectors for all modes.
        :math:`\\frac{d\\omega_{\\mathbf{q}\\nu}}{d\\mathbf{q}}`, can then
        be obtained by differentiating the above equation with respect
        to :math:`\\mathbf{q}` using the product rule:

        .. math::

          \\frac{d\\Omega}{d\\mathbf{q}} = 2\\omega_{\\mathbf{q}\\nu}\\frac{d\\omega_{\\mathbf{q}\\nu}}{d\\mathbf{q}}\\delta_{\\nu \\nu^{\\prime}}

        .. math::

          \\frac{d\\omega_{\\mathbf{q}\\nu}}{d\\mathbf{q}} = \\frac{1}{2\\omega_{\\mathbf{q}\\nu}}{(
          \\frac{d{E^{-1}}}{d\\mathbf{q}}DE +
          E^{-1}\\frac{dD}{d\\mathbf{q}}E +
          E^{-1}D\\frac{dE}{d\\mathbf{q}})}

        Given that eigenvectors are normalised and orthogonal, an identity can be employed:

        .. math::

          \\frac{d}{d\\lambda}E^{\\prime}E = 0

        So terms involving the first derivative of the eigenvector matrix can be set to zero, resulting in:

        .. math::

          \\frac{d\\omega_{\\mathbf{q}\\nu}}{d\\mathbf{q}} = \\frac{1}{2\\omega_{\\mathbf{q}\\nu}}{(E^{-1}\\frac{dD}{d\\mathbf{q}}E)}

        :math:`\\frac{dD}{d\\mathbf{q}}` can be obtained by differentiating the Fourier equation above:

        .. math::

          \\frac{dD_{\\alpha {\\alpha}^\\prime}^{\\kappa {\\kappa}^\\prime}}{d\\mathbf{q}} =
          \\frac{-i \\mathbf{R}_l}{\\sqrt{M_\\kappa M_{\\kappa ^\\prime}}}
          \\sum_{l}\\Phi_{\\alpha\\alpha^\\prime}^{\\kappa\\kappa^\\prime}\\exp\\left(-i\\mathbf{q}\\cdot \\mathbf{R}_l\\right)

        .. [3] J. R. Yates, X. Wang, D. Vanderbilt and I. Souza, Phys. Rev. B, 2007, 75, 195121
        """  # noqa: E501
        qpts, freqs, weights, evecs, grads = self._calculate_phonons_at_qpts(
            qpts, weights, asr, dipole, dipole_parameter, splitting,
            insert_gamma, reduce_qpts, use_c, n_threads,
            return_mode_gradients, return_eigenvectors=True)
        qpt_ph_modes = QpointPhononModes(
            self.crystal, qpts, freqs, evecs, weights=weights)
        if return_mode_gradients:
            return qpt_ph_modes, grads
        return qpt_ph_modes

    def calculate_qpoint_frequencies(
            self,
            qpts: np.ndarray,
            *,
            weights: np.ndarray | None = None,
            asr: Literal['realspace', 'reciprocal'] | None = None,
            dipole: bool = True,
            dipole_parameter: float = 1.0,
            splitting: bool = True,
            insert_gamma: bool = False,
            reduce_qpts: bool = True,
            use_c: bool | None = None,
            n_threads: int | None = None,
            return_mode_gradients: bool = False,
            ) -> QpointFrequencies | tuple[QpointFrequencies, Quantity]:
        """
        Calculate phonon frequencies (without eigenvectors) at specified
        q-points. See ForceConstants.calculate_qpoint_phonon_modes for
        argument and algorithm details
        """
        qpts, freqs, weights, _, grads = self._calculate_phonons_at_qpts(
            qpts, weights, asr, dipole, dipole_parameter, splitting,
            insert_gamma, reduce_qpts, use_c, n_threads,
            return_mode_gradients, return_eigenvectors=False)
        qpt_freqs = QpointFrequencies(
            self.crystal, qpts, freqs, weights=weights)
        if return_mode_gradients:
            return qpt_freqs, grads
        return qpt_freqs


    def _calculate_phonons_at_qpts(  # noqa: C901
            self,
            qpts: np.ndarray,
            weights: np.ndarray | None,
            asr: Literal['realspace', 'reciprocal'] | None,
            dipole: bool,                # noqa: FBT001
            dipole_parameter: float,
            splitting: bool,             # noqa: FBT001
            insert_gamma: bool,          # noqa: FBT001
            reduce_qpts: bool,           # noqa: FBT001
            use_c: bool | None,          # noqa: FBT001
            n_threads: int | None,
            return_mode_gradients: bool, # noqa: FBT001
            return_eigenvectors: bool) -> tuple[  # noqa: FBT001
                np.ndarray, Quantity, np.ndarray | None,
                np.ndarray | None, Quantity] | None:
        """
        Calculates phonon frequencies, and optionally eigenvectors and
        phonon frequency gradients. See calculate_qpoint_phonon_modes
        for argument details

        Returns
        -------
        qpts
            Shape (n_qpts, 3) float ndarray. The calculated q-points,
            note that this may not be the same as the input q-points
            if splitting and insert_gamma=True and there are gamma
            points
        frequencies
            Shape (n_qpts, 3*n_atoms) float Quantity in energy units,
            the phonon frequencies. n_qpts may not be the same as the
            number of input q-points, if splitting and
            insert_gamma=True and there are gamma points
        weights
            Shape (n_qpts,) float ndarray. The weight of each q-point
        eigenvectors
            Shape (n_qpts, 3*n_atoms, n_atoms, 3) complex ndarray
        gradients
            Shape (n_qpts, 3*n_atoms, 3) float Quantity in
            energy*length units. The phonon mode gradients
        """
        # Check weights is of appropriate type and shape, to avoid doing all
        # the interpolation only for it to fail creating QpointPhononModes
        _check_constructor_inputs(
            InputCheck(weights, (np.ndarray, NoneType),
                       {(len(qpts),)}, 'weights'),
        )

        # Set default splitting params
        if self.born is None or self.dielectric is None:
            dipole = False
        if not dipole:
            splitting = False

        if splitting and insert_gamma:
            # Duplicate gamma points where there is splitting
            gamma_i = np.where(is_gamma(qpts))[0]
            split_gamma = gamma_i[np.where(
                np.logical_and(gamma_i > 0, gamma_i < len(qpts) - 1))]
            qpts = np.insert(qpts, split_gamma, qpts[split_gamma], axis=0)
            # It doesn't necessarily make sense to use both weights
            # (usually used for DOS) and splitting (usually used for
            # bandstructures) but we need to handle this case anyway
            # Where 1 q-point splits into 2, half the weight for each
            if weights is not None:
                # Don't change original array
                weights = np.copy(weights)
                weights[split_gamma] = weights[split_gamma]/2
                weights = np.insert(weights, split_gamma,
                                    weights[split_gamma])

        if reduce_qpts:
            norm_qpts = qpts - np.rint(qpts)
            # Ensure gamma points are exactly zero, otherwise you may
            # have a case where small fp differences mean np.unique
            # doesn't reduce them, yet they're all classified as gamma
            # points. This causes indexing errors later when calculating
            # q-directions as there are then points in reduced_qpts
            # whose index isn't in qpts_i
            gamma_i = np.where(is_gamma(qpts))[0]
            n_gamma = len(gamma_i)
            norm_qpts[gamma_i] = 0.
            reduced_qpts, qpts_i = np.unique(norm_qpts, return_inverse=True,
                                             axis=0)
            qpts_i = qpts_i.flatten()

            n_rqpts = len(reduced_qpts)
            # Special handling of gamma points - don't reduce gamma
            # points if LO-TO splitting
            if splitting and n_gamma > 1:
                # Replace any gamma points and their indices with new
                # gamma points appended onto the reduced q-point array,
                # so each gamma can have its own splitting
                qpts_i[gamma_i[1:]] = range(n_rqpts, n_rqpts + n_gamma - 1)
                reduced_qpts = np.append(reduced_qpts,
                                         np.tile(np.array([0., 0., 0. ]),
                                                 (n_gamma - 1, 1)),
                                         axis=0)
                n_rqpts = len(reduced_qpts)
        else:
            reduced_qpts = qpts
            qpts_i = np.arange(0, len(qpts), dtype=np.int32)
            n_rqpts = len(qpts)

        # Get q-directions for non-analytical corrections
        if splitting:
            split_idx = np.where(is_gamma(reduced_qpts))[0]
            q_dirs = self._get_q_dirs(qpts, qpts_i, split_idx)
        else:
            split_idx = np.array([])
            q_dirs = np.array([])

        n_sc_shells = 2  # How many supercells out to search for atom images
        # Construct list of supercell atom images
        if not hasattr(self, '_sc_image_i'):
            self._calculate_supercell_images(n_sc_shells)

        # Get a list of all the unique supercell image origins and cell
        # origins in x, y, z and how to rebuild them to minimise
        # expensive phase calculations later
        sc_image_r = get_all_origins(
            np.repeat(n_sc_shells, 3) + 1, min_xyz=-np.repeat(n_sc_shells, 3))
        sc_origins = (sc_image_r @ self.sc_matrix).astype(np.int32)
        unique_sc_origins = [[] for i in range(3)]
        unique_sc_i = np.zeros((len(sc_origins), 3), dtype=np.int32)
        unique_cell_origins = [[] for i in range(3)]
        unique_cell_i = np.zeros((len(self.cell_origins), 3), dtype=np.int32)
        for i in range(3):
            unique_sc_origins[i], unique_sc_i[:, i] = np.unique(
                sc_origins[:, i], return_inverse=True)
            unique_cell_origins[i], unique_cell_i[:, i] = np.unique(
                self.cell_origins[:, i], return_inverse=True)
        if return_mode_gradients:
            cell_origins_cart = self.cell_origins @ self.crystal._cell_vectors
            # Append 0. to sc_origins_cart, so that when being indexed by
            # sc_image_i to get the origins for each image, an index of -1
            # and a value of 0. can be used
            sc_origins_cart = np.zeros((len(sc_origins) + 1, 3))
            sc_origins_cart[:len(sc_origins)] = (
                sc_origins @ self.crystal._cell_vectors)
            all_origins_cart = (sc_origins_cart[self._sc_image_i]
                                + cell_origins_cart[:, None, None, None, :])
        else:
            all_origins_cart = np.zeros((0, 3), dtype=np.float64)

        # Precompute dynamical matrix mass weighting
        atom_mass = self.crystal._atom_mass
        n_atoms = self.crystal.n_atoms
        masses = np.tile(np.repeat(atom_mass, 3), (3*n_atoms, 1))
        dyn_mat_weighting = 1/np.sqrt(masses*np.transpose(masses))

        # Initialise dipole correction calc to FC matrix if required
        if dipole and (not hasattr(self, '_dipole_init_data') or
                       dipole_parameter != self._dipole_init_data[
                           'dipole_parameter']):
            self._dipole_init_data = self._dipole_correction_init(
                self.crystal, self._born, self._dielectric, dipole_parameter)

        force_constants = self._force_constants
        if asr == 'realspace':
            if not hasattr(self, '_force_constants_asr'):
                self._force_constants_asr = self._enforce_realspace_asr()
            force_constants = self._force_constants_asr
        # Precompute fc matrix weighted by number of supercell atom
        # images (for cumulant method)
        n_sc_images_repeat = (
            self._n_sc_images.repeat(3, axis=2).repeat(3, axis=1))
        fc_img_weighted = np.divide(
            force_constants,
            n_sc_images_repeat,
            where=n_sc_images_repeat != 0,
            out=None,
        )

        recip_asr_correction = np.array([], dtype=np.complex128)
        if asr == 'reciprocal':
            # Calculate dyn mat at gamma for reciprocal ASR
            q_gamma = np.array([0., 0., 0.])
            dyn_mat_gamma, _ = self._calculate_dyn_mat(
                q_gamma, fc_img_weighted, unique_sc_origins,
                unique_sc_i, unique_cell_origins, unique_cell_i,
                all_origins_cart)
            if dipole:
                dyn_mat_gamma += self._calculate_dipole_correction(
                    q_gamma, self.crystal, self._born, self._dielectric,
                    self._dipole_init_data)
            recip_asr_correction = self._enforce_reciprocal_asr(dyn_mat_gamma)


        rfreqs = np.zeros((n_rqpts, 3*n_atoms))

        n_reigenvecs = n_rqpts if return_eigenvectors else 0
        # Dummy zero-length eigenvectors can be detected in C,
        # in which case eigenvectors won't be saved

        if return_mode_gradients:
            rmode_gradients = np.zeros((n_rqpts, 3*n_atoms, 3),
                                       dtype=np.complex128)
        else:
            rmode_gradients = np.zeros((0, 3*n_atoms, 3), dtype=np.complex128)

        euphonic_path = Path(__file__).parent
        cext_err_msg = (f"Euphonic's C extension couldn't be imported "
                        f'from {euphonic_path}, it may not have been '
                        f'installed.')
        cext_no_libomp_msg = (
            "Euphonic's C extension could not load a library: {lib}. "
            "It may not have been installed."
        )


        # Check if C extension can be used and handle appropriately
        use_c_status = False
        if use_c is not False:
            try:
                import euphonic._euphonic as euphonic_c  # noqa: PLC0415
                use_c_status = True
            except ImportError as err:
                if err.msg is not None and (missing_lib := re.match(
                    r'.*Library not loaded: (.*)\n', err.msg, re.DOTALL,
                )):
                    err_msg = cext_no_libomp_msg.format(
                        lib=missing_lib.group(1),
                    )
                else:
                    err_msg = cext_err_msg

                if use_c is None:
                    warnings.warn((
                        err_msg
                        + ' Falling back to pure Python calculation.'),
                        stacklevel=3)
                else:
                    raise ImportCError(err_msg) from None

        if use_c_status is True:
            if n_threads is None:
                n_threads_env = os.environ.get(
                    'EUPHONIC_NUM_THREADS', '')  # type: str
                if n_threads_env:
                    n_threads = int(n_threads_env)
                else:
                    n_threads = cpu_count()
            # Temporary fix to https://github.com/pace-neutrons/Euphonic/issues/191
            # Append extra elements to avoid overflow in eigenvectors
            # in openblas
            if n_reigenvecs > 0:
                n_reigenvecs += 1
            reigenvecs = np.zeros((n_reigenvecs, 3*n_atoms, n_atoms, 3),
                                  dtype=np.complex128)
            cell_vectors = self.crystal._cell_vectors
            recip_vectors = self.crystal.reciprocal_cell.to(
                '1/bohr').magnitude
            # Get conj transpose - the dynamical matrix calculated in C
            # is passed to Fortran libs so uses Fortran ordering, make
            # sure reciprocal correction matches this. This only makes
            # a very small difference and can only be seen in near-flat
            # mode gradients, but should be corrected anyway
            recip_asr_correction =  recip_asr_correction.conj().T
            # Make sure all arrays are contiguous before calling C
            (cell_vectors, recip_vectors, reduced_qpts, split_idx, q_dirs,
             fc_img_weighted, sc_origins, recip_asr_correction,
             dyn_mat_weighting, rfreqs, reigenvecs, rmode_gradients,
             all_origins_cart) = _ensure_contiguous_args(
                 cell_vectors, recip_vectors, reduced_qpts, split_idx,
                 q_dirs, fc_img_weighted, sc_origins, recip_asr_correction,
                 dyn_mat_weighting, rfreqs, reigenvecs, rmode_gradients,
                 all_origins_cart)
            attrs = ['_n_sc_images', '_sc_image_i', 'cell_origins']
            dipole_attrs = ['atom_r', '_born', '_dielectric', '_H_ab',
                            '_cells', '_gvec_phases', '_gvecs_cart',
                            '_dipole_q0']
            _ensure_contiguous_attrs(self, attrs, opt_attrs=dipole_attrs)

            with threadpool_limits(limits=1):
                n_threads = _check_openmp_conflict(n_threads)

                euphonic_c.calculate_phonons(
                    self, cell_vectors, recip_vectors, reduced_qpts,
                    split_idx, q_dirs, fc_img_weighted, sc_origins,
                    recip_asr_correction, dyn_mat_weighting, dipole,
                    splitting, rfreqs, reigenvecs, rmode_gradients,
                    all_origins_cart, n_threads)
        else:
            reigenvecs = np.zeros((n_reigenvecs, 3*n_atoms, n_atoms, 3),
                                  dtype=np.complex128)
            for qi, qpt in enumerate(reduced_qpts):
                q_dir = None
                if splitting and is_gamma(qpt):
                    q_dir_idx = np.where(split_idx == qi)[0][0]
                    q_dir = q_dirs[q_dir_idx]
                rfreqs[qi], evecs, grads = self._calculate_phonons_at_q(
                    qpt, fc_img_weighted, unique_sc_origins, unique_sc_i,
                    unique_cell_origins, unique_cell_i, all_origins_cart,
                    dyn_mat_weighting, recip_asr_correction, dipole, q_dir)
                if return_eigenvectors:
                    reigenvecs[qi] = evecs
                if return_mode_gradients:
                    rmode_gradients[qi] = grads

        freqs = rfreqs[qpts_i]*ureg('hartree').to('meV')
        eigenvectors = reigenvecs[qpts_i] if return_eigenvectors else None

        mode_gradients = None
        if return_mode_gradients:
            max_real = np.amax(np.absolute(rmode_gradients.real))
            idx = np.where(
                rmode_gradients.imag/max_real > 1e-10)
            if (n_idx := len(idx[0])) > 0:
                n_print = min(5, n_idx)
                warnings.warn(f"""
Unexpected values for mode gradients at {n_idx}/{rmode_gradients.size} indices
{list(zip(*idx, strict=True))[:n_print]} ..., expected near-zero
imaginary elements, got values of {rmode_gradients.imag[idx][:n_print]}...,
compared to a max real value of {max_real}. Data may have been lost when
casting to real mode gradients.
                """,
                stacklevel=3)
            mode_gradients = rmode_gradients.real[qpts_i]*ureg(
                'hartree*bohr').to(
                    f'meV*{self.crystal.cell_vectors.units!s}')
        return qpts, freqs, weights, eigenvectors, mode_gradients

    def _calculate_phonons_at_q(
            self,
            qpt: np.ndarray,
            fc_img_weighted: np.ndarray,
            unique_sc_origins: Sequence[Sequence[int]],
            unique_sc_i: np.ndarray,
            unique_cell_origins: Sequence[Sequence[int]],
            unique_cell_i: np.ndarray,
            all_origins_cart: np.ndarray,
            dyn_mat_weighting: np.ndarray,
            recip_asr_correction: np.ndarray,
            dipole: bool,  # noqa: FBT001
            q_dir: np.ndarray | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """
        Given a q-point and some precalculated q-independent values,
        calculate and diagonalise the dynamical matrix and return the
        frequencies, eigenvectors and optionally mode gradients

        Parameters
        ----------
        qpt
            Shape (3,) float ndarray. The q-point to calculate
        fc_img_weighted
            Shape (n_cells_in_sc, 3*n_atoms, 3*n_atoms) float ndarray.
            The force constants matrix weighted by the number of
            supercell atom images for each ij displacement
        unique_sc_origins
            A list containing 3 lists of the unique supercell image
            offsets in each direction. The supercell offset is
            calculated by multiplying the supercell matrix by the
            supercell image indices (obtained by _get_all_origins()). A
            list of lists rather than a Numpy array is used as the 3
            lists are independent and their size is not known
            beforehand
        unique_sc_i
            Shape ((2*n_sc_shells + 1)**3, 3) int ndarray, where
            n_sc_shells is how many supercells out to go to search for
            atom images. The indices needed to reconstruct sc_origins
            from the unique values in unique_sc_origins
        unique_cell_origins
            A list containing 3 lists of the unique cell origins in
            each direction. A list of lists rather than a Numpy array
            is used as the 3 lists are independent and their size is
            not known beforehand
        unique_cell_i
            Shape (n_cells_in_sc, 3) int ndarray. The indices needed to
            reconstruct cell_origins from the unique values in
            unique_cell_origins
        all_origins_cart
            Shape (n_cells_in_sc, n_atoms, n_atoms, n_images, 3) or
            (0, 3) float ndarray. The Cartesian coordinate of each atom
            in each supercell image. Is only used if calculating
            dynamical matrix gradients
        dyn_mat_weighting
            Shape (3*n_atoms, 3*n_atoms) float ndarray. The dynamical
            matrix mass weighting
        recip_asr_correction
            Shape (3*n_atoms, 3*n_atoms) or (0,) complex ndarray. Is
            only used if the reciprocal ASR was requested
        dipole
            Whether to apply the dipole correction
        q_dir
            Shape (3,) float ndarray, the q-direction to use in LO-TO
            splitting, if applicable

        Returns
        -------
        frequencies
            Shape (3*n_atoms) float ndarray. The phonon frequencies
        eigenvectors
            Shape (3*n_atoms, n_atoms, 3) complex ndarray. The
            eigenvectors
        mode_gradients
            Shape (3*n_atoms, 3) complex ndarray. The gradient for
            each mode
        """
        n_atoms = self.crystal.n_atoms

        dyn_mat, dmat_grad = self._calculate_dyn_mat(
            qpt, fc_img_weighted, unique_sc_origins, unique_sc_i,
            unique_cell_origins, unique_cell_i, all_origins_cart)

        if dipole:
            dipole_corr = self._calculate_dipole_correction(
                qpt, self.crystal, self._born, self._dielectric,
                self._dipole_init_data)
            dyn_mat += dipole_corr

        if len(recip_asr_correction) > 0:
            dyn_mat += recip_asr_correction

        # Calculate LO-TO splitting by calculating non-analytic
        # correction to dynamical matrix
        if q_dir is not None:
            dyn_mat += self._calculate_gamma_correction(q_dir)

        # Mass weight dynamical matrix
        dyn_mat *= dyn_mat_weighting

        evals, evecs = np.linalg.eigh(dyn_mat, UPLO='U')
        evecs = np.reshape(np.transpose(evecs),
                           (3*n_atoms, n_atoms, 3))
        # Set imaginary frequencies to negative
        imag_freqs = np.where(evals < 0)
        evals = np.sqrt(np.abs(evals))
        evals[imag_freqs] *= -1

        if dmat_grad is not None:
            n_modes = len(evecs)
            dmat_grad *= dyn_mat_weighting[..., np.newaxis]
            evecs_sq_view = np.reshape(evecs, (n_modes, n_modes))
            mode_grads_xyz = np.einsum(
                'ij,ik,jkl->il', np.conj(evecs_sq_view),
                                 evecs_sq_view,
                                 dmat_grad)/(2*evals[:, np.newaxis])
            return evals, evecs, mode_grads_xyz
        return evals, evecs, None

    def _calculate_dyn_mat(
            self,
            qpt: np.ndarray,
            fc_img_weighted: np.ndarray,
            unique_sc_origins: Sequence[Sequence[int]],
            unique_sc_i: np.ndarray,
            unique_cell_origins: Sequence[Sequence[int]],
            unique_cell_i: np.ndarray,
            all_origins_cart: np.ndarray) -> tuple[np.ndarray,
                                                   np.ndarray] | None:
        """
        Calculate the non mass weighted dynamical matrix at a specified
        q-point from the image weighted force constants matrix and the
        indices specifying the periodic images. See eq. 1.5:
        http://www.tcm.phy.cam.ac.uk/castep/Phonons_Guide/Castep_Phonons.html

        Parameters
        ----------
        qpt
            Shape (3,) float ndarray. The q-point to calculate
        fc_img_weighted
            Shape (n_cells_in_sc, 3*n_atoms, 3*n_atoms) float ndarray.
            The force constants matrix weighted by the number of
            supercell atom images for each ij displacement
        unique_sc_origins
            A list containing 3 lists of the unique supercell image
            offsets in each direction. The supercell offset is
            calculated by multiplying the supercell matrix by the
            supercell image indices (obtained by _get_all_origins()). A
            list of lists rather than a Numpy array is used as the 3
            lists are independent and their size is not known
            beforehand
        unique_sc_i
            Shape ((2*n_sc_shells + 1)**3, 3) int ndarray, where
            n_sc_shells is how many supercells out to go to search for
            atom images. The indices needed to reconstruct sc_origins
            from the unique values in unique_sc_origins
        unique_cell_origins
            A list containing 3 lists of the unique cell origins in
            each direction. A list of lists rather than a Numpy array
            is used as the 3 lists are independent and their size is
            not known beforehand
        unique_cell_i
            Shape (n_cells_in_sc, 3) int ndarray. The indices needed to
            reconstruct cell_origins from the unique values in
            unique_cell_origins
        all_origins_cart
            Shape (n_cells_in_sc, n_atoms, n_atoms, n_images, 3) or
            (0, 3) float ndarray. The Cartesian coordinate of each atom
            in each supercell image. Is only used if calculating
            dynamical matrix gradients

        Returns
        -------
        dyn_mat
            Shape (3*n_atoms, 3*n_atoms) complex ndarray. The non mass
            weighted dynamical matrix at q
        dyn_mat_grad
            Shape (3*n_atoms, 3*n_atoms, 3) complex ndarray. The dynamical
            matrix gradient in each Cartesian direction
        """
        sc_image_i = self._sc_image_i

        # Cumulant method: for each ij ion-ion displacement sum phases
        # for all possible supercell images, then multiply by the cell
        # phases to account for j ions in different cells. Then multiply
        # by the image weighted fc matrix for each 3 x 3 ij displacement

        # Make sc_phases 1 longer than necessary, so when summing phases
        # for supercell images if there is no image, an index of -1 and
        # hence phase of zero can be used
        sc_phases = np.zeros(len(unique_sc_i) + 1, dtype=np.complex128)
        sc_phases[:-1], cell_phases = self._calculate_phases(
            qpt, unique_sc_origins, unique_sc_i, unique_cell_origins,
            unique_cell_i)
        sc_phase_sum = np.sum(sc_phases[sc_image_i],
                              axis=3)

        ij_phases = cell_phases[:, None, None]*sc_phase_sum
        full_dyn_mat = fc_img_weighted*(
            ij_phases.repeat(3, axis=2).repeat(3, axis=1))
        dyn_mat = np.sum(full_dyn_mat, axis=0)

        if all_origins_cart.size == 0:
            return dyn_mat, None

        all_phases = np.einsum('ijkl,i->ijkl',
                               sc_phases[sc_image_i], cell_phases)
        r_vec_sum = 1j*np.einsum('ijkl,ijklm->ijkm',
                                 all_phases, all_origins_cart)
        dmat_gradient = fc_img_weighted[..., None]*(r_vec_sum.repeat(
            3, axis=2).repeat(3, axis=1))
        dmat_gradient = np.sum(dmat_gradient, axis=0)
        return dyn_mat, dmat_gradient


    @staticmethod
    def _dipole_correction_init(crystal: Crystal,
                                born: np.ndarray,
                                dielectric: np.ndarray,
                                dipole_parameter: float = 1.0,
                                ) -> dict[str, float | np.ndarray]:
        """
        Calculate the q-independent parts of the long range correction
        to the dynamical matrix for efficiency. The method used is based
        on the Ewald sum, see eqs 72-74 from Gonze and Lee PRB 55, 10355
        (1997)

        Parameters
        ----------
        crystal
            Lattice and atom information
        born
            Shape (n_atoms, 3, 3) float Quantity in charge units. The
            Born charges for each atom.
        dielectric
            Shape (3, 3) float Quantity in charge**2/(length*energy)
            units. The dielectric permittivity tensor.
        dipole_parameter
            Changes the cutoff in real/reciprocal space for the dipole
            Ewald sum. A higher value uses more reciprocal terms.

        Returns
        -------
        dipole_init_data
            A dictionary with the following keys/values:
            - 'dipole_parameter': float
                The input dipole parameter
            - 'lambda': float
                Scaling factor for the real space sums, derived from
                dipole_parameter
            - 'H_ab': (n_cells, n_elems, 3, 3) float ndarray
                Where n_cells is the number of unit cells in the real
                space sum, and n_elems is the number of elements in the
                upper triangular of a (3*n_atoms, 3*n_atoms) matrix.
            - 'cells': (n_cells, 3) float ndarray
                The origin coordinates of cells used in the real space
                sum
            - 'gvecs_cart': (n_vecs, 3) float ndarray
                The G vectors used in the reciprocal space sum in
                Cartesian
            - 'gvec_phases': (n_vecs, n_atoms) complex ndarray
                e^i(G.r) for each G vector and atom in the unit cell
            - 'dipole_q0': (3*n_atoms, 3*n_atoms) float ndarray
                The dipole correction to the dynamical matrix at
                q=0
        """
        cell_vectors = crystal._cell_vectors
        recip = crystal.reciprocal_cell.to('1/bohr').magnitude
        n_atoms = crystal.n_atoms
        atom_r = crystal.atom_r
        inv_dielectric = np.linalg.inv(dielectric)
        sqrt_pi = math.sqrt(math.pi)

        # Make guess for balance between real/recip terms
        abc_mag = np.linalg.norm(cell_vectors, axis=1)
        mean_abc_mag = np.prod(abc_mag)**(1.0/3)
        # Using upper_lambda varname as lambda is a reserved keyword
        upper_lambda = (sqrt_pi/mean_abc_mag*n_atoms**(1.0/6)
                        *np.linalg.det(dielectric)**(1.0/6))
        upper_lambda *= dipole_parameter
        lambda_2 = upper_lambda**2

        # Set limits and tolerances
        max_shells = 50
        frac_tol = 1e-15

        # Calculate q=0 real space term
        real_q0 = np.zeros((n_atoms, n_atoms, 3, 3))
        # No. of independent i, j ion entries (to use i, j symmetry to
        # minimise size of stored H_ab)
        triu_i, triu_j = np.triu_indices(n_atoms)
        n_elems = len(triu_i)
        h_ab_shells: list[np.ndarray] = []
        cells_shells: list[np.ndarray] = []

        atom_r_cart = atom_r @ cell_vectors
        atom_r_e = atom_r_cart @ inv_dielectric
        # Precompute dielectric-metric diameter for exact shell early-exit
        # bound (valid when inv_dielectric is symmetric positive-definite).
        use_real_bound = (
            n_atoms > 0
            and np.allclose(inv_dielectric, inv_dielectric.T)
            and bool(np.all(np.linalg.eigvalsh(inv_dielectric) > 0))
        )
        if use_real_bound:
            center = 0.5 * (
                atom_r_cart.min(axis=0) + atom_r_cart.max(axis=0)
            )
            centered = atom_r_cart - center
            centered_m2 = np.einsum(
                'ij,jk,ik->i', centered, inv_dielectric, centered
            )
            diam_m = 2.0 * float(np.sqrt(np.max(np.maximum(centered_m2, 0.0))))
            max_inv_diel = float(np.max(np.abs(inv_dielectric)))
        else:
            diam_m = float('inf')
            max_inv_diel = float('inf')

        r0_max = 0.0
        for n in range(max_shells):
            cells_tmp = ForceConstants._get_shell_origins(n)
            cells_cart = cells_tmp @ cell_vectors
            if n > 0 and use_real_bound:
                cell_m2 = np.einsum(
                    'ij,jk,ik->i', cells_cart, inv_dielectric, cells_cart
                )
                x_min = (
                    max(0.0, float(np.sqrt(np.min(cell_m2))) - diam_m)
                    * upper_lambda
                )
                if x_min > 0.0:
                    x_min_2 = x_min * x_min
                    g_bound = (
                        4.0 * float(erfc(x_min)) / (x_min * x_min_2)
                        + (4.0 / sqrt_pi)
                        * math.exp(-x_min_2)
                        * (2.0 / x_min_2 + 1.0)
                    )
                    if g_bound * max_inv_diel <= 0.5 * frac_tol * r0_max:
                        break
            cells_e = cells_cart @ inv_dielectric
            h_ab_tmp, shell_max = _calculate_dipole_real_shell(
                cells_cart,
                cells_e,
                atom_r_cart,
                atom_r_e,
                triu_i,
                triu_j,
                inv_dielectric,
                lambda_2,
                sqrt_pi,
                skip_diag=(n == 0),
            )
            # End series when current terms are less than the fractional
            # tolerance multiplied by the term for the cell at R=0
            if n == 0:
                r0_max = shell_max
            if shell_max > frac_tol * r0_max:
                h_ab_shells.append(h_ab_tmp)
                cells_shells.append(cells_tmp)
            else:
                break
        del h_ab_tmp
        if len(h_ab_shells) == 1:
            H_ab = h_ab_shells[0]
            cells = cells_shells[0].astype(np.float64, copy=False)
        elif h_ab_shells:
            H_ab = np.concatenate(h_ab_shells, axis=0)
            cells = np.concatenate(cells_shells, axis=0).astype(
                np.float64, copy=False
            )
        else:
            H_ab = np.zeros((0, n_elems, 3, 3))
            cells = np.zeros((0, 3))
        del h_ab_shells, cells_shells
        # Use compact H_ab to fill in upper triangular of realspace term
        real_q0[triu_i, triu_j] = np.sum(H_ab, axis=0)
        real_q0 *= upper_lambda**3 / math.sqrt(np.linalg.det(dielectric))
        # Fill in lower triangle of real_q0 by symmetry (H_ab is real)
        off_diag = triu_i != triu_j
        real_q0[triu_j[off_diag], triu_i[off_diag]] = real_q0[
            triu_i[off_diag], triu_j[off_diag]
        ]

        # Calculate the q=0 reciprocal term
        recip_q0 = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.complex128)
        # Add G = 0 vectors to list, for later calculations when q !=0,
        # but don't calculate for q=0
        gvecs_cart_shells = [np.array([[0., 0., 0.]])]
        gvec_phases_shells = [np.ones((1, n_atoms), dtype=np.complex128)]
        first_shell_max = 0.0
        for n in range(1, max_shells):
            gvecs = ForceConstants._get_shell_origins(n)
            gvecs_cart_tmp = gvecs @ recip
            gvecs_ab = gvecs_cart_tmp[:, :, None] * gvecs_cart_tmp[:, None, :]
            k_len_2 = (
                np.einsum('ijk,jk->i', gvecs_ab, dielectric) / (4 * lambda_2)
            )
            recip_exp = np.exp(-k_len_2) / k_len_2
            recip_weights = gvecs_ab * recip_exp[:, None, None]
            # For an SPD dielectric tensor, recip_exp > 0 and |g_a g_b| <=
            # (g_a^2 + g_b^2)/2, so the shell maximum over all (i, j, a, b)
            # is attained on the diagonal i == j, a == b where phases cancel
            # to 1. Checking it here skips phase exponentials and matmuls on
            # the terminating shell without changing the cutoff.
            if use_real_bound:
                shell_max = float(
                    np.amax(
                        np.sum(recip_weights[:, [0, 1, 2], [0, 1, 2]], axis=0)
                    )
                )
                if n == 1:
                    first_shell_max = shell_max
                if shell_max <= frac_tol * first_shell_max:
                    break
            gvec_dot_r = gvecs @ atom_r.T
            gvec_phases_tmp = np.exp(2j * math.pi * gvec_dot_r)
            recip_q0_tmp = _sum_recip_dipole(gvec_phases_tmp, recip_weights)
            if not use_real_bound:
                shell_max = float(np.amax(np.abs(recip_q0_tmp)))
                if n == 1:
                    first_shell_max = shell_max
                if shell_max <= frac_tol * first_shell_max:
                    del gvec_phases_tmp, recip_q0_tmp
                    break
            gvecs_cart_shells.append(gvecs_cart_tmp)
            gvec_phases_shells.append(gvec_phases_tmp)
            recip_q0 += recip_q0_tmp
        gvecs_cart = np.concatenate(gvecs_cart_shells, axis=0)
        gvec_phases = np.concatenate(gvec_phases_shells, axis=0)
        del gvecs_cart_shells, gvec_phases_shells
        vol = crystal.cell_volume.to('bohr^3').magnitude
        recip_q0 *= math.pi / (vol * lambda_2)

        # Calculate the q=0 correction, to be subtracted from the
        # corrected diagonal at each q
        recip_q0 -= real_q0
        del real_q0
        dipole_q0 = np.einsum(
            'iac,icb->iab',
            born,
            np.einsum('ijcd,jbd->icb', recip_q0, born, optimize=True),
        )
        # Symmetrise 3x3
        dipole_q0 = np.ascontiguousarray(
            0.5 * (dipole_q0 + np.swapaxes(dipole_q0, 1, 2)),
            dtype=np.complex128,
        )

        dipole_init_data = {}
        dipole_init_data['dipole_parameter'] = dipole_parameter
        dipole_init_data['lambda'] = upper_lambda
        dipole_init_data['H_ab'] = H_ab
        dipole_init_data['cells'] = cells
        dipole_init_data['gvecs_cart'] = gvecs_cart
        dipole_init_data['gvec_phases'] = gvec_phases
        dipole_init_data['dipole_q0'] = dipole_q0
        return dipole_init_data

    @staticmethod
    def _calculate_dipole_correction(
            q: np.ndarray, crystal: Crystal, born: np.ndarray,
            dielectric: np.ndarray,
            dipole_init_data: dict[str, float | np.ndarray],
            ) -> np.ndarray:
        """
        Calculate the long range correction to the dynamical matrix
        using the Ewald sum, see eqs 72-74 from Gonze and Lee PRB 55,
        10355 (1997)

        Parameters
        ----------
        q
            Shape (3,) float ndarray. The q-point to calculate the
            correction for.
        crystal
            Lattice and atom information
        born
            Shape (n_atoms, 3, 3) float Quantity in charge units.
            The Born charges for each atom.
        dielectric
            Shape (3, 3) float Quantity in charge**2/(length*energy)
            units. The dielectric permittivity tensor.
        dipole_init_data
            This should be the same dictionary as output by
            _dipole_correction_init. See the docstring for that
            function for details of required keys and values.

        Returns
        -------
        corr
            Shape (3*n_atoms, 3*n_atoms) complex ndarray. The
            correction to the dynamical matrix.
        """
        recip = crystal.reciprocal_cell.to('1/bohr').magnitude
        n_atoms = crystal.n_atoms
        atom_r = crystal.atom_r
        upper_lambda = dipole_init_data['lambda']
        lambda_2 = upper_lambda**2
        H_ab = dipole_init_data['H_ab']
        cells = dipole_init_data['cells']
        gvec_phases = dipole_init_data['gvec_phases']
        gvecs_cart = dipole_init_data['gvecs_cart']
        dipole_q0 = dipole_init_data['dipole_q0']
        q_norm = q - np.rint(q)  # Normalised q-pt

        # Don't include G=0 vector if q=0
        if is_gamma(q_norm):
            gvec_phases = gvec_phases[1:]
            gvecs_cart = gvecs_cart[1:]

        # Calculate real space term
        real_dipole = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.complex128)
        # Calculate real space phase factor
        q_dot_ra = cells @ q_norm
        real_phases = np.exp(2j * math.pi * q_dot_ra)
        h_ab_2d = H_ab.reshape(len(cells), H_ab.shape[1] * 9)
        real_dipole_tmp = (
            (real_phases.real @ h_ab_2d) + 1j * (real_phases.imag @ h_ab_2d)
        ).reshape(H_ab.shape[1], 3, 3)
        triu_i, triu_j = np.triu_indices(n_atoms)
        real_dipole[triu_i, triu_j] = real_dipole_tmp
        real_dipole *= upper_lambda**3 / math.sqrt(np.linalg.det(dielectric))
        # Fill in lower triangle of real_dipole by Hermitian symmetry
        off_diag = triu_i != triu_j
        real_dipole[triu_j[off_diag], triu_i[off_diag]] = np.conj(
            real_dipole[triu_i[off_diag], triu_j[off_diag]]
        )

        # Calculate reciprocal term
        q_dot_r = atom_r @ q_norm
        q_phases = np.exp(2j * math.pi * q_dot_r)
        q_cart = np.dot(q_norm, recip)
        # Calculate k-vector symmetric matrix
        kvecs = gvecs_cart + q_cart
        kvecs_ab = kvecs[:, :, None] * kvecs[:, None, :]
        k_len_2 = (
            np.einsum('ijk,jk->i', kvecs_ab, dielectric) / (4 * lambda_2)
        )
        recip_exp = kvecs_ab * (np.exp(-k_len_2) / k_len_2)[:, None, None]
        recip_dipole = _sum_recip_dipole(gvec_phases, recip_exp)
        recip_dipole *= q_phases[:, None, None, None]
        recip_dipole *= np.conj(q_phases)[None, :, None, None]
        cell_volume = crystal.cell_volume.to('bohr^3').magnitude
        recip_dipole *= math.pi / (cell_volume * lambda_2)

        # Multiply by Born charges and subtract q=0 from diagonal
        recip_dipole -= real_dipole
        born_c = born.astype(np.complex128, copy=False)
        np.matmul(
            recip_dipole,
            np.swapaxes(born_c, 1, 2)[None, :, :, :],
            out=real_dipole,
        )
        np.matmul(born_c[:, None, :, :], real_dipole, out=recip_dipole)
        del real_dipole
        diag_idx = np.arange(n_atoms)
        recip_dipole[diag_idx, diag_idx] -= dipole_q0

        return np.reshape(
            np.transpose(recip_dipole, axes=[0, 2, 1, 3]),
            (3 * n_atoms, 3 * n_atoms),
        )

    def _get_q_dirs(self, qpts: np.ndarray, qpts_i: np.ndarray,
                   gamma_idx: np.ndarray) -> np.ndarray:
        """
        Get q-directions at gamma points

        Parameters
        ----------
        qpts
            Shape (n_qpts, 3) float ndarray. The q-points.
        qpts_i
            Shape (n_qpts,) int ndarray. Describes how to index
            the 'reduced' q-points back into the full q-points
            array
        gamma_idx
            Shape (n_gamma_points,) int ndarray. The indices
            of gamma-points in the full q-points array

        Returns
        -------
        q_dirs
            Shape (n_gamma_points, 3 float ndarray. The q-direction
            for splitting at each gamma point)
        """
        q_dirs = np.zeros((len(gamma_idx), 3))
        if len(qpts) > 1:
            for i, idx in enumerate(gamma_idx):
                idx_in_qpts = np.where(qpts_i == idx)[0]
                # If first q-point
                if idx_in_qpts == 0:
                    q_dirs[i] = qpts[1] - qpts[0]
                # If last q-point
                elif idx_in_qpts == (len(qpts) - 1):
                    q_dirs[i] = qpts[-1] - qpts[-2]
                else:
                    # If splitting=True there should be an adjacent gamma
                    # point. Calculate splitting in whichever direction
                    # isn't gamma
                    q_dirs[i] = qpts[idx_in_qpts + 1] - qpts[idx_in_qpts]
                    if is_gamma(q_dirs[i]):
                        q_dirs[i] = qpts[idx_in_qpts] - qpts[idx_in_qpts - 1]
        return q_dirs

    def _calculate_gamma_correction(self, q_dir: np.ndarray) -> np.ndarray:
        """
        Calculate non-analytic correction to the dynamical matrix at q=0
        for a specified direction of approach. See Eq. 60 of X. Gonze
        and C. Lee, PRB (1997) 55, 10355-10368.

        Parameters
        ----------
        q_dir
            Shape (3,) float ndarray. The direction along which q
            approaches 0, in reciprocal fractional coordinates

        Returns
        -------
        na_corr
            Shape (3*n_atoms, 3*n_atoms) complex ndarray. The
            correction to the dynamical matrix
        """
        n_atoms = self.crystal.n_atoms
        born = self._born
        dielectric = self._dielectric
        na_corr = np.zeros((3*n_atoms, 3*n_atoms), dtype=np.complex128)

        if is_gamma(q_dir):
            return na_corr

        recip_cell = self.crystal.reciprocal_cell.to('1/bohr').magnitude
        q_dir_cart = np.einsum('ij,i->j', recip_cell, q_dir)

        cell_volume = self.crystal.cell_volume.to('bohr^3').magnitude
        denominator = np.einsum('ij,i,j', dielectric, q_dir_cart, q_dir_cart)
        factor = 4*math.pi/(cell_volume*denominator)

        q_born_sum = np.einsum('ijk,k->ij', born, q_dir_cart)
        for i in range(n_atoms):
            for j in range(n_atoms):
                na_corr[3*i:3*(i+1), 3*j:3*(j+1)] = np.einsum(
                    'i,j->ij', q_born_sum[i], q_born_sum[j])
        na_corr *= factor

        return na_corr

    @staticmethod
    def _get_shell_origins(n: int) -> np.ndarray:
        """
        Given the shell number, compute all the cell origins that lie in
        that shell

        Parameters
        ----------
        n
            The shell number

        Returns
        -------
        origins
            Shape ((2*n + 1)**3 - (2*n - 1)**3, 3) int ndarray. The
            cell origins. Note: if n = 0, origins = [[0, 0, 0]]
        """

        if n == 0:
            return np.array([[0, 0, 0]], dtype=np.int32)

        # Coordinates of cells in xy plane where z=0, xz plane where
        # y=0, yz plane where x=0. Note: to avoid duplicating cells at
        # the edges, the xz plane has (2*n + 1) - 2 rows in z, rather
        # than (2*n + 1). The yz plane also has (2*n + 1) - 2 rows in z
        # and (2*n + 1) - 2 columns in y
        xy = get_all_origins((n+1, n+1, 1), min_xyz=(-n, -n, 0))
        xz = get_all_origins((n+1, 1, n), min_xyz=(-n, 0, -n+1))
        yz = get_all_origins((1, n, n), min_xyz=(0, -n+1, -n+1))

        # Offset each plane by n and -n to get the 6 planes that make up
        # the shell
        origins = np.zeros(((2*n+1)**3-(2*n-1)**3, 3), dtype=np.int32)
        for i, ni in enumerate([-n, n]):
            origins[i*len(xy):(i+1)*len(xy)] = xy
            origins[i*len(xy):(i+1)*len(xy), 2] = ni
            io = 2*len(xy)
            origins[io+i*len(xz):io+(i+1)*len(xz)] = xz
            origins[io+i*len(xz):io+(i+1)*len(xz), 1] = ni
            io = 2*(len(xy) + len(xz))
            origins[io+i*len(yz):io+(i+1)*len(yz)] = yz
            origins[io+i*len(yz):io+(i+1)*len(yz), 0] = ni

        return origins

    def _enforce_realspace_asr(self) -> np.ndarray:
        """
        Apply a transformation to the force constants matrix so that it
        satisfies the acousic sum rule. Diagonalise, shift the acoustic
        modes to almost zero then construct the correction to the force
        constants matrix using the eigenvectors. For more information
        see section 2.3.4:
        http://www.tcm.phy.cam.ac.uk/castep/Phonons_Guide/Castep_Phonons.html

        Returns
        -------
        force_constants
            Shape (n_cells_in_sc, 3*n_atoms, 3*n_atoms) float ndarray. The
            corrected force constants matrix
        """
        n_cells_in_sc = self.n_cells_in_sc
        n_atoms = self.crystal.n_atoms
        n_atoms_in_sc = n_cells_in_sc*n_atoms
        force_constants = self._force_constants

        sc_rel_idx = _get_supercell_relative_idx(self.cell_origins,
                                                 self.sc_matrix)

        # Compute square matrix from compact force constants
        sq_fc = np.zeros((3*n_atoms_in_sc, 3*n_atoms_in_sc))
        for nc in range(n_cells_in_sc):
            sq_fc[3*nc*n_atoms:3*(nc+1)*n_atoms, :] = np.transpose(
                np.reshape(force_constants[sc_rel_idx[nc]],
                           (3*n_cells_in_sc*n_atoms, 3*n_atoms)))

        try:
            ac_i, evals, evecs = self._find_acoustic_modes(sq_fc)
        except NotEnoughAcousticModesError:
            warnings.warn((
                '\nError correcting for acoustic sum rule, could not '
                'find 3 acoustic modes.\nReturning uncorrected FC '
                'matrix'), stacklevel=3)
            return self._force_constants

        # Correct fc matrix - set acoustic modes to almost zero
        fc_tol = 1e-8*np.min(np.abs(evals))
        for ac in ac_i:
            sq_fc -= (fc_tol + evals[ac])*np.einsum(
                'i,j->ij', evecs[:, ac], evecs[:, ac])

        return np.reshape(sq_fc[:, :3*n_atoms],
                        (n_cells_in_sc, 3*n_atoms, 3*n_atoms))


    def _enforce_reciprocal_asr(self, dyn_mat_gamma: np.ndarray,
            ) -> np.ndarray:
        """
        Calculate the correction to the dynamical matrix that would have
        to be applied to satisfy the acousic sum rule. Diagonalise the
        gamma-point dynamical matrix, shift the acoustic modes to almost
        zero then reconstruct the dynamical matrix using the
        eigenvectors. For more information see section 2.3.4:
        http://www.tcm.phy.cam.ac.uk/castep/Phonons_Guide/Castep_Phonons.html

        Parameters
        ----------
        dyn_mat_gamma
            Shape (3*n_atoms, 3*n_atoms) complex ndarray. The non
            mass-weighted dynamical matrix at gamma

        Returns
        -------
        dyn_mat
            Shape (3*n_atoms, 3*n_atoms) complex ndarray or empty array
            The corrected, non mass-weighted dynamical matrix at q.
            Returns empty array if finding the 3 acoustic modes fails
        """
        tol = 5e-15

        try:
            ac_i, g_evals, g_evecs = self._find_acoustic_modes(
                dyn_mat_gamma)
        except NotEnoughAcousticModesError:
            warnings.warn(('\nError correcting for acoustic sum rule, '
                           'could not find 3 acoustic modes.\nNot '
                           'correcting dynamical matrix'), stacklevel=3)
            return np.array([], dtype=np.complex128)

        n_atoms = self.crystal.n_atoms
        recip_asr_correction = np.zeros((3*n_atoms, 3*n_atoms),
                                        dtype=np.complex128)
        for i, ac in enumerate(ac_i):
            recip_asr_correction -= (tol*i + g_evals[ac])*np.einsum(
                'i,j->ij', g_evecs[:, ac], g_evecs[:, ac])

        return recip_asr_correction

    def _find_acoustic_modes(self, dyn_mat: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Find the acoustic modes from a dynamical matrix, they should
        have the sum of c of m amplitude squared = mass (note: have not
        actually included mass weighting here so assume mass = 1.0)

        Parameters
        ----------
        dyn_mat
            Shape (3*n_atoms, 3*n_atoms) complex ndarray. A dynamical
            matrix

        Returns
        -------
        ac_i
            Shape (3,) int ndarray. The indices of the acoustic modes
        evals
            Shape (3*n_atoms) float ndarray. Dynamical matrix
            eigenvalues
        evecs
            Shape (3*n_atoms, n_atoms, 3) complex ndarray. Dynamical
            matrix eigenvectors
        """
        n_branches = dyn_mat.shape[0]
        n_atoms = int(n_branches/3)

        evals, evecs = np.linalg.eigh(dyn_mat, UPLO='U')
        evec_reshape = np.reshape(
            np.transpose(evecs), (n_branches, n_atoms, 3))
        # Sum displacements for all ions in each branch
        c_of_m_disp = np.sum(evec_reshape, axis=1)
        c_of_m_disp_sq = np.sum(np.abs(c_of_m_disp)**2, axis=1)
        sensitivity = 0.5
        sc_mass = 1.0*n_atoms
        # Check number of acoustic modes
        if np.sum(c_of_m_disp_sq > sensitivity * sc_mass) < 3:
            msg = format_error(
                'Could not find 3 acoustic modes.',
                fix='Check convergence of phonon calculations.',
            )
            raise NotEnoughAcousticModesError(msg) from None
        # Find idx of acoustic modes (3 largest c of m displacements)
        ac_i = np.argsort(c_of_m_disp_sq)[-3:]

        return ac_i, evals, evecs

    def _calculate_phases(
            self,
            qpt: np.ndarray,
            unique_sc_origins: Sequence[Sequence[int]],
            unique_sc_i: np.ndarray,
            unique_cell_origins: Sequence[Sequence[int]],
            unique_cell_i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate the phase factors for the supercell images and cells
        for a single q-point. The unique supercell and cell origins
        indices are required to minimise expensive exp and power
        operations

        Parameters
        ----------
        qpt
            Shape (3,) float ndarray. The q-point to calculate
        unique_sc_origins
            A list containing 3 lists of the unique supercell image
            offsets in each direction. The supercell offset is
            calculated by multiplying the supercell matrix by the
            supercell image indices (obtained by _get_all_origins()). A
            list of lists rather than a Numpy array is used as the 3
            lists are independent and their size is not known
            beforehand
        unique_sc_i
            Shape ((2*n_sc_shells + 1)**3, 3) int ndarray, where
            n_sc_shells is how many supercells out to go to search for
            atom images. The indices needed to reconstruct sc_origins
            from the unique values in unique_sc_origins
        unique_cell_origins
            A list containing 3 lists of the unique cell origins in
            each direction. A list of lists rather than a Numpy array
            is used as the 3 lists are independent and their size is
            not known beforehand
        unique_cell_i
            Shape (n_cells_in_sc, 3) int ndarray. The indices needed to
            reconstruct cell_origins from the unique values in
            unique_cell_origins

        Returns
        -------
        sc_phases
            Shape (unique_sc_i,) float ndarray. Phase factors exp(iq.r)
            for each supercell image coordinate in sc_origins
        cell_phases
            Shape (unique_cell_i,) float ndarray. Phase factors
            exp(iq.r) for each cell coordinate in the supercell
        """

        # Only calculate exp(iq) once, then raise to power to get the
        # phase at different supercell/cell coordinates to minimise
        # expensive exp calculations
        # exp(iq.r) = exp(iqh.ra)*exp(iqk.rb)*exp(iql.rc)
        #           = (exp(iqh)^ra)*(exp(iqk)^rb)*(exp(iql)^rc)
        phase = np.exp(2j*math.pi*qpt)
        sc_phases = np.ones(len(unique_sc_i), dtype=np.complex128)
        cell_phases = np.ones(len(unique_cell_i), dtype=np.complex128)
        for i in range(3):
            unique_sc_phases = np.power(phase[i], unique_sc_origins[i])
            sc_phases *= unique_sc_phases[unique_sc_i[:, i]]

            unique_cell_phases = np.power(phase[i], unique_cell_origins[i])
            cell_phases *= unique_cell_phases[unique_cell_i[:, i]]

        return sc_phases, cell_phases

    def _calculate_supercell_images(self, n_sc_shells: int) -> None:
        """
        For each displacement of ion i in the unit cell and ion j in
        the supercell, calculate the number of supercell periodic
        images there are and which supercells they reside in, and sets
        the _sc_image_i, and _n_sc_images ForceConstants attributes

        Parameters
        ----------
        n_sc_shells
            The number of supercells out to go to search for atom
            images
        """

        n_atoms = self.crystal.n_atoms
        cell_vectors = self.crystal._cell_vectors
        atom_r = self.crystal.atom_r
        cell_origins = self.cell_origins
        n_cells_in_sc = self.n_cells_in_sc
        sc_matrix = self.sc_matrix

        # List of points defining Wigner-Seitz cell
        ws_frac = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                            [0, 1, -1], [1, 0, 0], [1, 0, 1], [1, 0, -1],
                            [1, 1, 0], [1, 1, 1], [1, 1, -1], [1, -1, 0],
                            [1, -1, 1], [1, -1, -1]])
        cutoff_scale = 1.0

        # Calculate points of WS cell for this supercell
        sc_vecs = sc_matrix @ cell_vectors
        ws_list = ws_frac @ sc_vecs
        inv_ws_sq = 1.0/np.sum(np.square(ws_list[1:]), axis=1)
        ws_list_norm = ws_list[1:]*inv_ws_sq[:, None]

        # Get Cartesian coords of supercell images and ions in supercell
        sc_image_r = get_all_origins(
            np.repeat(n_sc_shells, 3) + 1, min_xyz=-np.repeat(n_sc_shells, 3))
        sc_image_cart = sc_image_r @ sc_vecs
        sc_atom_cart = np.einsum('ijk,kl->ijl',
                                 cell_origins[:, None, :] + atom_r[None, :, :],
                                 cell_vectors)

        sc_image_i = np.full(
            (n_cells_in_sc, n_atoms, n_atoms, (2*n_sc_shells + 1)**3),
            -1, dtype=np.int32)
        n_sc_images = np.zeros((n_cells_in_sc, n_atoms, n_atoms),
                               dtype=np.int32)

        # Ordering of loops here is for efficiency:
        # ions in unit cell -> periodic supercell images -> WS points
        # This is so the ion-ion vectors in each loop will be similar,
        # so they are more likely to pass/fail the WS check together
        # so the last loop can be broken early
        for i in range(n_atoms):
            rij = sc_atom_cart[0, i] - sc_atom_cart
            for im, sc_r in enumerate(sc_image_cart):
                # Get vector between j in sc image and i in unit cell
                dists = rij - sc_r
                # Only want to include images where ion < halfway to ALL
                # ws points, so compare vector to all ws points
                for n, wsp in enumerate(ws_list_norm):
                    dist_wsp = np.absolute(np.sum(dists*wsp, axis=-1))
                    if n == 0:
                        nc_idx, nj_idx = np.where(
                            dist_wsp <= (0.5*cutoff_scale + 0.001),
                        )
                        # Reindex dists to remove elements where the ion
                        # is > halfway to WS point for efficiency
                        dists = dists[nc_idx, nj_idx]
                    else:
                        # After first reindex, dists is now 1D so need
                        # to reindex like this instead
                        idx = np.where(
                            dist_wsp <= (0.5*cutoff_scale + 0.001),
                        )[0]
                        nc_idx = nc_idx[idx]
                        nj_idx = nj_idx[idx]
                        dists = dists[idx]
                    if len(nc_idx) == 0:
                        break
                    # If ion-ion vector has been < halfway to all WS
                    # points, this is a valid image! Save it
                    if n == len(ws_list_norm) - 1:
                        n_im_idx = n_sc_images[nc_idx, i, nj_idx]
                        sc_image_i[nc_idx, i, nj_idx, n_im_idx] = im
                        n_sc_images[nc_idx, i, nj_idx] += 1

        self._n_sc_images = n_sc_images
        # Truncate sc_image_i to the maximum ACTUAL images rather than
        # the maximum possible images to avoid storing and summing over
        # nonexistent images
        self._sc_image_i = sc_image_i[:, :, :, :np.max(n_sc_images)]

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to a dictionary. See ForceConstants.from_dict for
        details on keys/values

        Returns
        -------
        dict
        """
        return _obj_to_dict(self, ['crystal', 'force_constants',
                                   'n_cells_in_sc', 'sc_matrix',
                                   'cell_origins', 'born',
                                   'dielectric'])

    def to_json_file(self, filename: Path | str) -> None:
        """
        Write to a JSON file. JSON fields are equivalent to
        ForceConstants.from_dict keys

        Parameters
        ----------
        filename
            Name of the JSON file to write to
        """
        _obj_to_json_file(self, filename)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """
        Convert a dictionary to a ForceConstants object

        Parameters
        ----------
        d
            A dictionary with the following keys/values:

            - 'crystal': dict, see Crystal.from_dict
            - 'force_constants':
              (n_cells_in_sc, 3*crystal.n_atoms, 3*crystal.n_atoms)
              float ndarray
            - 'force_constants_unit': str
            - 'sc_matrix': (3,3) int ndarray
            - 'cell_origins': (n_cells_in_sc, 3) int ndarray

            There are also the following optional keys:

            - 'born': (3*crystal.n_atoms, 3, 3) float ndarray
            - 'born_unit': str
            - 'dielectric': (3, 3) float ndarray
            - 'dielectric_unit': str

        Returns
        -------
        forceconstants
        """
        crystal = Crystal.from_dict(d['crystal'])
        d = _process_dict(
            d, quantities=['force_constants', 'born', 'dielectric'],
            optional=['born', 'dielectric'])
        return cls(crystal, d['force_constants'], d['sc_matrix'],
                   d['cell_origins'], d['born'], d['dielectric'])

    @classmethod
    def from_total_fc_with_dipole(
            cls, crystal: Crystal, force_constants: Quantity,
            sc_matrix: np.ndarray, cell_origins: np.ndarray, born: Quantity,
            dielectric: Quantity) -> Self:
        """
        Subtracts a dipole term from the input force constants matrix
        to convert the 'total' force constants matrix containing both
        dipole-dipole interactions and short-ranged interactions to one
        containing only short-ranged interactions, as defined in eq. 78
        from [4]_ . This correction may need to be applied as Euphonic
        requires the short-ranged matrix, whereas some codes output the
        total matrix (e.g Phonopy, but note that the from_phonopy
        method will apply this correction automatically). If the force
        constants matrix is already short ranged or the material has
        zero Born effective charges or dielectric permittivity tensor
        this correction should not be applied.

        .. [4] X. Gonze and C. Lee., Phys. Rev. B, 1997, 55, 10355-10368

        Parameters
        ----------
        force_constants
            Shape (n_cells_in_sc, 3*n_atoms, 3*n_atoms) float Quantity
            in energy/length**2 units. The 'total' force constants
            matrix containing both dipole-dipole interactions and
            short-ranged interactions.
        crystal
            Lattice and atom information
        sc_matrix
            Shape (3, 3) int ndarray. The transformation matrix to
            convert from the unit cell vectors to the supercell vectors
        cell_origins
            Shape (n_cells_in_sc, 3) int ndarray. The origin
            coordinates of each unit cell within the supercell, in
            units of the unit cell vectors
        born
            Shape (n_atoms, 3, 3) float Quantity in charge units. The
            Born charges for each atom
        dielectric
            Shape (3, 3) float Quantity in charge**2/(length*energy)
            units. The dielectric permittivity tensor

        Returns
        -------
        forceconstants
        """
        n_atoms = crystal.n_atoms
        n_cells = len(cell_origins)
        # The dynamical matrix of the supercell at Q=0 is equivalent
        # to the unit cell FC. Correct FC by calculating the dipole
        # correction to the supercell dynamical matrix and subtracting
        # it from the FC.
        # First create Crystal and Born charges for supercell
        sc_atom_r = (np.repeat(cell_origins, n_atoms, axis=0)
                     + np.tile(crystal.atom_r, (n_cells, 1)))
        sc_to_u_matrix = np.linalg.inv(sc_matrix)
        sc_atom_r_scell = sc_atom_r @ sc_to_u_matrix
        sc_vecs = sc_matrix @ crystal._cell_vectors
        sc_mass = np.tile(crystal._atom_mass, n_cells)
        sc_crystal = Crystal(sc_vecs*ureg('bohr'), sc_atom_r_scell,
                             np.tile(crystal.atom_type, n_cells),
                             sc_mass*ureg('m_e'))
        sc_born = np.tile(born.to(ureg('e')).magnitude,
                          (n_cells, 1, 1))
        # Now initialise, calculate and subtract the dipole correction
        dipole_data = cls._dipole_correction_init(
            sc_crystal, sc_born, dielectric.magnitude)
        corr = cls._calculate_dipole_correction(
            np.array([0., 0., 0.]), sc_crystal, sc_born,
            dielectric.magnitude, dipole_data)
        corr = np.transpose(
            np.reshape(corr[:, :3*n_atoms], (n_cells, 3*n_atoms, 3*n_atoms)),
            axes=[0, 2, 1])
        fc = force_constants.to('hartree/bohr**2').magnitude
        fc_corrected = np.real(fc - corr)*ureg('hartree/bohr**2').to(
            force_constants.units)
        return cls(crystal, fc_corrected, sc_matrix, cell_origins,
                   born=born, dielectric=dielectric)

    @classmethod
    def from_json_file(cls, filename: Path | str) -> Self:
        """
        Read from a JSON file. See ForceConstants.from_dict for required
        fields

        Parameters
        ----------
        filename
            The file to read from

        Returns
        -------
        forceconstants
        """
        return _obj_from_json_file(cls, filename)

    @classmethod
    def from_castep(cls, filename: Path | str) -> Self:
        """
        Reads from a .castep_bin or .check file

        Parameters
        ----------
        filename
            The path and name of the file to read

        Returns
        -------
        forceconstants
        """
        data = castep.read_interpolation_data(filename)
        return cls.from_dict(data)

    @classmethod
    def from_vasp(cls, filename: Path | str) -> Self:
        """
        Reads force constants data from a VASP HDF5 file (e.g. vaspout.h5).

        Parameters
        ----------
        filename
            The path and name of the VASP HDF5 file to read

        Returns
        -------
        forceconstants
        """
        data = vasp.read_interpolation_data(Path(filename))
        fc = cls.from_dict(data)
        if fc.born is not None:
            fc = cls.from_total_fc_with_dipole(
                fc.crystal, fc.force_constants, fc.sc_matrix, fc.cell_origins,
                born=fc.born, dielectric=fc.dielectric)
        return fc

    @classmethod
    def from_phonopy(cls,
                     *,
                     path: Path | str = '.',
                     summary_name: Path | str = 'phonopy.yaml',
                     born_name: str | None = None,
                     fc_name: Path | str = 'FORCE_CONSTANTS',
                     fc_format: str | None = None) -> Self:
        """
        Reads data from the phonopy summary file (default phonopy.yaml)
        and optionally born and force constants files. Only attempts to
        read from born or force constants files if these can't be found
        in the summary file.

        Parameters
        ----------
        path
            Path to directory containing the file(s)
        summary_name
            Filename of phonopy summary file, default phonopy.yaml. By
            default any information (e.g. force constants) read from
            this file takes priority
        born_name
            Name of the Phonopy file containing born charges and
            dielectric tensor (by convention in Phonopy this would be
            called BORN). Is only read if Born charges can't be found in
            the summary_name file
        fc_name
            Name of file containing force constants. Is only read if
            force constants can't be found in summary_name
        fc_format
            One of {'phonopy', 'hdf5'}. Format of file containing force
            constants data, if it can't be determined from the
            extension. FORCE_CONSTANTS is type 'phonopy'

        Returns
        -------
        forceconstants
        """
        data = phonopy.read_interpolation_data(
            path=path, summary_name=summary_name, born_name=born_name,
            fc_name=fc_name, fc_format=fc_format)
        fc = cls.from_dict(data)
        if fc.born is not None:
            fc = cls.from_total_fc_with_dipole(
                fc.crystal, fc.force_constants, fc.sc_matrix, fc.cell_origins,
                born=fc.born, dielectric=fc.dielectric)
        return fc


def _check_openmp_conflict(n_threads: int) -> int:
    """Get safe n_threads if multiple conflicting OpenMP have been loaded

    Otherwise, return input n_threads.

    This is intended to prevent hangs/segfaults when multiple OpenMP libraries
    are active.
    """
    msg = dedent_and_fill("""
        More than one OpenMP library has been loaded:  limiting Euphonic to
        serial operation in order to avoid possible deadlocks.""",
    )

    if len({info['filepath'] for info in threadpool_info()
            if info['user_api'] == 'openmp'}) > 1:
        warnings.warn(msg, stacklevel=2)
        return 1
    return n_threads


_REAL_SHELL_MAX_WORK = 65536
_RECIP_MAX_WORK = 262144


def _eval_ewald_h_ab(
    diffs: np.ndarray,
    deltas: np.ndarray,
    inv_dielectric: np.ndarray,
    lambda_2: float,
    sqrt_pi: float,
) -> np.ndarray:
    """Evaluate real-space Ewald H_ab tensor from displacement arrays."""
    norms_2 = np.sum(deltas * diffs, axis=-1) * lambda_2
    norms = np.sqrt(norms_2)
    inv_norms_2 = 1.0 / norms_2
    exp_term = (2.0 / sqrt_pi) * np.exp(-norms_2) * inv_norms_2
    erfc_term = erfc(norms) / (norms * norms_2)
    f1 = lambda_2 * (
        3.0 * erfc_term * inv_norms_2 + exp_term * (3.0 * inv_norms_2 + 2.0)
    )
    f2 = erfc_term + exp_term
    deltas_ab = deltas[..., :, None] * deltas[..., None, :]
    return (
        f1[..., None, None] * deltas_ab - f2[..., None, None] * inv_dielectric
    )


def _calculate_dipole_real_shell(
    cells_cart: np.ndarray,
    cells_e: np.ndarray,
    atom_r_cart: np.ndarray,
    atom_r_e: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    inv_dielectric: np.ndarray,
    lambda_2: float,
    sqrt_pi: float,
    *,
    skip_diag: bool,
) -> tuple[np.ndarray, float]:
    """Calculate real-space Ewald H_ab tensor and max |H_ab| for one shell."""
    n_cells = len(cells_cart)
    n_elems = len(triu_i)
    h_ab_tmp = np.zeros((n_cells, n_elems, 3, 3), dtype=np.float64)
    pair_indices = np.flatnonzero(triu_i != triu_j) if skip_diag else None
    n_active = n_elems if pair_indices is None else len(pair_indices)
    if n_active == 0:
        return h_ab_tmp, 0.0

    # Bound temporary workspace to ~4.5 MB while writing contiguously
    # into h_ab_tmp along its inner (pair) axis.
    max_work = _REAL_SHELL_MAX_WORK
    shell_max = 0.0
    if pair_indices is None and n_elems >= max_work:
        for c_idx in range(n_cells):
            cell_cart = cells_cart[c_idx]
            cell_e = cells_e[c_idx]
            for start in range(0, n_elems, max_work):
                end = min(start + max_work, n_elems)
                i_idx = triu_i[start:end]
                j_idx = triu_j[start:end]
                diffs = (atom_r_cart[i_idx] - atom_r_cart[j_idx]) - cell_cart
                deltas = (atom_r_e[i_idx] - atom_r_e[j_idx]) - cell_e
                block = _eval_ewald_h_ab(
                    diffs, deltas, inv_dielectric, lambda_2, sqrt_pi
                )
                h_ab_tmp[c_idx, start:end] = block
                shell_max = max(
                    shell_max,
                    abs(float(block.min())),
                    abs(float(block.max())),
                )
        return h_ab_tmp, shell_max

    pair_batch = max(1, max_work // max(1, n_cells))
    for start in range(0, n_active, pair_batch):
        end = min(start + pair_batch, n_active)
        sl: slice | np.ndarray = (
            slice(start, end)
            if pair_indices is None
            else pair_indices[start:end]
        )
        i_idx = triu_i[sl]
        j_idx = triu_j[sl]
        rij_cart = atom_r_cart[i_idx] - atom_r_cart[j_idx]
        rij_e = atom_r_e[i_idx] - atom_r_e[j_idx]
        diffs = rij_cart[None, :, :] - cells_cart[:, None, :]
        deltas = rij_e[None, :, :] - cells_e[:, None, :]
        block = _eval_ewald_h_ab(
            diffs, deltas, inv_dielectric, lambda_2, sqrt_pi
        )
        h_ab_tmp[:, sl] = block
        shell_max = max(
            shell_max,
            abs(float(block.min())),
            abs(float(block.max())),
        )
    return h_ab_tmp, shell_max


def _sum_recip_dipole(
    phases: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute sum_g weights[g, a, b] * phases[g, i] * conj(phases[g, j])."""
    n_g, n_atoms = phases.shape
    out = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.complex128)
    # Chunk along G to cap temporary (g_block, n_atoms) complex buffers
    # at ~4 MiB each regardless of total G-vector count.
    g_block = max(1, _RECIP_MAX_WORK // max(1, n_atoms))
    for start in range(0, n_g, g_block):
        end = min(start + g_block, n_g)
        ph = phases[start:end]
        ph_conj = np.conj(ph)
        w = weights[start:end]
        for a in range(3):
            for b in range(a, 3):
                ab_term = (ph * w[:, a, b, None]).T @ ph_conj
                out[:, :, a, b] += ab_term
                if a != b:
                    out[:, :, b, a] += ab_term
    return out
