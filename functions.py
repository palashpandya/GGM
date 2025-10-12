import numpy as np
from functools import reduce
from scipy import linalg, optimize

def random_pure(dim):
    """
    A pure state/projector of dimension dim.
    :param dim:
    :return: Column Matrix
    """
    proj = np.transpose([np.array(np.random.normal(0, 1, dim) + complex(0, 1) * np.random.normal(0, 1, dim))])
    proj /= np.linalg.norm(proj)
    return proj


def random_pure_dl(dim_list):
    """
    Generateds a random pure state (ket) with subsystem dimensions from dim_list
    :param dim_list: List of integers
    :return: Column Matrix
    """
    ket_list = [random_pure(d) for d in dim_list]
    return reduce(np.kron, ket_list)

def make_density(ket):
    return ket @ np.transpose(np.conjugate(ket))


def get_diagonal(rho):
    return np.diag(np.diag(rho))

def matrix_ejk(aj, ak, dim):
    """
    A dim x dim matrix with a 1 at index (aj,ak), and zeroes elsewhere.
    :param aj: int
    :param ak: int
    :param dim: int
    :return: Matrix
    """
    mat = np.zeros((dim, dim), complex)
    mat[aj, ak] = complex(1, 0)
    return mat


def gell_mann_basis(dim: int):
    """
    A list of (dim**2 -1) matrices that are the generators of SU(dim) Lie Algebra
    :param dim:
    :return: A list of matrices
    """
    idm = np.identity(dim, complex)
    idm /= np.linalg.norm(idm)
    # symmetric matrices in the basis:
    sym = np.zeros((int((dim * (dim - 1) / 2)), dim, dim), complex)
    idx = 0
    for k in range(dim):
        for j in range(k):
            sym[idx] = matrix_ejk(j, k, dim) + matrix_ejk(k, j, dim)
            sym[idx] /= np.linalg.norm(sym[idx])
            idx += 1
    # antisymmetric matrices in the basis
    anti_sym = np.zeros((int((dim * (dim - 1) / 2)), dim, dim), complex)
    idx = 0
    for k in range(dim):
        for j in range(k):
            anti_sym[idx] = complex(0, -1) * (matrix_ejk(j, k, dim) - matrix_ejk(k, j, dim))
            anti_sym[idx] /= np.linalg.norm(anti_sym[idx])
            idx += 1
    # diagonal matrices in the basis
    diag = np.zeros((dim - 1, dim, dim), complex)
    idx = 0
    for k in range(dim - 1):
        for j in range(k + 1):
            diag[idx] += matrix_ejk(j, j, dim)
        diag[idx] -= (k + 1) * matrix_ejk(k + 1, k + 1, dim)
        diag[idx] *= complex(np.sqrt(2 / ((k + 1) * (k + 2))), 0)
        diag[idx] /= np.linalg.norm(diag[idx])
        idx += 1
    return np.concatenate((sym, anti_sym, diag, [idm]))


def to_maximize(x, *args):
#Old definition with more expm operations
    rho0, rho2_ket, base_un, dim_list, lenlist, herm = args
    # herm = [np.eye(d) for d in dim_list]
    # lenlist = [len(base_un[i]) for i in range(len(base_un))]
    offset = 0
    l_base = len(base_un)
    for i in range(l_base):
        herm[i] = sum(1j * x[j + offset] * base_un[i][j] for j in range(lenlist[i]))
        herm[i] = linalg.expm(herm[i])
        offset += lenlist[i]
    unit = reduce(np.kron, herm)
    rho2u = unit @ rho2_ket
    return -np.trace(rho2u.conj().T @ rho0 @ rho2u ).real

def to_maximize2(x, *args):
    # New definition with less expm operations
    rho0, rho2_ket, base_un, dim_list, lenlist, herm = args
    # herm = [np.eye(d) for d in dim_list]
    # lenlist = [len(base_un[i]) for i in range(len(base_un))]
    offset = 0
    l_base = len(base_un)
    exponent = np.zeros((np.prod(dim_list), np.prod(dim_list)), complex)
    for i in range(l_base):
        herm[i] = sum(1j * x[j + offset] * base_un[i][j] for j in range(lenlist[i]))
        list_id = np.array([np.eye(d, dtype=complex) for d in dim_list])
        list_id[i] = herm[i]
        exponent += reduce(np.kron, list_id)
        offset += lenlist[i]
    unit = linalg.expm(exponent)
    # rho2u = unit @ np.transpose(np.conjugate(unit))

    rho2u = unit @ rho2_ket
    # print(unit)
    return -np.trace(rho2u.conj().T @ rho0 @ rho2u).real


def optimize_rho2(rho0, rho2_ket, dim_list, basis_unitary, herm):
    """
    Maximize the overlap of rho2 with the vector (rho1-rho3) using local unitary rotations on the partitions
    :param rho0: Matrix
    :param rho2_ket: Vector
    :param dim_list:
    :param basis_unitary:
    :param herm:
    :return:
    """

    pre1 = np.trace(rho2_ket.conj().T @ rho0 @ rho2_ket).real
    lenlist = dim_list*dim_list
    x0 = np.ones(sum(lenlist))
    #x_bounds = optimize.Bounds(np.full_like(x0, -10.), np.full_like(x0, 10.), False)
    res = optimize.minimize(to_maximize, x0, (rho0, rho2_ket , basis_unitary, dim_list, lenlist, herm), method='bfgs')#, bounds=x_bounds)
    # res = sp.optimize.basinhopping(to_maximize, x0, 100, minimizer_kwargs={
    # 'args': (rho2, rho3, basis_unitary, dim_list, lenlist, herm)})
    # res = sp.optimize.differential_evolution(to_maximize, x_bounds, (rho2, rho3, basis_unitary, dim_list, lenlist, herm))
    # res = sp.optimize.minimize(to_maximize, x0, (rho2new, rho3, basis_unitary, dim_list, lenlist, herm), 'Nelder-Mead')
    # res = sp.optimize.dual_annealing(to_maximize, x_bounds,
    #                                        (rho2, rho3, basis_unitary, dim_list, lenlist, herm))
    # minimizer_kwargs={args:(rho2, rho3, basis_unitary, dim_list, lenlist, herm)})
    xres = res.x
    offset = 0
    l_base = len(basis_unitary)
    exponent = np.zeros((np.prod(dim_list), np.prod(dim_list)), complex)
    for i in range(l_base):
        herm[i] = sum(1j * xres[j + offset] * basis_unitary[i][j] for j in range(lenlist[i]))
        list_id = [np.eye(d, dtype=complex) for d in dim_list]
        list_id[i] = herm[i]
        exponent += reduce(np.kron, list_id)
        offset += lenlist[i]
    unit = linalg.expm(exponent)
    rho4 = unit @ rho2_ket
    pre2 = np.trace(rho4.conj().T @ rho0 @ rho4).real
    # print(pre2,pre11)

    if pre2 > pre1:
        return pre2, rho4
    else:
        return pre1, rho2_ket


def hs_distance(r1, r2):
    """
    Squared Hilbert-Schmidt distance between r1 and r2
    :param r1: Matrix
    :param r2: Matrix
    :return: distance as real number
    """
    return (np.linalg.norm(r1 - r2)).real ** 2


def overlap(r0, rket):
    """
    Overlap of the state r0, and state vector rKet
    :param r0:
    :param rket:
    :return:
    """
    return np.trace(rket @ r0 @ rket.conj().T).real


def calculateGGM(rhoIn, dimList):
    """
    Optimize a pure state with the given partition structure to maximize GGM
    :param rhoIn: reference state density matrix
    :param dimList:
    :return:
    """
    rho2_ket = random_pure_dl(dimList)
    rho2 = make_density(rho2_ket)
    basis_unitary = [gell_mann_basis(x) for x in dimList]
    # print(map(len,basis_unitary))
    herm = [np.eye(d, dtype=complex) for d in dimList]
    rho2_ket, measure = optimize_rho2(rhoIn, rho2_ket, dimList, basis_unitary, herm)
    # probably do not need rho2 here, as the calculation requires only a pure state.

    return rho2_ket, measure

