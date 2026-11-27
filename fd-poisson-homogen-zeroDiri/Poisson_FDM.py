# Solving the 2D variable-coefficient Poisson problem
#
#       -div( k(x,y) grad u ) = f(x,y)      on a rectangle
#
# with Dirichlet and/or Neumann B.C. on each side, using the Finite
# Difference Method at the grid nodes, built from 1D difference matrices
# and Kronecker products.
#
#   Dirichlet:  u = g_D
#   Neumann:    k du/dn = g_N        (n = outward unit normal)
#
# Structure of A (generalising  A = kron(Iy,Dx^T Dx) + kron(Dy^T Dy,Ix)):
#
#   A = Wx Gx^T Kx Gx  +  Wy Gy^T Ky Gy
#
#   Gx = kron(Iy, Dx), Gy = kron(Dy, Ix)   difference node -> midpoint
#   Kx, Ky   diagonal, k at the midpoints (harmonic mean of the 2 nodes)
#   Wx, Wy   diagonal, 1 at interior nodes, 2 at the boundary nodes in that
#            direction (comes from eliminating the ghost node, see below)
#
# Unknown ordering: x runs fastest (lexicographic, order='F').

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as la


def generate_grid(LeftX, LeftY, RightX, RightY, Nx, Ny):
    """ Full grid INCLUDING boundary nodes, shape (Nx+1, Ny+1).
    linspace is used so the number of points is always exactly Nx+1, Ny+1. """

    dx = (RightX - LeftX) / Nx
    dy = (RightY - LeftY) / Ny

    xv = np.linspace(LeftX, RightX, Nx + 1)
    yv = np.linspace(LeftY, RightY, Ny + 1)

    x, y = np.meshgrid(xv, yv, indexing='ij')

    return x, y, dx, dy


def face_coefficients(k):
    """ k at the midpoints between neighbouring nodes (harmonic mean).
    Returns kx of shape (Nx, Ny+1) and ky of shape (Nx+1, Ny). """

    kx = 2 * k[:-1, :] * k[1:, :] / (k[:-1, :] + k[1:, :])
    ky = 2 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])

    return kx, ky


def FDLaplacian2D(k, Nx, Ny, dx, dy):
    """ Inputs: coefficient k on all nodes, intervals Nx, Ny, mesh size.
    Returns A in sparse csc format, size (Nx+1)(Ny+1). """

    # 1D difference matrices: (u_{i+1} - u_i)/dx, node -> midpoint
    Dx = (1/dx) * sp.diags([-1.0, 1.0], [0, 1], shape=(Nx, Nx + 1))
    Dy = (1/dy) * sp.diags([-1.0, 1.0], [0, 1], shape=(Ny, Ny + 1))

    Ix = sp.eye(Nx + 1)
    Iy = sp.eye(Ny + 1)

    Gx = sp.kron(Iy, Dx)
    Gy = sp.kron(Dy, Ix)

    kx, ky = face_coefficients(k)
    Kx = sp.diags(kx.ravel(order='F'))
    Ky = sp.diags(ky.ravel(order='F'))

    # factor 2 on the rows of Neumann (boundary) nodes: ghost-node elimination
    wx = np.ones(Nx + 1); wx[[0, -1]] = 2
    wy = np.ones(Ny + 1); wy[[0, -1]] = 2
    Wx = sp.diags(np.tile(wx, Ny + 1))
    Wy = sp.diags(np.repeat(wy, Nx + 1))

    A = Wx @ Gx.T @ Kx @ Gx + Wy @ Gy.T @ Ky @ Gy

    return A.tocsc()


def sourcefunc(x, y):
    """ f(x,y) = sum_{i=1..9} sum_{j=1..4} exp(alpha*(x-i)^2 + alpha*(y-j)^2)
    Vectorised over the whole grid. """

    alpha = -40.0
    f = np.zeros_like(x)

    for i in range(1, 10):
        for j in range(1, 5):
            f += np.exp(alpha*(x - i)**2 + alpha*(y - j)**2)

    return f


def coefficient(x, y):
    """ Example variable coefficient k(x,y) > 0. """

    return 1.0 + 4.0*np.exp(-((x - 5.0)**2 + (y - 2.5)**2) / 4.0)


def _as_func(g):
    """ BC data may be a constant or a function g(x,y). """

    return g if callable(g) else (lambda x, y: g*np.ones_like(x))


def apply_boundary_conditions(f, x, y, dx, dy, bc):
    """ bc = {'left','right','bottom','top': (type, value)},
    type in {'dirichlet','neumann'}.

    Neumann, ghost node at the left side (x_0), outward normal = -x:
        k u_x = -g   ->   u_{-1} = u_1 + 2 dx g / k
    eliminating u_{-1} in the row of node 0 doubles the coefficient of u_1
    (the factor 2 in Wx) and adds  2 g / dx  to the RHS. Same on all sides.

    Returns RHS b, Boolean mask of Dirichlet nodes, and their values. """

    sides = {
        'left':   ((0, slice(None)),  dx),
        'right':  ((-1, slice(None)), dx),
        'bottom': ((slice(None), 0),  dy),
        'top':    ((slice(None), -1), dy),
    }

    if not any(bc[s][0] == 'dirichlet' for s in sides):
        raise ValueError("Pure Neumann problem is singular: "
                         "at least one side needs a Dirichlet condition.")

    b = f.copy()
    isD = np.zeros(f.shape, dtype=bool)
    uD = np.zeros(f.shape)

    for side, (sl, h) in sides.items():
        kind, g = bc[side]
        if kind == 'neumann':
            b[sl] += 2 * _as_func(g)(x[sl], y[sl]) / h

    for side, (sl, h) in sides.items():       # Dirichlet wins at corners
        kind, g = bc[side]
        if kind == 'dirichlet':
            isD[sl] = True
            uD[sl] = _as_func(g)(x[sl], y[sl])

    return b, isD, uD


def solve(A, b, isD, uD, order="F"):
    """ Dirichlet nodes are eliminated (their known values moved to the RHS),
    the remaining system is solved, and u is returned on the full grid. """

    shape = b.shape
    bv = b.reshape(-1, order=order)
    D = isD.reshape(-1, order=order)
    uDv = uD.reshape(-1, order=order)

    free = np.where(~D)[0]
    fixed = np.where(D)[0]

    A = A.tocsr()
    rhs = bv[free] - A[free][:, fixed] @ uDv[fixed]

    u = uDv.copy()
    u[free] = la.spsolve(A[free][:, free].tocsc(), rhs)

    return u.reshape(shape, order=order)


def plot_field(field, LeftX, RightX, LeftY, RightY, title):

    plt.figure()
    plt.imshow(field.T, origin='lower', extent=[LeftX, RightX, LeftY, RightY])
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.colorbar(shrink=0.55)


def verify():
    """ Manufactured solution u = sin(x)cos(y), k = 2 + x*y, mixed BCs.
    The error should drop ~4x per grid refinement (2nd order). """

    u_ex = lambda x, y: np.sin(x)*np.cos(y)
    ux = lambda x, y: np.cos(x)*np.cos(y)
    uy = lambda x, y: -np.sin(x)*np.sin(y)
    k_fun = lambda x, y: 2.0 + x*y
    f_fun = lambda x, y: -(y*ux(x, y) + x*uy(x, y) - 2.0*k_fun(x, y)*u_ex(x, y))

    bc = {
        'left':   ('dirichlet', u_ex),
        'top':    ('dirichlet', u_ex),
        'right':  ('neumann',   lambda x, y:  k_fun(x, y)*ux(x, y)),
        'bottom': ('neumann',   lambda x, y: -k_fun(x, y)*uy(x, y)),
    }

    prev = None
    for N in (20, 40, 80, 160):
        x, y, dx, dy = generate_grid(0.0, 0.0, 2.0, 1.0, 2*N, N)
        A = FDLaplacian2D(k_fun(x, y), 2*N, N, dx, dy)
        b, isD, uD = apply_boundary_conditions(f_fun(x, y), x, y, dx, dy, bc)
        u = solve(A, b, isD, uD)
        err = np.max(np.abs(u - u_ex(x, y)))
        rate = '' if prev is None else f'  order = {np.log2(prev/err):.2f}'
        print(f'N = {N:4d}   max error = {err:.3e}{rate}')
        prev = err


def main():

    LeftX, RightX = 0.0, 10.0
    LeftY, RightY = 0.0, 5.0
    Nx, Ny = 100, 80

    x, y, dx, dy = generate_grid(LeftX, LeftY, RightX, RightY, Nx, Ny)

    k = coefficient(x, y)               # np.ones_like(x) gives k = 1
    A = FDLaplacian2D(k, Nx, Ny, dx, dy)

    f = sourcefunc(x, y)
    bc = {
        'left':   ('dirichlet', 1.0),
        'right':  ('neumann',   0.0),
        'bottom': ('neumann',   0.0),
        'top':    ('dirichlet', 1.0),
    }
    b, isD, uD = apply_boundary_conditions(f, x, y, dx, dy, bc)

    u = solve(A, b, isD, uD)

    plot_field(f, LeftX, RightX, LeftY, RightY, 'Source function f')
    plot_field(k, LeftX, RightX, LeftY, RightY, 'Coefficient k')
    plot_field(u, LeftX, RightX, LeftY, RightY, 'Solution u')
    plt.show()


if __name__ == "__main__":
    import sys
    if "--verify" in sys.argv:
        verify()
    else:
        main()
