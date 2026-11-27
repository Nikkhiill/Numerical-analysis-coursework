# Solving the 2D variable-coefficient Poisson problem
#
#       -div( k(x,y) grad u ) = f(x,y)      on a rectangle
#
# with Dirichlet and/or Neumann boundary conditions on each side, using a
# conservative (finite-volume style) Finite Difference Method on a
# node-centred grid.
#
#   Dirichlet:  u = g_D(x,y)
#   Neumann:    k du/dn = g_N(x,y)    (n = outward unit normal)
#
# Setting k = 1 recovers the constant-coefficient Poisson equation.

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as la


# ----------------------------------------------------------------------------
# Grid
# ----------------------------------------------------------------------------
def generate_grid(LeftX, LeftY, RightX, RightY, Nx, Ny):
    """ Full grid INCLUDING boundary nodes, shape (Nx+1, Ny+1).
    Uses linspace (not mgrid with a float step) so the number of points is
    always exactly Nx+1 / Ny+1. Returns x, y, dx, dy. """

    dx = (RightX - LeftX) / Nx
    dy = (RightY - LeftY) / Ny

    xv = np.linspace(LeftX, RightX, Nx + 1)
    yv = np.linspace(LeftY, RightY, Ny + 1)

    x, y = np.meshgrid(xv, yv, indexing='ij')

    return x, y, dx, dy


# ----------------------------------------------------------------------------
# Problem data
# ----------------------------------------------------------------------------
def sourcefunc(x, y):
    """ f(x,y) = sum_{i=1..9} sum_{j=1..4} exp(alpha*(x-i)^2 + alpha*(y-j)^2)
    Vectorised: works on whole arrays at once. """

    alpha = -40.0
    f = np.zeros_like(x)

    for i in range(1, 10):
        for j in range(1, 5):
            f += np.exp(alpha * (x - i)**2 + alpha * (y - j)**2)

    return f


def coefficient(x, y):
    """ Example variable coefficient k(x,y) > 0 (smooth, 1 to ~5). """

    return 1.0 + 4.0 * np.exp(-((x - 5.0)**2 + (y - 2.5)**2) / 4.0)


def _as_func(g):
    """ Allow BC data to be given either as a constant or as a function. """

    if callable(g):
        return g
    return lambda x, y: g * np.ones_like(x)


# ----------------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------------
def face_coefficients(k):
    """ Coefficient at the midpoints between neighbouring nodes using the
    harmonic mean (the correct choice for conservative schemes, also for
    jumps in k). Returns kx (Nx, Ny+1) and ky (Nx+1, Ny). """

    kx = 2.0 * k[:-1, :] * k[1:, :] / (k[:-1, :] + k[1:, :])
    ky = 2.0 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])

    return kx, ky


def assemble_system(x, y, dx, dy, f, k, bc):
    """ Builds the sparse matrix A and RHS b for all (Nx+1)*(Ny+1) nodes.

    bc is a dict with keys 'left','right','bottom','top', each a tuple
    (type, value) with type in {'dirichlet','neumann'} and value a constant
    or a function g(x,y).

    Each node owns a control volume (half-size at boundaries). The flux
    balance over that volume gives the stencil; a Neumann condition simply
    prescribes the flux through the boundary face. Dirichlet nodes are
    replaced by identity rows. """

    Nx1, Ny1 = x.shape
    Nx, Ny = Nx1 - 1, Ny1 - 1
    N = Nx1 * Ny1

    idx = np.arange(N).reshape(Nx1, Ny1)    # node numbering, y fastest

    # control-volume widths (half at the boundary)
    Vx = np.full(Nx1, dx); Vx[[0, -1]] = dx / 2
    Vy = np.full(Ny1, dy); Vy[[0, -1]] = dy / 2
    VX, VY = np.meshgrid(Vx, Vy, indexing='ij')

    kx, ky = face_coefficients(k)

    rows, cols, vals = [], [], []

    # x-direction faces: between node (i,j) and (i+1,j)
    p = idx[:-1, :].ravel(); q = idx[1:, :].ravel()
    cp = (kx / (dx * VX[:-1, :])).ravel()
    cq = (kx / (dx * VX[1:, :])).ravel()
    rows += [p, p, q, q]
    cols += [p, q, q, p]
    vals += [cp, -cp, cq, -cq]

    # y-direction faces: between node (i,j) and (i,j+1)
    p = idx[:, :-1].ravel(); q = idx[:, 1:].ravel()
    cp = (ky / (dy * VY[:, :-1])).ravel()
    cq = (ky / (dy * VY[:, 1:])).ravel()
    rows += [p, p, q, q]
    cols += [p, q, q, p]
    vals += [cp, -cp, cq, -cq]

    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(N, N)).tolil()

    b = f.copy()

    # --- boundary conditions ------------------------------------------------
    # side -> (node slice, outward-normal cell width)
    sides = {
        'left':   ((0,  slice(None)), dx / 2),
        'right':  ((-1, slice(None)), dx / 2),
        'bottom': ((slice(None), 0),  dy / 2),
        'top':    ((slice(None), -1), dy / 2),
    }

    if not any(bc[s][0] == 'dirichlet' for s in sides):
        raise ValueError("Pure Neumann problem is singular: "
                         "at least one side needs a Dirichlet condition.")

    # Neumann first (adds flux to RHS), Dirichlet afterwards (overrides)
    for side, (sl, half) in sides.items():
        kind, g = bc[side]
        if kind == 'neumann':
            b[sl] += _as_func(g)(x[sl], y[sl]) / half

    for side, (sl, half) in sides.items():
        kind, g = bc[side]
        if kind == 'dirichlet':
            nodes = idx[sl].ravel()
            vals_D = _as_func(g)(x[sl], y[sl]).ravel()
            for n, v in zip(nodes, vals_D):
                A.rows[n] = [n]
                A.data[n] = [1.0]
                b.flat[n] = v

    return A.tocsc(), b.reshape(-1)


# ----------------------------------------------------------------------------
# Solve
# ----------------------------------------------------------------------------
def solve(A, b, shape):
    """ Solve A u = b and return u on the (Nx+1, Ny+1) grid. """

    return la.spsolve(A, b).reshape(shape)


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_field(field, LeftX, RightX, LeftY, RightY, title):

    plt.figure()
    plt.imshow(field.T, origin='lower', extent=[LeftX, RightX, LeftY, RightY])
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.colorbar(shrink=0.55)


# ----------------------------------------------------------------------------
# Verification with a manufactured solution
# ----------------------------------------------------------------------------
def verify():
    """ Method of manufactured solutions: u = sin(x) cos(y), k = 2 + x*y,
    mixed BCs. The error should drop ~4x each time the grid is refined 2x. """

    u_ex = lambda x, y: np.sin(x) * np.cos(y)
    ux = lambda x, y: np.cos(x) * np.cos(y)
    uy = lambda x, y: -np.sin(x) * np.sin(y)
    k_fun = lambda x, y: 2.0 + x * y
    # f = -(k_x u_x + k_y u_y + k lap u),  lap u = -2u
    f_fun = lambda x, y: -(y * ux(x, y) + x * uy(x, y)
                           - 2.0 * k_fun(x, y) * u_ex(x, y))

    LX, RX, LY, RY = 0.0, 2.0, 0.0, 1.0
    bc = {
        'left':   ('dirichlet', u_ex),
        'top':    ('dirichlet', u_ex),
        'right':  ('neumann',   lambda x, y:  k_fun(x, y) * ux(x, y)),
        'bottom': ('neumann',   lambda x, y: -k_fun(x, y) * uy(x, y)),
    }

    prev = None
    for N in (20, 40, 80, 160):
        x, y, dx, dy = generate_grid(LX, LY, RX, RY, 2 * N, N)
        A, b = assemble_system(x, y, dx, dy, f_fun(x, y), k_fun(x, y), bc)
        u = solve(A, b, x.shape)
        err = np.max(np.abs(u - u_ex(x, y)))
        rate = '' if prev is None else f'  order = {np.log2(prev / err):.2f}'
        print(f'N = {N:4d}   max error = {err:.3e}{rate}')
        prev = err


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():

    LeftX, RightX = 0.0, 10.0
    LeftY, RightY = 0.0, 5.0
    Nx, Ny = 100, 80

    x, y, dx, dy = generate_grid(LeftX, LeftY, RightX, RightY, Nx, Ny)

    f = sourcefunc(x, y)
    k = coefficient(x, y)          # use np.ones_like(x) for k = 1

    # Choose BCs per side. Examples:
    #   ('dirichlet', 1.0)   u = 1
    #   ('neumann',   0.0)   zero flux (insulated)
    bc = {
        'left':   ('dirichlet', 1.0),
        'right':  ('neumann',   0.0),
        'bottom': ('neumann',   0.0),
        'top':    ('dirichlet', 1.0),
    }

    A, b = assemble_system(x, y, dx, dy, f, k, bc)
    u = solve(A, b, x.shape)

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
