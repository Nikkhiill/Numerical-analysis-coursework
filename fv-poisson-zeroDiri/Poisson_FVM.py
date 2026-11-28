# Solving a 2D homogeneous & non-homogeneous Poisson's equation
#
#         -div( K(x,y) grad u ) = f(x,y)
#
# with a given source function and Dirichlet, Neumann or Robin B.C. on each
# side, using the (vertex-centred) Finite Volume Method.
#
# Boundary conditions, chosen per side ('left','right','bottom','top'):
#   ('dirichlet', g)          u = g
#   ('neumann',   g)          K du/dn = g              (n = outward normal)
#   ('robin', (alpha, u0))    -K du/dn = alpha*(u - u0)
# g, alpha, u0 can be constants or functions of (x,y).
# (Robin with alpha=0 is homogeneous Neumann, Robin = Neumann with
#  g = -alpha*(u - u0), so both end up in the same boundary-node equation.)
#
# Dirichlet nodes are eliminated (known values moved to the RHS, as before).
# Neumann/Robin boundary nodes are unknowns with a half (or quarter, at a
# corner) control volume. For a boundary node on the right side, e.g.
#
#  -2 k_w/hx^2 u_{i-1,j} - k_s/hy^2 u_{i,j-1} - k_n/hy^2 u_{i,j+1}
#  + ( 2 k_w/hx^2 + k_s/hy^2 + k_n/hy^2 + 2 alpha/hx ) u_{i,j}
#                                          = f_ij + 2 alpha u0/hx
#
# In general: a node on a Neumann/Robin side has its normal-direction
# coefficients doubled (Wx or Wy = 2), only its existing faces appear, and the
# boundary face adds  2 alpha/h  to the diagonal and  2 alpha u0/h  (Robin)
# or  2 g/h  (Neumann) to the RHS.

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as la


def _as_func(g):
    """ BC data may be a constant or a function g(x,y). """
    return g if callable(g) else (lambda x, y: g*np.ones_like(x))


# Generate grid for coefficient K (all nodes, boundary included)
def generate_Kgrid(LeftX, LeftY, RightX, RightY, Nx, Ny):

    """
    Inputs: X and Y co-ordinates of the domain and the no. of intervals in each direction
    Returns arrays x and y of ALL grid points (Nx+1, Ny+1), on which K is evaluated
    """

    x,y = np.meshgrid(np.linspace(LeftX,RightX,Nx+1),
                      np.linspace(LeftY,RightY,Ny+1), indexing='ij')

    return x,y


def unknown_block(Nx,Ny,bc):

    """ Index range (inclusive) of the unknown nodes. A side with Dirichlet
    BC is eliminated, a Neumann/Robin side keeps its boundary nodes. """

    i0 = 1    if bc['left'][0]   == 'dirichlet' else 0
    i1 = Nx-1 if bc['right'][0]  == 'dirichlet' else Nx
    j0 = 1    if bc['bottom'][0] == 'dirichlet' else 0
    j1 = Ny-1 if bc['top'][0]    == 'dirichlet' else Ny

    return i0,i1,j0,j1


# Generate grid for FV mesh (the unknown nodes only)
def generate_FVgrid(LeftX, LeftY, RightX, RightY, Nx, Ny, bc):

    """
    Returns arrays x and y of the unknown nodes of the Finite Volume mesh
    and dx,dy - the mesh size
    """

    dx = (RightX-LeftX)/Nx
    dy = (RightY-LeftY)/Ny

    xK,yK = generate_Kgrid(LeftX, LeftY, RightX, RightY, Nx, Ny)
    i0,i1,j0,j1 = unknown_block(Nx,Ny,bc)

    return xK[i0:i1+1,j0:j1+1], yK[i0:i1+1,j0:j1+1], dx, dy


#Function for generating the source function f - (works on any grid shape)
def sourcefunc(x,y):
    alpha = -40
    f = np.zeros_like(x)
    for i in range(1,10):
        for j in range(1,5):
            f = f+np.exp(alpha*np.power(x-i,2)+alpha*np.power(y-j,2))

    return f


#Defining the coefficient functions -
def coeffK1(x,y):

    """ Homogeneous coefficient K = 1 """

    return np.ones_like(x)


def coeffK2(x,y):

    """ Non homogeneous coefficient example - K = 1 + 0.1*(x + y + xy) """

    return 1+0.1*(x+y+np.multiply(x,y))


def _side_slices(side,Nx,Ny,nx,ny,i0,i1,j0,j1,dx,dy):

    """ For a Neumann/Robin side: slice in the unknown block, slice in the
    full node grid, and the mesh size normal to the side. """

    if side == 'left':
        return (0,slice(None)),    (0,slice(j0,j1+1)),    dx
    if side == 'right':
        return (nx-1,slice(None)), (Nx,slice(j0,j1+1)),   dx
    if side == 'bottom':
        return (slice(None),0),    (slice(i0,i1+1),0),    dy
    return (slice(None),ny-1),     (slice(i0,i1+1),Ny),   dy


def create2DLFVM(Nx,Ny,dx,dy,K,x1,y1,bc):

    """ Creates the 2D FVM matrix for the homogeneous / non-homogeneous
    Poisson equation with Dirichlet, Neumann or Robin boundary conditions.
    K, x1, y1 live on the full node grid (Nx+1, Ny+1). """

    if not any(bc[s][0] in ('dirichlet','robin') for s in bc):
        raise ValueError("Pure Neumann problem is singular: at least one "
                         "side needs a Dirichlet or Robin condition.")

    i0,i1,j0,j1 = unknown_block(Nx,Ny,bc)
    nx = i1-i0+1
    ny = j1-j0+1

    # coefficient at the faces (arithmetic mean of the two nodes)
    kx = 0.5*(K[:-1,:]+K[1:,:])     # face between (i,j) and (i+1,j), (Nx,Ny+1)
    ky = 0.5*(K[:,:-1]+K[:,1:])     # face between (i,j) and (i,j+1), (Nx+1,Ny)

    # weight 2 in the direction normal to a Neumann/Robin side
    # (half control volume); 1 everywhere else
    Wx = np.ones(Nx+1); Wx[[0,Nx]] = 2
    Wy = np.ones(Ny+1); Wy[[0,Ny]] = 2

    diag1 = np.zeros(shape=(nx,ny))
    upx = np.zeros(shape=(nx,ny))
    lox = np.zeros(shape=(nx,ny))
    upy = np.zeros(shape=(nx,ny))
    loy = np.zeros(shape=(nx,ny))

    for m in range(nx):
        for n in range(ny):
            i = i0+m
            j = j0+n
            kw = kx[i-1,j] if i > 0  else 0.0      # only faces that exist
            ke = kx[i,j]   if i < Nx else 0.0
            ks = ky[i,j-1] if j > 0  else 0.0
            kn = ky[i,j]   if j < Ny else 0.0

            diag1[m,n] = Wx[i]*(kw+ke)/np.power(dx,2) + Wy[j]*(ks+kn)/np.power(dy,2)

            if m < nx-1: upx[m,n] = -Wx[i]*ke/np.power(dx,2)
            if m > 0:    lox[m,n] = -Wx[i]*kw/np.power(dx,2)
            if n < ny-1: upy[m,n] = -Wy[j]*kn/np.power(dy,2)
            if n > 0:    loy[m,n] = -Wy[j]*ks/np.power(dy,2)

    # Robin: the boundary face adds 2*alpha/h to the diagonal
    for side,(kind,val) in bc.items():
        if kind == 'robin':
            blk,glob,h = _side_slices(side,Nx,Ny,nx,ny,i0,i1,j0,j1,dx,dy)
            alpha = _as_func(val[0])(x1[glob],y1[glob])
            diag1[blk] += 2*alpha/h

    diag1 = np.reshape(diag1,(nx*ny),order='F')

    # x-neighbours (offsets +-1); no longer symmetric because of the weights
    upx = np.delete(np.reshape(upx,(nx*ny),order='F'),-1)
    lox = np.delete(np.reshape(lox,(nx*ny),order='F'),0)

    # y-neighbours (offsets +-nx)
    upy = np.reshape(upy[:,:-1],(nx*(ny-1)),order='F')
    loy = np.reshape(loy[:,1:],(nx*(ny-1)),order='F')

    diagonals = [diag1,lox,upx,loy,upy]
    A = sp.diags(diagonals,[0,-1,1,-nx,nx],format='csc')

    return A


def apply_boundary_conditions(f,Nx,Ny,dx,dy,K,x1,y1,bc):

    """ Builds the RHS on the unknown block:
    - Dirichlet side: the known neighbour value (times its face coefficient)
      moves to the RHS
    - Neumann side:   + 2 g / h
    - Robin side:     + 2 alpha u0 / h """

    i0,i1,j0,j1 = unknown_block(Nx,Ny,bc)
    nx,ny = f.shape

    kx = 0.5*(K[:-1,:]+K[1:,:])
    ky = 0.5*(K[:,:-1]+K[:,1:])
    Wx = np.ones(Nx+1); Wx[[0,Nx]] = 2
    Wy = np.ones(Ny+1); Wy[[0,Ny]] = 2

    gi = slice(i0,i1+1)
    gj = slice(j0,j1+1)

    b = f.copy()

    for side,(kind,val) in bc.items():

        if kind == 'dirichlet':
            g = _as_func(val)
            if side == 'left':
                b[0,:]    += Wx[1]*kx[0,gj]*g(x1[0,gj],y1[0,gj])/np.power(dx,2)
            elif side == 'right':
                b[nx-1,:] += Wx[Nx-1]*kx[Nx-1,gj]*g(x1[Nx,gj],y1[Nx,gj])/np.power(dx,2)
            elif side == 'bottom':
                b[:,0]    += Wy[1]*ky[gi,0]*g(x1[gi,0],y1[gi,0])/np.power(dy,2)
            else:
                b[:,ny-1] += Wy[Ny-1]*ky[gi,Ny-1]*g(x1[gi,Ny],y1[gi,Ny])/np.power(dy,2)

        else:
            blk,glob,h = _side_slices(side,Nx,Ny,nx,ny,i0,i1,j0,j1,dx,dy)
            xs,ys = x1[glob],y1[glob]
            if kind == 'neumann':
                b[blk] += 2*_as_func(val)(xs,ys)/h
            else:   # robin
                alpha,u0 = val
                b[blk] += 2*_as_func(alpha)(xs,ys)*_as_func(u0)(xs,ys)/h

    return b


def solve(A,b,Nx,Ny,x1,y1,bc,order="f"):

    """
    Given the system matrix A and the RHS b (on the unknown block),
    return the solution u on every node of the full grid (Nx+1, Ny+1)

    order = 'f' corresponds to lexicographic ordering
    """

    i0,i1,j0,j1 = unknown_block(Nx,Ny,bc)

    # Reshape 2d array into a 1d array following lexicographic ordering (f)
    bLX = b.reshape(-1, order=order)

    # Solve u = A^{-1} * b
    u = la.spsolve(A,bLX)

    u2d = u.reshape(b.shape, order=order)

    uArr = np.zeros((Nx+1,Ny+1))

    # unknown nodes (interior + Neumann/Robin boundary nodes)
    uArr[i0:i1+1,j0:j1+1] = u2d

    # Dirichlet sides
    for side,(kind,val) in bc.items():
        if kind == 'dirichlet':
            g = _as_func(val)
            sl = {'left':(0,slice(None)), 'right':(Nx,slice(None)),
                  'bottom':(slice(None),0), 'top':(slice(None),Ny)}[side]
            uArr[sl] = g(x1[sl],y1[sl])

    return uArr


def plot_field(field, LeftX,RightX,LeftY,RightY, title):

    plt.figure()
    plt.imshow(field.transpose(), origin='lower',extent=[LeftX,RightX,LeftY,RightY])
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.colorbar(shrink=0.55)
    plt.show(block = True)


def verify():

    """ Manufactured solution u = sin(x)cos(y), K = 2 + x*y on [0,2]x[0,1].
    Error should drop ~4x per grid refinement (2nd order). """

    u_ex = lambda x,y: np.sin(x)*np.cos(y)
    ux   = lambda x,y: np.cos(x)*np.cos(y)
    uy   = lambda x,y: -np.sin(x)*np.sin(y)
    K_f  = lambda x,y: 2.0+x*y
    f_f  = lambda x,y: -(y*ux(x,y)+x*uy(x,y)-2.0*K_f(x,y)*u_ex(x,y))

    nL = lambda x,y: -K_f(x,y)*ux(x,y)       # K du/dn on each side
    nR = lambda x,y:  K_f(x,y)*ux(x,y)
    nB = lambda x,y: -K_f(x,y)*uy(x,y)
    nT = lambda x,y:  K_f(x,y)*uy(x,y)

    alpha = 3.0
    u0 = lambda x,y: u_ex(x,y) + K_f(x,y)*ux(x,y)/alpha    # for -K du/dn = alpha(u-u0)

    cases = {
      'all Dirichlet (nonzero)': {'left':('dirichlet',u_ex),'right':('dirichlet',u_ex),
                                  'bottom':('dirichlet',u_ex),'top':('dirichlet',u_ex)},
      'Dirichlet + Neumann':     {'left':('dirichlet',u_ex),'top':('dirichlet',u_ex),
                                  'right':('neumann',nR),'bottom':('neumann',nB)},
      'Neumann + Robin (no Dirichlet)': {'left':('neumann',nL),'bottom':('neumann',nB),
                                  'top':('neumann',nT),'right':('robin',(alpha,u0))},
    }

    for name,bc in cases.items():
        print(name)
        prev = None
        for N in (20,40,80,160):
            Nx,Ny = 2*N,N
            x1,y1 = generate_Kgrid(0.0,0.0,2.0,1.0,Nx,Ny)
            x,y,dx,dy = generate_FVgrid(0.0,0.0,2.0,1.0,Nx,Ny,bc)
            K = K_f(x1,y1)
            A = create2DLFVM(Nx,Ny,dx,dy,K,x1,y1,bc)
            b = apply_boundary_conditions(f_f(x,y),Nx,Ny,dx,dy,K,x1,y1,bc)
            u = solve(A,b,Nx,Ny,x1,y1,bc)
            err = np.max(np.abs(u-u_ex(x1,y1)))
            rate = '' if prev is None else f'  order = {np.log2(prev/err):.2f}'
            print(f'  N = {N:4d}   max error = {err:.3e}{rate}')
            prev = err


def main():

    #Problem parameters -
    LeftX = 0.0
    RightX = 10.0
    LeftY = 0.0
    RightY = 5.0
    Nx = 200
    Ny = 100

    # Boundary conditions per side (see top of file)
    bc = {
        'left':   ('dirichlet', 1.0),
        'right':  ('robin',     (2.0, 0.0)),
        'bottom': ('neumann',   0.0),
        'top':    ('neumann',   0.0),
    }

    # Generate grid for coefficient K (all nodes) and for the FV mesh (unknowns)
    x1, y1 = generate_Kgrid(LeftX, LeftY, RightX, RightY, Nx, Ny)
    x,y,dx,dy = generate_FVgrid(LeftX, LeftY, RightX, RightY, Nx, Ny, bc)

    # specify the source function f (modify the source function accordingly)
    f = sourcefunc(x,y)

    # Generate coefficient K (modify/add this coefficient accordingly)
    K = coeffK2(x1,y1)

    # Get the sparse 2D FVM matrix A
    A = create2DLFVM(Nx,Ny,dx,dy,K,x1,y1,bc)

    b = apply_boundary_conditions(f,Nx,Ny,dx,dy,K,x1,y1,bc)

    # Main solve
    u = solve(A, b, Nx,Ny,x1,y1,bc,order='f')

    # plotting the desired fields
    plot_field(sourcefunc(x1,y1), LeftX,RightX,LeftY,RightY, 'Source function f')
    plot_field(u, LeftX,RightX,LeftY,RightY, 'Solution u')
    plot_field(K, LeftX,RightX,LeftY,RightY, 'Coefficient function K')


if __name__ == "__main__":
    import sys
    if "--verify" in sys.argv:
        verify()
    else:
        main()
