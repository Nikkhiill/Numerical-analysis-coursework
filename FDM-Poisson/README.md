# 2D Poisson Solver with Finite Differences

A python solver for the 2D Poisson equation with a variable coefficient and mixed Dirichlet/Neumann boundary conditions on a rectangular domain, using Finite Difference Method (FDM) on a uniform grid

## Problem
We solve:

$$
-\nabla \dot (k(x,y) u(x,y)) = f(x,y), \quad (x,y)\in \Omega = [L_x, R_x]\times[L_y, R_y]
$$

with Dirichlet boundary conditions:

$$
u(x,y) = g_D, \quad (x,y)\in \partial\Omega_D
$$

and/or Neumann boundary condition:

$$
k \partial u(x,y)/ \partial n = g_N, \quad (x,y)\in \partial\Omega_N
$$

## Features
* Variable coefficient $k(x,y)$. Set $k=1$ for the standard Poisson equation
* Dirichlet or Neumann boundary conditions, chosen independently on each side
* Boundary data can be constants or functions of $(x,y)$
* Sparse matrix assembly with Kronecker products (SciPy)
* Verified againts a manufactured solution: second-order convergence

## Requirements
Python 3, NumPy, SciPy, Matplotlib

```bash
pip install numpy scipy matplotlib
```

## Usage

Run the example (a source term made of Gaussian bumps, a smooth $k$, and mixed boundary conditions):
 
```bash
python poisson_fdm.py
```
 
Run the convergence test:
 
```bash
python poisson_fdm.py --verify
```
 
Minimal example:
 
```python
from poisson_fdm import *
 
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
```
 
At least one side must be Dirichlet. A problem with Neumann conditions on all sides only determines $u$ up to a constant.
 
## Method
 
**Grid.** Nodes on a uniform grid including the boundary, $(N_x+1) \times (N_y+1)$ unknowns, ordered with $x$ running fastest.
 
**Interior.** The operator is discretised in conservative form with the coefficient evaluated at the midpoints between nodes:
 
$$
\frac{d}{dx}\left(k \frac{du}{dx}\right)\Big|_i \approx \frac{k_{i+1/2}(u_{i+1}-u_i) - k_{i-1/2}(u_i-u_{i-1})}{\Delta x^2}
$$
 
The midpoint value is the harmonic mean of the two neighbouring node values, which remains accurate when $k$ varies sharply. In matrix form:
 
$$
A = W_x\, G_x^T K_x G_x + W_y\, G_y^T K_y G_y
$$
 
where $G_x = I_y \otimes D_x$ and $G_y = D_y \otimes I_x$ are the 1D difference matrices, $K_x, K_y$ are diagonal matrices of the midpoint coefficients, and $W_x, W_y$ are diagonal weights (see below). For $k = 1$ this reduces to the usual five-point Laplacian.
 
**Neumann.** A ghost node outside the boundary is eliminated using the boundary condition. This doubles the weight of the inner neighbour in the boundary row (the factor 2 in $W$) and adds $2g/\Delta x$ to the right-hand side.
 
**Dirichlet.** Nodes on a Dirichlet side are eliminated from the system and their known values are moved to the right-hand side. Where a Dirichlet and a Neumann side meet at a corner, the Dirichlet condition takes precedence.

## Verification
 
Tested with the manufactured solution $u = \sin x \cos y$, $k = 2 + xy$ on $[0,2] \times [0,1]$, with Dirichlet conditions on the left and top and Neumann conditions on the right and bottom. The source and boundary data are derived analytically from $u$.
 
| Grid $N_y$ | Max error | Observed order |
|-----------:|----------:|---------------:|
| 20  | 1.74e-04 | – |
| 40  | 4.36e-05 | 2.00 |
| 80  | 1.09e-05 | 2.00 |
| 160 | 2.72e-06 | 2.00 |
 
The error decreases by a factor of 4 each time the grid is refined by 2, confirming second-order accuracy.
 
## Limitations
 
- Rectangular domain and uniform grid only
- Direct sparse solver (`spsolve`); for very fine grids an iterative solver with a preconditioner would scale better
- The Neumann ghost-node treatment mirrors the face coefficient at the boundary; it is second-order in the test above, but I have not tested strongly discontinuous $k$ at a boundary
- Pure Neumann problems are not supported (singular system)
