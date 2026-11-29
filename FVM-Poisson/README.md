# 2D Poisson Solver with Finite Volume Method

A python solver for the 2D Poisson equation with a variable coefficient and mixed Dirichlet/Neumann boundary conditions on a rectangular domain, using Finite Volume Method (FVM) on a uniform grid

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
```
 
At least one side must be Dirichlet. A problem with Neumann conditions on all sides only determines $u$ up to a constant.
 
## Method
 
**Grid.** Nodes on a uniform grid including the boundary, $(N_x+1) \times (N_y+1)$ unknowns, ordered with $x$ running fastest.
 
**Interior.** The descretized equation for an interior node is: 
 
$$
-\frac{k_{i-1/2,j}}{h_x^2}u_{i-1,j} - \frac{k_{i,j-1/2}}{h_y^2}u_{i,j-1} + \left( \frac{k_{i-1/2,j}}{h_x^2} + \frac{k_{i,j-1/2}}{h_y^2} + \frac{k_{i+1/2,j}}{h_x^2} + \frac{k_{i,j+1/2}}{h_y^2} \right) u_{i,j} - \frac{k_{i+1/2,j}}{h_x^2}u_{i+1,j} - \frac{k_{i,j+1/2}}{h_y^2}u_{i,j+1} = f_{i,j}
$$
 
 
**Neumann.** At the Neumann boundary the discretized equation (assuming the left edge of the control volume is a Neumann boundary) is:

$$
-\frac{2k_{i-1/2,j}}{h_x^2}u_{i-1,j} -\frac{2k_{i,j-1/2}}{2h_y^2}u_{i,j-1} + \left( \frac{k_{i-1/2,j}}{h_x^2} + \frac{k_{i,j-1/2}}{h_y^2} + \frac{k_{i,j+1/2}}{h_x^2} \right) u_{i,j} - \frac{2k_{i,j+1/2}}{h_y^2}u_{i,j+1} = f_{i,j} + \frac{2g_N}{h_x}
$$
 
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
- Pure Neumann problems are not supported (singular system)
