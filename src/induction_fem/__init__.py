"""Finite-element induction models for the return-current study.

The modules are:

- ``reference``: analytic references, written independently of the FEM
  code. They are the layered C-response recursion, the exact wavenumber
  integrals for a line current over a layered earth, the complex-image
  method (CIM), and the depth-integrated return current.
- ``fem1d``: P1/P2 finite elements for the 1-D TE equation
  ``-E'' + (k^2 + i w mu0 sigma) E = 0``. It applies a Neumann source at
  the surface and an exact Robin condition at the bottom.
- ``fem2d``: Q1 finite elements for 2-D E-polarization (``E_x(y, z)``),
  driven by a line current in the air. It covers layered earths and an
  ocean-continent coast.
- ``fem25d``: 2.5-D: the finite U-shaped electrojet of Pirjola & Viljanen
  (1998) over a layered earth, as one fem2d-type solve per wavenumber along
  the electrojet. It gives map views of the earth current (PV98 axes).
- ``fem25d_coupled``: the same electrojet over a straight coast parallel to
  it. Current crossing the coast couples TE and TM, so each wavenumber has
  two unknowns, E_y and H_y. It gives depth-integrated currents, the ocean's
  share, the current crossing the coast, the electric field at the sea floor
  and vertical sections.

Conventions: ``exp(+i w t)``; z positive down; quasi-static; mu = mu0.
The source current flows along +x at height h above y = y0.
See ``docs/05_fem_feasibility.md``.
"""

from .fem1d import FEM1DSolution, layered_mesh, observed_orders, refine, solve_te1d
from .fem2d import (
    CoastModel,
    FEM2DSolution,
    LayeredModel,
    MeshSpec,
    ShelfModel,
    build_mesh,
    shelf_steps,
    solve_line_current,
)
from .fem25d import FEM25DMap, u_current_map, u_current_stream_function_hat
from .fem25d_coupled import Coupled25DSolution, u_current_coupled
from .reference import (
    MU0,
    LayeredEarth,
    LineSource,
    c_response,
    cim_surface_fields,
    image_depth,
    line_source_surface_fields,
    pv98_earth,
    return_fraction,
    sheet_current,
    total_earth_current,
)

__all__ = [
    "MU0",
    "CoastModel",
    "ShelfModel",
    "shelf_steps",
    "Coupled25DSolution",
    "FEM1DSolution",
    "FEM25DMap",
    "FEM2DSolution",
    "LayeredEarth",
    "LayeredModel",
    "LineSource",
    "MeshSpec",
    "build_mesh",
    "c_response",
    "cim_surface_fields",
    "image_depth",
    "layered_mesh",
    "line_source_surface_fields",
    "observed_orders",
    "pv98_earth",
    "refine",
    "return_fraction",
    "sheet_current",
    "solve_line_current",
    "solve_te1d",
    "total_earth_current",
    "u_current_coupled",
    "u_current_map",
    "u_current_stream_function_hat",
]
