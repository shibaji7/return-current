"""Real bathymetry on the model's map grid, for the thin-sheet model (docs/07 §7.6).

The data are NOAA's ETOPO1 relief (Amante & Eakins 2009), 1 arc-minute,
fetched once from NOAA's ERDDAP server as NetCDF-3 (read with scipy) into the
git-ignored ``data/`` folder. The model grid is a local map: x north and y east
(km from a centre point), in the azimuthal equidistant projection on a sphere,
which keeps distances from the centre true.

The sea is the part of the relief below sea level that connects to the open
ocean; lakes whose beds lie below sea level (the Great Lakes) are fresh water,
about as resistive as the crust, so they are left out.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

EARTH_RADIUS = 6_371.0e3  # m, mean
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc"


def etopo_url(lat: tuple[float, float], lon: tuple[float, float], stride: int = 1) -> str:
    """ERDDAP query for ETOPO1 relief (m) in a latitude and longitude box (degrees)."""
    query = f"altitude[({lat[0]:g}):{stride}:({lat[1]:g})][({lon[0]:g}):{stride}:({lon[1]:g})]"
    return f"{ERDDAP}?{quote(query, safe='():')}"


def fetch_etopo(path: Path, lat: tuple[float, float], lon: tuple[float, float], timeout: float = 300.0) -> Path:
    """Download the box to ``path`` unless it is there already."""
    from urllib.request import urlopen  # noqa: PLC0415

    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(etopo_url(lat, lon), timeout=timeout) as response:  # noqa: S310  (fixed https URL)
            data = response.read()
        if not data.startswith(b"CDF"):
            raise ValueError("the server did not return a NetCDF-3 file")
        path.write_bytes(data)
    return path


def read_etopo(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lat, lon, relief) from an ERDDAP ETOPO1 NetCDF-3 file; relief in m, positive up."""
    from scipy.io import netcdf_file  # noqa: PLC0415

    with netcdf_file(path, mmap=False) as f:
        lat = np.array(f.variables["latitude"][:], dtype=float)
        lon = np.array(f.variables["longitude"][:], dtype=float)
        relief = np.array(f.variables["altitude"][:], dtype=float)
    return lat, lon, relief


def aeqd_inverse(north, east, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) in degrees of map points (m north and east of the centre)."""
    north, east = np.broadcast_arrays(np.asarray(north, float), np.asarray(east, float))
    phi0, lam0 = np.radians(lat0), np.radians(lon0)
    rho = np.hypot(north, east)
    c = rho / EARTH_RADIUS
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.arcsin(np.cos(c) * np.sin(phi0) + np.where(rho > 0, north * np.sin(c) * np.cos(phi0) / rho, 0.0))
        lam = lam0 + np.arctan2(east * np.sin(c), rho * np.cos(phi0) * np.cos(c) - north * np.sin(phi0) * np.sin(c))
    phi = np.where(rho > 0, phi, phi0)
    lam = np.where(rho > 0, lam, lam0)
    return np.degrees(phi), (np.degrees(lam) + 180.0) % 360.0 - 180.0


def aeqd_forward(lat, lon, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """(north, east) in m of points given in degrees."""
    phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    phi0, lam0 = np.radians(lat0), np.radians(lon0)
    cos_c = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(lam - lam0)
    c = np.arccos(np.clip(cos_c, -1.0, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(c > 0, c / np.sin(c), 1.0)
    east = EARTH_RADIUS * k * np.cos(phi) * np.sin(lam - lam0)
    north = EARTH_RADIUS * k * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam - lam0))
    return north, east


def open_sea(relief: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """Cells below sea level connected (8-neighbour) to the cell ``seed`` (row, column) in the open ocean."""
    labels, _ = ndimage.label(relief < 0.0, structure=np.ones((3, 3), dtype=int))
    if labels[seed] == 0:
        raise ValueError("the seed cell is not below sea level")
    return labels == labels[seed]


def sea_conductance_map(lat, lon, relief, north, east, lat0: float, lon0: float, rho_sea: float = 0.3,
                        seed: tuple[int, int] | None = None) -> np.ndarray:
    """Sheet conductance (S) of the sea at the map points (``north``, ``east``, m).

    S = water depth / rho_sea on the data grid (0 on land and in lakes),
    interpolated bilinearly (S is the quantity that adds). Map points outside
    the data box take the value at the nearest edge of the box. ``seed`` is a
    data cell in the open ocean; the default is the box's south-east corner."""
    seed = (0, relief.shape[1] - 1) if seed is None else seed
    S = np.where(open_sea(relief, seed), -relief / rho_sea, 0.0)
    lat_p, lon_p = aeqd_inverse(north, east, lat0, lon0)
    lat_p = np.clip(lat_p, lat[0], lat[-1])
    lon_p = np.clip(lon_p, lon[0], lon[-1])
    f = RegularGridInterpolator((lat, lon), S)
    return f(np.stack([lat_p, lon_p], axis=-1))
