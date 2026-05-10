"""Shared utilities for async-hdf5's Zarr and VirtualiZarr integrations."""

from __future__ import annotations

from typing import Any

# Sentinel value returned by Rust for an axis with no dimension scale.
_NO_SCALE = 2**64 - 1  # u64::MAX


def hdf5_filters_to_zarr_codecs(
    filters: list[dict[str, Any]],
    element_size: int,
) -> list[dict[str, Any]]:
    """Map async-hdf5 filter dicts to zarr v3 codec configs.

    Args:
        filters: HDF5 filter pipeline entries, each a dict with keys
            ``"id"`` (int), ``"name"`` (str), and ``"client_data"``
            (list of int).
        element_size: Size of a single array element in bytes.

    Returns:
        A list of zarr v3 codec configuration dicts.
    """
    codecs: list[dict[str, Any]] = []
    for f in filters:
        fid = f["id"]
        cd = f.get("client_data", [])
        if fid == 2:  # SHUFFLE
            codecs.append(
                {
                    "name": "numcodecs.shuffle",
                    "configuration": {"elementsize": element_size},
                }
            )
        elif fid == 1:  # DEFLATE
            codecs.append(
                {
                    "name": "numcodecs.zlib",
                    "configuration": {"level": cd[0] if cd else 6},
                }
            )
        elif fid == 3:  # FLETCHER32
            pass  # checksum only
        elif fid == 32015:  # ZSTD
            codecs.append(
                {
                    "name": "numcodecs.zstd",
                    "configuration": {"level": cd[0] if cd else 3},
                }
            )
        else:
            name = f.get("name", f"unknown({fid})")
            raise ValueError(
                f"Unsupported HDF5 filter: {name} (id={fid}). "
                "Use drop_variables to skip this dataset."
            )
    return codecs


def assign_phony_dims(
    variables: list[tuple[str, tuple[int, ...]]],
) -> dict[str, tuple[str, ...]]:
    """Assign phony_dim names grouped by size.

    Dimensions with the same size share the same phony_dim name (unless a
    variable has multiple axes of the same size, in which case additional
    unique names are created).  This mimics h5netcdf's ``phony_dims="sort"``
    behaviour without requiring HDF5 dimension scale resolution.

    Args:
        variables: A list of ``(name, shape)`` tuples.

    Returns:
        A dict mapping variable names to tuples of dimension names.
    """
    dim_counter = 0
    size_to_dims: dict[int, list[str]] = {}
    result: dict[str, tuple[str, ...]] = {}

    for varname, shape in variables:
        dims: list[str] = []
        for size in shape:
            candidates = size_to_dims.get(size, [])
            chosen = None
            for c in candidates:
                if c not in dims:
                    chosen = c
                    break
            if chosen is None:
                chosen = f"phony_dim_{dim_counter}"
                dim_counter += 1
                size_to_dims.setdefault(size, []).append(chosen)
            dims.append(chosen)
        result[varname] = tuple(dims)

    return result


def resolve_dimension_names(
    varname: str,
    shape: tuple[int, ...],
    attrs: dict[str, Any],
    addr_to_name: dict[int, str],
    phony_counter: list[int],
) -> tuple[str, ...] | None:
    """Resolve real dimension names using HDF5 dimension scale metadata.

    Handles two cases:
    - Dimension scale variables (``CLASS == "DIMENSION_SCALE"``): the variable
      names its own single dimension after itself.
    - Variables with ``DIMENSION_LIST``: each axis is named by the referenced
      dimension scale dataset.

    Args:
        varname: Name of the dataset.
        shape: Shape of the dataset.
        attrs: Decoded attribute dict for the dataset.
        addr_to_name: Map of object header address → dataset name.
        phony_counter: Single-element list holding the next phony_dim index
            (mutated in place so callers share a global counter).

    Returns:
        A tuple of dimension names, or ``None`` if no dimension metadata found.
        Axes without a resolvable dimension scale get a ``phony_dim_N`` name.
    """
    # Dimension scale variables name their sole axis after themselves.
    if attrs.get("CLASS") == "DIMENSION_SCALE" and len(shape) == 1:
        return (varname,)

    dim_list = attrs.get("DIMENSION_LIST")
    if dim_list is None:
        return None
    if not isinstance(dim_list, list):
        dim_list = [dim_list]

    dims: list[str] = []
    for addr in dim_list:
        name = addr_to_name.get(int(addr)) if int(addr) != _NO_SCALE else None
        if name is not None:
            dims.append(name)
        else:
            dims.append(f"phony_dim_{phony_counter[0]}")
            phony_counter[0] += 1
    return tuple(dims)
