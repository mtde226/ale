"""
Track thinning: keep a row whenever the track has moved far enough since the
last kept row, measured in the observables and in the inputs that vary along
the track (e.g. age), rather than by the simulator's own time steps.

MESA's steps are dense both where the star evolves quickly (useful for the
emulator) and where the solver struggled while nothing changed (redundant
rows that over-weight those stretches in the training loss and inflate the
apparent amount of data). Resampling by distance along the track follows the
approach of MIST (Dotter 2016), which places points evenly along each track
between equivalent evolutionary phases.

Each varying input is measured in its own spacing, as the emulator sees it:
its ParameterSet unit-box coordinate (log10 for a log-spaced parameter, such
as a log-spaced age, linear otherwise). So where neither the outputs nor the
inputs change significantly, a track is thinned.

Methodology (discussed): distance-along-track thinning, on by default,
Delta s = 0.25 (in units of the scales), input spacing tied to each input's
Parameter, rows on both sides of every class change kept, a minimum number
of rows per track. See "Necessary reading": Dotter (2016).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

#: Default step in units of the scales (0.25 sigma).
DEFAULT_STEP = 0.25
#: Default scale of the varying inputs: a fraction of each one's unit-box range (an assumed value).
DEFAULT_INPUT_SCALE = 0.02
#: Fewest rows kept per track.
DEFAULT_MIN_ROWS = 10


# Methodology [NR-31] (discussed): distance-along-track thinning, in the outputs and in the varying inputs' own
#   spacing. See docs/necessary_reading.md.
def thin_track(outputs, inputs, step: float = DEFAULT_STEP, scales: Optional[Sequence[float]] = None,
               input_scale: float = DEFAULT_INPUT_SCALE, classes=None, min_rows: int = DEFAULT_MIN_ROWS) -> np.ndarray:
    """
    Indices of the rows to keep from one track, ordered along the track by
    its first varying input (e.g. age).

    A row i is kept when, since the last kept row j,

        Delta s^2 = sum_l ((y_l,i - y_l,j) / s_l)^2 + sum_m ((u_m,i - u_m,j) / s_u)^2 >= step^2

    where y_l is output l in the emulator's transformed space and s_l its
    scale (default: the typical observational sigma, or the tolerance in
    threshold mode); u_m is varying input m (e.g. age) as a unit-box
    coordinate in its own spacing, and s_u = ``input_scale`` the fraction of
    its range that counts as one scale unit. Rows on either side of every
    class change are always kept, as are the first and last rows; if fewer
    than min_rows survive, rows are added evenly along the track. Missing
    outputs count as unchanged.

    outputs : (n, K) array; inputs : (n, m) array of unit-box coordinates.
    """
    y = np.asarray(outputs, float).reshape(len(outputs), -1)
    u = np.asarray(inputs, float).reshape(len(inputs), -1)
    n = len(u)
    if n <= min_rows:
        return np.arange(n)
    order = np.argsort(u[:, 0], kind="stable")
    y, u = y[order], u[order]
    s = np.ones(y.shape[1]) if scales is None else np.asarray(scales, float)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    if classes is not None:
        c = np.asarray(classes, dtype=object)[order]
        change = np.flatnonzero(c[1:] != c[:-1])
        keep[change] = keep[change + 1] = True
    last = 0
    for i in range(1, n):
        dy = (y[i] - y[last]) / s
        dy = np.where(np.isfinite(dy), dy, 0.0)
        du = (u[i] - u[last]) / input_scale
        ds2 = float(np.sum(dy ** 2) + np.sum(du ** 2))
        if keep[i] or ds2 >= step ** 2:
            keep[i] = True
            last = i
    if keep.sum() < min_rows:
        extra = np.unique(np.round(np.linspace(0, n - 1, min_rows)).astype(int))
        keep[extra] = True
    return np.sort(order[np.flatnonzero(keep)])


def thin_frame(frame, run_column: str, varying, output_names: Sequence[str], outputs=None,
               class_column: Optional[str] = None, **options):
    """
    Thin every track (run) of a results table with thin_track.

    varying : ParameterSet
        The inputs that vary along a track (e.g. age), measured in their own
        spacing through to_unit.
    outputs : OutputSet, optional
        Transforms the output columns first (log10 for log-space outputs).

    Returns the thinned table (original row order kept within runs).
    """
    keep = []
    names = list(varying.names)
    for _, rows in frame.groupby(run_column, sort=False):
        cols = []
        for name in output_names:
            v = rows[name].to_numpy(float)
            if outputs is not None and outputs[name].log_space:
                v = outputs[name].transform(np.where(v > 0, v, np.nan))
            cols.append(v)
        y = np.column_stack(cols) if cols else np.zeros((len(rows), 0))
        u = varying.to_unit(rows[names].to_numpy(float))
        classes = rows[class_column].to_numpy(dtype=object) if class_column else None
        idx = thin_track(y, u, classes=classes, **options)
        keep.extend(rows.index[idx].tolist())
    return frame.loc[sorted(keep)]
