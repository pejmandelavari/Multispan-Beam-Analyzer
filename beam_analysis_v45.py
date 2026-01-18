
import io
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import math
import streamlit as st

import plotly.graph_objects as go
import plotly.io as pio
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
)
from reportlab.lib.utils import ImageReader

from openpyxl import Workbook
from openpyxl.utils import get_column_letter


# =============================
# Data Models
# =============================

@dataclass
class Support:
    x: float
    fix_v: bool = True
    fix_theta: bool = False  # simple support => rotation free

@dataclass
class BeamModel:
    span_lengths: List[float]
    EI: float               # kN*m^2
    n_el_per_span: int = 20
    supports: Optional[List[Support]] = None

    def total_length(self) -> float:
        return float(np.sum(self.span_lengths))

@dataclass
class PointLoad:
    P: float  # kN downward-positive in UI
    x: float  # m absolute from beam start

@dataclass
class DeadLoadCase:
    udl_per_span: List[float]          # kN/m downward-positive
    point_loads: List[PointLoad]       # downward-positive

@dataclass
class AxleLoad:
    P: float
    x_rel: float

@dataclass
class UDLLoad:
    w: float
    x_start_rel: float
    length: float

@dataclass
class TrainLoad:
    name: str
    axles: List[AxleLoad]
    udls: List[UDLLoad]

@dataclass
class AnalysisResults:
    x: np.ndarray
    V: np.ndarray
    M: np.ndarray
    v: np.ndarray                 # deflection (m), upward +
    reactions: Dict[float, float] # support x -> reaction (kN upward +)

@dataclass
class EnvelopeResults:
    x: np.ndarray
    Vmax: np.ndarray
    Vmin: np.ndarray
    Mmax: np.ndarray
    Mmin: np.ndarray
    vmax: np.ndarray
    vmin: np.ndarray

    X_Vmax: np.ndarray
    X_Vmin: np.ndarray
    X_Mmax: np.ndarray
    X_Mmin: np.ndarray
    X_vmax: np.ndarray
    X_vmin: np.ndarray

    Rmax: Dict[float, float]
    Rmin: Dict[float, float]
    XRmax: Dict[float, float]
    XRmin: Dict[float, float]


# =============================
# FEM Core (Euler–Bernoulli Beam)
# DOFs: [v, theta] per node
# Convention:
#  v positive upward
#  user loads downward-positive
#  internally: q_up = -w_down, P_up = -P_down
# =============================

def beam_element_stiffness(EI: float, L: float) -> np.ndarray:
    L2 = L * L
    L3 = L2 * L
    return (EI / L3) * np.array([
        [ 12,   6*L, -12,   6*L],
        [ 6*L, 4*L2, -6*L, 2*L2],
        [-12,  -6*L,  12,  -6*L],
        [ 6*L, 2*L2, -6*L, 4*L2],
    ], dtype=float)

def shape_functions(xi: float, L: float) -> np.ndarray:
    x = xi
    N1 = 1 - 3*x**2 + 2*x**3
    N2 = L * (x - 2*x**2 + x**3)
    N3 = 3*x**2 - 2*x**3
    N4 = L * (-x**2 + x**3)
    return np.array([N1, N2, N3, N4], dtype=float)

def d2_shape_dx2(xi: float, L: float) -> np.ndarray:
    x = xi
    d2N1_dxi2 = -6 + 12*x
    d2N2_dxi2 = L * (-4 + 6*x)
    d2N3_dxi2 = 6 - 12*x
    d2N4_dxi2 = L * (-2 + 6*x)
    return np.array([d2N1_dxi2, d2N2_dxi2, d2N3_dxi2, d2N4_dxi2], dtype=float) / (L**2)

def d3_shape_dx3(L: float) -> np.ndarray:
    d3N1_dxi3 = 12.0
    d3N2_dxi3 = L * 6.0
    d3N3_dxi3 = -12.0
    d3N4_dxi3 = L * 6.0
    return np.array([d3N1_dxi3, d3N2_dxi3, d3N3_dxi3, d3N4_dxi3], dtype=float) / (L**3)

def gauss_points(n: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    if n == 2:
        gp = np.array([-1/np.sqrt(3), 1/np.sqrt(3)])
        w  = np.array([1.0, 1.0])
    elif n == 3:
        gp = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
        w  = np.array([5/9, 8/9, 5/9])
    else:
        raise ValueError("Only n=2 or n=3 supported")
    return gp, w

def consistent_nodal_load_for_q(q_up: float, L: float, a: float, b: float, n_gauss: int = 3) -> np.ndarray:
    if b <= a:
        return np.zeros(4)
    gp, w = gauss_points(n_gauss)
    J = (b - a) / 2.0
    fe = np.zeros(4, dtype=float)
    for si, wi in zip(gp, w):
        x = (a + b) / 2.0 + J * si
        xi = x / L
        N = shape_functions(xi, L)
        fe += N * (q_up) * (wi * J)
    return fe

def consistent_nodal_load_for_point(P_up: float, L: float, x0: float) -> np.ndarray:
    xi = x0 / L
    N = shape_functions(xi, L)
    return N * P_up

def build_mesh(model: BeamModel) -> Tuple[np.ndarray, np.ndarray]:
    x_coords = [0.0]
    for Ls in model.span_lengths:
        dx = Ls / model.n_el_per_span
        for _ in range(model.n_el_per_span):
            x_coords.append(x_coords[-1] + dx)
    nodes_x = np.array(x_coords, dtype=float)
    elements = np.array([(i, i+1) for i in range(len(nodes_x)-1)], dtype=int)
    return nodes_x, elements

def default_supports_for_spans(model: BeamModel) -> List[Support]:
    xs = [0.0]
    acc = 0.0
    for Ls in model.span_lengths:
        acc += Ls
        xs.append(acc)
    return [Support(x=float(x), fix_v=True, fix_theta=False) for x in xs]

def find_node_by_x(nodes_x: np.ndarray, x: float, tol: float = 1e-6) -> Optional[int]:
    idx = np.where(np.abs(nodes_x - x) < tol)[0]
    return int(idx[0]) if len(idx) else None

def assemble_system(model: BeamModel) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nodes_x, elements = build_mesh(model)
    n_nodes = len(nodes_x)
    ndof = 2 * n_nodes
    dof_map = np.zeros((n_nodes, 2), dtype=int)
    for i in range(n_nodes):
        dof_map[i, 0] = 2*i
        dof_map[i, 1] = 2*i + 1

    K = np.zeros((ndof, ndof), dtype=float)
    for (n1, n2) in elements:
        L = nodes_x[n2] - nodes_x[n1]
        ke = beam_element_stiffness(model.EI, L)
        edofs = np.array([dof_map[n1,0], dof_map[n1,1], dof_map[n2,0], dof_map[n2,1]])
        K[np.ix_(edofs, edofs)] += ke
    return nodes_x, elements, K, dof_map

def assemble_load_vector(
    nodes_x: np.ndarray,
    elements: np.ndarray,
    dof_map: np.ndarray,
    q_segments_up: List[Tuple[float, float, float]],
    point_loads_up: List[Tuple[float, float]]
) -> np.ndarray:
    """Assemble global load vector.

    IMPORTANT FIX:
    When the mesh is refined to include point-load locations as nodes, a point load can lie exactly
    on an element boundary (shared node). If we distribute that point load to every element whose
    [x1, x2] interval includes xp using inclusive bounds, it gets counted twice (left + right element),
    which can double reactions and moments.

    Strategy:
    1) If xp matches an existing node (within tolerance), apply it directly to that node's vertical DOF.
    2) Otherwise (xp strictly inside an element), use consistent nodal loads for a point load in that element.
       Use a half-open interval [x1, x2) to avoid double-counting, with a special case for the last element.
    """
    ndof = 2 * len(nodes_x)
    F = np.zeros(ndof, dtype=float)

    tol = 1e-9

    # --- Apply point loads that land exactly on a node directly (no element double-counting) ---
    remaining_point_loads: List[Tuple[float, float]] = []
    for (xp, P_up) in point_loads_up:
        # find exact node match
        idx = int(np.argmin(np.abs(nodes_x - xp)))
        if abs(nodes_x[idx] - xp) <= tol:
            F[dof_map[idx, 0]] += float(P_up)
        else:
            remaining_point_loads.append((float(xp), float(P_up)))

    # --- Element-wise consistent loads for distributed loads and interior point loads ---
    for e_i, (n1, n2) in enumerate(elements):
        x1, x2 = float(nodes_x[n1]), float(nodes_x[n2])
        L = x2 - x1
        fe = np.zeros(4, dtype=float)

        # Distributed segments that overlap this element
        for (xs, xe, q_up) in q_segments_up:
            a = max(x1, xs)
            b = min(x2, xe)
            if b > a:
                fe += consistent_nodal_load_for_q(float(q_up), L, a - x1, b - x1, n_gauss=3)

        # Point loads strictly inside this element (half-open interval)
        is_last = (e_i == len(elements) - 1)
        for (xp, P_up) in remaining_point_loads:
            if is_last:
                inside = (xp > x1 + tol) and (xp <= x2 + tol)
            else:
                inside = (xp > x1 + tol) and (xp < x2 - tol)
            if inside:
                x_loc = float(np.clip(xp - x1, 0.0, L))
                fe += consistent_nodal_load_for_point(float(P_up), L, x_loc)

        edofs = np.array([dof_map[n1,0], dof_map[n1,1], dof_map[n2,0], dof_map[n2,1]])
        F[edofs] += fe

    return F

def apply_supports_and_solve(
    K: np.ndarray,
    F: np.ndarray,
    nodes_x: np.ndarray,
    dof_map: np.ndarray,
    supports: List[Support]
) -> Tuple[np.ndarray, Dict[float, float]]:
    ndof = K.shape[0]
    fixed_dofs = []
    support_nodes = []

    for s in supports:
        ni = find_node_by_x(nodes_x, s.x)
        if ni is None:
            continue
        support_nodes.append((s.x, ni))
        if s.fix_v:
            fixed_dofs.append(dof_map[ni,0])
        if s.fix_theta:
            fixed_dofs.append(dof_map[ni,1])

    fixed_dofs = np.array(sorted(set(fixed_dofs)), dtype=int)
    fixed_set = set(fixed_dofs.tolist())
    free_dofs = np.array([i for i in range(ndof) if i not in fixed_set], dtype=int)

    Kff = K[np.ix_(free_dofs, free_dofs)]
    Ff  = F[free_dofs]
    uf = np.linalg.solve(Kff, Ff)

    u = np.zeros(ndof, dtype=float)
    u[free_dofs] = uf

    R_full = K @ u - F
    reactions = {}
    for x_s, ni in support_nodes:
        rv = R_full[dof_map[ni,0]]  # upward-positive
        reactions[float(x_s)] = float(rv)

    return u, reactions

def recover_VM(
    model: BeamModel,
    nodes_x: np.ndarray,
    elements: np.ndarray,
    dof_map: np.ndarray,
    u: np.ndarray,
    n_sample_per_el: int = 6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs_all, Ms_all, Vs_all = [], [], []

    for (n1, n2) in elements:
        x1, x2 = nodes_x[n1], nodes_x[n2]
        L = x2 - x1
        edofs = np.array([dof_map[n1,0], dof_map[n1,1], dof_map[n2,0], dof_map[n2,1]])
        ue = u[edofs]
        d3N = d3_shape_dx3(L)

        for i in range(n_sample_per_el):
            xi = i / (n_sample_per_el - 1) if n_sample_per_el > 1 else 0.0
            x = x1 + xi * L
            d2N = d2_shape_dx2(xi, L)

            v2 = float(d2N @ ue)
            v3 = float(d3N @ ue)
            M_raw = model.EI * v2
            V_raw = model.EI * v3

            # SAP-like sign convention:
            #   Moment: sagging (tension at bottom) positive
            #   Shear: upward positive, downward negative
            M = M_raw
            V = -V_raw
            xs_all.append(x)
            Ms_all.append(M)
            Vs_all.append(V)

    x = np.array(xs_all)
    M = np.array(Ms_all)
    V = np.array(Vs_all)

    idx = np.argsort(x)
    return x[idx], V[idx], M[idx]

def recover_deflection(
    nodes_x: np.ndarray,
    elements: np.ndarray,
    dof_map: np.ndarray,
    u: np.ndarray,
    n_sample_per_el: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    xs_all, vs_all = [], []

    for (n1, n2) in elements:
        x1, x2 = nodes_x[n1], nodes_x[n2]
        L = x2 - x1
        edofs = np.array([dof_map[n1,0], dof_map[n1,1], dof_map[n2,0], dof_map[n2,1]])
        ue = u[edofs]

        for i in range(n_sample_per_el):
            xi = i / (n_sample_per_el - 1) if n_sample_per_el > 1 else 0.0
            x = x1 + xi * L
            N = shape_functions(xi, L)
            v = float(N @ ue)
            xs_all.append(x)
            vs_all.append(v)

    x = np.array(xs_all)
    v = np.array(vs_all)
    idx = np.argsort(x)
    return x[idx], v[idx]


# =============================
# Loads & Helpers
# =============================

def span_boundaries(model: BeamModel) -> List[Tuple[float, float]]:
    bounds = []
    x0 = 0.0
    for Ls in model.span_lengths:
        x1 = x0 + Ls
        bounds.append((x0, x1))
        x0 = x1
    return bounds

def max_abs_deflection_per_span(model: BeamModel, x: np.ndarray, v: np.ndarray) -> List[Dict]:
    out = []
    for i, (xa, xb) in enumerate(span_boundaries(model), start=1):
        mask = (x >= xa - 1e-12) & (x <= xb + 1e-12)
        if not np.any(mask):
            out.append({"span": i, "max_abs_v": None, "x_at": None, "v_at": None})
            continue
        vv = v[mask]
        xx = x[mask]
        j = int(np.argmax(np.abs(vv)))
        out.append({
            "span": i,
            "max_abs_v": float(np.abs(vv[j])),
            "x_at": float(xx[j]),
            "v_at": float(vv[j]),
        })
    return out

def build_dead_load_vectors(model: BeamModel, dl: DeadLoadCase):
    q_segments_up = []
    x0 = 0.0
    for w_down, Ls in zip(dl.udl_per_span, model.span_lengths):
        xs, xe = x0, x0 + Ls
        q_up = -float(w_down)
        if abs(q_up) > 0:
            q_segments_up.append((xs, xe, q_up))
        x0 = xe

    point_loads_up = [(float(pl.x), -float(pl.P)) for pl in dl.point_loads]
    return q_segments_up, point_loads_up

def train_to_loads_at_position(train: TrainLoad, Xref: float, L_total: float, impact_factor: float):
    mult = 1.0 + float(impact_factor)

    point_loads_up = []
    for ax in train.axles:
        x_abs = Xref + ax.x_rel
        if 0.0 <= x_abs <= L_total:
            point_loads_up.append((float(x_abs), -mult * float(ax.P)))

    q_segments_up = []
    for udl in train.udls:
        xs = Xref + udl.x_start_rel
        xe = xs + udl.length
        xs_clip = max(0.0, xs)
        xe_clip = min(L_total, xe)
        if xe_clip > xs_clip and udl.length > 0 and abs(udl.w) > 0:
            q_segments_up.append((float(xs_clip), float(xe_clip), -mult * float(udl.w)))

    return q_segments_up, point_loads_up


# =============================
# Analysis
# =============================

def analyze_case(model: BeamModel, q_segments_up, point_loads_up) -> AnalysisResults:
    nodes_x, elements, K, dof_map = assemble_system(model)
    supports = model.supports or default_supports_for_spans(model)

    F = assemble_load_vector(nodes_x, elements, dof_map, q_segments_up, point_loads_up)
    u, reactions = apply_supports_and_solve(K, F, nodes_x, dof_map, supports)

    x, V, M = recover_VM(model, nodes_x, elements, dof_map, u, n_sample_per_el=6)
    xd, v = recover_deflection(nodes_x, elements, dof_map, u, n_sample_per_el=10)

    v_on_x = np.interp(x, xd, v) if not np.array_equal(xd, x) else v

    return AnalysisResults(x=x, V=V, M=M, v=v_on_x, reactions=reactions)

def analyze_live_load_envelope(model: BeamModel, train: TrainLoad, X_min: float, X_max: float, dX: float, impact_factor: float) -> EnvelopeResults:
    L_total = model.total_length()
    Xs = np.arange(X_min, X_max + 0.5*dX, dX)
    supports = model.supports or default_supports_for_spans(model)

    first = True
    Rmax, Rmin, XRmax, XRmin = {}, {}, {}, {}
    for s in supports:
        Rmax[s.x] = -np.inf
        Rmin[s.x] = +np.inf
        XRmax[s.x] = float("nan")
        XRmin[s.x] = float("nan")

    for Xref in Xs:
        q_seg, p_loads = train_to_loads_at_position(train, float(Xref), L_total, impact_factor)
        res = analyze_case(model, q_seg, p_loads)

        if first:
            x = res.x.copy()
            Vmax = np.full_like(x, -np.inf)
            Vmin = np.full_like(x, +np.inf)
            Mmax = np.full_like(x, -np.inf)
            Mmin = np.full_like(x, +np.inf)
            vmax = np.full_like(x, -np.inf)
            vmin = np.full_like(x, +np.inf)

            X_Vmax = np.full_like(x, np.nan, dtype=float)
            X_Vmin = np.full_like(x, np.nan, dtype=float)
            X_Mmax = np.full_like(x, np.nan, dtype=float)
            X_Mmin = np.full_like(x, np.nan, dtype=float)
            X_vmax = np.full_like(x, np.nan, dtype=float)
            X_vmin = np.full_like(x, np.nan, dtype=float)
            first = False

        if not np.array_equal(res.x, x):
            V = np.interp(x, res.x, res.V)
            M = np.interp(x, res.x, res.M)
            vv = np.interp(x, res.x, res.v)
        else:
            V, M, vv = res.V, res.M, res.v

        mask = V > Vmax
        Vmax[mask] = V[mask]
        X_Vmax[mask] = Xref

        mask = V < Vmin
        Vmin[mask] = V[mask]
        X_Vmin[mask] = Xref

        mask = M > Mmax
        Mmax[mask] = M[mask]
        X_Mmax[mask] = Xref

        mask = M < Mmin
        Mmin[mask] = M[mask]
        X_Mmin[mask] = Xref

        mask = vv > vmax
        vmax[mask] = vv[mask]
        X_vmax[mask] = Xref

        mask = vv < vmin
        vmin[mask] = vv[mask]
        X_vmin[mask] = Xref

        for sx, R in res.reactions.items():
            if R > Rmax[sx]:
                Rmax[sx] = R
                XRmax[sx] = Xref
            if R < Rmin[sx]:
                Rmin[sx] = R
                XRmin[sx] = Xref

    return EnvelopeResults(
        x=x,
        Vmax=Vmax, Vmin=Vmin,
        Mmax=Mmax, Mmin=Mmin,
        vmax=vmax, vmin=vmin,
        X_Vmax=X_Vmax, X_Vmin=X_Vmin,
        X_Mmax=X_Mmax, X_Mmin=X_Mmin,
        X_vmax=X_vmax, X_vmin=X_vmin,
        Rmax=Rmax, Rmin=Rmin, XRmax=XRmax, XRmin=XRmin
    )


# =============================
# Plotly helpers (clear force arrows + adjustable arrow size)
# =============================

def add_x_marker(fig: go.Figure, x0: float, label: str = "x-location") -> go.Figure:
    """Add a prominent marker line at specified x location."""
    fig.add_vline(
        x=x0, 
        line_width=3, 
        line_dash="dash", 
        line_color="rgba(231, 76, 60, 0.8)"
    )
    fig.add_annotation(
        x=x0, y=1.05, yref="paper", 
        text=f"<b>{label}: {x0:.2f} m</b>", 
        showarrow=False, 
        font=dict(color="rgb(231, 76, 60)", size=12, family='Arial'),
        bgcolor='rgba(255,255,255,0.9)',
        bordercolor='rgb(231, 76, 60)',
        borderwidth=2,
        borderpad=4
    )
    return fig

def plot_line_plotly(x, y, title, ylab, y_flip=False, vlines=None):
    """Professional line plot with enhanced styling."""
    fig = go.Figure()
    
    # Main trace with gradient fill
    fig.add_trace(go.Scatter(
        x=x, y=y, 
        mode="lines",
        line=dict(color='rgb(31, 119, 180)', width=3),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.1)',
        name=ylab
    ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color='#2c3e50', family='Arial Black')),
        xaxis_title=dict(text="Position along beam (m)", font=dict(size=12, color='#34495e')),
        yaxis_title=dict(text=ylab, font=dict(size=12, color='#34495e')),
        height=380,
        margin=dict(l=60, r=40, t=60, b=50),
        plot_bgcolor='rgba(240,240,240,0.3)',
        paper_bgcolor='white',
        font=dict(family='Arial'),
        hovermode='x unified',
        showlegend=False
    )
    
    # Grid lines for better readability
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(200,200,200,0.3)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(200,200,200,0.3)')
    
    # Enhanced zero line
    fig.add_hline(y=0, line_width=2.5, line_dash="solid", line_color="rgba(0,0,0,0.8)")
    
    # Highlight interior supports with professional style
    if vlines is None:
        vlines = st.session_state.get("_support_x_internal", [])
    for xv in (vlines or []):
        fig.add_vline(x=float(xv), line_width=2, line_dash="dash", 
                     line_color="rgba(231, 76, 60, 0.4)")
    
    # Moment diagram convention: positive (sagging) below, negative (hogging) above
    if y_flip:
        fig.update_yaxes(autorange="reversed")
    
    return fig

def plot_envelope_plotly(x, y_max, y_min, title, ylab, y_flip=False, vlines=None):
    """Professional envelope plot with color-coded max/min."""
    fig = go.Figure()
    
    # Max envelope - red theme
    fig.add_trace(go.Scatter(
        x=x, y=y_max, 
        mode="lines",
        line=dict(color='rgb(231, 76, 60)', width=3),
        fill='tonexty',
        fillcolor='rgba(231, 76, 60, 0.15)',
        name="Maximum"
    ))
    
    # Min envelope - blue theme  
    fig.add_trace(go.Scatter(
        x=x, y=y_min, 
        mode="lines",
        line=dict(color='rgb(52, 152, 219)', width=3),
        fill='tozeroy',
        fillcolor='rgba(52, 152, 219, 0.15)',
        name="Minimum"
    ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color='#2c3e50', family='Arial Black')),
        xaxis_title=dict(text="Position along beam (m)", font=dict(size=12, color='#34495e')),
        yaxis_title=dict(text=ylab, font=dict(size=12, color='#34495e')),
        height=380,
        margin=dict(l=60, r=40, t=60, b=50),
        plot_bgcolor='rgba(240,240,240,0.3)',
        paper_bgcolor='white',
        font=dict(family='Arial'),
        hovermode='x unified',
        legend=dict(
            orientation="h", 
            yanchor="bottom", 
            y=1.02, 
            xanchor="right", 
            x=1,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='#95a5a6',
            borderwidth=1
        )
    )
    
    # Grid
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(200,200,200,0.3)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(200,200,200,0.3)')
    
    # Enhanced zero line
    fig.add_hline(y=0, line_width=2.5, line_dash="solid", line_color="rgba(0,0,0,0.8)")
    
    # Support lines
    if vlines is None:
        vlines = st.session_state.get("_support_x_internal", [])
    for xv in (vlines or []):
        fig.add_vline(x=float(xv), line_width=2, line_dash="dash", 
                     line_color="rgba(231, 76, 60, 0.4)")
    
    # Moment diagram convention: positive (sagging) below, negative (hogging) above
    if y_flip:
        fig.update_yaxes(autorange="reversed")
    
    return fig

def range_for_arrows(arrow_scale: float) -> Tuple[float, float]:
    s = float(arrow_scale)
    return (-0.65 * s, 0.65 * s)

def plot_train_preview_plotly(train: TrainLoad, arrow_scale: float = 1.0):
    """Preview in train local coordinates (x_rel)."""
    xs = [0.0]
    for ax in train.axles:
        xs.append(ax.x_rel)
    for udl in train.udls:
        xs.append(udl.x_start_rel)
        xs.append(udl.x_start_rel + udl.length)
    xmin, xmax = min(xs), max(xs)
    pad = 0.1 * max(1.0, (xmax - xmin))
    xmin -= pad
    xmax += pad

    s = float(arrow_scale)
    y_load_tail = 0.48 * s
    y_load_head = 0.08 * s
    y_udl_head = y_load_head
    y_ax_head = y_load_head

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[xmin, xmax], y=[0, 0], mode="lines", name="reference"))
    fig.add_trace(go.Scatter(x=[0, 0], y=[-0.2*s, 0.2*s], mode="lines", name="Xref"))

    # UDL as repeated downward arrows
    for udl in train.udls:
        x0 = udl.x_start_rel
        x1 = udl.x_start_rel + udl.length
        n_ar = max(3, int(np.ceil(max(udl.length, 0.1) / 1.0)))
        xs_arr = np.linspace(x0, x1, n_ar)
        for xa in xs_arr:
            fig.add_annotation(
                x=float(xa), y=y_udl_head, ax=float(xa), ay=y_load_tail,
                axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowwidth=max(1, int(round(2*s))),
                arrowcolor="red",
                text=""
            )
        fig.add_annotation(x=(x0 + x1) / 2, y=y_load_tail + 0.10*s, text=f"w={udl.w:.1f} kN/m", showarrow=False)

    # Axles as downward arrows
    for ax in train.axles:
        fig.add_annotation(
            x=float(ax.x_rel), y=y_ax_head, ax=float(ax.x_rel), ay=y_load_tail,
            axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=max(1, int(round(2*s))),
            text=f"P={ax.P:.1f} kN"
        )

    fig.update_layout(
        title=f"Train preview: {train.name}",
        xaxis_title="x_rel (m)  (+ = leading, - = trailing)",
        yaxis=dict(visible=False, range=list(_y_range_for_arrows(s))),
        height=260, margin=dict(l=10, r=10, t=45, b=10)
    )
    return fig


def _y_range_for_arrows(scale: float = 1.0) -> Tuple[float, float]:
    """Return a y-axis range that comfortably contains load arrows above the beam
    and reaction arrows/support symbols below the beam.

    This is a display helper (no effect on analysis).
    """
    s = float(scale)
    # Above-beam arrows/labels
    ymax = 0.60 * s
    # Below-beam supports + reaction arrows/labels
    ymin = -0.75 * s
    return (ymin, ymax)

def plot_beam_sketch_plotly(
    model: BeamModel,
    dl: Optional[DeadLoadCase] = None,
    reactions: Optional[Dict[float, float]] = None,
    arrow_scale: float = 1.0
):
    """Professional beam sketch with CAD-style rendering."""
    L = model.total_length()
    supports = model.supports or default_supports_for_spans(model)
    st.session_state['_support_x_internal'] = [float(sp.x) for sp in supports[1:-1]] if len(supports) > 2 else []

    s = float(arrow_scale)
    y_load_tail = 0.55 * s
    y_load_head = 0.10 * s
    y_react_near = -0.12 * s
    y_react_far  = -0.55 * s
    arrow_w = max(2, int(round(2.5*s)))

    fig = go.Figure()
    
    # BEAM - thick black line with shadow effect
    fig.add_trace(go.Scatter(
        x=[0, L], y=[0, 0], 
        mode="lines", 
        line=dict(color='black', width=8),
        name="Beam",
        showlegend=False
    ))
    
    # Add subtle shadow
    fig.add_trace(go.Scatter(
        x=[0, L], y=[-0.01*s, -0.01*s], 
        mode="lines", 
        line=dict(color='rgba(0,0,0,0.2)', width=10),
        showlegend=False
    ))

    # SUPPORTS - Professional triangular symbols
    tri_top = -0.03 * s
    tri_side = max(0.6, 0.018 * L) * s  # Smaller for better reaction visibility
    tri_dx = 0.5 * tri_side
    tri_h  = 0.5 * tri_side  # Reduced height (was 0.866)
    tri_bot = tri_top - tri_h
    
    for i, sp in enumerate(supports):
        x0 = float(sp.x)
        
        # Filled triangle
        fig.add_shape(
            type="path",
            path=f"M {x0} {tri_top} L {x0-tri_dx} {tri_bot} L {x0+tri_dx} {tri_bot} Z",
            line=dict(width=3, color="black"),
            fillcolor="rgba(70,70,70,1.0)"
        )
        
        # Ground hatch pattern below support
        hatch_y = tri_bot - 0.04*s
        hatch_spacing = tri_side / 5
        for j in range(6):
            x_offset = (j - 2.5) * hatch_spacing * 0.4
            fig.add_shape(
                type="line",
                x0=x0 + x_offset, y0=tri_bot,
                x1=x0 + x_offset - hatch_spacing*0.3, y1=hatch_y,
                line=dict(color="rgba(100,100,100,0.8)", width=2)
            )
        
        # Support label
        label_text = f"Support {i+1}\n{x0:.2f} m"
        fig.add_annotation(
            x=x0, y=hatch_y - 0.12*s, 
            text=label_text, 
            showarrow=False,
            font=dict(size=10, color='#34495e', family='Arial')
        )

    # REACTIONS - Color-coded arrows
    if reactions:
        for sp in supports:
            rv = None
            for k, v in reactions.items():
                if abs(float(k) - float(sp.x)) < 1e-6:
                    rv = float(v)
                    break
            if rv is None or abs(rv) < 0.01:
                continue
                
            if rv >= 0.0:
                y_head, y_tail = y_react_near, y_react_far
                acolor = "rgb(46, 204, 113)"  # Green for upward
            else:
                y_head, y_tail = y_react_far, y_react_near
                acolor = "rgb(231, 76, 60)"  # Red for downward
            
            fig.add_annotation(
                x=float(sp.x), y=y_head, ax=float(sp.x), ay=y_tail,
                axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowwidth=arrow_w,
                arrowcolor=acolor, text=""
            )
            
            fig.add_annotation(
                x=float(sp.x), y=y_react_far - 0.12 * s,
                text=f"<b>R = {abs(rv):.1f} kN</b>",
                showarrow=False,
                font=dict(color=acolor, size=11, family='Arial'),
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor=acolor,
                borderwidth=1,
                borderpad=3
            )

    # DEAD LOADS
    if dl is not None:
        x_left = 0.0
        for span_idx, (w, Ls) in enumerate(zip(dl.udl_per_span, model.span_lengths)):
            x_right = x_left + Ls
            if abs(w) > 1e-12:
                n_ar = max(7, int(np.ceil(Ls / 1.2)))
                xs_arr = np.linspace(x_left, x_right, n_ar)
                for xa in xs_arr:
                    fig.add_annotation(
                        x=float(xa), y=y_load_head, ax=float(xa), ay=y_load_tail,
                        axref="x", ayref="y",
                        showarrow=True, arrowhead=2, arrowwidth=arrow_w,
                        arrowcolor="rgb(230, 126, 34)", text=""
                    )
                
                fig.add_annotation(
                    x=(x_left + x_right) / 2, 
                    y=y_load_tail + 0.12*s, 
                    text=f"<b>w = {w:.1f} kN/m</b>",
                    showarrow=False,
                    font=dict(size=11, color='rgb(230, 126, 34)', family='Arial'),
                    bgcolor='rgba(255,255,255,0.9)',
                    bordercolor='rgb(230, 126, 34)',
                    borderwidth=1,
                    borderpad=3
                )
            x_left = x_right

        for pl in dl.point_loads:
            fig.add_annotation(
                x=float(pl.x), y=y_load_head, ax=float(pl.x), ay=y_load_tail,
                axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowwidth=arrow_w,
                arrowcolor="rgb(192, 57, 43)",
                text=f"<b>P={pl.P:.1f} kN</b>",
                font=dict(color='rgb(192, 57, 43)', size=11)
            )

    fig.update_layout(
        title=dict(
            text="Beam Configuration" + (" with Dead Loads" if dl else ""),
            font=dict(size=16, color='#2c3e50', family='Arial Black')
        ),
        xaxis_title=dict(text="Position along beam (m)", font=dict(size=12)),
        yaxis=dict(visible=False, range=list(_y_range_for_arrows(s))),
        height=320,
        margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor='rgba(250,250,250,1)',
        paper_bgcolor='white',
        showlegend=False
    )
    
    # Equilibrium check
    try:
        sum_R = float(sum(reactions.values())) if reactions else 0.0
        sum_P = sum(float(pl.P) for pl in (dl.point_loads if dl else []))
        if dl:
            x_acc = 0.0
            for w, Ls in zip(dl.udl_per_span, model.span_lengths):
                sum_P += float(w) * Ls
                x_acc += Ls
        residual = sum_R - sum_P
        fig.add_annotation(
            x=0.5, y=1.05, xref='paper', yref='paper', showarrow=False,
            text=f"<b>Equilibrium Check:</b> ΣR = {sum_R:.2f} kN  |  ΣP = {sum_P:.2f} kN  |  Residual = {residual:.3f} kN",
            font=dict(size=11, color='#7f8c8d', family='Arial'),
            bgcolor='rgba(236, 240, 241, 0.9)',
            bordercolor='#95a5a6',
            borderwidth=1
        )
    except:
        pass
        
    return fig

def plot_train_on_beam_plotly(
    model: BeamModel,
    train: TrainLoad,
    Xref: float,
    impact_factor: float,
    reactions: Optional[Dict[float, float]] = None,
    arrow_scale: float = 1.0
):
    """Professional train-on-beam visualization with impact factor display."""
    L = model.total_length()
    supports = model.supports or default_supports_for_spans(model)
    mult = 1.0 + float(impact_factor)

    s = float(arrow_scale)
    y_load_tail = 0.55 * s
    y_load_head = 0.10 * s
    y_react_near = -0.12 * s
    y_react_far  = -0.55 * s
    arrow_w = max(2, int(round(2.5*s)))

    fig = go.Figure()
    
    # BEAM - Professional rendering
    fig.add_trace(go.Scatter(
        x=[0, L], y=[0, 0], 
        mode="lines", 
        line=dict(color='black', width=8),
        showlegend=False
    ))
    
    # Shadow
    fig.add_trace(go.Scatter(
        x=[0, L], y=[-0.01*s, -0.01*s], 
        mode="lines", 
        line=dict(color='rgba(0,0,0,0.2)', width=10),
        showlegend=False
    ))

    # SUPPORTS
    tri_top = -0.03 * s
    tri_side = max(0.6, 0.018 * L) * s
    tri_dx = 0.5 * tri_side
    tri_h  = 0.5 * tri_side  # Reduced height
    tri_bot = tri_top - tri_h
    
    for sp in supports:
        x0 = float(sp.x)
        fig.add_shape(
            type="path",
            path=f"M {x0} {tri_top} L {x0-tri_dx} {tri_bot} L {x0+tri_dx} {tri_bot} Z",
            line=dict(width=3, color="black"),
            fillcolor="rgba(70,70,70,1.0)"
        )

    # REACTIONS
    if reactions:
        for sp in supports:
            rv = None
            for k, v in reactions.items():
                if abs(float(k) - float(sp.x)) < 1e-6:
                    rv = float(v)
                    break
            if rv is None or abs(rv) < 0.01:
                continue
                
            if rv >= 0.0:
                y_head, y_tail = y_react_near, y_react_far
                acolor = "rgb(46, 204, 113)"
            else:
                y_head, y_tail = y_react_far, y_react_near
                acolor = "rgb(231, 76, 60)"
            
            fig.add_annotation(
                x=float(sp.x), y=y_head, ax=float(sp.x), ay=y_tail,
                axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowwidth=arrow_w,
                arrowcolor=acolor, text=""
            )
            
            fig.add_annotation(
                x=float(sp.x), y=y_react_far - 0.12 * s,
                text=f"<b>{abs(rv):.1f} kN</b>",
                showarrow=False,
                font=dict(color=acolor, size=10),
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor=acolor, borderwidth=1, borderpad=2
            )

    # TRAIN LOADS - UDLs
    for udl_comp in train.udls:
        xa = Xref + udl_comp.x_start_rel
        xb = xa + udl_comp.length
        if xb < 0.0 or xa > L:
            continue
        xa_c = max(0.0, xa)
        xb_c = min(L, xb)
        if xb_c > xa_c:
            w_eff = udl_comp.w * mult
            n_ar = max(5, int((xb_c - xa_c) / 1.0))
            xs_arr = np.linspace(xa_c, xb_c, n_ar)
            for xarr in xs_arr:
                fig.add_annotation(
                    x=float(xarr), y=y_load_head, ax=float(xarr), ay=y_load_tail,
                    axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowwidth=arrow_w,
                    arrowcolor="rgb(155, 89, 182)", text=""
                )
            
            fig.add_annotation(
                x=(xa_c + xb_c) / 2, y=y_load_tail + 0.12*s,
                text=f"<b>w={w_eff:.1f} kN/m</b>",
                showarrow=False,
                font=dict(size=10, color='rgb(155, 89, 182)'),
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor='rgb(155, 89, 182)', borderwidth=1, borderpad=2
            )

    # TRAIN LOADS - Axles
    for axle in train.axles:
        x_abs = Xref + axle.x_rel
        if 0.0 <= x_abs <= L:
            P_eff = axle.P * mult
            fig.add_annotation(
                x=float(x_abs), y=y_load_head, ax=float(x_abs), ay=y_load_tail,
                axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowwidth=arrow_w+1,
                arrowcolor="rgb(231, 76, 60)",
                text=f"<b>P={P_eff:.1f} kN</b>",
                font=dict(color='rgb(231, 76, 60)', size=11)
            )

    # Reference position marker
    if 0 <= Xref <= L:
        fig.add_vline(
            x=Xref, 
            line_width=3, 
            line_dash="dash", 
            line_color="rgba(52, 152, 219, 0.6)"
        )
        fig.add_annotation(
            x=Xref, y=0.95, yref='paper',
            text=f"<b>Xref = {Xref:.2f} m</b>",
            showarrow=False,
            font=dict(size=11, color='rgb(52, 152, 219)'),
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='rgb(52, 152, 219)',
            borderwidth=2, borderpad=3
        )

    fig.update_layout(
        title=dict(
            text=f"Train Position Analysis: {train.name} (IM = {impact_factor*100:.0f}%)",
            font=dict(size=16, color='#2c3e50', family='Arial Black')
        ),
        xaxis_title=dict(text="Position along beam (m)", font=dict(size=12)),
        yaxis=dict(visible=False, range=list(_y_range_for_arrows(s))),
        height=320,
        margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor='rgba(250,250,250,1)',
        paper_bgcolor='white',
        showlegend=False
    )
    
    return fig
# --- equilibrium check (visual aid) ---
    try:
        sum_R = float(sum(reactions.values())) if reactions else 0.0  # kN, upward +
        sum_P = 0.0  # kN, downward +
        # point loads (kN)
        for p in getattr(train, 'point_loads', []):
            if p and len(p) >= 2:
                sum_P += float(p[0]) * float(mult)  # magnitude down
        # UDL segments: train.udl_segments = [(w_kNpm, x_start_rel, x_end_rel), ...]
        for seg in getattr(train, 'udl_segments', []):
            if seg and len(seg) >= 3:
                w, a, b = float(seg[0]), float(seg[1]), float(seg[2])
                # overlap of segment with beam [0, L]
                xa = x_ref + a
                xb = x_ref + b
                x1 = max(0.0, min(xa, xb))
                x2 = min(L, max(xa, xb))
                if x2 > x1:
                    sum_P += w * float(mult) * (x2 - x1)
        residual = sum_R - sum_P
        fig.add_annotation(
            x=0.5, y=1.08, xref='paper', yref='paper', showarrow=False,
            text=f"ΣR (up+) = {sum_R:.1f} kN | ΣP (down+) = {sum_P:.1f} kN | ΣR−ΣP = {residual:.1f} kN",
            font=dict(size=12, color='#555')
        )
    except Exception:
        pass
    return fig
# =============================
# Matplotlib helpers (PDF images)
# =============================

def mpl_fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plotly_fig_to_png_bytes(fig: "go.Figure", *, width: int = 1200, height: int = 360, scale: float = 1.5) -> Optional[bytes]:
    """Export a Plotly figure to PNG bytes (requires kaleido). Returns None if export fails.
    We force a deterministic pixel size to keep PDF charts crisp and readable.
    """
    try:
        # Create a lightweight copy so we don't mutate figures used in the app UI
        f = go.Figure(fig)
        f.update_layout(
            template="plotly_white",
            width=width,
            height=height,
            font=dict(size=14),
            title=dict(font=dict(size=16)),
            margin=dict(l=65, r=25, t=50, b=50),
            legend=dict(font=dict(size=12))
        )
        f.update_xaxes(title_font=dict(size=14), tickfont=dict(size=12), zeroline=False)
        f.update_yaxes(title_font=dict(size=14), tickfont=dict(size=12), zeroline=False)

        png = pio.to_image(f, format="png", width=width, height=height, scale=scale)
        return png
    except Exception:
        return None

def mpl_plot_line(x, y, title, ylab, y_flip=False):
    """Matplotlib line plot styled to match Plotly charts."""
    fig = plt.figure(figsize=(9.0, 3.5), facecolor='white')
    ax = fig.add_subplot(111, facecolor='#f5f5f5')
    
    # Main line with gradient-like appearance
    ax.plot(x, y, linewidth=2.5, color='#1f77b4', zorder=3)
    ax.fill_between(x, y, 0, alpha=0.15, color='#1f77b4', zorder=2)
    
    # Enhanced zero line
    ax.axhline(0.0, linewidth=2.2, color='black', alpha=0.7, zorder=4)
    
    # Grid styling to match Plotly
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8, color='#cccccc', zorder=1)
    
    # Title and labels with professional styling
    ax.set_title(title, fontsize=13, fontweight='bold', color='#2c3e50', pad=12)
    ax.set_xlabel("Position along beam (m)", fontsize=11, color='#34495e')
    ax.set_ylabel(ylab, fontsize=11, color='#34495e')
    
    # Axis styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    if y_flip:
        ax.invert_yaxis()
    
    fig.tight_layout(pad=1.5)
    return fig

def mpl_plot_envelope(x, y_max, y_min, title, ylab, y_flip=False):
    """Matplotlib envelope plot styled to match Plotly charts."""
    fig = plt.figure(figsize=(9.0, 3.5), facecolor='white')
    ax = fig.add_subplot(111, facecolor='#f5f5f5')
    
    # Max envelope - red theme (matches Plotly)
    ax.plot(x, y_max, linewidth=2.5, color='#e74c3c', label='Maximum', zorder=3)
    ax.fill_between(x, y_max, y_min, alpha=0.15, color='#e74c3c', zorder=2)
    
    # Min envelope - blue theme (matches Plotly)
    ax.plot(x, y_min, linewidth=2.5, color='#3498db', label='Minimum', zorder=3)
    ax.fill_between(x, y_min, 0, alpha=0.15, color='#3498db', zorder=2)
    
    # Enhanced zero line
    ax.axhline(0.0, linewidth=2.2, color='black', alpha=0.7, zorder=4)
    
    # Grid styling
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8, color='#cccccc', zorder=1)
    
    # Title and labels
    ax.set_title(title, fontsize=13, fontweight='bold', color='#2c3e50', pad=12)
    ax.set_xlabel("Position along beam (m)", fontsize=11, color='#34495e')
    ax.set_ylabel(ylab, fontsize=11, color='#34495e')
    
    # Legend styling
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='#95a5a6', fontsize=10)
    
    # Axis styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    if y_flip:
        ax.invert_yaxis()
    
    fig.tight_layout(pad=1.5)
    return fig


# =============================
# Excel Export
# =============================

def autosize_columns(ws):
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                max_len = max(max_len, len(str(cell.value)) if cell.value is not None else 0)
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(60, max(10, max_len + 2))

def export_to_excel_bytes(
    model: BeamModel,
    dl_case: Optional[DeadLoadCase],
    dl_res: Optional[AnalysisResults],
    train: Optional[TrainLoad],
    ll_env: Optional[EnvelopeResults],
    impact_factor: float,
    gamma_DL: float,
    gamma_LL: float,
):
    wb = Workbook()
    wb.remove(wb.active)

    # Inputs
    ws = wb.create_sheet("Inputs")
    ws.append(["Item", "Value", "Units"])
    ws.append(["Span lengths", ", ".join([f"{L:.3f}" for L in model.span_lengths]), "m"])
    ws.append(["Total length", f"{model.total_length():.3f}", "m"])
    ws.append(["EI", f"{model.EI:.6e}", "kN*m^2"])
    ws.append(["Elements per span", str(model.n_el_per_span), "-"])
    ws.append(["Impact factor (IM)", f"{impact_factor:.3f}", "-"])
    ws.append(["Gamma DL", f"{gamma_DL:.3f}", "-"])
    ws.append(["Gamma LL", f"{gamma_LL:.3f}", "-"])
    autosize_columns(ws)

    # DL loads
    if dl_case is not None:
        ws = wb.create_sheet("DL_Loads")
        ws.append(["Span", "w_DL (kN/m, down +)"])
        for i, w in enumerate(dl_case.udl_per_span, start=1):
            ws.append([i, float(w)])
        ws.append([])
        ws.append(["Point Load #", "P_DL (kN, down +)", "x (m)"])
        if dl_case.point_loads:
            for i, pl in enumerate(dl_case.point_loads, start=1):
                ws.append([i, float(pl.P), float(pl.x)])
        else:
            ws.append(["-", "-", "-"])
        autosize_columns(ws)

    # Train
    if train is not None:
        ws = wb.create_sheet("LL_Train")
        ws.append(["Train name", train.name, ""])
        ws.append([])
        ws.append(["Axle #", "P (kN, down +)", "x_rel (m)"])
        if train.axles:
            for i, ax in enumerate(train.axles, start=1):
                ws.append([i, float(ax.P), float(ax.x_rel)])
        else:
            ws.append(["-", "-", "-"])
        ws.append([])
        ws.append(["UDL #", "w (kN/m, down +)", "x_start_rel (m)", "length (m)"])
        if train.udls:
            for i, udl in enumerate(train.udls, start=1):
                ws.append([i, float(udl.w), float(udl.x_start_rel), float(udl.length)])
        else:
            ws.append(["-", "-", "-", "-"])
        autosize_columns(ws)

    # DL results
    if dl_res is not None:
        ws = wb.create_sheet("DL_Results")
        ws.append(["x (m)", "M_DL (kN*m)", "V_DL (kN)", "v_DL (m, up +)"])
        for xi, Mi, Vi, vi in zip(dl_res.x.tolist(), dl_res.M.tolist(), dl_res.V.tolist(), dl_res.v.tolist()):
            ws.append([float(xi), float(Mi), float(Vi), float(vi)])
        autosize_columns(ws)

        ws = wb.create_sheet("DL_Reactions")
        ws.append(["Support x (m)", "R_DL (kN, up +)"])
        for sx in sorted(dl_res.reactions.keys()):
            ws.append([float(sx), float(dl_res.reactions[sx])])
        autosize_columns(ws)

        ws = wb.create_sheet("DL_Deflection_Check")
        ws.append(["Span", "Max |Δ| (m)", "x at max (m)", "Δ at max (m)"])
        rows = max_abs_deflection_per_span(model, dl_res.x, dl_res.v)
        for r in rows:
            ws.append([r["span"], r["max_abs_v"], r["x_at"], r["v_at"]])
        autosize_columns(ws)

    # LL envelope results
    if ll_env is not None:
        ws = wb.create_sheet("LL_Envelope")
        ws.append([
            "x (m)",
            "Mmax (kN*m)", "Xref_Mmax (m)",
            "Mmin (kN*m)", "Xref_Mmin (m)",
            "Vmax (kN)",   "Xref_Vmax (m)",
            "Vmin (kN)",   "Xref_Vmin (m)",
            "vmax (m)",    "Xref_vmax (m)",
            "vmin (m)",    "Xref_vmin (m)",
        ])
        for i in range(len(ll_env.x)):
            ws.append([
                float(ll_env.x[i]),
                float(ll_env.Mmax[i]), float(ll_env.X_Mmax[i]) if not np.isnan(ll_env.X_Mmax[i]) else None,
                float(ll_env.Mmin[i]), float(ll_env.X_Mmin[i]) if not np.isnan(ll_env.X_Mmin[i]) else None,
                float(ll_env.Vmax[i]), float(ll_env.X_Vmax[i]) if not np.isnan(ll_env.X_Vmax[i]) else None,
                float(ll_env.Vmin[i]), float(ll_env.X_Vmin[i]) if not np.isnan(ll_env.X_Vmin[i]) else None,
                float(ll_env.vmax[i]), float(ll_env.X_vmax[i]) if not np.isnan(ll_env.X_vmax[i]) else None,
                float(ll_env.vmin[i]), float(ll_env.X_vmin[i]) if not np.isnan(ll_env.X_vmin[i]) else None,
            ])
        autosize_columns(ws)

        ws = wb.create_sheet("LL_Reactions_Env")
        ws.append(["Support x (m)", "Rmax (kN, up +)", "Xref_Rmax (m)", "Rmin (kN, up +)", "Xref_Rmin (m)"])
        for sx in sorted(ll_env.Rmax.keys()):
            ws.append([
                float(sx),
                float(ll_env.Rmax[sx]), float(ll_env.XRmax[sx]) if not np.isnan(ll_env.XRmax[sx]) else None,
                float(ll_env.Rmin[sx]), float(ll_env.XRmin[sx]) if not np.isnan(ll_env.XRmin[sx]) else None,
            ])
        autosize_columns(ws)

        # LL deflection check by span from envelope
        ws = wb.create_sheet("LL_Deflection_Check_Env")
        ws.append(["Span", "Max |Δ| (m)", "x at max (m)", "Δ at max (m)", "Xref causing max (m)"])
        for si, (xa, xb) in enumerate(span_boundaries(model), start=1):
            mask = (ll_env.x >= xa - 1e-12) & (ll_env.x <= xb + 1e-12)
            if not np.any(mask):
                ws.append([si, None, None, None, None])
                continue
            xv = ll_env.x[mask]
            vvmax = ll_env.vmax[mask]
            vvmin = ll_env.vmin[mask]
            vabs = np.maximum(np.abs(vvmax), np.abs(vvmin))
            j = int(np.argmax(vabs))
            x_at = float(xv[j])

            if np.abs(vvmax[j]) >= np.abs(vvmin[j]):
                v_at = float(vvmax[j])
                Xcrit = float(ll_env.X_vmax[mask][j])
            else:
                v_at = float(vvmin[j])
                Xcrit = float(ll_env.X_vmin[mask][j])

            ws.append([si, float(vabs[j]), x_at, v_at, Xcrit])
        autosize_columns(ws)

    # Combination envelope-based (NO deflection by request)
    if (dl_res is not None) and (ll_env is not None):
        x = dl_res.x
        Mdl, Vdl = dl_res.M, dl_res.V

        MLLmax = np.interp(x, ll_env.x, ll_env.Mmax)
        MLLmin = np.interp(x, ll_env.x, ll_env.Mmin)
        VLLmax = np.interp(x, ll_env.x, ll_env.Vmax)
        VLLmin = np.interp(x, ll_env.x, ll_env.Vmin)

        Mu_max = gamma_DL*Mdl + gamma_LL*MLLmax
        Mu_min = gamma_DL*Mdl + gamma_LL*MLLmin
        Vu_max = gamma_DL*Vdl + gamma_LL*VLLmax
        Vu_min = gamma_DL*Vdl + gamma_LL*VLLmin

        ws = wb.create_sheet("Combo_Envelope")
        ws.append(["x (m)", "Mu_max (kN*m)", "Mu_min (kN*m)", "Vu_max (kN)", "Vu_min (kN)"])
        for xi, mu1, mu2, vu1, vu2 in zip(
            x.tolist(), Mu_max.tolist(), Mu_min.tolist(), Vu_max.tolist(), Vu_min.tolist()
        ):
            ws.append([float(xi), float(mu1), float(mu2), float(vu1), float(vu2)])
        autosize_columns(ws)

        ws = wb.create_sheet("Combo_Reactions_Env")
        ws.append(["Support x (m)", "Ru_max (kN, up +)", "Ru_min (kN, up +)"])
        for sx, Rdl in sorted(dl_res.reactions.items(), key=lambda t: t[0]):
            Ru_max = gamma_DL*Rdl + gamma_LL*ll_env.Rmax.get(sx, 0.0)
            Ru_min = gamma_DL*Rdl + gamma_LL*ll_env.Rmin.get(sx, 0.0)
            ws.append([float(sx), float(Ru_max), float(Ru_min)])
        autosize_columns(ws)

    out = io.BytesIO()
    wb.save(out)
    out.seek(0)
    return out.getvalue()


# =============================
# PDF Report
# =============================

def make_table(data, col_widths=None):
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#f0f0f0")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.black),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,0), 9),
        ("FONTSIZE",   (0,1), (-1,-1), 9),
        ("GRID",       (0,0), (-1,-1), 0.4, colors.HexColor("#c8c8c8")),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING",(0,0), (-1,-1), 5),
        ("RIGHTPADDING",(0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0), (-1,-1), 4),
    ]))
    return tbl

def build_pdf_bytes(
    report_title: str,
    logo_bytes: Optional[bytes],
    model: BeamModel,
    dl_case: Optional[DeadLoadCase],
    dl_res: Optional[AnalysisResults],
    train: Optional[TrainLoad],
    ll_env: Optional[EnvelopeResults],
    impact_factor: float,
    gamma_DL: float,
    gamma_LL: float
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=15*mm, rightMargin=15*mm,
        # Extra top margin to avoid any overlap with header
        topMargin=32*mm, bottomMargin=15*mm
    )
    styles = getSampleStyleSheet()
    story = []

    img_cache: dict[str, bytes] = {}

    def _fig_png_cached(fig: 'go.Figure', *, key: str, width: int=1200, height: int=360, scale: float=1.5) -> Optional[bytes]:
        if key in img_cache:
            return img_cache[key]
        b = plotly_fig_to_png_bytes(fig, width=width, height=height, scale=scale)
        if b is not None:
            img_cache[key] = b
        return b

    def _interior_support_x() -> list[float]:
        xs = [0.0]
        acc = 0.0
        for L in model.span_lengths:
            acc += float(L)
            xs.append(acc)
        return [float(x) for x in xs[1:-1]]

    def header_footer(canvas, doc_):
        canvas.saveState()
        w, h = A4
        margin = 15*mm

        # Header line moved up to create more clear space for body content
        canvas.setLineWidth(0.8)
        canvas.line(margin, h - 14*mm, w - margin, h - 14*mm)

        x_title = margin
        if logo_bytes:
            try:
                img = ImageReader(io.BytesIO(logo_bytes))
                canvas.drawImage(img, margin, h - 13*mm, width=28*mm, height=11*mm,
                                 preserveAspectRatio=True, mask="auto")
                x_title = margin + 34*mm
            except Exception:
                x_title = margin

        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawString(x_title, h - 10.5*mm, report_title)

        canvas.setLineWidth(0.6)
        canvas.line(margin, 14*mm, w - margin, 14*mm)
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(w - margin, 9*mm, f"Page {doc_.page}")
        canvas.restoreState()

    story.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
    summary_data = [
        ["Item", "Value"],
        ["Span lengths (m)", ", ".join([f"{L:.3f}" for L in model.span_lengths])],
        ["Total length (m)", f"{model.total_length():.3f}"],
        ["EI (kN·m²)", f"{model.EI:.6e}"],
        ["Elements per span", f"{model.n_el_per_span}"],
        ["Impact factor (IM)", f"{impact_factor:.3f}"],
        ["Combination factors (ULS)", f"γDL={gamma_DL:.3f},  γLL={gamma_LL:.3f}"],
    ]
    story.append(make_table(summary_data, col_widths=[55*mm, 115*mm]))
    story.append(Spacer(1, 6*mm))

    story.append(Paragraph("<b>Inputs</b>", styles["Heading2"]))

    if dl_case is not None:
        story.append(Paragraph("<b>Dead Load (DL)</b>", styles["Heading3"]))
        udl_data = [["Span", "w_DL (kN/m, down +)"]]
        for i, w in enumerate(dl_case.udl_per_span, start=1):
            udl_data.append([str(i), f"{float(w):.3f}"])
        story.append(make_table(udl_data, col_widths=[25*mm, 70*mm]))
        story.append(Spacer(1, 2*mm))

        pl_data = [["#", "P_DL (kN, down +)", "x (m from start)"]]
        if dl_case.point_loads:
            for i, pl in enumerate(dl_case.point_loads, start=1):
                pl_data.append([str(i), f"{pl.P:.3f}", f"{pl.x:.3f}"])
        else:
            pl_data.append(["-", "-", "-"])
        story.append(make_table(pl_data, col_widths=[12*mm, 55*mm, 45*mm]))
        story.append(Spacer(1, 6*mm))

    if train is not None:
        story.append(Paragraph("<b>Live Load (LL) Train</b>", styles["Heading3"]))
        story.append(Paragraph(f"Train name: <b>{train.name}</b>", styles["BodyText"]))
        ax_data = [["Axle #", "P (kN, down +)", "x_rel (m)"]]
        if train.axles:
            for i, ax in enumerate(train.axles, start=1):
                ax_data.append([str(i), f"{ax.P:.3f}", f"{ax.x_rel:.3f}"])
        else:
            ax_data.append(["-", "-", "-"])
        story.append(make_table(ax_data, col_widths=[20*mm, 55*mm, 35*mm]))
        story.append(Spacer(1, 2*mm))

        udl_data = [["UDL #", "w (kN/m, down +)", "x_start_rel (m)", "length (m)"]]
        if train.udls:
            for i, udl in enumerate(train.udls, start=1):
                udl_data.append([str(i), f"{udl.w:.3f}", f"{udl.x_start_rel:.3f}", f"{udl.length:.3f}"])
        else:
            udl_data.append(["-", "-", "-", "-"])
        story.append(make_table(udl_data, col_widths=[18*mm, 50*mm, 40*mm, 30*mm]))
        story.append(Spacer(1, 6*mm))

    story.append(PageBreak())

    if dl_res is not None:
        story.append(Paragraph("<b>Dead Load (DL) Results</b>", styles["Heading2"]))
        figM = plot_line_plotly(dl_res.x, dl_res.M, "DL Bending Moment", "M (kN·m)", y_flip=True, vlines=_interior_support_x())
        imgM = _fig_png_cached(figM, key='DL_M')
        if imgM is None:
            imgM = mpl_fig_to_png_bytes(mpl_plot_line(dl_res.x, dl_res.M, "DL Bending Moment", "M (kN·m)", y_flip=True))

        figV = plot_line_plotly(dl_res.x, dl_res.V, "DL Shear Force", "V (kN)", vlines=_interior_support_x())
        imgV = _fig_png_cached(figV, key='DL_V')
        if imgV is None:
            imgV = mpl_fig_to_png_bytes(mpl_plot_line(dl_res.x, dl_res.V, "DL Shear Force", "V (kN)"))

        figD = plot_line_plotly(dl_res.x, dl_res.v, "DL Deflection", "Δ (m)", vlines=_interior_support_x())
        imgD = _fig_png_cached(figD, key='DL_D')
        if imgD is None:
            imgD = mpl_fig_to_png_bytes(mpl_plot_line(dl_res.x, dl_res.v, "DL Deflection", "Δ (m)"))


        story.append(Image(io.BytesIO(imgM), width=180*mm, height=70*mm))
        story.append(Spacer(1, 3*mm))
        story.append(Image(io.BytesIO(imgV), width=180*mm, height=70*mm))
        story.append(Spacer(1, 3*mm))
        story.append(Image(io.BytesIO(imgD), width=180*mm, height=70*mm))
        story.append(Spacer(1, 4*mm))

        r_data = [["Support x (m)", "R_DL (kN, up +)"]]
        for sx in sorted(dl_res.reactions.keys()):
            r_data.append([f"{sx:.3f}", f"{dl_res.reactions[sx]:.3f}"])
        story.append(make_table(r_data, col_widths=[45*mm, 55*mm]))
        story.append(Spacer(1, 4*mm))

        drows = max_abs_deflection_per_span(model, dl_res.x, dl_res.v)
        dtab = [["Span", "Max |Δ| (m)", "x at max (m)", "Δ at max (m)"]]
        for r in drows:
            dtab.append([str(r["span"]), f'{r["max_abs_v"]:.6e}', f'{r["x_at"]:.3f}', f'{r["v_at"]:.6e}'])
        story.append(Paragraph("<b>Deflection check (DL)</b>", styles["Heading3"]))
        story.append(make_table(dtab, col_widths=[20*mm, 45*mm, 40*mm, 55*mm]))

        story.append(PageBreak())

    if ll_env is not None:
        story.append(Paragraph("<b>Live Load (LL) Envelope (IM applied)</b>", styles["Heading2"]))
        figM = plot_envelope_plotly(ll_env.x, ll_env.Mmax, ll_env.Mmin, "LL Moment Envelope", "M (kN·m)", y_flip=True)
        imgM = _fig_png_cached(figM, key='DL_M')
        if imgM is None:
            imgM = mpl_fig_to_png_bytes(mpl_plot_envelope(ll_env.x, ll_env.Mmax, ll_env.Mmin, "LL Moment Envelope", "M (kN·m)", y_flip=True))

        figV = plot_envelope_plotly(ll_env.x, ll_env.Vmax, ll_env.Vmin, "LL Shear Envelope", "V (kN)", vlines=_interior_support_x())
        imgV = _fig_png_cached(figV, key='DL_V')
        if imgV is None:
            imgV = mpl_fig_to_png_bytes(mpl_plot_envelope(ll_env.x, ll_env.Vmax, ll_env.Vmin, "LL Shear Envelope", "V (kN)"))

        figD = plot_envelope_plotly(ll_env.x, ll_env.vmax, ll_env.vmin, "Live Load - Deflection Envelope (Δ)", "Δ (m)", vlines=_interior_support_x())
        imgD = _fig_png_cached(figD, key='DL_D')
        if imgD is None:
            imgD = mpl_fig_to_png_bytes(mpl_plot_envelope(ll_env.x, ll_env.vmax, ll_env.vmin, "Live Load - Deflection Envelope (Δ)", "Δ (m)"))


        story.append(Image(io.BytesIO(imgM), width=170*mm, height=62*mm))
        story.append(Spacer(1, 3*mm))
        story.append(Image(io.BytesIO(imgV), width=170*mm, height=62*mm))
        story.append(Spacer(1, 3*mm))
        story.append(Image(io.BytesIO(imgD), width=170*mm, height=62*mm))
        story.append(Spacer(1, 4*mm))

        rr = [["Support x (m)", "Rmax (kN)", "Xref_Rmax (m)", "Rmin (kN)", "Xref_Rmin (m)"]]
        for sx in sorted(ll_env.Rmax.keys()):
            rr.append([f"{sx:.3f}", f"{ll_env.Rmax[sx]:.3f}", f"{ll_env.XRmax[sx]:.3f}",
                       f"{ll_env.Rmin[sx]:.3f}", f"{ll_env.XRmin[sx]:.3f}"])
        story.append(make_table(rr, col_widths=[30*mm, 30*mm, 30*mm, 30*mm, 30*mm]))
        story.append(Spacer(1, 4*mm))

        story.append(Paragraph("<b>Deflection check (LL envelope, IM applied)</b>", styles["Heading3"]))
        dtab = [["Span", "Max |Δ| (m)", "x at max (m)", "Δ at max (m)", "Xref causing max (m)"]]
        for si, (xa, xb) in enumerate(span_boundaries(model), start=1):
            mask = (ll_env.x >= xa - 1e-12) & (ll_env.x <= xb + 1e-12)
            if not np.any(mask):
                dtab.append([str(si), "-", "-", "-", "-"])
                continue
            xv = ll_env.x[mask]
            vvmax = ll_env.vmax[mask]
            vvmin = ll_env.vmin[mask]
            vabs = np.maximum(np.abs(vvmax), np.abs(vvmin))
            j = int(np.argmax(vabs))
            x_at = float(xv[j])
            if np.abs(vvmax[j]) >= np.abs(vvmin[j]):
                v_at = float(vvmax[j]); Xcrit = float(ll_env.X_vmax[mask][j])
            else:
                v_at = float(vvmin[j]); Xcrit = float(ll_env.X_vmin[mask][j])
            dtab.append([str(si), f"{float(vabs[j]):.6e}", f"{x_at:.3f}", f"{v_at:.6e}", f"{Xcrit:.3f}"])
        story.append(make_table(dtab, col_widths=[18*mm, 40*mm, 30*mm, 45*mm, 35*mm]))

        story.append(PageBreak())

    # Combination (NO deflection)
    if (dl_res is not None) and (ll_env is not None):
        story.append(Paragraph("<b>Design Combination (Envelope-based, ULS)</b>", styles["Heading2"]))

        x = dl_res.x
        Mdl, Vdl = dl_res.M, dl_res.V
        MLLmax = np.interp(x, ll_env.x, ll_env.Mmax)
        MLLmin = np.interp(x, ll_env.x, ll_env.Mmin)
        VLLmax = np.interp(x, ll_env.x, ll_env.Vmax)
        VLLmin = np.interp(x, ll_env.x, ll_env.Vmin)

        Mu_max = gamma_DL*Mdl + gamma_LL*MLLmax
        Mu_min = gamma_DL*Mdl + gamma_LL*MLLmin
        Vu_max = gamma_DL*Vdl + gamma_LL*VLLmax
        Vu_min = gamma_DL*Vdl + gamma_LL*VLLmin

        figMu = plot_envelope_plotly(x, Mu_max, Mu_min, "Design Moment Envelope (ULS)", "Mu (kN·m)", y_flip=True)
        figVu = plot_envelope_plotly(x, Vu_max, Vu_min, "Design Shear Envelope (ULS)", "Vu (kN)")
        imgMu = _fig_png_cached(figMu, key="uls_mu") or mpl_fig_to_png_bytes(mpl_plot_envelope(x, Mu_max, Mu_min, "Design Moment Envelope (ULS)", "Mu (kN·m)", y_flip=True))
        imgVu = _fig_png_cached(figVu, key="uls_vu") or mpl_fig_to_png_bytes(mpl_plot_envelope(x, Vu_max, Vu_min, "Design Shear Envelope (ULS)", "Vu (kN)"))

        story.append(Image(io.BytesIO(imgMu), width=170*mm, height=62*mm))
        story.append(Spacer(1, 3*mm))
        story.append(Image(io.BytesIO(imgVu), width=170*mm, height=62*mm))
        story.append(Spacer(1, 4*mm))

        Ru_data = [["Support x (m)", "Ru_max (kN, up +)", "Ru_min (kN, up +)"]]
        for sx, Rdl in sorted(dl_res.reactions.items(), key=lambda t: t[0]):
            Ru_max = gamma_DL*Rdl + gamma_LL*ll_env.Rmax.get(sx, 0.0)
            Ru_min = gamma_DL*Rdl + gamma_LL*ll_env.Rmin.get(sx, 0.0)
            Ru_data.append([f"{sx:.3f}", f"{Ru_max:.3f}", f"{Ru_min:.3f}"])
        story.append(make_table(Ru_data, col_widths=[40*mm, 55*mm, 55*mm]))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    buffer.seek(0)
    return buffer.getvalue()



def add_section_separator(title: str, icon: str = "📊"):
    """Add a professional section separator."""
    st.markdown(f"""
        <div style='margin: 2rem 0 1rem 0; padding: 0.8rem; 
                    background: linear-gradient(90deg, rgba(52,152,219,0.1) 0%, rgba(46,204,113,0.1) 100%);
                    border-left: 5px solid #3498db; border-radius: 5px;'>
            <h3 style='margin: 0; color: #2c3e50;'>{icon} {title}</h3>
        </div>
    """, unsafe_allow_html=True)



def display_result_metrics(res: AnalysisResults, title: str = "Analysis Results"):
    """Display key metrics in a professional card layout."""
    st.markdown(f"#### 📊 {title} - Key Values")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Moment metrics
    M_max_pos = float(np.max(res.M[res.M > 0])) if np.any(res.M > 0) else 0.0
    M_max_neg = float(np.min(res.M[res.M < 0])) if np.any(res.M < 0) else 0.0
    M_max_abs = float(np.max(np.abs(res.M)))
    
    with col1:
        st.metric(
            label="Max Positive Moment (Sagging)",
            value=f"{M_max_pos:.2f} kN·m",
            help="Maximum positive moment (tension on bottom)"
        )
    
    with col2:
        st.metric(
            label="Max Negative Moment (Hogging)",
            value=f"{M_max_neg:.2f} kN·m",
            help="Maximum negative moment (tension on top)"
        )
    
    with col3:
        st.metric(
            label="Max Absolute Shear",
            value=f"{float(np.max(np.abs(res.V))):.2f} kN",
            help="Maximum shear force magnitude"
        )
    
    with col4:
        # Downward deflection (negative values in upward+ convention)
        delta_down = float(np.min(res.v))
        st.metric(
            label="Max Downward Δ",
            value=f"{abs(delta_down):.4f} m",
            delta=f"{delta_down*1000:.2f} mm",
            delta_color="inverse",
            help="Maximum downward deflection"
        )

def display_envelope_metrics(env: EnvelopeResults, title: str = "Envelope Results"):
    """Display envelope key metrics."""
    st.markdown(f"#### 📊 {title} - Key Values")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Max Positive Moment",
            value=f"{float(np.max(env.Mmax)):.2f} kN·m",
            help="Maximum positive moment from envelope"
        )
    
    with col2:
        st.metric(
            label="Max Negative Moment", 
            value=f"{float(np.min(env.Mmin)):.2f} kN·m",
            help="Maximum negative moment from envelope"
        )
    
    with col3:
        V_max_abs = max(float(np.max(np.abs(env.Vmax))), float(np.max(np.abs(env.Vmin))))
        st.metric(
            label="Max Absolute Shear",
            value=f"{V_max_abs:.2f} kN",
            help="Maximum shear force magnitude"
        )
    
    with col4:
        delta_down = float(np.min(env.vmin))
        st.metric(
            label="Max Downward Δ",
            value=f"{abs(delta_down):.4f} m",
            delta=f"{delta_down*1000:.2f} mm",
            delta_color="inverse",
            help="Maximum downward deflection"
        )


# =============================
# Streamlit UI (English)
# =============================

st.set_page_config(page_title="Continuous Beam — DL / LL / Combo / Deflection / Export", layout="wide")

# =============================
# Professional UI Styling
# =============================

st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 95%;
    }
    
    /* Headers and titles */
    h1 {
        color: #2c3e50 !important;
        font-family: 'Arial Black', sans-serif !important;
        border-bottom: 4px solid #3498db;
        padding-bottom: 0.5rem;
        margin-bottom: 1.5rem;
    }
    
    h2 {
        color: #34495e !important;
        font-family: 'Arial', sans-serif !important;
        margin-top: 2rem;
        padding-left: 10px;
        border-left: 5px solid #e74c3c;
    }
    
    h3 {
        color: #2c3e50 !important;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ecf0f1 0%, #ffffff 100%);
    }
    
    [data-testid="stSidebar"] h2 {
        color: #2c3e50 !important;
        border-left: 5px solid #27ae60;
    }
    
    /* Input fields */
    .stNumberInput > div > div > input {
        background-color: #ffffff;
        border: 2px solid #bdc3c7;
        border-radius: 5px;
        font-size: 14px;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #3498db;
        box-shadow: 0 0 0 0.2rem rgba(52, 152, 219, 0.25);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 16px;
        transition: all 0.3s;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: white;
        border-radius: 8px;
        padding: 0.8rem 1.5rem;
        font-weight: 600;
        border: 2px solid transparent;
        transition: all 0.3s;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #e8f4f8;
        border-color: #3498db;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3498db 0%, #2ecc71 100%);
        color: white !important;
        border-color: transparent;
    }
    
    /* Metrics and info boxes */
    .stMetric {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3498db;
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background-color: #ecf0f1;
        border-radius: 5px;
        font-weight: 600;
        border-left: 4px solid #e67e22;
    }
    
    /* Info/Warning/Success boxes */
    .stAlert {
        border-radius: 8px;
        border-left-width: 5px;
    }
    
    /* Tables */
    table {
        border-collapse: collapse;
        width: 100%;
        background: white;
    }
    
    thead tr {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    thead th {
        padding: 12px;
        font-weight: 600;
    }
    
    tbody tr:nth-child(even) {
        background-color: #f8f9fa;
    }
    
    tbody td {
        padding: 10px;
        border-bottom: 1px solid #dee2e6;
    }
    
    /* Plotly charts */
    .js-plotly-plot {
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Professional title with gradient and icon
st.markdown("""
    <div style='text-align: center; padding: 1.5rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                border-radius: 10px; margin-bottom: 2rem; box-shadow: 0 4px 12px rgba(0,0,0,0.15);'>
        <h1 style='color: white; margin: 0; font-size: 2.5rem; font-weight: 700;'>
            🏗️ Multi-Span Continuous Beam Analysis
        </h1>
        <p style='color: rgba(255,255,255,0.95); font-size: 1.1rem; margin-top: 0.5rem; margin-bottom: 0;'>
            Professional Structural Analysis Tool | Dead Load • Live Load • Moving Train • Impact Factor • ULS Combinations
        </p>
    </div>
""", unsafe_allow_html=True)

# Direct access enabled
allow_run = True

# Session state defaults
st.session_state.setdefault("dl_case", None)
st.session_state.setdefault("dl_res", None)
st.session_state.setdefault("train", None)
st.session_state.setdefault("ll_env", None)
st.session_state.setdefault("impact_factor", 0.25)
st.session_state.setdefault("comb_factors", (1.25, 1.70))
st.session_state.setdefault("arrow_scale", 1.0)
st.session_state.setdefault("x_pick", None)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1) Beam",
    "2) Dead Load (DL)",
    "3) Live Load (LL Train)",
    "4) Load Combination (ULS)",
    "5) Export (Excel & PDF)"
])

# -----------------------------
# Tab 1: Beam
# -----------------------------
with tab1:
    st.subheader("Beam geometry, material and section properties")
    nsp = st.number_input("Number of spans", min_value=1, max_value=10, value=3, step=1)

    cols = st.columns(min(5, int(nsp)))
    span_lengths = []
    for i in range(int(nsp)):
        c = cols[i % len(cols)]
        span_lengths.append(c.number_input(f"Span L{i+1} (m)", min_value=0.5, value=10.0, step=0.5))

    st.markdown("**Flexural stiffness input**")
    c1, c2, c3 = st.columns([1.1, 1.1, 1.2])

    E_unit = c1.selectbox("E units", ["GPa", "MPa"], index=0)
    E_val  = c2.number_input(f"Elastic modulus E ({E_unit})", min_value=1.0, value=200.0 if E_unit == "GPa" else 200000.0, step=1.0)

    I_unit = c1.selectbox("I units", ["m^4", "mm^4"], index=0)
    I_val  = c2.number_input(f"Second moment of area I ({I_unit})", min_value=1e-12, value=0.05 if I_unit == "m^4" else 5e10, step=0.01 if I_unit == "m^4" else 1e9, format="%.6g")

    # Convert to EI in kN*m^2
    if E_unit == "GPa":
        E_Pa = float(E_val) * 1e9
    else:
        E_Pa = float(E_val) * 1e6

    if I_unit == "m^4":
        I_m4 = float(I_val)
    else:
        I_m4 = float(I_val) * 1e-12

    EI = (E_Pa * I_m4) / 1000.0  # N*m^2 -> kN*m^2

    n_el = st.slider("Elements per span (mesh density)", min_value=5, max_value=80, value=20, step=5)

    model = BeamModel(span_lengths=span_lengths, EI=float(EI), n_el_per_span=int(n_el))
    model.supports = default_supports_for_spans(model)

    st.info(f"Total length = {model.total_length():.3f} m | Simple supports at all span boundaries | EI = {model.EI:.3e} kN·m²")
    arrow_scale = st.slider("Arrow size (display)", min_value=0.5, max_value=2.5,
                           value=float(st.session_state.arrow_scale), step=0.1, key="arrow_scale_slider")
    st.session_state.arrow_scale = float(arrow_scale)
    st.plotly_chart(
    plot_beam_sketch_plotly(
        model,
        dl=None,                 # show bare beam only on Tab 1
        reactions=None,
        arrow_scale=float(st.session_state.arrow_scale)
    ),
    use_container_width=True,
    key="beam_sketch_tab1"
)


# -----------------------------
# Tab 2: Dead Load
# -----------------------------
with tab2:
    st.subheader("Dead Load (DL): Uniform UDL per span + optional point loads")
    st.caption("Inputs are DOWNWARD positive. Reactions are reported UPWARD positive. Deflection v is UPWARD positive.")

    udl_per_span = []
    cols = st.columns(min(5, int(nsp)))
    for i in range(int(nsp)):
        c = cols[i % len(cols)]
        udl_per_span.append(c.number_input(f"w_DL on span {i+1} (kN/m, down +)", value=20.0, step=1.0))

    st.write("Optional point DLs")
    n_pl = st.number_input("Number of DL point loads", min_value=0, max_value=50, value=0, step=1)
    point_loads = []
    for i in range(int(n_pl)):
        c1, c2 = st.columns(2)
        P = c1.number_input(f"P_DL[{i+1}] (kN, down +)", value=100.0, step=10.0)
        x = c2.number_input(f"x_DL[{i+1}] (m from beam start)", value=min(1.0 + i, model.total_length()), step=0.5)
        point_loads.append(PointLoad(P=float(P), x=float(x)))

    dl_case = DeadLoadCase(udl_per_span=[float(w) for w in udl_per_span], point_loads=point_loads)
    st.session_state.dl_case = dl_case

    st.plotly_chart(plot_beam_sketch_plotly(model, dl_case, reactions=(st.session_state.dl_res.reactions if st.session_state.dl_res else None), arrow_scale=float(st.session_state.arrow_scale)), use_container_width=True, key="beam_sketch_tab2")

    if st.button("Run DL analysis", type="primary", disabled=not allow_run):
        q_seg, p_loads_up = build_dead_load_vectors(model, dl_case)
        st.session_state.dl_res = analyze_case(model, q_seg, p_loads_up)
        st.rerun()

    if st.session_state.dl_res is not None:
        res: AnalysisResults = st.session_state.dl_res

        # x-location marker (manual)
        if st.session_state["x_pick"] is None:
            st.session_state["x_pick"] = 0.5 * model.total_length()

        st.markdown("**x-location selection (DL plots)**")
        mode_x_dl = st.radio("x-location input (DL)", ["Manual", "Slider"], horizontal=True, key="x_mode_dl")
        if mode_x_dl == "Manual":
            x_pick_dl = st.number_input(
                "x location (m) for marker",
                min_value=0.0, max_value=float(model.total_length()),
                value=float(st.session_state["x_pick"]),
                step=0.1,
                key="x_pick_dl_manual"
            )
        else:
            x_pick_dl = st.slider(
                "x location (m) for marker",
                min_value=0.0, max_value=float(model.total_length()),
                value=float(st.session_state["x_pick"]),
                step=float(max(0.01, model.total_length()/200)),
                key="x_pick_dl_slider"
            )
        st.session_state["x_pick"] = float(x_pick_dl)

        c1, c2 = st.columns(2)
        figM = plot_line_plotly(res.x, res.M, "DL Bending Moment", "M (kN·m)", y_flip=True)
        figV = plot_line_plotly(res.x, res.V, "DL Shear Force", "V (kN)")
        c1.plotly_chart(add_x_marker(figM, float(x_pick_dl)), use_container_width=True, key="dl_M")
        c2.plotly_chart(add_x_marker(figV, float(x_pick_dl)), use_container_width=True, key="dl_V")

        figD = plot_line_plotly(res.x, res.v, "DL Deflection", "Δ (m)")
        st.plotly_chart(add_x_marker(figD, float(x_pick_dl)), use_container_width=True, key="dl_defl")

        st.write("DL support reactions (upward +, kN)")
        st.json(res.reactions)

        st.subheader("Deflection check (DL): maximum |v| per span")
        dl_defl = max_abs_deflection_per_span(model, res.x, res.v)
        st.table([{
            "Span": r["span"],
            "Max |Δ| (m)": f'{r["max_abs_v"]:.6e}' if r["max_abs_v"] is not None else None,
            "x at max (m)": f'{r["x_at"]:.3f}' if r["x_at"] is not None else None,
            "Δ at max (m)": f'{r["v_at"]:.6e}' if r["v_at"] is not None else None,
        } for r in dl_defl])

# -----------------------------
# Tab 3: Live Load
# -----------------------------
with tab3:
    st.subheader("Live Load (LL): Moving train (axles + UDL segments) + impact factor (IM)")
    train_name = st.text_input("Train name", value="Custom Train")

    st.write("Axles (P downward +, x_rel relative to train reference; + leading, - trailing)")
    n_ax = st.number_input("Number of axles", min_value=0, max_value=50, value=2, step=1)
    axles = []
    for i in range(int(n_ax)):
        c1, c2 = st.columns(2)
        P = c1.number_input(f"P_axle[{i+1}] (kN, down +)", value=200.0, step=10.0)
        xr = c2.number_input(f"x_rel_axle[{i+1}] (m)", value=float(i*4.0), step=0.5)
        axles.append(AxleLoad(P=float(P), x_rel=float(xr)))

    st.write("UDL segments (w downward +, start x_rel, length)")
    n_udl = st.number_input("Number of UDL segments", min_value=0, max_value=20, value=1, step=1)
    udls = []
    for i in range(int(n_udl)):
        c1, c2, c3 = st.columns(3)
        w_udl = c1.number_input(f"w_udl[{i+1}] (kN/m, down +)", value=10.0, step=1.0)
        xs = c2.number_input(f"x_start_rel_udl[{i+1}] (m)", value=-6.0 if i == 0 else 0.0, step=0.5)
        Lw = c3.number_input(f"length_udl[{i+1}] (m)", value=6.0, step=0.5, min_value=0.0)
        udls.append(UDLLoad(w=float(w_udl), x_start_rel=float(xs), length=float(Lw)))

    train = TrainLoad(name=train_name, axles=axles, udls=udls)
    st.session_state.train = train

    st.plotly_chart(plot_train_preview_plotly(train, arrow_scale=float(st.session_state.arrow_scale)), use_container_width=True, key="train_preview")

    st.write("Train movement settings")
    L_total = model.total_length()

    auto_range = st.checkbox(
        "Auto-set Xref range to cover the full beam",
        value=True,
        help="Automatically computes Xref min/max so the moving train fully sweeps across the beam length."
    )

    if auto_range and st.session_state.train is not None:
        # Compute train extents in local coordinates (relative to Xref)
        min_rel = +1e30
        max_rel = -1e30

        # Axles
        for ax in st.session_state.train.axles:
            min_rel = min(min_rel, float(ax.x_rel))
            max_rel = max(max_rel, float(ax.x_rel))

        # UDL segments
        for u in st.session_state.train.udls:
            xs = float(u.x_start_rel)
            xe = xs + float(u.length)
            min_rel = min(min_rel, xs)
            max_rel = max(max_rel, xe)

        # Scan Xref so that the whole train passes from "just entering" to "just leaving"
        X_min = -max_rel
        X_max = L_total - min_rel

        st.caption(
            f"Auto Xref range: [{X_min:.3f}, {X_max:.3f}]  "
            f"(train span in local coords: [{min_rel:.3f}, {max_rel:.3f}] m)"
        )
    else:
        X_min = st.number_input("Xref min (m)", value=-20.0, step=1.0)
        X_max = st.number_input("Xref max (m)", value=L_total + 20.0, step=1.0)

    dX = st.number_input("Step dX (m)", value=0.25, step=0.05, min_value=0.01)

    IM = st.number_input(
        "Impact factor IM (e.g., 0.25 means +25%)",
        value=float(st.session_state.impact_factor),
        step=0.05,
        min_value=0.0
    )
    st.session_state.impact_factor = float(IM)
    if st.button("Run LL envelope (IM applied)", type="primary", disabled=not allow_run):
        st.session_state.ll_env = analyze_live_load_envelope(model, train, float(X_min), float(X_max), float(dX), float(IM))

    if st.session_state.ll_env is not None:
        env: EnvelopeResults = st.session_state.ll_env

        # x-location manual input (exact marker)
        if st.session_state["x_pick"] is None:
            st.session_state["x_pick"] = 0.5 * L_total

        st.markdown("**x-location selection**")
        mode_x = st.radio("x-location input", ["Manual", "Slider"], horizontal=True, key="x_mode_ll")
        if mode_x == "Manual":
            x_pick = st.number_input("x location (m)", min_value=0.0, max_value=float(L_total),
                                     value=float(st.session_state["x_pick"]), step=0.1, key="x_pick_ll_manual")
        else:
            x_pick = st.slider("x location (m)", min_value=0.0, max_value=float(L_total),
                               value=float(st.session_state["x_pick"]), step=float(max(0.01, L_total/200)),
                               key="x_pick_ll_slider")
        st.session_state["x_pick"] = float(x_pick)

        # nearest grid index for critical Xref (because Xref arrays are discrete)
        i_near = int(np.argmin(np.abs(env.x - float(x_pick))))
        x_near = float(env.x[i_near])

        c1, c2 = st.columns(2)
        figM = plot_envelope_plotly(env.x, env.Mmax, env.Mmin, "LL Moment Envelope (IM applied)", "M (kN·m)", y_flip=True)
        figV = plot_envelope_plotly(env.x, env.Vmax, env.Vmin, "LL Shear Envelope (IM applied)", "V (kN)")
        c1.plotly_chart(add_x_marker(figM, float(x_pick)), use_container_width=True, key="ll_env_M")
        c2.plotly_chart(add_x_marker(figV, float(x_pick)), use_container_width=True, key="ll_env_V")
        figD = plot_envelope_plotly(env.x, env.vmax, env.vmin, "Live Load - Deflection Envelope (Δ) (IM applied)", "Δ (m)")
        st.plotly_chart(add_x_marker(figD, float(x_pick)), use_container_width=True, key="ll_env_defl")

        st.write("LL reaction envelope (upward +, kN)")
        st.json({"Rmax": env.Rmax, "XRmax": env.XRmax, "Rmin": env.Rmin, "XRmin": env.XRmin})

        st.subheader("Deflection check (LL envelope, IM applied): maximum |Δ| per span")
        rows = []
        for si, (xa, xb) in enumerate(span_boundaries(model), start=1):
            mask = (env.x >= xa - 1e-12) & (env.x <= xb + 1e-12)
            if not np.any(mask):
                rows.append({"Span": si, "Max |Δ| (m)": None, "x at max (m)": None, "Δ at max (m)": None, "Xref causing max (m)": None})
                continue
            xv = env.x[mask]
            vvmax = env.vmax[mask]
            vvmin = env.vmin[mask]
            vabs = np.maximum(np.abs(vvmax), np.abs(vvmin))
            j = int(np.argmax(vabs))
            x_at = float(xv[j])
            if np.abs(vvmax[j]) >= np.abs(vvmin[j]):
                v_at = float(vvmax[j]); Xcrit = float(env.X_vmax[mask][j])
            else:
                v_at = float(vvmin[j]); Xcrit = float(env.X_vmin[mask][j])

            rows.append({
                "Span": si,
                "Max |Δ| (m)": f"{float(vabs[j]):.6e}",
                "x at max (m)": f"{x_at:.3f}",
                "Δ at max (m)": f"{v_at:.6e}",
                "Xref causing max (m)": f"{Xcrit:.3f}",
            })
        st.table(rows)

        st.markdown("---")
        st.subheader("Critical train position at the selected x-location")
        st.caption("Marker is at your exact x-location. Critical Xref is evaluated at the nearest envelope grid point (shown below).")

        metric_group = st.selectbox("Metric group", ["Moment (M)", "Shear (V)", "Deflection (Δ)"], key="metric_group_ll")
        if metric_group == "Moment (M)":
            metric_label = st.radio("Metric", ["Mmax (sagging +)", "Mmin (hogging -)"], horizontal=True, key="metric_m_ll")
            metric = "Mmax" if metric_label.startswith("Mmax") else "Mmin"
        elif metric_group == "Shear (V)":
            metric_label = st.radio("Metric", ["Vmax", "Vmin"], horizontal=True, key="metric_v_ll")
            metric = "Vmax" if metric_label == "Vmax" else "Vmin"
        else:
            metric_label = st.radio("Metric", ["Δmax", "Δmin"], horizontal=True, key="metric_d_ll")
            metric = "dmax" if metric_label == "Δmax" else "dmin"

        # envelope value at exact x_pick (interpolated)
        Mmax_x = float(np.interp(float(x_pick), env.x, env.Mmax))
        Mmin_x = float(np.interp(float(x_pick), env.x, env.Mmin))
        Vmax_x = float(np.interp(float(x_pick), env.x, env.Vmax))
        Vmin_x = float(np.interp(float(x_pick), env.x, env.Vmin))
        vmax_x = float(np.interp(float(x_pick), env.x, env.vmax))
        vmin_x = float(np.interp(float(x_pick), env.x, env.vmin))

        if metric == "Mmax":
            Xcrit = float(env.X_Mmax[i_near]); val = Mmax_x
        elif metric == "Mmin":
            Xcrit = float(env.X_Mmin[i_near]); val = Mmin_x
        elif metric == "Vmax":
            Xcrit = float(env.X_Vmax[i_near]); val = Vmax_x
        elif metric == "Vmin":
            Xcrit = float(env.X_Vmin[i_near]); val = Vmin_x
        elif metric == "dmax":
            Xcrit = float(env.X_vmax[i_near]); val = vmax_x
        else:  # dmin
            Xcrit = float(env.X_vmin[i_near]); val = vmin_x


        st.write(f"Selected x-location = **{float(x_pick):.3f} m** | Nearest envelope grid x = **{x_near:.3f} m**")
        st.write(f"Interpolated value at x-location for **{metric_label}** = **{val:.4g}**")

        if np.isnan(Xcrit):
            st.warning("No recorded critical train position for this location (train may not be effective within your movement range).")
        else:
            st.write(f"Critical train reference position **Xref = {Xcrit:.3f} m** (based on nearest grid point)")

            q_seg, p_loads = train_to_loads_at_position(train, Xcrit, L_total, float(IM))
            crit_res = analyze_case(model, q_seg, p_loads)

            st.plotly_chart(plot_train_on_beam_plotly(model, train, Xcrit, float(IM), reactions=crit_res.reactions, arrow_scale=float(st.session_state.arrow_scale)), use_container_width=True, key=f"train_on_beam_{metric}")

            c1, c2 = st.columns(2)
            figCM = plot_line_plotly(crit_res.x, crit_res.M, f"LL Critical Case ({metric_label}) — M(x)", "M (kN·m)", y_flip=True)
            figCV = plot_line_plotly(crit_res.x, crit_res.V, f"LL Critical Case ({metric_label}) — V(x)", "V (kN)")
            c1.plotly_chart(add_x_marker(figCM, float(x_pick)), use_container_width=True, key=f"ll_crit_M_{metric}")
            c2.plotly_chart(add_x_marker(figCV, float(x_pick)), use_container_width=True, key=f"ll_crit_V_{metric}")

            figCD = plot_line_plotly(crit_res.x, crit_res.v, f"LL Critical Case ({metric_label}) — Δ(x)", "Δ (m)")
            st.plotly_chart(add_x_marker(figCD, float(x_pick)), use_container_width=True, key=f"ll_crit_defl_{metric}")

            st.write("Support reactions for this critical case (upward +, kN)")
            st.json(crit_res.reactions)

# -----------------------------
# Tab 4: Combination (ULS, no deflection)
# -----------------------------
with tab4:
    st.subheader("ULS load combination (envelope-based): γDL·DL + γLL·LL")
    if st.session_state.dl_res is None:
        st.warning("Run DL analysis in tab 2 first.")
    if st.session_state.ll_env is None:
        st.warning("Run LL envelope in tab 3 first.")

    gamma_DL = st.number_input("γDL", value=float(st.session_state.comb_factors[0]), step=0.05, min_value=0.0, key="gamma_dl")
    gamma_LL = st.number_input("γLL", value=float(st.session_state.comb_factors[1]), step=0.05, min_value=0.0, key="gamma_ll")
    st.session_state.comb_factors = (float(gamma_DL), float(gamma_LL))

    if (st.session_state.dl_res is not None) and (st.session_state.ll_env is not None):
        dlr: AnalysisResults = st.session_state.dl_res
        env: EnvelopeResults = st.session_state.ll_env
        x = dlr.x

        Mdl, Vdl = dlr.M, dlr.V
        MLLmax = np.interp(x, env.x, env.Mmax)
        MLLmin = np.interp(x, env.x, env.Mmin)
        VLLmax = np.interp(x, env.x, env.Vmax)
        VLLmin = np.interp(x, env.x, env.Vmin)

        Mu_max = gamma_DL*Mdl + gamma_LL*MLLmax
        Mu_min = gamma_DL*Mdl + gamma_LL*MLLmin
        Vu_max = gamma_DL*Vdl + gamma_LL*VLLmax
        Vu_min = gamma_DL*Vdl + gamma_LL*VLLmin

        # show marker at saved x_pick if available
        x_marker = float(st.session_state["x_pick"]) if st.session_state["x_pick"] is not None else 0.5 * model.total_length()

        c1, c2 = st.columns(2)
        figMu = plot_envelope_plotly(x, Mu_max, Mu_min, "Design Moment Envelope (ULS)", "Mu (kN·m)", y_flip=True)
        figVu = plot_envelope_plotly(x, Vu_max, Vu_min, "Design Shear Envelope (ULS)", "Vu (kN)")
        c1.plotly_chart(add_x_marker(figMu, x_marker), use_container_width=True, key="combo_M")
        c2.plotly_chart(add_x_marker(figVu, x_marker), use_container_width=True, key="combo_V")

        # Display combination metrics
        st.markdown("---")
        st.markdown("#### 📊 Design Values Summary")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Max Design Moment", f"{float(np.max(np.abs(Mu_max))):.2f} kN·m")
        with col2:
            st.metric("Min Design Moment", f"{float(np.min(Mu_min)):.2f} kN·m")
        with col3:
            st.metric("Max Design Shear", f"{max(float(np.max(np.abs(Vu_max))), float(np.max(np.abs(Vu_min)))):.2f} kN")
        with col4:
            st.metric("Load Factors", f"γDL={gamma_DL:.2f}, γLL={gamma_LL:.2f}")
        st.markdown("---")

        Ru_max, Ru_min = {}, {}
        for sx, Rdl in dlr.reactions.items():
            Ru_max[sx] = gamma_DL*Rdl + gamma_LL*env.Rmax.get(sx, 0.0)
            Ru_min[sx] = gamma_DL*Rdl + gamma_LL*env.Rmin.get(sx, 0.0)

        st.write("Design support reaction envelope (upward +, kN)")
        st.json({"Ru_max": Ru_max, "Ru_min": Ru_min})

        st.info("Deflection is NOT computed for ULS combination (as requested). Use DL and LL serviceability checks separately.")

# -----------------------------
# Tab 5: Export
# -----------------------------
with tab5:
    st.subheader("Export")
    st.write("Generate a clean PDF report and an Excel workbook (inputs + results + envelopes + deflection checks).")

    report_title = st.text_input("Report title", value="Continuous Beam Analysis Report")
    logo_file = st.file_uploader("Upload logo (PNG/JPG) — optional", type=["png", "jpg", "jpeg"])
    logo_bytes = logo_file.read() if logo_file is not None else None

    gamma_DL, gamma_LL = st.session_state.comb_factors
    IM = float(st.session_state.impact_factor)

    c1, c2 = st.columns(2)

    with c1:
        if st.button("Build PDF report", type="primary", disabled=not allow_run):
            pdf_bytes = build_pdf_bytes(
                report_title=report_title,
                logo_bytes=logo_bytes,
                model=model,
                dl_case=st.session_state.dl_case,
                dl_res=st.session_state.dl_res,
                train=st.session_state.train,
                ll_env=st.session_state.ll_env,
                impact_factor=IM,
                gamma_DL=float(gamma_DL),
                gamma_LL=float(gamma_LL),
            )
            st.download_button(
                label="Download PDF",
                data=pdf_bytes,
                file_name="beam_report.pdf",
                mime="application/pdf"
            )

    with c2:
        if st.button("Build Excel export", type="primary", disabled=not allow_run):
            xlsx_bytes = export_to_excel_bytes(
                model=model,
                dl_case=st.session_state.dl_case,
                dl_res=st.session_state.dl_res,
                train=st.session_state.train,
                ll_env=st.session_state.ll_env,
                impact_factor=IM,
                gamma_DL=float(gamma_DL),
                gamma_LL=float(gamma_LL),
            )
            st.download_button(
                label="Download Excel",
                data=xlsx_bytes,
                file_name="beam_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    st.caption("Tip: For complete exports, run DL (tab 2) and LL envelope (tab 3) first.")