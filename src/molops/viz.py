"""Visualization helpers for 2D/3D electrostatic potential fields and benchmarks.

Requires the optional ``viz`` dependency group: ``pip install "molops[viz]"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from molops.graph import MolecularGraph
from molops.potential import Grid3D

ATOM_COLORS: dict[str, str] = {
    "H": "#E5E7EB",
    "C": "#374151",
    "N": "#2563EB",
    "O": "#DC2626",
    "F": "#16A34A",
    "S": "#CA8A04",
    "Cl": "#15803D",
}

ATOM_SIZES: dict[str, float] = {
    "H": 90.0,
    "C": 220.0,
    "N": 200.0,
    "O": 190.0,
    "F": 170.0,
    "S": 260.0,
    "Cl": 240.0,
}


@dataclass(frozen=True)
class CameraConfig:
    """Camera orientation for 3D molecular rendering."""

    elev: float = 22.0
    azim: float = 35.0


def _import_matplotlib() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    return plt, (FuncAnimation, PillowWriter)


def save_esp_and_benchmark_figure(
    graph: MolecularGraph,
    grid: Grid3D,
    esp: NDArray[np.float64],
    t_naive: float,
    t_vec: float,
    output_path: Path,
    *,
    slice_z_idx: int | None = None,
    vmin: float = -2.0,
    vmax: float = 2.0,
) -> Path:
    """Save a clean two-panel PNG: ESP contour slice + runtime benchmark chart.

    Args:
        graph: Molecular graph with 3D ``coords`` populated.
        grid: Uniform ``Grid3D`` used to compute ``esp``.
        esp: 3D electrostatic potential array of shape ``grid.shape``.
        t_naive: Naive Python-loop runtime in seconds.
        t_vec: Vectorized SciPy/NumPy runtime in seconds.
        output_path: Destination image path.
        slice_z_idx: Index along the Z axis to slice (defaults to mid-plane).
        vmin: Lower color clamp for the ESP contour map.
        vmax: Upper color clamp for the ESP contour map.
    """
    plt, _ = _import_matplotlib()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ox, oy, oz = grid.origin
    nx, ny, nz = grid.shape
    z_idx = nz // 2 if slice_z_idx is None else slice_z_idx
    z_val = oz + z_idx * grid.spacing

    xs = ox + np.arange(nx, dtype=np.float64) * grid.spacing
    ys = oy + np.arange(ny, dtype=np.float64) * grid.spacing
    slice_2d = np.clip(esp[:, :, z_idx].T, vmin, vmax)

    fig, (ax_esp, ax_bench) = plt.subplots(
        1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    fig.patch.set_facecolor("#0F172A")

    # Left panel: 2D ESP slice + molecular skeleton overlay
    ax_esp.set_facecolor("#0F172A")
    contour = ax_esp.contourf(xs, ys, slice_2d, levels=40, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax_esp.contour(xs, ys, slice_2d, levels=12, colors="white", linewidths=0.3, alpha=0.35)

    if graph.coords is not None:
        for i in range(graph.num_atoms):
            for j in range(i + 1, graph.num_atoms):
                order = int(graph.adjacency[i, j])
                if order > 0:
                    ax_esp.plot(
                        [graph.coords[i, 0], graph.coords[j, 0]],
                        [graph.coords[i, 1], graph.coords[j, 1]],
                        color="#F8FAFC",
                        linewidth=1.6 + 0.9 * (order - 1),
                        alpha=0.9,
                        zorder=3,
                    )
        for i, el in enumerate(graph.atoms):
            ax_esp.scatter(
                graph.coords[i, 0],
                graph.coords[i, 1],
                s=ATOM_SIZES.get(el, 180.0),
                color=ATOM_COLORS.get(el, "#94A3B8"),
                edgecolors="#F8FAFC",
                linewidths=1.2,
                zorder=4,
            )
            ax_esp.text(
                graph.coords[i, 0],
                graph.coords[i, 1],
                el,
                color="#0F172A" if el == "H" else "#FFFFFF",
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                zorder=5,
            )

    cbar = fig.colorbar(contour, ax=ax_esp, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1")
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1", fontsize=8)
    cbar.set_label("ESP (arb. units)", color="#E2E8F0", fontsize=9)

    ax_esp.set_title(f"2D ESP Slice (z = {z_val:.2f} Å)", color="#F8FAFC", fontsize=11, pad=10)
    ax_esp.set_xlabel("x (Å)", color="#CBD5E1", fontsize=9)
    ax_esp.set_ylabel("y (Å)", color="#CBD5E1", fontsize=9)
    ax_esp.tick_params(colors="#CBD5E1", labelsize=8)
    ax_esp.set_aspect("equal")

    # Right panel: benchmark comparison bar chart
    speedup = t_naive / t_vec if t_vec > 0 else float("inf")
    ax_bench.set_facecolor("#1E293B")
    labels = ["Naive Python\nloop", "Vectorized\nSciPy / NumPy"]
    values_ms = [t_naive * 1000.0, t_vec * 1000.0]
    bars = ax_bench.bar(labels, values_ms, color=["#F97316", "#22C55E"], width=0.52, zorder=3)
    ax_bench.grid(axis="y", color="#334155", linestyle="--", linewidth=0.7, zorder=0)

    for bar, val in zip(bars, values_ms, strict=True):
        ax_bench.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values_ms) * 0.03,
            f"{val:.1f} ms" if val >= 10 else f"{val:.2f} ms",
            ha="center",
            va="bottom",
            color="#F8FAFC",
            fontsize=9.5,
            fontweight="bold",
        )

    ax_bench.set_ylim(0, max(values_ms) * 1.22)
    ax_bench.set_ylabel("Runtime (ms, lower is better)", color="#CBD5E1", fontsize=9)
    ax_bench.set_title(
        f"ESP Benchmark — {speedup:.1f}× Speedup", color="#38BDF8", fontsize=11, pad=10
    )
    ax_bench.tick_params(colors="#CBD5E1", labelsize=9)
    for spine in ("top", "right"):
        ax_bench.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_bench.spines[spine].set_color("#475569")

    fig.tight_layout(pad=2.0)
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_rotating_molecule_gif(
    graph: MolecularGraph,
    charges: NDArray[np.float64],
    output_path: Path,
    *,
    camera: CameraConfig = CameraConfig(),
    frames: int = 48,
    fps: int = 16,
    title: str = "molops — 3D Molecular Graph & Partial Charges",
) -> Path:
    """Render an animated 360-degree rotating 3D molecular graph as a GIF.

    Args:
        graph: Molecular graph with 3D ``coords`` populated.
        charges: Partial atomic charges of shape ``(num_atoms,)``.
        output_path: Destination GIF path.
        camera: Base camera elevation and starting azimuth.
        frames: Number of animation frames for one full rotation.
        fps: Playback frames per second.
        title: Figure title.
    """
    if graph.coords is None:
        raise ValueError("graph.coords must be set to render a 3D molecule.")

    plt, (FuncAnimation, PillowWriter) = _import_matplotlib()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    coords = graph.coords

    fig = plt.figure(figsize=(6.4, 5.2), facecolor="#0F172A")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0F172A")

    # Draw bonds
    for i in range(graph.num_atoms):
        for j in range(i + 1, graph.num_atoms):
            order = int(graph.adjacency[i, j])
            if order > 0:
                ax.plot(
                    [coords[i, 0], coords[j, 0]],
                    [coords[i, 1], coords[j, 1]],
                    [coords[i, 2], coords[j, 2]],
                    color="#E2E8F0",
                    linewidth=2.0 + 1.2 * (order - 1),
                    alpha=0.9,
                )

    # Draw atoms colored by partial charge using RdBu_r
    sizes = np.array([ATOM_SIZES.get(el, 180.0) * 1.45 for el in graph.atoms], dtype=np.float64)
    vmax = max(float(np.max(np.abs(charges))), 0.2)
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        s=sizes,
        c=charges,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        edgecolors="#F8FAFC",
        linewidths=1.2,
        depthshade=False,
    )

    for i, el in enumerate(graph.atoms):
        ax.text(
            coords[i, 0],
            coords[i, 1],
            coords[i, 2],
            el,
            color="#FFFFFF",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    cbar = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.08)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1")
    plt.setp(cbar.ax.get_yticklabels(), color="#CBD5E1", fontsize=8)
    cbar.set_label("Partial charge (e)", color="#E2E8F0", fontsize=9)

    # Clean dark styling
    max_range = float(np.max(np.ptp(coords, axis=0)) / 2.0) + 0.8
    mid = coords.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    ax.set_title(title, color="#F8FAFC", fontsize=11, pad=12)
    ax.set_xlabel("x (Å)", color="#94A3B8", fontsize=8, labelpad=4)
    ax.set_ylabel("y (Å)", color="#94A3B8", fontsize=8, labelpad=4)
    ax.set_zlabel("z (Å)", color="#94A3B8", fontsize=8, labelpad=4)
    ax.tick_params(colors="#64748B", labelsize=7)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#334155")

    def _update(frame: int) -> tuple[Any, ...]:
        ax.view_init(elev=camera.elev, azim=camera.azim + frame * (360.0 / frames))
        return (sc,)

    anim = FuncAnimation(fig, _update, frames=frames, interval=1000 // fps, blit=False)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path
