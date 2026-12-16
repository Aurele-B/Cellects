#!/usr/bin/env python3
"""
This script contains functions to display images.
"""
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from matplotlib import pyplot as plt
from cellects.image.morphological_operations import get_line_points, cross_33, dilate_coord
from cellects.display.param import blue_rgb, crimson_rgb, lightgreen_rgb, yellow_rgb


def show(img, interactive: bool=True, cmap=None, axes: bool=True, show: bool=True):
    """
    Display a 2D image using Matplotlib.

    Parameters
    ----------
    img
        Image data array with shape (height, width) or (height, width,
        channels).  Must be convertible to a NumPy array.
    interactive
        If ``True``, enable Matplotlib's interactive mode (``ion``);
        otherwise disable it (``ioff``).  Default is ``True``.
    cmap
        Colormap to apply when displaying the image.  If ``None`` the
        default image colors are used.  Default is ``None``.
    axes
        When ``False``, hide axis ticks and labels.  Default is ``True``.
    show
        If ``True``, call ``fig.tight_layout()`` and display the figure
        immediately.  If ``False``, the figure can be further modified
        before being shown.  Default is ``True``.

    Returns
    -------
    fig
        The created Matplotlib ``Figure`` object.
    ax
        The ``Axes`` instance on which the image is drawn.

    Notes
    -----
    This function alters Matplotlib's global interactive state, which may
    affect subsequent plotting commands.  Use ``interactive=False`` when
    creating figures programmatically to avoid unintended side effects.
    """
    sizes = 10 * img.shape[0] / img.shape[1],  10
    if interactive:
        plt.ion()
    else:
        plt.ioff()
    fig = plt.figure(figsize=(sizes[1], sizes[0]))
    ax = fig.gca()
    if cmap is None:
        ax.imshow(img, interpolation="none", extent=(0, sizes[1], 0, sizes[0]))
    else:
        ax.imshow(img, cmap=cmap, interpolation="none", extent=(0, sizes[1], 0, sizes[0]))
    if not axes:
        ax.axis('off')
    if show:
        fig.tight_layout()
        fig.show()

    return fig, ax


def display_boxes(binary_image: NDArray, box_diameter: int, show: bool = True):
    """
    Display grid lines on a binary image at specified box diameter intervals.

    This function displays the given binary image with vertical and horizontal
    grid lines drawn at regular intervals defined by `box_diameter`. The function
    returns the total number of grid lines drawn.

    Parameters
    ----------
    binary_image : ndarray
        Binary image on which to draw the grid lines.
    box_diameter : int
        Diameter of each box in pixels.

    Returns
    -------
    line_nb : int
        Number of grid lines drawn, both vertical and horizontal.

    Examples
    --------
    >>> import numpy as np
    >>> binary_image = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
    >>> display_boxes(binary_image, box_diameter=25)
    """
    plt.imshow(binary_image, cmap='gray', extent=(0, binary_image.shape[1], 0, binary_image.shape[0]))
    height, width = binary_image.shape
    line_nb = 0
    for x in range(0, width + 1, box_diameter):
        line_nb += 1
        plt.axvline(x=x, color='white', linewidth=1)
    for y in range(0, height + 1, box_diameter):
        line_nb += 1
        plt.axhline(y=y, color='white', linewidth=1)

    if show:
        plt.show()

    return line_nb


def display_network_methods(network_detection: object, save_path: str=None):
    """

    Display segmentation results from a network detection object.

    Extended Description
    --------------------

    Plots the binary segmentation results for various methods stored in ``network_detection.all_results``.
    Highlights the best result based on quality metrics and allows for saving the figure to a file.

    Parameters
    ----------
    network_detection : object
        An object containing segmentation results and quality metrics.
    save_path : str, optional
        Path to save the figure. If ``None``, the plot is displayed.

    """
    row_nb = 6
    fig, axes = plt.subplots(int(np.ceil(len(network_detection.all_results) / row_nb)), row_nb, figsize=(10, 8))
    fig.suptitle(f'Segmentation result with 12 variants of Frangi and Sato filters', fontsize=16)

    # Plot all results
    for idx, result in enumerate(network_detection.all_results):
        row = idx // row_nb
        col = idx % row_nb

        ax = axes[row, col]

        # Display binary segmentation result
        ax.imshow(result['binary'], cmap='gray')

        # Create title with filter info and quality score
        title = f"{result['filter']}\ns={tuple(result['sigmas'])}"

        # Highlight the best result
        if idx == network_detection.best_idx:
            ax.set_title(title, fontsize=8, color='red', fontweight='bold')
            ax.add_patch(plt.Rectangle((0, 0), result['binary'].shape[1] - 1,
                                       result['binary'].shape[0] - 1,
                                       fill=False, edgecolor='red', linewidth=3))
        else:
            ax.set_title(title, fontsize=8)

        ax.axis('off')
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0., transparent=True, dpi=500)
        plt.close()
    else:
        plt.show()

def rgb_gradient(value:int | float, min_val: int=0, max_val: int=None):
    # Normalize the value to a range between 0 and 1
    if max_val is None:
        max_val = 3
        if value > 3:
            value = 3
    normalized = (value - min_val) / (max_val - min_val)

    # Define the colors at the endpoints of the gradient
    start_color = (0, 0, 255)   # blue
    end_color = (255, 40, 40)     #

    # # Compute the RGB values based on the normalized value
    red = start_color[0] * (1 - normalized) + end_color[0] * normalized
    green = start_color[1] * (1 - normalized) + end_color[1] * normalized
    blue = start_color[2] * (1 - normalized) + end_color[2] * normalized

    return int(red), int(green), int(blue)

def draw_graph(img: NDArray[np.uint8], vertices_coord, edges_coord=None, edges_to_vertices=None, cell_contours=None, weight: int = 5):
    v_coord = vertices_coord.copy()
    if isinstance(v_coord, pd.DataFrame):
        if 't' in v_coord.columns:
            del v_coord["t"]
        v_coord = np.array(v_coord)

    e_coord = None
    if edges_coord is not None:
        e_coord = edges_coord.copy()
        if isinstance(e_coord, pd.DataFrame):
            if 't' in e_coord.columns:
                del e_coord["t"]
            e_coord = np.array(e_coord)
    if edges_to_vertices is not None:
        e2v = edges_to_vertices.copy()
        if isinstance(e2v, pd.DataFrame):
            if 't' in e2v.columns:
                del e2v["t"]
            e2v = np.array(e2v)

    if cell_contours is not None:
        # i) Draw the cell contour on the graph:
        graph = np.full((img.shape[0], img.shape[1], 3), 255, dtype=np.uint8)
        graph[cell_contours > 0] = 200
    else:
        graph = img.copy()

    if e2v is not None:
        edge_names = np.unique(e2v[:, 0])
        min_weight, max_weight = e2v[:, weight].min(), e2v[:, weight].max()

        if e_coord is not None:
            for edge_id in edge_names:
                edge_i_coord = e_coord[e_coord[:, 2] == edge_id, :]
                edge = e2v[e2v[:, 0] == edge_id, :]
                if np.isnan(edge[:, weight]) or max_weight - min_weight == 0:
                    graph[edge_i_coord[:, 0], edge_i_coord[:, 1], :] = crimson_rgb
                else:
                    graph[edge_i_coord[:, 0], edge_i_coord[:, 1], :] = rgb_gradient(edge[:, weight][0], min_weight, max_weight)[::-1]

        else:
            # ii) Draw the shortest path of every edge on the graph
            for edge_id in edge_names:
                edge = e2v[e2v[:, 0] == edge_id, :]
                v1 = v_coord[v_coord[:, 2] == int(edge[0, 1]), :]
                v2 = v_coord[v_coord[:, 2] == int(edge[0, 2]), :]
                v1_coord = v1[0, 0], v1[0, 1]
                v2_coord = v2[0, 0], v2[0, 1]
                shortest_path = get_line_points(v1_coord, v2_coord)
                if np.isnan(edge[:, weight]) or max_weight - min_weight == 0:
                    graph[shortest_path[:, 0], shortest_path[:, 1], :] = crimson_rgb
                else:
                    graph[shortest_path[:, 0], shortest_path[:, 1], :] = rgb_gradient(edge[:, weight][0], min_weight)[::-1]

    # Draw a green cross on branching vertices
    branching_vertices = v_coord[:, 3] == 0
    if branching_vertices.any():
        dil_coord = dilate_coord(v_coord[branching_vertices, :2], connectivity=4, max_y=img.shape[0], max_x=img.shape[1])
        graph[dil_coord[:, 0], dil_coord[:, 1], :] = lightgreen_rgb  # 255, 165, 0

    # Draw a red cross on food vertices
    origin_vertices = v_coord[:, 4] == 1
    if origin_vertices.any():
        dil_coord = dilate_coord(v_coord[origin_vertices, :2], connectivity=4, max_y=img.shape[0], max_x=img.shape[1])
        graph[dil_coord[:, 0], dil_coord[:, 1], :] = yellow_rgb

    # Draw a white cross on pseudopod vertices
    pseudopod_vertices = v_coord[:, 4] == 2
    if pseudopod_vertices.any():
        dil_coord = dilate_coord(v_coord[pseudopod_vertices, :2], connectivity=4, max_y=img.shape[0], max_x=img.shape[1])
        graph[dil_coord[:, 0], dil_coord[:, 1], :] = 255

    # Draw a blue cross on tips
    tips = v_coord[:, 3] == 1
    if tips.any():
        dil_coord = dilate_coord(v_coord[tips, :2], connectivity=4, max_y=img.shape[0], max_x=img.shape[1])
        graph[dil_coord[:, 0], dil_coord[:, 1], :] = blue_rgb

    # Draw a black dot on all vertices
    graph[v_coord[:, 0], v_coord[:, 1], :] = 20, 20, 20

    return graph