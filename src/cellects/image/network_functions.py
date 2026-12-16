#!/usr/bin/env python3
"""
Network detection and skeleton analysis for biological networks (such as Physarum polycephalum's) images.

This module provides tools for analyzing network structures in grayscale images of biological networks.
It implements vessel detection using Frangi/Sato filters, thresholding methods, and quality metrics to select optimal
network representations. Additional functionality includes pseudopod detection, skeletonization, loop removal,
edge identification, and network topology analysis through vertex/edge tracking.

Classes
-------
NetworkDetection : Detects vessels in images using multi-scale filters with parameter variations.
EdgeIdentification : Identifies edges between vertices in a skeletonized network structure.

Functions
---------
get_skeleton_and_widths: Computes medial axis skeleton and distance transforms for networks.
remove_small_loops: Eliminates small loops from skeletons while preserving topology.
get_neighbor_comparisons: Analyzes pixel connectivity patterns in skeletons.
get_vertices_and_tips_from_skeleton: Identifies junctions and endpoints in network skeletons.
merge_network_with_pseudopods: Combines detected network structures with identified pseudopods.

Notes
-----
Uses morphological operations for network refinement, including hole closing, component labeling,
and distance transform analysis. Implements both Otsu thresholding and rolling window segmentation
methods for image processing workflows.
"""
import numpy as np
from collections import defaultdict
from cellects.image.morphological_operations import *
from cellects.image.shape_descriptors import ShapeDescriptors
from cellects.image.filters import sato_filter, frangi_filter, masked_vessel_filters
from cellects.utils.utilitarian import *
from cellects.utils.formulas import *
from cellects.io.save import *
from cellects.utils.utilitarian import zoom_on_nonzero
from cellects.image.image_segmentation import rolling_window_segmentation, binary_quality_index, find_threshold_given_mask, get_otsu_threshold, otsu_thresholding
from numba.typed import Dict as TDict
from cellects.image.skeletonize import *
from collections import deque
from scipy.spatial.distance import cdist
from scipy.ndimage import distance_transform_edt
import networkx as nx


class  NetworkDetection:
    """
    NetworkDetection

    Class for detecting vessels in images using Frangi and Sato filters with various parameter sets.
    It applies different thresholding methods, calculates quality metrics, and selects the best detection method.
    """
    def __init__(self, greyscale_image: NDArray[np.uint8], possibly_filled_pixels: NDArray[np.uint8]=None, add_rolling_window: bool=False, origin_to_add: NDArray[np.uint8]=None, morphological_closing: bool=True, lighter_background: bool=None, best_result: dict=None):
        """
        Initialize the object with given parameters.

        Parameters
        ----------
        greyscale_image : NDArray[np.uint8]
            The input greyscale image.
        possibly_filled_pixels : NDArray[np.uint8], optional
            Image containing possibly filled pixels. Defaults to None.
        add_rolling_window : bool, optional
            Flag to add rolling window. Defaults to False.
        origin_to_add : NDArray[np.uint8], optional
            Origin to add. Defaults to None.
        morphological_closing : bool, optional (default=True)
            Flag indicating whether to apply morphological closing on binary images of the network.
        lighter_background : bool
            Boolean flag to indicate if the background should be considered lighter.
        best_result : dict, optional
            Best result dictionary. Defaults to None.
        """
        self.greyscale_image = greyscale_image
        self.use_possibly_filled_pixels: bool = True
        if possibly_filled_pixels is None:
            self.possibly_filled_pixels = np.ones(self.greyscale_image.shape, dtype=np.uint8)
            self.use_possibly_filled_pixels = False
        else:
            self.possibly_filled_pixels = possibly_filled_pixels
        self.is_lighter_background(lighter_background)
        self.kernel = cross_33
        self.morphological_closing = morphological_closing
        self.best_result = best_result
        self.add_rolling_window = add_rolling_window
        self.origin_to_add = origin_to_add
        self.frangi_beta = 1.
        self.frangi_gamma = 1.
        self.black_ridges = True

    def is_lighter_background(self, lighter_background: bool=None):
        if lighter_background is not None:
            self.lighter_background = lighter_background
        else:
            if self.use_possibly_filled_pixels:
                specimen = self.greyscale_image[self.possibly_filled_pixels > 0]
                background = self.greyscale_image[self.possibly_filled_pixels == 0]
                if specimen.any() and background.any():
                    self.lighter_background = specimen.mean() < background.mean()
                else:
                    self.use_possibly_filled_pixels = False
            if not self.use_possibly_filled_pixels:
                self.lighter_background = self.greyscale_image.mean() < np.median(self.greyscale_image)


    def apply_frangi_variations(self, include_images: bool=False) -> list:
        """
        Applies various Frangi filter variations with different sigma values and thresholding methods.

        This method applies the Frangi vesselness filter with multiple sets of sigma values
        to detect vessels at different scales. It applies both Otsu thresholding and rolling window
        segmentation to the filtered results and calculates binary quality indices.

        Returns
        -------
        results : list of dict
            A list containing dictionaries with the method name, binary result, quality index,
            filtered image, filter type, rolling window flag, and sigma values used.
        """
        results = []

        # Parameter variations for Frangi filter
        frangi_sigmas = {
            'micro_structures': [0.25, 0.4, 0.6, 0.9], # Extremely small structures: micro-capillaries, tiny fibers, narrow filaments
            's_fine_vessels': [0.75], # Single fine scale: thin vessels/fibers when the target width is fairly consistent
            'fine_vessels': [0.5, 1.0], # Very fine capillaries, thin fibers, narrow elongated structures
            'small_vessels': [1.0, 2.0], # Small vessels and fine tubular/linear structures
            'multi_scale_medium': [1.0, 2.0, 3.0], # General-purpose detection of small-to-medium structures
            'ultra_fine': [0.3, 0.5, 0.8], # Ultra-fine structures: tiny capillaries, microfibers, very narrow ridges
            'medium_large_structures': [2.0, 4.0, 6.0, 8.0], # Medium-to-large vessels/tubular structures; useful when fine structures are not the target
            'comprehensive': [0.5, 1.0, 2.0, 4.0], # General multi-scale coverage from fine to medium-sized structures
            'retinal_vessels': [1.0, 2.0, 4.0, 8.0], # Retinal vasculature spanning thin capillaries to larger vessels
            'microscopy': [0.5, 1.0, 1.5, 2.5], # Microscopy: fine cellular/tubular structures and small elongated objects
            'broad_spectrum': [0.5, 1.5, 3.0, 6.0, 10.0], # Very broad scale coverage for structures with highly variable widths
            'log_broad': [0.5, 1.0, 2.0, 4.0, 8.0, 16.0], # Log-spaced multi-scale detection for very wide variation in structure size
        }

        for i, (key, sigmas) in enumerate(frangi_sigmas.items()):
            # Apply Frangi filter
            frangi_result = frangi_filter(self.greyscale_image, sigmas=sigmas)
            # Apply both thresholding methods
            # Method 1: Otsu thresholding
            binary_otsu = otsu_thresholding(frangi_result)
            quality_otsu = binary_quality_index(binary_otsu)
            # Method 2: Rolling window thresholding

            # Store results
            results.append({
                'quality': quality_otsu,
                'surface_area': binary_otsu.sum(),
                'filter': f'Frangi',
                'rolling_window': False,
                'sigmas': sigmas
            })
            if include_images:
                results[-1]['binary'] = binary_otsu
                results[-1]['filtered'] = frangi_result
            # Method 2: Rolling window thresholding
            if self.add_rolling_window:
                binary_rolling = rolling_window_segmentation(frangi_result, self.possibly_filled_pixels, patch_size=(10, 10))
                quality_rolling = binary_quality_index(binary_rolling)
                results.append({
                    'quality': quality_rolling,
                    'surface_area': binary_rolling.sum(),
                    'filter': f'Frangi',
                    'rolling_window': True,
                    'sigmas': sigmas
                })
                if include_images:
                    results[-1]['binary'] = binary_rolling
                    results[-1]['filtered'] = frangi_result

        return results


    def apply_sato_variations(self, include_images: bool=False) -> list:
        """
        Apply various Sato filter variations to an image and store the results.

        This function applies different parameter sets for the Sato vesselness
        filter to an image, applies two thresholding methods (Otsu and rolling window),
        and stores the results. The function supports optional rolling window
        segmentation based on a configuration flag.

        Returns
        -------
        list of dict
            A list containing dictionaries with the results for each filter variation.
            Each dictionary includes method name, binary image, quality index,
            filtered result, filter type, rolling window flag, and sigma values.
        """
        results = []

        # Parameter variations for Frangi filter
        sato_sigmas = {
            'super_small_tubes': [0.01, 0.05, 0.1, 0.15],  #
            'small_tubes': [0.1, 0.2, 0.4, 0.8],  #
            's_thick_ridges': [0.25, 0.75],  # Thick ridges/tubes
            'small_multi_scale': [0.1, 0.2, 0.4, 0.8, 1.6],  #
            'fine_ridges': [0.8, 1.5],  # Fine ridge detection
            'medium_ridges': [1.5, 3.0],  # Medium ridge structures
            'multi_scale_fine': [0.8, 1.5, 2.5],  # Multi-scale fine detection
            'multi_scale_standard': [1.0, 2.5, 5.0],  # Standard multi-scale
            'edge_enhanced': [0.5, 1.0, 2.0],  # Edge-enhanced detection
            'noise_robust': [1.5, 2.5, 4.0],  # Robust to noise
            'fingerprint': [1.0, 1.5, 2.0, 3.0],  # Fingerprint ridge detection
            'geological': [2.0, 5.0, 10.0, 15.0]  # Geological structures
        }

        for i, (key, sigmas) in enumerate(sato_sigmas.items()):
            # Apply sato filter
            sato_result = sato_filter(self.greyscale_image, sigmas=sigmas)
            # Apply both thresholding methods
            # Method 1: Otsu thresholding
            binary_otsu = otsu_thresholding(sato_result)
            quality_otsu = binary_quality_index(binary_otsu)
            # Store results
            results.append({
                'quality': quality_otsu,
                'surface_area': binary_otsu.sum(),
                'filter': f'Sato',
                'rolling_window': False,
                'sigmas': sigmas
            })
            if include_images:
                results[-1]['binary'] = binary_otsu
                results[-1]['filtered'] = sato_result

            # Method 2: Rolling window thresholding
            if self.add_rolling_window:
                binary_rolling = rolling_window_segmentation(sato_result, self.possibly_filled_pixels, patch_size=(10, 10))
                quality_rolling = binary_quality_index(binary_rolling)

                results.append({
                    'binary': binary_rolling,
                    'surface_area': binary_rolling.sum(),
                    'quality': quality_rolling,
                    'filter': f'Sato',
                    'rolling_window': True,
                    'sigmas': sigmas
                })
                if include_images:
                    results[-1]['binary'] = binary_rolling
                    results[-1]['filtered'] = sato_result

        return results

    def get_best_network_detection_method(self, include_images: bool=True):
        """
        Get the best network detection method based on quality metrics.

        This function applies Frangi and Sato variations, combines their results,
        calculates quality metrics for each result, and selects the best method.

        Attributes
        ----------
        all_results : list of dicts
            Combined results from Frangi and Sato variations.
        quality_metrics : ndarray of float64
            Quality metrics for each detection result.
        best_idx : int
            Index of the best detection method based on quality metrics.
        best_result : dict
            The best detection result from all possible methods.
        incomplete_network : ndarray of bool
            Binary representation of the best detection result.

        Examples
        ----------
        >>> possibly_filled_pixels = np.zeros((9, 9), dtype=np.uint8)
        >>> possibly_filled_pixels[3:6, 3:6] = 1
        >>> possibly_filled_pixels[1:6, 3] = 1
        >>> possibly_filled_pixels[6:-1, 5] = 1
        >>> possibly_filled_pixels[4, 1:-1] = 1
        >>> greyscale_image = possibly_filled_pixels.copy()
        >>> greyscale_image[greyscale_image > 0] = np.random.randint(170, 255, possibly_filled_pixels.sum())
        >>> greyscale_image[greyscale_image == 0] = np.random.randint(0, 120, int(possibly_filled_pixels.size - possibly_filled_pixels.sum()))
        >>> add_rolling_window=False
        >>> origin_to_add = np.zeros((9, 9), dtype=np.uint8)
        >>> origin_to_add[3:6, 3:6] = 1
        >>> NetDet = NetworkDetection(greyscale_image, possibly_filled_pixels, add_rolling_window, origin_to_add)
        >>> NetDet.get_best_network_detection_method()
        >>> print(NetDet.best_result['method'])
        >>> print(NetDet.best_result['binary'])
        >>> print(NetDet.best_result['quality'])
        >>> print(NetDet.best_result['filtered'])
        >>> print(NetDet.best_result['filter'])
        >>> print(NetDet.best_result['rolling_window'])
        >>> print(NetDet.best_result['sigmas'])
        bgr_image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        """
        frangi_res = self.apply_frangi_variations(include_images)
        sato_res = self.apply_sato_variations(include_images)
        self.all_results = frangi_res + sato_res
        self.quality_metrics = np.array([[result['quality'], result['surface_area']] for result in self.all_results])
        self.best_idx = np.argmax(self.quality_metrics[:, 0])
        self.best_result = self.all_results[self.best_idx]
        if include_images:
            self.incomplete_network = self.best_result['binary'] * self.possibly_filled_pixels
            if self.origin_to_add  is not None:
                computed_network = self.incomplete_network * (1 - self.origin_to_add)
                origin_contours = get_contours(self.origin_to_add)
                self.incomplete_network = np.logical_or(origin_contours, computed_network).astype(np.uint8)
            if self.morphological_closing:
                self.incomplete_network = cv2.morphologyEx(self.incomplete_network, cv2.MORPH_CLOSE, kernel=self.kernel)


    def detect_network(self):
        """
        Process and detect network features in the greyscale image.

        This method applies a frangi or sato filter based on the best result and
        performs segmentation using either rolling window or Otsu's thresholding.
        The final network detection result is stored in `self.incomplete_network`.
        """
        if self.best_result['filter'] == 'Frangi':
            filtered_result = frangi_filter(self.greyscale_image, sigmas=self.best_result['sigmas'])
        else:
            filtered_result = sato_filter(self.greyscale_image, sigmas=self.best_result['sigmas'])

        if self.best_result['rolling_window']:
            binary_image = rolling_window_segmentation(filtered_result, self.possibly_filled_pixels, patch_size=(10, 10))
        else:
            binary_image = otsu_thresholding(filtered_result)
        self.incomplete_network = binary_image * self.possibly_filled_pixels

        # Replace original shape by its contour
        if self.origin_to_add  is not None:
            computed_network = self.incomplete_network * (1 - self.origin_to_add)
            origin_contours = get_contours(self.origin_to_add)
            self.incomplete_network = np.logical_or(origin_contours, computed_network).astype(np.uint8)

        if self.morphological_closing:
            self.incomplete_network = cv2.morphologyEx(self.incomplete_network.astype(np.uint8), cv2.MORPH_CLOSE, kernel=self.kernel)

    def change_greyscale(self, new_greyscale: NDArray[np.uint8]):
        """
        Change the greyscale image and update lighter_background.

        Parameters
        ----------
        new_greyscale : ndarray of uint8
            The greyscale image.
        """
        self.greyscale_image  = new_greyscale
        self.is_lighter_background()

    def detect_pseudopods(self, pseudopod_min_size: int=50, only_one_connected_component: bool=True, max_connection_distance: float=25, edge_max_width: int=None):
        """
        Detect pseudopods in a binary image.

        Identify and process regions that resemble pseudopods based on width, size,
        and connectivity criteria. This function is used to detect and label areas
        that are indicative of pseudopod-like structures within a binary image.

        Parameters
        ----------
        pseudopod_min_size : int, optional
            Minimum size for pseudopods to be considered valid. Default is 50.
        only_one_connected_component : bool, optional
            Flag to ensure only one connected component is kept. Default is True.
        max_connection_distance : float, optional
            When only_one_connected_component, the distance below which create one pixel wide connections between
             shapes larger than pseudopod_min_size.
        edge_max_width : int, optional
            Anything above this width threshold will be considered as a pseudopod.

        Notes
        -----
        This function modifies internal attributes of the object, specifically setting `self.pseudopods` to an array indicating pseudopod regions.

        Examples
        --------
        >>> result = detect_pseudopods(True, 5, 50)
        >>> print(self.pseudopods)
        array([[0, 1, ..., 0],
               [0, 0, ..., 0],
               ...,
               [0, 1, ..., 0]], dtype=uint8)

        """
        # Score possible pixels according to their distance to the border, their intensity and their distance to origin (when available)
        # Then find a threshold to minimize hole area and maximize convexity (to avoid including network parts)
        scored_im = self.possibly_filled_pixels
        if self.use_possibly_filled_pixels:
            scored_im = close_holes(self.possibly_filled_pixels.copy())
            scored_im = distance_transform_edt(scored_im)
            scored_im = scored_im.max() - scored_im
        # Add dilatation of bracket of distances from medial_axis to the multiplication
        grey = self.greyscale_image
        if self.lighter_background:
            grey = self.greyscale_image.max() - self.greyscale_image
        if self.origin_to_add is not None:
            scored_im = scored_im * distance_transform_edt(1 - self.origin_to_add) * grey
        else:
            scored_im = scored_im * grey
        scored_im = bracket_to_uint8_image_contrast(scored_im)
        score_thresh = get_otsu_threshold(scored_im)
        score_thresh = find_threshold_given_mask(scored_im, self.possibly_filled_pixels, min_threshold=score_thresh)
        high_score_mask = (scored_im > score_thresh).astype(np.uint8) * self.possibly_filled_pixels

        high_score_mask = high_score_mask | self.incomplete_network

        pseudopod_widths = distance_transform_edt(high_score_mask)
        # Find all areas above pseudopod_width
        if edge_max_width is None:
            max_size = high_score_mask.sum()
            convexity = 0.
            total_hole_area = max_size
            edge_max_width = 10
            while (total_hole_area > max_size * .5 or convexity < .5) and edge_max_width < 100:
                potential_mask = pseudopod_widths > edge_max_width
                SD = ShapeDescriptors(potential_mask, ['total_hole_area', 'convexity'])
                total_hole_area = SD.total_hole_area
                convexity = SD.convexity
                edge_max_width += 1
            if edge_max_width == 100:
                edge_max_width = 10

        # large_width_mask = cv2.dilate((pseudopod_widths >= edge_max_width).astype(np.uint8), create_ellipse(edge_max_width * 2, edge_max_width * 2).astype(np.uint8))
        kernel = create_ellipse(edge_max_width, edge_max_width).astype(np.uint8)
        large_width_mask = cv2.dilate((pseudopod_widths >= edge_max_width).astype(np.uint8), kernel)
        self.complete_network = (pseudopod_widths > 0).astype(np.uint8)
        self.complete_network[large_width_mask > 0] = 0
        SD = ShapeDescriptors(self.complete_network, ['perimeter'])
        ref_perimeter = SD.perimeter

        # Try to re-segment large areas to try to detect less contrasted networks
        shapes, stats, centro = cc(large_width_mask)
        large_shapes = np.nonzero(stats[:, 4] > pseudopod_min_size)[0][1:]
        x_mins, y_mins, x_maxs, y_maxs = stats[:, 0], stats[:, 1], stats[:, 2],stats[:, 3]
        ref_int = 127
        if self.incomplete_network.any():
            ref_int = grey[self.incomplete_network > 0].mean()
        for i_ in large_shapes: # i_=1
            x_min, x_max, y_min, y_max = x_mins[i_], x_maxs[i_], y_mins[i_], y_maxs[i_]
            shape_i = shapes[y_min:y_max, x_min:x_max] == i_
            if grey[y_min:y_max, x_min:x_max][shape_i].min() > ref_int:
                large_width_mask[y_min:y_max, x_min:x_max][shape_i] = 1
                continue
            masked_filtered = masked_vessel_filters(self.greyscale_image[y_min:y_max, x_min:x_max], self.best_result['filter'], self.best_result['sigmas'], shape_i)
            area_thresh = get_otsu_threshold(masked_filtered[shape_i])
            binary = shape_i & (masked_filtered > area_thresh)
            if not binary.any():
                large_width_mask[y_min:y_max, x_min:x_max][shape_i] = 1
                continue
            complete_network = self.complete_network.copy()
            complete_network[y_min:y_max, x_min:x_max][binary] = 1
            SD = ShapeDescriptors(complete_network, ['perimeter'])
            if SD.perimeter > ref_perimeter:
                large_width_mask[y_min:y_max, x_min:x_max][binary] = 1
            else:
                large_width_mask[y_min:y_max, x_min:x_max][shape_i] = 1

        # # Close the extended network to foster connectivity between the new and the old parts
        large_width_mask = cv2.dilate(large_width_mask, kernel=kernel)

        if only_one_connected_component:
            self.complete_network *= (1 - large_width_mask)
            shapes, stats, centro = cc(self.complete_network)
            large_shapes = np.nonzero(stats[:, 4] > pseudopod_min_size)[0][1:]
            self.complete_network = connect_components(np.isin(shapes, large_shapes), max_distance=max_connection_distance)
            # Remove non-connected small parts from the complete network to add them to the pseudopods
            one_component = keep_one_connected_component(self.complete_network)
            large_width_mask[(self.complete_network - one_component) > 0] = 1
            self.complete_network = one_component

        self.pseudopods = large_width_mask * self.possibly_filled_pixels

        # Any net hole, near the periphery, containing pseudopod pixels become a bigger pseudopod
        periphery_dist = (distance_transform_edt(close_holes(self.complete_network.copy())))
        _, num_holes = cv2.connectedComponents(1 - self.complete_network)
        holes_near_periphery = np.unique(num_holes * (periphery_dist < edge_max_width))
        holes_near_periphery = holes_near_periphery[holes_near_periphery > 1]
        for i_ in holes_near_periphery:
            hole_bool = num_holes == i_
            if np.any(hole_bool * self.pseudopods) and scored_im[hole_bool].mean() > score_thresh:
                hole_bool = cv2.dilate(hole_bool.astype(np.uint8), kernel) > 0
                self.pseudopods[hole_bool] = 1

        # Validate pseudopods only if they are large enough
        # and if adding them to the complete network do not change total connected component number
        net_nb, _ = cv2.connectedComponents(self.complete_network)
        num_pseu, stats, centro = cc(self.pseudopods)
        large_shapes = np.nonzero(stats[:, 4] > pseudopod_min_size)[0][1:]
        self.pseudopods[np.logical_not(np.isin(num_pseu, large_shapes))] = 0
        half_net_size = self.complete_network.sum() * .5
        for i_ in large_shapes:
            pseu_bool = num_pseu == i_
            nb_i, _ = cv2.connectedComponents(pseu_bool.astype(np.uint8))
            if net_nb == nb_i:
                # And if removing the pseudopod break the network
                nb_parts, broke_parts = cv2.connectedComponents(self.complete_network - pseu_bool)
                if nb_parts > net_nb:
                    for part_i in range(1, nb_parts):
                        part_bool = broke_parts == part_i
                        if part_bool.sum() < pseu_bool.sum() and (self.complete_network * part_bool).sum() < half_net_size:
                            self.pseudopods[part_bool] = 1
                            # pseu_bool += part_bool
                            # SD = ShapeDescriptors(pseu_bool, ['convexity'])
                            # if SD.convexity > .5:
                            #     self.pseudopods[part_bool] = 1
            else:
                self.pseudopods[pseu_bool] = 0
        self.pseudopods *= self.possibly_filled_pixels
        self.complete_network[self.pseudopods > 0] = 1
        if only_one_connected_component:
            self.complete_network = keep_one_connected_component(self.complete_network)
            self.pseudopods *= self.complete_network

        self.incomplete_network = self.complete_network.copy()
        self.incomplete_network *= (1 - self.pseudopods)

def get_skeleton_and_widths(pad_network: NDArray[np.uint8], pad_origin: NDArray[np.uint8]=None, pad_origin_centroid: NDArray[np.int64]=None) -> Tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.uint8]]:
    """
    Get skeleton and widths from a network.

    This function computes the morphological skeleton of a network and calculates
    the distances to the closest zero pixel for each non-zero pixel using medial_axis.
    If pad_origin is provided, it adds a central contour. Finally, the function
    removes small loops and keeps only one connected component.

    Parameters
    ----------
    pad_network : ndarray of uint8
        The binary pad network image.
    pad_origin : ndarray of uint8, optional
        An array indicating the origin for adding central contour.
    pad_origin_centroid : ndarray, optional
        The centroid of the pad origin. Defaults to None.

    Returns
    -------
    out : tuple(ndarray of uint8, ndarray of uint8, ndarray of uint8)
        A tuple containing:
        - pad_skeleton: The skeletonized image.
        - pad_distances: The distances to the closest zero pixel.
        - pad_origin_contours: The contours of the central origin, or None if not
          used.

    Examples
    --------
    >>> pad_network = np.array([[0, 1], [1, 0]])
    >>> skeleton, distances, contours = get_skeleton_and_widths(pad_network)
    >>> print(skeleton)
    """
    # pad_skeleton, pad_distances = morphology.medial_axis(pad_network, return_distance=True, rng=0)
    pad_skeleton, pad_distances = medial_axis(pad_network, return_distance=True)
    pad_skeleton = pad_skeleton.astype(np.uint8)
    if pad_origin is not None:
        pad_skeleton, pad_distances, pad_origin_contours = _add_central_contour(pad_skeleton, pad_distances, pad_origin, pad_network, pad_origin_centroid)
    else:
        pad_origin_contours = None

    # Remove small loops: repeat algo until no loop remain
    after, pad_distances = remove_small_loops(pad_skeleton, pad_distances)
    count = 0
    while after.sum() < pad_skeleton.sum() and count < 10:
        pad_skeleton = after
        after = remove_small_loops(pad_skeleton)
        count += 1

    pad_skeleton = keep_one_connected_component(pad_skeleton)
    pad_distances *= pad_skeleton
    return pad_skeleton, pad_distances, pad_origin_contours


def remove_small_loops(pad_skeleton: NDArray[np.uint8], pad_distances: NDArray[np.float64]=None):
    """
    Remove small loops from a skeletonized image.

    This function identifies and removes small loops in a skeletonized image, returning the modified skeleton.
    If distance information is provided, it updates that as well.

    Parameters
    ----------
    pad_skeleton : ndarray of uint8
        The skeletonized image with potential small loops.
    pad_distances : ndarray of float64, optional
        The distance map corresponding to the skeleton image. Default is `None`.

    Returns
    -------
    out : ndarray of uint8 or tuple(ndarray of uint8, ndarray of float64)
        If `pad_distances` is None, returns the modified skeleton. Otherwise,
        returns a tuple of the modified skeleton and updated distances.
    """
    cnv4, cnv8 = get_neighbor_comparisons(pad_skeleton)

    cnv_diag_0 = CompareNeighborsWithValue(pad_skeleton, 0)
    cnv_diag_0.is_equal(0, and_itself=True)

    cnv4_false = CompareNeighborsWithValue(pad_skeleton, 4)
    cnv4_false.is_equal(1, and_itself=False)

    loop_centers = np.logical_and((cnv4_false.equal_neighbor_nb == 4), cnv_diag_0.equal_neighbor_nb > 2).astype(np.uint8)

    surrounding = cv2.dilate(loop_centers, kernel=square_33)
    surrounding -= loop_centers
    surrounding = surrounding * cnv8.equal_neighbor_nb

    # Every 2 can be replaced by 0 if the loop center becomes 1
    filled_loops = pad_skeleton.copy()
    filled_loops[surrounding == 2] = 0
    filled_loops += loop_centers

    # new_pad_skeleton = morphology.skeletonize(filled_loops, method='lee')
    new_pad_skeleton = skeletonize(filled_loops)

    # Put the new pixels in pad_distances
    new_pixels = new_pad_skeleton * (1 - pad_skeleton)
    pad_skeleton = new_pad_skeleton.astype(np.uint8)
    if pad_distances is None:
        return pad_skeleton
    else:
        pad_distances[np.nonzero(new_pixels)] = np.nan # 2. # Put nearest value instead?
        pad_distances *= pad_skeleton
        # for yi, xi in zip(npY, npX): # yi, xi = npY[0], npX[0]
        #     distances[yi, xi] = 2.
        return pad_skeleton, pad_distances


def get_neighbor_comparisons(pad_skeleton: NDArray[np.uint8]) -> Tuple[object, object]:
    """
    Get neighbor comparisons for a padded skeleton.

    This function creates two `CompareNeighborsWithValue` objects with different
    neighborhood sizes (4 and 8) and checks if the neighbors are equal to 1. It
    returns both comparison objects.

    Parameters
    ----------
    pad_skeleton : ndarray of uint8
        The input padded skeleton array.

    Returns
    -------
    out : tuple of CompareNeighborsWithValue, CompareNeighborsWithValue
        Two comparison objects for 4 and 8 neighbors.

    Examples
    --------
    >>> cnv4, cnv8 = get_neighbor_comparisons(pad_skeleton)
    """
    cnv4 = CompareNeighborsWithValue(pad_skeleton, 4)
    cnv4.is_equal(1, and_itself=True)
    cnv8 = CompareNeighborsWithValue(pad_skeleton, 8)
    cnv8.is_equal(1, and_itself=True)
    return cnv4, cnv8


def get_vertices_and_tips_from_skeleton(pad_skeleton: NDArray[np.uint8]) -> Tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """
    Get vertices and tips from a padded skeleton.

    This function identifies the vertices and tips of a skeletonized image.
    Tips are endpoints of the skeleton while vertices include tips and points where three or more edges meet.

    Parameters
    ----------
    pad_skeleton : ndarray of uint8
        Input skeleton image that has been padded.

    Returns
    -------
    out : tuple (ndarray of uint8, ndarray of uint8)
        Tuple containing arrays of vertex points and tip points.
    """
    cnv4, cnv8 = get_neighbor_comparisons(pad_skeleton)
    potential_tips = get_terminations_and_their_connected_nodes(pad_skeleton, cnv4, cnv8)
    pad_vertices, pad_tips = get_inner_vertices(pad_skeleton, potential_tips, cnv4, cnv8)
    return pad_vertices, pad_tips


def get_terminations_and_their_connected_nodes(pad_skeleton: NDArray[np.uint8], cnv4: object, cnv8: object) -> NDArray[np.uint8]:
    """
    Get terminations in a skeleton and their connected nodes.

    This function identifies termination points in a padded skeleton array
    based on pixel connectivity, marking them and their connected nodes.

    Parameters
    ----------
    pad_skeleton : ndarray of uint8
        The padded skeleton array where terminations are to be identified.
    cnv4 : object
        Convolution object with 4-connectivity for neighbor comparison.
    cnv8 : object
        Convolution object with 8-connectivity for neighbor comparison.

    Returns
    -------
    out : ndarray of uint8
        Array containing marked terminations and their connected nodes.

    Examples
    --------
    >>> result = get_terminations_and_their_connected_nodes(pad_skeleton, cnv4, cnv8)
    >>> print(result)
    """
    # All pixels having only one neighbor, and containing the value 1, are terminations for sure
    potential_tips = np.zeros(pad_skeleton.shape, dtype=np.uint8)
    potential_tips[cnv8.equal_neighbor_nb == 1] = 1
    # Add more terminations using 4-connectivity
    # If a pixel is 1 (in 4) and all its neighbors are neighbors (in 4), it is a termination

    coord1_4 = cnv4.equal_neighbor_nb == 1
    if np.any(coord1_4):
        coord1_4 = np.nonzero(coord1_4)
        for y1, x1 in zip(coord1_4[0], coord1_4[1]): # y1, x1 = 3,5
            # If, in the neighborhood of the 1 (in 4), all (in 8) its neighbors are 4-connected together, and none of them are terminations, the 1 is a termination
            is_4neigh = cnv4.equal_neighbor_nb[(y1 - 1):(y1 + 2), (x1 - 1):(x1 + 2)] != 0
            all_4_connected = pad_skeleton[(y1 - 1):(y1 + 2), (x1 - 1):(x1 + 2)] == is_4neigh
            is_not_term = 1 - potential_tips[y1, x1]
            if np.all(all_4_connected * is_not_term):
                is_4neigh[1, 1] = 0
                is_4neigh = np.pad(is_4neigh, [(1,), (1,)], mode='constant')
                cnv_4con = CompareNeighborsWithValue(is_4neigh, 4)
                cnv_4con.is_equal(1, and_itself=True)
                all_connected = (is_4neigh.sum() - (cnv_4con.equal_neighbor_nb > 0).sum()) == 0
                # If they are connected, it can be a termination
                if all_connected:
                    # If its closest neighbor is above 3 (in 8), this one is also a node
                    is_closest_above_3 = cnv8.equal_neighbor_nb[(y1 - 1):(y1 + 2), (x1 - 1):(x1 + 2)] * cross_33 > 3
                    if np.any(is_closest_above_3):
                        Y, X = np.nonzero(is_closest_above_3)
                        Y += y1 - 1
                        X += x1 - 1
                        potential_tips[Y, X] = 1
                    potential_tips[y1, x1] = 1
    return potential_tips


def get_inner_vertices(pad_skeleton: NDArray[np.uint8], potential_tips: NDArray[np.uint8], cnv4: object, cnv8: object) -> Tuple[NDArray[np.uint8], NDArray[np.uint8]]: # potential_tips=pad_tips
    """
    Get inner vertices from skeleton image.

    This function identifies and returns the inner vertices of a skeletonized image.
    It processes potential tips to determine which pixels should be considered as
    vertices based on their neighbor count and connectivity.

    Parameters
    ----------
    pad_skeleton : ndarray of uint8
        The padded skeleton image.
    potential_tips : ndarray of uint8, optional
        Potential tip points in the skeleton. Defaults to pad_tips.
    cnv4 : object
        Object for handling 4-connections.
    cnv8 : object
        Object for handling 8-connections.

    Returns
    -------
    out : tuple of ndarray of uint8, ndarray of uint8
        A tuple containing the final vertices matrix and the updated potential tips.

    Examples
    --------
    >>> pad_vertices, potential_tips = get_inner_vertices(pad_skeleton, potential_tips)
    >>> print(pad_vertices)
    """

    # Initiate the vertices final matrix as a copy of the potential_tips
    pad_vertices = potential_tips.copy()
    for neighbor_nb in [8, 7, 6, 5, 4]:
        # All pixels having neighbor_nb neighbor are potential vertices
        potential_vertices = np.zeros(potential_tips.shape, dtype=np.uint8)

        potential_vertices[cnv8.equal_neighbor_nb == neighbor_nb] = 1
        # remove the false intersections that are a neighbor of a previously detected intersection
        # Dilate vertices to make sure that no neighbors of the current potential vertices are already vertices.
        dilated_previous_intersections = cv2.dilate(pad_vertices, cross_33, iterations=1)
        potential_vertices *= (1 - dilated_previous_intersections)
        pad_vertices[np.nonzero(potential_vertices)] = 1

    # Having 3 neighbors is ambiguous
    with_3_neighbors = cnv8.equal_neighbor_nb == 3
    if np.any(with_3_neighbors):
        # If, in the neighborhood of the 3, there is at least a 2 (in 8) that is 0 (in 4), and not a termination: the 3 is a node
        # We loop over all 3 connected
        coord_3 = np.nonzero(with_3_neighbors)
        # Precompute 8-neighbor mask
        has_2_8neigh_mask = cnv8.equal_neighbor_nb > 0
        # Check for the "not a termination" condition
        node_but_not_term = pad_vertices * (1 - potential_tips)
        for y3, x3 in zip(coord_3[0], coord_3[1]): # y3, x3 = 4,6
            has_2_8neigh = has_2_8neigh_mask[(y3 - 1):(y3 + 2), (x3 - 1):(x3 + 2)]
            has_2_8neigh_without_focal = has_2_8neigh.copy()
            has_2_8neigh_without_focal[1, 1] = 0
            all_are_node_but_not_term = np.array_equal(has_2_8neigh_without_focal, node_but_not_term[(y3 - 1):(y3 + 2), (x3 - 1):(x3 + 2)])
            if np.any(has_2_8neigh * (1 - all_are_node_but_not_term)):
                # At least 3 of the 8neigh are not connected:
                has_2_8neigh_without_focal = ad_pad(has_2_8neigh_without_focal)
                cnv_8con = CompareNeighborsWithValue(has_2_8neigh_without_focal, 4)
                cnv_8con.is_equal(1, and_itself=True)
                disconnected_nb = has_2_8neigh_without_focal.sum() - (cnv_8con.equal_neighbor_nb > 0).sum()
                if disconnected_nb > 2:
                    pad_vertices[y3, x3] = 1
    # Now there may be too many vertices:
    # - Those that are 4-connected:
    nb, sh, st, ce = cv2.connectedComponentsWithStats(pad_vertices, connectivity=4)
    problematic_vertices = np.nonzero(st[:, 4] > 1)[0][1:]
    for prob_v in problematic_vertices:
        vertices_group = sh == prob_v
        # If there is a tip in the group, do
        if np.any(potential_tips[vertices_group]):
            # Change the most connected one from tip to vertex
            curr_neighbor_nb = cnv8.equal_neighbor_nb * vertices_group
            wrong_tip = np.nonzero(curr_neighbor_nb == curr_neighbor_nb.max())
            potential_tips[wrong_tip] = 0
        else:
            #  otherwise do:
            # Find the most 8-connected one, if its 4-connected neighbors have no more 8-connexions than 4-connexions + 1, they can be removed
            # Otherwise,
            # Find the most 4-connected one, and remove its 4 connected neighbors having only 1 or other 8-connexion
            c = zoom_on_nonzero(vertices_group)
            # 1. Find the most 8-connected one:
            sub_v_grp = vertices_group[c[0]:c[1], c[2]:c[3]]
            c8 = cnv8.equal_neighbor_nb[c[0]:c[1], c[2]:c[3]]
            vertices_group_8 = c8 * sub_v_grp
            max_8_con = vertices_group_8.max()
            most_8_con = np.nonzero(vertices_group_8 == max_8_con)
            # c4[(most_8_con[0][0] - 1):(most_8_con[0][0] + 2), (most_8_con[1][0] - 1):(most_8_con[1][0] + 2)]
            if len(most_8_con[0]) == 1:
                skel_copy = pad_skeleton[c[0]:c[1], c[2]:c[3]].copy()
                skel_copy[most_8_con] = 0
                sub_cnv8 = CompareNeighborsWithValue(skel_copy, 8)
                sub_cnv8.is_equal(1, and_itself=False)
                sub_cnv4 = CompareNeighborsWithValue(skel_copy, 4)
                sub_cnv4.is_equal(1, and_itself=False)
                v_to_remove = sub_v_grp * (sub_cnv8.equal_neighbor_nb <= sub_cnv4.equal_neighbor_nb + 1)
            else:
                c4 = cnv4.equal_neighbor_nb[c[0]:c[1], c[2]:c[3]]
                # 1. # Find the most 4-connected one:
                vertices_group_4 = c4 * sub_v_grp
                max_con = vertices_group_4.max()
                most_con = np.nonzero(vertices_group_4 == max_con)
                if len(most_con[0]) < sub_v_grp.sum():
                    # 2. Check its 4-connected neighbors and remove those having only 1 other 8-connexion
                    skel_copy = pad_skeleton[c[0]:c[1], c[2]:c[3]].copy()
                    skel_copy[most_con] = 0
                    skel_copy[most_con[0] - 1, most_con[1]] = 0
                    skel_copy[most_con[0] + 1, most_con[1]] = 0
                    skel_copy[most_con[0], most_con[1] - 1] = 0
                    skel_copy[most_con[0], most_con[1] + 1] = 0
                    sub_cnv8 = CompareNeighborsWithValue(skel_copy, 8)
                    sub_cnv8.is_equal(1, and_itself=False)
                    # There are:
                    v_to_remove = ((vertices_group_4 > 0) * sub_cnv8.equal_neighbor_nb) == 1
                else:
                    v_to_remove = np.zeros(sub_v_grp.shape, dtype=bool)
            pad_vertices[c[0]:c[1], c[2]:c[3]][v_to_remove] = 0

    # Other vertices to remove:
    # - Those that are forming a cross with 0 at the center while the skeleton contains 1
    cnv4_false = CompareNeighborsWithValue(pad_vertices, 4)
    cnv4_false.is_equal(1, and_itself=False)
    cross_vertices = cnv4_false.equal_neighbor_nb == 4
    wrong_cross_vertices = cross_vertices * pad_skeleton
    if wrong_cross_vertices.any():
        pad_vertices[np.nonzero(wrong_cross_vertices)] = 1
        cross_fix = cv2.dilate(wrong_cross_vertices, kernel=cross_33, iterations=1)
        # Remove the 4-connected vertices that have no more than 4 8-connected neighbors
        # i.e. the three on the side of the surrounded 0 and only one on edge on the other side
        cross_fix = ((cnv8.equal_neighbor_nb * cross_fix) == 4) * (1 - wrong_cross_vertices)
        pad_vertices *= (1 - cross_fix)
    return pad_vertices, potential_tips


def get_branches_and_tips_coord(pad_vertices: NDArray[np.uint8], pad_tips: NDArray[np.uint8]) -> Tuple[CoordSet, CoordSet]:
    """
    Extracts the coordinates of branches and tips from vertices and tips binary images.

    This function calculates branch coordinates by subtracting
    tips from vertices. Then it finds and outputs the non-zero indices of branches and tips separatly.

    Parameters
    ----------
    pad_vertices : ndarray
        Array containing the vertices to be padded.
    pad_tips : ndarray
        Array containing the tips of the padding.

    Returns
    -------
    branch_v_coord : Coordset
        Coordinates of branches derived from subtracting tips from vertices.
    tips_coord : Coordset
        Coordinates of the tips.

    Examples
    --------
    >>> branch_v, tip_c = get_branches_and_tips_coord(pad_vertices, pad_tips)
    >>> branch_v
    >>> tip_c
    """
    pad_branches = pad_vertices - pad_tips
    branch_v_coord = nonzero_to_set(pad_branches)
    tips_coord = nonzero_to_set(pad_tips)
    return branch_v_coord, tips_coord


class EdgeIdentification:
    """Initialize the class with skeleton and distance arrays.

    This class is used to identify edges within a skeleton structure based on
    provided skeleton and distance arrays. It performs various operations to
    refine and label edges, ultimately producing a fully identified network.
    """
    def __init__(self, pad_skeleton: NDArray[np.uint8], pad_distances: NDArray[np.float64], t=0):
        """
        Initialize the class with skeleton and distance arrays.

        Parameters
        ----------
        pad_skeleton : ndarray of uint8
            Array representing the skeleton to pad.
        pad_distances : ndarray of float64
            Array representing distances corresponding to the skeleton.
        t : int or str
            Image identifier

        Attributes
        ----------
        remaining_vertices : None
            Remaining vertices. Initialized as `None`.
        vertices : None
            Vertices. Initialized as `None`.
        growing_vertices : None
            Growing vertices. Initialized as `None`.
        im_shape : tuple of ints
            Shape of the skeleton array.

        Notes
        -----
        Coordinate representation policy:
        - image-shaped maps are NumPy arrays
        - coordinate collections are set[(y, x)]
        - edge graph data is stored in dictionaries keyed by edge_id
        - NumPy edge arrays are derived views, rebuilt only when needed
        """
        self.pad_skeleton = pad_skeleton
        self.pad_distances = pad_distances
        self.t = t
        self.remaining_vertices = None
        self.growing_vertices = None
        self.im_shape = pad_skeleton.shape
        self.padding_removed: bool = False

        self.edge_to_vertices_map: dict[int, tuple[int, int]] = {}
        self.edge_to_length_map: dict[int, float] = {}
        self.edge_to_coord_map: dict[int, CoordSet] = {}
        # Create a set allowing two edges to connect the same two vertices only if they do not use the same pixel path
        self.detected_edge_keys: set[tuple[frozenset[int], frozenset[Coord]]] = set()

        self.edges_coord = np.zeros((0, 3), dtype=np.int32)

    def run_edge_identification(self):
        """
        Run the edge identification process.

        This method orchestrates a series of steps to identify and label edges
        within the graph structure. Each step handles a specific aspect of edge
        identification, ultimately leading to a clearer and more refined edge network.

        Steps involved:
        1. Get vertices and tips coordinates.
        2. Identify tipped edges.
        3. Remove tipped edges smaller than branch width.
        4. Label tipped edges and their vertices.
        5. Label edges connected with vertex clusters.
        6. Label edges connecting vertex clusters.
        7. Label edges from known vertices iteratively.
        8. Label edges looping on 1 vertex.
        9. Clear areas with 1 or 2 unidentified pixels.
        10. Clear edge duplicates.
        11. Clear vertices connecting 2 edges.
        """
        self.get_vertices_and_tips_coord()
        self.get_tipped_edges()
        self.remove_tipped_edge_smaller_than_branch_width()
        self.label_tipped_edges_and_their_vertices()
        self.check_vertex_existence()
        if len(self.vertex_to_coord_map) > 2:
            self.label_edges_connected_with_vertex_clusters()
            self.label_edges_connecting_vertex_clusters()
            self.label_edges_from_known_vertices_iteratively()
            self.label_edges_looping_on_1_vertex()
            self.clear_areas_of_1_or_2_unidentified_pixels()
            self.clear_edge_duplicates()
            self.clear_vertices_connecting_2_edges()

    def get_vertices_and_tips_coord(self):
        """Process skeleton data to extract non-tip vertices and tip coordinates.

        This method processes the skeleton stored in `self.pad_skeleton` by first
        extracting all vertices and tips. It then separates these into branch points
        (non-tip vertices) and specific tip coordinates using internal processing.

        Attributes
        ----------
        self.non_tip_vertices : Coordset
            Coordinates of non-tip (branch) vertices.
        self.tips_coord : Coordset
            Coordinates of identified tips in the skeleton.
        """
        pad_vertices, pad_tips = get_vertices_and_tips_from_skeleton(self.pad_skeleton)
        self.non_tip_vertices, self.tips_coord = get_branches_and_tips_coord(pad_vertices, pad_tips)

    def get_tipped_edges(self):
        """
        get_tipped_edges : method to extract skeleton edges connecting branching points and tips.

        Makes sure that there is only one connected component constituting the skeleton of the network and
        identifies all edges that are connected to a tip.
        """
        self.pad_skeleton = keep_one_connected_component(self.pad_skeleton)

        self.vertices_branching_tips_by_tip, self.edge_lengths_by_tip, self.initial_edge_to_coord_map = _find_closest_vertices(
            self.pad_skeleton,
            self.non_tip_vertices,
            self.tips_coord,
        )

        self.vertices_branching_tips = set(self.vertices_branching_tips_by_tip.values())

        # Clear dicts to restart cleanly
        self.edge_to_vertices_map.clear()
        self.edge_to_length_map.clear()
        self.edge_to_coord_map.clear()
        self.detected_edge_keys.clear()

        self.tip_to_initial_edge_id = {}
        edge_id = 1
        for tip, branch in self.vertices_branching_tips_by_tip.items():
            length = self.edge_lengths_by_tip.get(tip, np.nan)
            if np.isnan(length) or length == 0:
                continue

            self.tip_to_initial_edge_id[tip] = edge_id
            edge_id += 1

    def remove_tipped_edge_smaller_than_branch_width(self):
        """Remove very short edges from the skeleton.

        This method focuses on edges connecting tips. When too short, they are considered are noise and
        removed from the skeleton and distances matrices. These edges are considered too short when their length is
        smaller than the width of the nearest network branch (an information included in pad_distances).
        This method also updates internal data structures (skeleton, edge coordinates, vertex/tip positions)
        accordingly through pixel-wise analysis and connectivity checks.
        """
        # Identify edges that are smaller than the width of the branch it is attached to
        branches_to_remove: CoordSet = set()
        for tip, edge_id in self.tip_to_initial_edge_id.items():
            branch = self.vertices_branching_tips_by_tip.get(tip)
            if branch is None:
                continue
            Y, X = branch
            edge_pixels = self.initial_edge_to_coord_map.get(edge_id, set())
            edge_length = self.edge_lengths_by_tip.get(tip, np.nan)
            edge_pixel_widths = self.pad_distances[(Y - 1): (Y + 2), (X - 1): (X + 2)]
            if np.isnan(edge_length) or np.isnan(edge_pixel_widths).all():
                continue
            if np.nanmax(edge_pixel_widths) >= edge_length:
                # Remove the edge
                # Remove the coordinates corresponding to that edge
                for eY, eX in edge_pixels:
                    self.pad_skeleton[eY, eX] = 0
                # Remove the tip
                tip_y, tip_x = tip
                self.pad_skeleton[tip_y, tip_x] = 0

                # check whether the connecting vertex remains a vertex of not
                pad_sub_skeleton = ad_pad(self.pad_skeleton[(Y - 2): (Y + 3), (X - 2): (X + 3)])
                if pad_sub_skeleton.shape != (7, 7):
                    continue
                sub_vertices, sub_tips = get_vertices_and_tips_from_skeleton(pad_sub_skeleton)
                # If the vertex does not connect at least 3 edges anymore, remove its vertex label
                if sub_vertices[3, 3] == 0:
                    branches_to_remove.add(branch)
                # If that pixel became a tip connected to another vertex remove it from the skeleton
                while sub_tips[3, 3]:
                    sub_tips[3, 3] = 0
                    vertex_neighbors = sub_vertices[2:5, 2:5]
                    if vertex_neighbors.sum() > 1:
                        self.pad_skeleton[Y, X] = 0
                        branches_to_remove.add(branch)
                        if vertex_neighbors.sum() == 2:
                            vertex_neighbors[1, 1] = 0
                            sY, sX = np.nonzero(vertex_neighbors)
                            Y = Y + sY[0] - 1
                            X = X + sX[0] - 1
                            pad_sub_skeleton = ad_pad(self.pad_skeleton[(Y - 2): (Y + 3), (X - 2): (X + 3)])
                            if pad_sub_skeleton.shape != (7, 7):
                                continue
                            sub_vertices, sub_tips = get_vertices_and_tips_from_skeleton(pad_sub_skeleton)

        nb, sh = cv2.connectedComponents(self.pad_skeleton)
        if nb > 2:
            # Check that supplementary components are 1 or 2 pixel size, if so:
            # It means that they were neighbors to removed tips and not necessary for the skeleton
            # and will be removed by clear_areas_of_1_or_2_unidentified_pixels
            sh, st, ce = cc(self.pad_skeleton)
            nb = len(st)
            if (st[:, 4] > 2).sum() > 2:
                # Removing small tipped edges split the skeleton
                dists = distance_transform_edt(1 - (sh == 1))
                new_nb = nb
                # Loop over these split parts and make the shortest path to reconnect them
                for split_i in range(2, nb):
                    prev_nb = new_nb
                    split_shape = sh == split_i
                    cnv4, cnv8 = get_neighbor_comparisons(split_shape)
                    split_tips = get_terminations_and_their_connected_nodes(split_shape, cnv4, cnv8)
                    # Add pixels, starting from the neighborhood of the tips, along the distance gradient.
                    while prev_nb == new_nb:
                        split_tips = cv2.dilate(split_tips, cross_33)
                        closest_pix = dists * split_tips
                        closest_dist = np.unique(closest_pix)
                        closest_dist = closest_dist[closest_dist > 0].min()
                        split_tips = (closest_pix == closest_dist).astype(np.uint8)
                        close_tip_nb, close_tip_sh, close_tip_st, _ = cv2.connectedComponentsWithStats(split_tips)
                        for close_tip_i in range(1, close_tip_nb):
                            if close_tip_st[close_tip_i, 4] > 1:
                                # If new pixels are connected, only keep the first
                                close_tip_coord = np.nonzero(close_tip_sh == close_tip_i)
                                split_tips[close_tip_coord[0][1:], close_tip_coord[1][1:]] = 0
                        self.pad_skeleton[split_tips > 0] = 1
                        new_nb, _ = cv2.connectedComponents(self.pad_skeleton)
                if new_nb != 2:
                    logging.error(f"Removing small tipped edges split the skeleton into {new_nb} at t={self.t}")

        # Remove in distances the pixels removed in skeleton:
        self.pad_distances *= self.pad_skeleton

        # # update edge_coord
        self.non_tip_vertices -= branches_to_remove

        self.get_vertices_and_tips_coord()
        self.get_tipped_edges()


    def label_tipped_edges_and_their_vertices(self):
        """Label edges connecting tip vertices to branching vertices and assign unique labels to all relevant vertices.

        Processes vertex coordinates by stacking tips, vertices branching from tips, and remaining non-tip vertices.
        Assigns unique sequential identifiers to these vertices in a new array. Constructs an array of edge-label information,
        where each row contains the edge label (starting at 1), corresponding tip label, and connected vertex label.

        Attributes
        ----------
        tip_number : int
            The number of tip coordinates available in `tips_coord`.

        ordered_v_coord : ndarray of float
            Stack of unique vertex coordinates ordered by: tips first, vertices branching tips second, non-tip vertices third.

        numbered_vertices : ndarray of uint32
            2D array where each coordinate position is labeled with a sequential integer (starting at 1) based on the order in `ordered_v_coord`.

        edges_labels : ndarray of uint32
            Array of shape (n_edges, 3). Each row contains:
            - Edge label (sequential from 1 to n_edges)
            - Label of the tip vertex for that edge.
            - Label of the vertex branching the tip.

        vertices_branching_tips : ndarray of float
            Unique coordinates of vertices directly connected to tips after removing duplicates.
        """
        self.tip_number = len(self.tips_coord)

        # Stack vertex coordinates in that order: 1. Tips, 2. Vertices branching tips, 3. All remaining vertices
        ordered_v_coord = sorted(self.tips_coord | self.vertices_branching_tips | self.non_tip_vertices)


        # Create arrays to store edges and vertices labels
        self.numbered_vertices = np.zeros(self.im_shape, dtype=np.uint32)
        self.coord_to_vertex_map: dict[Coord, int] = {}
        self.vertex_to_coord_map: dict[int, Coord] = {}

        for idx, coord in enumerate(ordered_v_coord, start=1):
            y, x = coord
            self.numbered_vertices[y, x] = idx
            self.coord_to_vertex_map[coord] = idx
            self.vertex_to_coord_map[idx] = coord

        self.edge_to_vertices_map.clear()
        new_edge_lengths_by_id = {}
        new_edge_to_coord_map = {}

        # Name edges from 1 to the number of edges connecting tips and set the vertices labels from all tips to their connected vertices:
        edge_id = 1
        unique_branching_tips = set()

        for tip, branch in sorted(self.vertices_branching_tips_by_tip.items()):
            if tip not in self.coord_to_vertex_map or branch not in self.coord_to_vertex_map:
                continue

            length = self.edge_lengths_by_tip.get(tip, np.nan)
            if np.isnan(length) or length == 0:
                continue

            edge_pixels = self.initial_edge_to_coord_map.get(edge_id, set())
            edge_key = (
                frozenset((self.coord_to_vertex_map[tip], self.coord_to_vertex_map[branch])),
                frozenset(edge_pixels),
            )
            if edge_key in self.detected_edge_keys:
                continue

            self.edge_to_vertices_map[edge_id] = (
                self.coord_to_vertex_map[tip],
                self.coord_to_vertex_map[branch],
            )
            new_edge_lengths_by_id[edge_id] = float(length)
            new_edge_to_coord_map[edge_id] = self.initial_edge_to_coord_map.get(edge_id, set())

            unique_branching_tips.add(branch)
            edge_id += 1

        self.edge_to_length_map = new_edge_lengths_by_id
        self.edge_to_coord_map = new_edge_to_coord_map
        self.vertices_branching_tips = unique_branching_tips

    def check_vertex_existence(self):
        if len(self.tips_coord) == 0 and len(self.non_tip_vertices) == 0:
            loop_coord = np.nonzero(self.pad_skeleton)
            start = 1
            end = 1
            vertex_coord = loop_coord[0][0], loop_coord[1][0]
            self.numbered_vertices[vertex_coord[0], vertex_coord[1]] = 1
            self.vertex_to_coord_map[1] = vertex_coord
            self.coord_to_vertex_map[vertex_coord] = 1
            self.non_tip_vertices = {vertex_coord}
            new_edge_length = float(len(loop_coord[0]) - 1)
            new_edge_pixels = set(zip(loop_coord[0][1:], loop_coord[1][1:]))

            self._update_edge_data(start, end, new_edge_length, new_edge_pixels)
            self.edges_coord = dict_to_coord_table(self.edge_to_coord_map)
        elif len(self.tips_coord) == 2 and len(self.non_tip_vertices) == 0 and not self.edge_to_vertices_map:
            # Handle single edge case (two tips, no branches)
            tip_coords = sorted(self.tips_coord)
            v1, v2 = tip_coords[0], tip_coords[1]

            self.numbered_vertices[v1[0], v1[1]] = 1
            self.numbered_vertices[v2[0], v2[1]] = 2
            self.coord_to_vertex_map[v1] = 1
            self.coord_to_vertex_map[v2] = 2
            self.vertex_to_coord_map[1] = v1
            self.vertex_to_coord_map[2] = v2

            edge_pixels = nonzero_to_set(self.pad_skeleton)
            edge_pixels.discard(v1)
            edge_pixels.discard(v2)

            new_edge_length = float(self.pad_skeleton.sum() - 1)
            self._update_edge_data(1, 2, new_edge_length, edge_pixels)

    def label_edges_connected_with_vertex_clusters(self):
        """
        Identify edges connected to touching vertices by processing vertex clusters.

        This function processes the skeleton to identify edges connecting vertices
        that are part of touching clusters. It creates a cropped version of the skeleton
        by removing already detected edges and their tips, then iterates through vertex
        clusters to explore and identify nearby edges.
        """
        self.edges_coord = dict_to_coord_table(self.edge_to_coord_map)
        # I.1. Identify edges connected to touching vertices:
        # First, create another version of these arrays, where we remove every already detected edge and their tips
        cropped_skeleton = self.pad_skeleton.copy()
        if self.edges_coord.shape[0] > 0:
            cropped_skeleton[self.edges_coord[:, 0], self.edges_coord[:, 1]] = 0
        clear_coords_from_mask(cropped_skeleton, self.tips_coord)

        # non_tip_vertices does not need to be updated yet, because it only contains verified branching vertices
        cropped_non_tip_vertices = self.non_tip_vertices.copy()

        self.new_level_vertices = None
        # The problem with vertex_to_vertex_connexion is that since they are not separated by zeros,
        # they always atract each other instead of exploring other paths.
        # To fix this, we loop over each vertex group to
        # 1. Add one edge per inter-vertex connexion inside the group
        # 2. Remove all except one, and loop as many time as necessary.
        # Inside that second loop, we explore and identify every edge nearby.
        # Find every vertex_to_vertex_connexion
        v_cluster_nb, self.v_cluster_lab, self.v_cluster_stats, vgc = cv2.connectedComponentsWithStats(
            (self.numbered_vertices > 0).astype(np.uint8), connectivity=8)
        if v_cluster_nb > 0:
            max_v_nb = np.max(self.v_cluster_stats[1:, 4])
            for v_nb in range(2, max_v_nb + 1):
                labels = np.nonzero(self.v_cluster_stats[:, 4] == v_nb)[0]
                coord_list = []
                for lab in labels:
                    coord_list.append(np.nonzero(self.v_cluster_lab == lab))
                for iter in range(v_nb):
                    for lab_ in range(labels.shape[0]):
                        cs = cropped_skeleton.copy()
                        v_c = coord_list[lab_]

                        starting_vertex = (int(v_c[0][iter]), int(v_c[1][iter]))

                        v_y = np.delete(v_c[0], iter)
                        v_x = np.delete(v_c[1], iter)
                        cs[v_y, v_x] = 0

                        _, _ = self._identify_edges_connecting_a_vertex_list(
                            cs, cropped_non_tip_vertices, {starting_vertex})

    def label_edges_connecting_vertex_clusters(self):
        """
        Label edges connecting vertex clusters.

        This method identifies the connections between connected vertices within
        vertex clusters and labels these edges. It uses the previously found connected
        vertices, creates an image of the connections, and then identifies
        and labels the edges between these touching vertices.
        """
        # I.2. Identify the connexions between connected vertices:
        all_connected_vertices = np.nonzero(self.v_cluster_stats[:, 4] > 1)[0][1:]
        all_con_v_im = np.zeros_like(self.pad_skeleton)
        for v_group in all_connected_vertices:
            all_con_v_im[self.v_cluster_lab == v_group] = 1
        cropped_skeleton = all_con_v_im
        # self.vertex_clusters_coord = np.transpose(np.array(np.nonzero(cropped_skeleton)))
        self.vertex_clusters_coord = nonzero_to_set(cropped_skeleton)
        _, _ = self._identify_edges_connecting_a_vertex_list(cropped_skeleton, self.vertex_clusters_coord, self.vertex_clusters_coord)
        # self.edges_labels
        del self.v_cluster_stats
        del self.v_cluster_lab

    def label_edges_from_known_vertices_iteratively(self):
        """
        Label edges iteratively from known vertices.

        This method labels edges in an iterative process starting from
        known vertices. It handles the removal of detected edges and
        updates the skeleton accordingly, to avoid detecting edges twice.
        """
        self.edges_coord = dict_to_coord_table(self.edge_to_coord_map)
        # II/ Identify all remaining edges
        if self.new_level_vertices is not None:
            starting_vertices_coord = self.new_level_vertices | self.vertices_branching_tips
        else:
            # We start from the vertices connecting tips
            starting_vertices_coord = set(self.vertices_branching_tips)
        # Remove the detected edges from cropped_skeleton:
        cropped_skeleton = self.pad_skeleton.copy()
        if self.edges_coord.shape[0] > 0:
            cropped_skeleton[self.edges_coord[:, 0], self.edges_coord[:, 1]] = 0

        clear_coords_from_mask(cropped_skeleton, self.tips_coord)
        clear_coords_from_mask(cropped_skeleton, self.vertex_clusters_coord)

        # Reinitialize cropped_non_tip_vertices to browse all vertices except tips and groups
        cropped_non_tip_vertices = self.non_tip_vertices - self.vertex_clusters_coord
        del self.vertex_clusters_coord

        remaining_v_remains_constant: int = 0
        while remaining_v_remains_constant < 2:
            # remaining_v = cropped_non_tip_vertices.shape[0]
            remaining_v = len(cropped_non_tip_vertices)
            cropped_skeleton, cropped_non_tip_vertices = self._identify_edges_connecting_a_vertex_list(cropped_skeleton, cropped_non_tip_vertices, starting_vertices_coord)
            if self.new_level_vertices is not None:
                # starting_vertices_coord = np.unique(self.new_level_vertices[:, :2], axis=0)
                starting_vertices_coord = set(self.new_level_vertices)
            # if remaining_v == cropped_non_tip_vertices.shape[0]:
            if remaining_v == len(cropped_non_tip_vertices):
                remaining_v_remains_constant += 1


    def label_edges_looping_on_1_vertex(self):
        """
        Identify and handle edges that form loops around a single vertex.
        This method processes the skeleton image to find looping edges and updates
        the edge data structure accordingly.
        """
        self.edges_coord = dict_to_coord_table(self.edge_to_coord_map)
        self.identified = np.zeros_like(self.pad_skeleton)
        if self.edges_coord.shape[0] > 0:
            self.identified[self.edges_coord[:, 0], self.edges_coord[:, 1]] = 1
        set_coords_in_mask(self.identified, self.non_tip_vertices, 1)
        set_coords_in_mask(self.identified, self.tips_coord, 1)
        unidentified = (1 - self.identified) * self.pad_skeleton

        non_tip_vertices = self.numbered_vertices.copy()
        clear_coords_from_mask(non_tip_vertices, self.tips_coord)

        # Find out the remaining non-identified pixels
        nb, self.unidentified_shapes, self.unidentified_stats, ce = cv2.connectedComponentsWithStats(unidentified.astype(np.uint8))
        # Handle the cases where edges are loops over only one vertex
        looping_edges = np.nonzero(self.unidentified_stats[:, 4 ] > 2)[0][1:]
        for loop_i in looping_edges: # loop_i = looping_edges[0] loop_i=11 #  zoom_on_nonzero(unique_vertices_im, return_coord=False)
            edge_i = (self.unidentified_shapes == loop_i).astype(np.uint8)
            dil_edge_i = cv2.dilate(edge_i, square_33)
            unique_vertices_im = non_tip_vertices.copy()
            unique_vertices_im = dil_edge_i * unique_vertices_im
            unique_vertices = np.unique(unique_vertices_im)
            unique_vertices = unique_vertices[unique_vertices > 0]
            v_nb = len(unique_vertices)
            new_edge_lengths = edge_i.sum()
            new_edges_coord = np.transpose(np.vstack((np.nonzero(edge_i))))
            new_edges_coord = np.hstack((new_edges_coord, np.repeat(1, new_edges_coord.shape[0])[:, None]))
            if v_nb == 1:
                start, end = unique_vertices[0], unique_vertices[0]
                self._update_edge_data(start, end, new_edge_lengths, new_edges_coord)
            elif v_nb == 2:
                # The edge loops around a group of connected vertices
                start, end = unique_vertices[0], unique_vertices[1]
                self._update_edge_data(start, end, new_edge_lengths, new_edges_coord)
                # conn_v_nb, conn_v = cv2.connectedComponents((unique_vertices_im > 0).astype(np.uint8))
                # if len(unique_vertices) == 2 and conn_v_nb == 2:
            elif v_nb > 2: # The question is: How to choose two vertices so that they link all missing pixels?
                # 1. Find every edge pixel connected to these vertices
                vertex_connected_pixels = np.nonzero(cv2.dilate((unique_vertices_im > 0).astype(np.uint8), square_33) * edge_i)
                # 2. Find the most distant pair of these
                pix1, pix2 = get_min_or_max_euclidean_pair(vertex_connected_pixels, "max")
                # 3. The two best vertices are the two nearest to these two most distant edge pixels
                unique_vertices_coord = np.transpose(np.array(np.nonzero(unique_vertices_im)))
                dist_to_pix1 = cdist(unique_vertices_coord, [pix1])
                dist_to_pix2 = cdist(unique_vertices_coord, [pix2])
                start_coord = unique_vertices_coord[dist_to_pix1.argmin(), :]
                start = np.unique(unique_vertices_im[start_coord[0], start_coord[1]])
                end_coord = unique_vertices_coord[dist_to_pix2.argmin(), :]
                end = np.unique(unique_vertices_im[end_coord[0], end_coord[1]])
                self._update_edge_data(start, end, new_edge_lengths, new_edges_coord)
            else:
                # v_nb is 0, Other edges blocked its access to vertices
                edge_im = np.zeros_like(self.numbered_vertices)
                edge_im[self.edges_coord[:, 0], self.edges_coord[:, 1]] = self.edges_coord[:, 2]
                # Find these edges
                connected_edges = dil_edge_i * edge_im
                # Identify the two conflicting pixels
                ce_coord = np.nonzero(connected_edges)
                if len(ce_coord[0]) >= 2:
                    e1_coord = ce_coord[0][0], ce_coord[1][0]
                    e2_coord = ce_coord[0][-1], ce_coord[1][-1]
                    e1_id = connected_edges[e1_coord]
                    e2_id = connected_edges[e2_coord]
                    dil_connected_edges = cv2.dilate((connected_edges > 0).astype(np.uint8), square_33)
                    # Identify the vertices connected to these conflicting pixels
                    unique_vertices_im = non_tip_vertices.copy()
                    unique_vertices_im = dil_connected_edges * unique_vertices_im
                    unique_vertices = np.unique(unique_vertices_im)
                    unique_vertices = unique_vertices[unique_vertices > 0]
                    if len(unique_vertices) >= 2:
                        start, end = unique_vertices[0], unique_vertices[-1]
                        # Try if removing conflicting pixels from these edges break their vertex connectivity
                        e1_coords = self.edge_to_coord_map[e1_id].copy()
                        e1_coords.remove(e1_coord)
                        e1v1_con = is_8_connected(self.vertex_to_coord_map[unique_vertices[0]], e1_coords)
                        e1v2_con = is_8_connected(self.vertex_to_coord_map[unique_vertices[1]], e1_coords)
                        if e1v1_con + e1v2_con:
                            # If not, remove them definitely
                            self.edge_to_coord_map[e1_id].remove(e1_coord)
                            self.edge_to_length_map[e1_id] -= 1
                            # Otherwise, the pixel will be used by two edges simultaneously
                        e2_coords = self.edge_to_coord_map[e2_id].copy()
                        e2_coords.remove(e2_coord)
                        e2v1_con = is_8_connected(self.vertex_to_coord_map[unique_vertices[0]], e2_coords)
                        e2v2_con = is_8_connected(self.vertex_to_coord_map[unique_vertices[1]], e2_coords)
                        if e2v1_con + e2v2_con:
                            self.edge_to_coord_map[e2_id].remove(e2_coord)
                            self.edge_to_length_map[e2_id] -= 1
                        # Create new edge with these two pixels to connect with the two vertices
                        new_edge_lengths += 2
                        new_edges_coord = np.vstack((new_edges_coord, [e1_coord[0], e1_coord[1], 1], [e2_coord[0], e2_coord[1], 1]))
                        self._update_edge_data(start, end, new_edge_lengths, new_edges_coord)
                    else:
                        logging.error(f"t={self.t}, One long edge is not identified: i={loop_i} of length={edge_i.sum()} close to {len(unique_vertices)} vertices.")
                else:
                    logging.error(f"t={self.t}, One long edge is not identified: i={loop_i} of length={edge_i.sum()} close to {len(unique_vertices)} vertices.")

        self.edges_coord = dict_to_coord_table(self.edge_to_coord_map)
        if self.edges_coord.shape[0] > 0:
            self.identified[self.edges_coord[:, 0], self.edges_coord[:, 1]] = 1

    def clear_areas_of_1_or_2_unidentified_pixels(self):
        """Removes 1 or 2 pixel size non-identified areas from the skeleton.

        This function checks whether small non-identified areas (1 or 2 pixels)
        can be removed without breaking the skeleton structure. It performs
        a series of operations to ensure only safe removals are made, logging
        errors if the final skeleton is not fully connected or if some unidentified pixels remain.
        """
        # Check whether the 1 or 2 pixel size non-identified areas can be removed without breaking the skel
        one_pix = np.nonzero(self.unidentified_stats[:, 4 ] <= 2)[0] # == 1)[0]
        for pix_i in one_pix: #pix_i=one_pix[0]
            skel_copy = self.pad_skeleton.copy()
            y1, y2, x1, x2 = self.unidentified_stats[pix_i, 1], self.unidentified_stats[pix_i, 1] + self.unidentified_stats[pix_i, 3], self.unidentified_stats[pix_i, 0], self.unidentified_stats[pix_i, 0] + self.unidentified_stats[pix_i, 2]
            skel_copy[y1:y2, x1:x2][self.unidentified_shapes[y1:y2, x1:x2] == pix_i] = 0
            nb1, sh1 = cv2.connectedComponents(skel_copy.astype(np.uint8), connectivity=8)
            if nb1 > 2:
                # Removing it break the skel, look for neighbors (vertices, and if necessary, edges) to identify it.
                edges = np.zeros_like(self.pad_skeleton)
                edges[self.edges_coord[:, 0], self.edges_coord[:, 1]] = self.edges_coord[:, 2]
                new_edges_coord_set = nonzero_to_set(self.unidentified_shapes == pix_i)
                new_edges_coord = coord_set_to_array(new_edges_coord_set)
                new_edge_length = len(new_edges_coord)
                connected_vertices = []
                if new_edge_length == 1:
                    # With one pixel length, look for vertices in its direct neighborhood
                    dilated_coord = dilate_coord(new_edges_coord, max_y=self.pad_skeleton.shape[0], max_x=self.pad_skeleton.shape[1])
                    connected_vertices = self.numbered_vertices[dilated_coord[:, 0], dilated_coord[:, 1]]
                    connected_vertices = connected_vertices[connected_vertices > 0]
                else:
                    # With two pixel length, find a different vertex connected to ech of them
                    dilated_coord1 = dilate_coord(new_edges_coord[0, :], max_y=self.pad_skeleton.shape[0], max_x=self.pad_skeleton.shape[1])
                    dilated_coord2 = dilate_coord(new_edges_coord[1, :], max_y=self.pad_skeleton.shape[0], max_x=self.pad_skeleton.shape[1])
                    dilated_coord = np.vstack((dilated_coord1, dilated_coord2))
                    connected_vertices1 = self.numbered_vertices[dilated_coord1[:, 0], dilated_coord1[:, 1]]
                    connected_vertices2 = self.numbered_vertices[dilated_coord2[:, 0], dilated_coord2[:, 1]]
                    connected_vertices1 = connected_vertices1[connected_vertices1 > 0]
                    connected_vertices2 = connected_vertices2[connected_vertices2 > 0]
                    if len(connected_vertices1) > 0 and len(connected_vertices2) > 0:
                        connected_vertices = [connected_vertices1[0], connected_vertices2[0]]
                if len(connected_vertices) > 1:
                    # Make the edge connect two vertices
                    start = connected_vertices[0]
                    end = connected_vertices[-1]
                    new_edges_coord = np.hstack((new_edges_coord, np.arange(1, new_edge_length + 1)[:, np.newaxis]))
                    self._update_edge_data(start, end, new_edge_length, new_edges_coord)
                else:
                    # There must be an edge in the neighborhood: increase it with these pixels
                    connected_edges = edges[dilated_coord[:, 0], dilated_coord[:, 1]]
                    connected_edges = connected_edges[connected_edges > 0]
                    self.edge_to_length_map[connected_edges[0]] += new_edge_length
                    self.edge_to_coord_map[connected_edges[0]] |= new_edges_coord_set
                self.identified[new_edges_coord[:, 0], new_edges_coord[:, 1]] = 1
            else:
                self.pad_skeleton[y1:y2, x1:x2][self.unidentified_shapes[y1:y2, x1:x2] == pix_i] = 0
        if (self.identified > 0).sum() != self.pad_skeleton.sum():
            logging.error(f"t={self.t}, Proportion of identified pixels in the skeleton: {(self.identified > 0).sum() / self.pad_skeleton.sum()}")
        self.pad_distances *= self.pad_skeleton
        del self.identified
        del self.unidentified_stats
        del self.unidentified_shapes


    def _identify_edges_connecting_a_vertex_list(self, cropped_skeleton: NDArray[np.uint8], cropped_non_tip_vertices: CoordSet, starting_vertices_coord: CoordSet) -> Tuple[NDArray[np.uint8], CoordSet]:
        """Identify edges connecting a list of vertices within a cropped skeleton.

        This function iteratively connects the closest vertices from starting_vertices_coord to their nearest neighbors,
        updating the skeleton and removing already connected vertices until no new connections can be made or
        a maximum number of connections is reached.

        Parameters
        ----------
        cropped_skeleton : ndarray of uint8
            A binary skeleton image where skeletal pixels are marked as 1.
        cropped_non_tip_vertices : CoordSet
            Coordinates of non-tip vertices in the cropped skeleton.
        starting_vertices_coord : CoordSet
            Coordinates of vertices from which to find connections.

        Returns
        -------
        cropped_skeleton : ndarray of uint8
            Updated skeleton with edges marked as 0.
        cropped_non_tip_vertices : CoordSet
            Updated list of non-tip vertices after removing those that have been connected.
        """
        explored_connexions_per_vertex = 0  # the maximal edge number that can connect a vertex
        new_connexions = True
        while new_connexions and explored_connexions_per_vertex < 5 and len(cropped_non_tip_vertices) > 0 and len(starting_vertices_coord) > 0:

            explored_connexions_per_vertex += 1
            # 1. Find the ith closest vertex to each focal vertex
            ending_vertices, new_edge_lengths_by_start, new_edge_to_coord_map = _find_closest_vertices(
                cropped_skeleton, cropped_non_tip_vertices, starting_vertices_coord)

            # In new_edge_lengths, zeros are duplicates and nan are lone vertices (from starting_vertices_coord)
            # Find out which starting_vertices_coord should be kept and which one should be used to save edges
            # no_new_connexion = np.isnan(new_edge_lengths)
            # no_found_connexion = np.logical_or(no_new_connexion, new_edge_lengths == 0)
            # found_connexion = np.logical_not(no_found_connexion)
            valid_connections = {
                start: end
                for start, end in ending_vertices.items()
                if not np.isnan(new_edge_lengths_by_start.get(start, np.nan))
                   and new_edge_lengths_by_start.get(start, 0.0) > 0
            }

            if not valid_connections:
                new_connexions = False
                continue

            # Any vertex_to_vertex_connexions must be analyzed only once. We remove them with the non-connectable vertices
            # vertex_to_vertex_connexions = new_edge_lengths == 1
            vertex_to_vertex_connexions = {
                start
                for start, length in new_edge_lengths_by_start.items()
                if length == 1
            }

            # Save edge data
            start_labels = []
            end_labels = []
            new_edge_lengths = []

            for start, end in valid_connections.items():
                start_labels.append(self.numbered_vertices[start[0], start[1]])
                end_labels.append(self.numbered_vertices[end[0], end[1]])
                new_edge_lengths.append(new_edge_lengths_by_start[start])
            new_edges_coord = dict_to_coord_table(new_edge_to_coord_map)
            self._update_edge_data(
                np.array(start_labels, dtype=np.uint32),
                np.array(end_labels, dtype=np.uint32),
                np.array(new_edge_lengths, dtype=np.float64),
                new_edges_coord,
            )

            no_new_connexion = {
                start
                for start, length in new_edge_lengths_by_start.items()
                if np.isnan(length)
            }
            vertices_to_crop = no_new_connexion | vertex_to_vertex_connexions

            # Remove non-connectable and connected_vertices from:
            cropped_non_tip_vertices -= vertices_to_crop
            starting_vertices_coord -= vertices_to_crop

            if new_edges_coord.shape[0] > 0:
                # Update cropped_skeleton to not identify each edge more than once
                cropped_skeleton[new_edges_coord[:, 0], new_edges_coord[:, 1]] = 0
            vertices_to_crop_arr = coord_set_to_array(vertices_to_crop)
            # And the starting vertices that cannot connect anymore
            if vertices_to_crop_arr.shape[0] > 0:
                cropped_skeleton[vertices_to_crop_arr[:, 0], vertices_to_crop_arr[:, 1]] = 0

            found_ends = set(valid_connections.values())
            if self.new_level_vertices is None:
                self.new_level_vertices = found_ends
            else:
                self.new_level_vertices |= found_ends

        return cropped_skeleton, cropped_non_tip_vertices

    def _update_edge_data(self, start, end, new_edge_lengths, new_edge_pixels):
        """
        Update edge data by expanding existing arrays with new edges.

        This method updates the internal edge data structures (lengths,
        labels, and pixel coordinates) by appending new edges.

        Parameters
        ----------
        start : int or ndarray
            Starting vertex label(s).
        end : int or ndarray
            Ending vertex label(s).
        new_edge_lengths : float or ndarray
            Edge length(s).
        new_edge_pixels : CoordSet, dict[int, CoordSet], or ndarray
            Edge pixels. If ndarray, expected rows are (y, x, local_edge_id).
        """
        if isinstance(start, np.ndarray):
            starts = start.astype(np.uint32, copy=False)
        else:
            starts = np.array([start], dtype=np.uint32)
        if isinstance(end, np.ndarray):
            ends = end.astype(np.uint32, copy=False)
        else:
            ends = np.array([end], dtype=np.uint32)
        if isinstance(new_edge_lengths, np.ndarray):
            lengths = np.asarray(new_edge_lengths, dtype=np.float64)
        else:
            lengths = np.array([new_edge_lengths], dtype=np.float64)

        if isinstance(new_edge_pixels, np.ndarray):
            edge_pixels_by_local_id = {}
            if new_edge_pixels.shape[0] > 0:
                for local_edge_id in np.unique(new_edge_pixels[:, 2]):
                    edge_pixels_by_local_id[int(local_edge_id)] = coord_array_to_set(
                        new_edge_pixels[new_edge_pixels[:, 2] == local_edge_id, :2]
                    )
        elif isinstance(new_edge_pixels, dict):
            edge_pixels_by_local_id = new_edge_pixels
        else:
            edge_pixels_by_local_id = {1: set(new_edge_pixels)}

        first_new_edge_id = max(self.edge_to_vertices_map.keys(), default=0) + 1
        next_edge_id = first_new_edge_id

        for offset, (s, e, length) in enumerate(zip(starts, ends, lengths), start=0):
            local_edge_id = offset + 1
            edge_pixels = edge_pixels_by_local_id.get(local_edge_id, set())

            # prevents exact duplicate insertion
            edge_key = (
                frozenset((int(s), int(e))),
                frozenset(edge_pixels),
            )
            if edge_key in self.detected_edge_keys:
                continue

            self.edge_to_vertices_map[next_edge_id] = (int(s), int(e))
            self.edge_to_length_map[next_edge_id] = float(length)
            self.edge_to_coord_map[next_edge_id] = edge_pixels
            self.detected_edge_keys.add(edge_key)

            next_edge_id += 1

    def clear_edge_duplicates(self):
        """
        Remove duplicate edges by checking vertices and coordinates.

        This method identifies and removes duplicate edges based on their vertex labels
        and pixel coordinates. It scans through the edge attributes, compares them,
        and removes duplicates if they are found.
        It catches anything introduced by legacy array surgery or unexpected paths.
        """
        # 1. Find all edges linking two identical vertices
        # 2. Clear them when their coordinates are identical
        vertices_to_edges_map = {}
        edges_to_remove = []
        for edge_id, v_names in self.edge_to_vertices_map.items():
            v_names_set = tuple(set(v_names))
            # If the (pair of) vertex is already mapped to one or several edge
            if v_names_set in vertices_to_edges_map:
                # Compare the edge coordinates with the coordinates of every edge associated with this vertex
                edge_i_coord = self.edge_to_coord_map.get(edge_id, set())
                for edge_j in vertices_to_edges_map[v_names_set]:
                    edge_j_coord = self.edge_to_coord_map.get(edge_j, set())
                    if edge_i_coord == edge_j_coord:
                        # Set them as removed when the coordinates match
                        edges_to_remove.append(edge_id)
                # Always add the current edge to the vertices_to_edges_map to not miss any comparison
                vertices_to_edges_map[v_names_set].append(edge_id)
            else:
                vertices_to_edges_map[v_names_set] = [edge_id]


        for edge_id in set(edges_to_remove):
            self.edge_to_vertices_map.pop(edge_id, None)
            self.edge_to_length_map.pop(edge_id, None)
            self.edge_to_coord_map.pop(edge_id, None)

        # Rebuild detected_edge_keys
        self.detected_edge_keys = {
            (
                frozenset(self.edge_to_vertices_map[edge_id]),
                frozenset(self.edge_to_coord_map.get(edge_id, set())),
            )
            for edge_id in self.edge_to_vertices_map
        }

    def clear_vertices_connecting_2_edges(self):
        """
        Remove vertices connecting exactly two edges and update edge-related attributes.

        This method identifies vertices that are connected to exactly 2 edges,
        renames edges, updates edge lengths and vertex coordinates accordingly.
        It also removes the corresponding vertices from non-tip vertices list.
        """
        # What do we need:
        # Count how many times each vertex connect one edge
        # Get the vertex id of those appearing twice
        # Discard cases where vertices link normal edges and loop
        # Update edge_to_vertices_map, edge_to_coords_map, edge_to_length_map
        vertex_to_edges_map = {}
        for edge_id, v_names in self.edge_to_vertices_map.items():
            for v_name in v_names:
                if v_name in vertex_to_edges_map:
                    vertex_to_edges_map[v_name].append(edge_id)
                else:
                    vertex_to_edges_map[v_name] = [edge_id]
        vertices_to_clear = []
        for k,v in vertex_to_edges_map.items():
            if len(v)==2:
                vertices_to_clear.append(k)
        lost_edges = []
        for vertex_to_clear in vertices_to_clear:  # vertex_to_clear = vertices_to_clear[1]
            # Get its two edges
            edges = vertex_to_edges_map[vertex_to_clear]
            # Get the two other vertices connected by these two edges
            v_names = np.array(self.edge_to_vertices_map.get(edges[0]) + self.edge_to_vertices_map.get(edges[1]))
            v_names = v_names[v_names != vertex_to_clear]

            # Keep the longest edge label
            is_longer_edge = self.edge_to_length_map[edges[0]] >= self.edge_to_length_map[edges[1]]
            kept_edge = edges[1 - is_longer_edge]
            lost_edge = edges[is_longer_edge]
            lost_edges.append(lost_edge)

            # Update vertex_to_edges_map to avoid gaps when clearing two connected vertices
            vertex_to_update = np.array(self.edge_to_vertices_map[lost_edge])
            vertex_to_update = vertex_to_update[vertex_to_update != vertex_to_clear]
            vertex_to_edges_map[vertex_to_update[0]].append(kept_edge)
            if lost_edge in vertex_to_edges_map[vertex_to_update[0]]:
                vertex_to_edges_map[vertex_to_update[0]].remove(lost_edge)

            # 1. Modify edge_to_length_map
            # Add the removed edge length to the kept edge length (minus 2, corresponding to the removed vertex)
            self.edge_to_length_map[kept_edge] += self.edge_to_length_map[lost_edge]

            # 2. Modify edge_to_vertices_map
            # Rename the vertex of the kept edge in edge_to_vertices_map
            self.edge_to_vertices_map[kept_edge] = v_names[0], v_names[1]

            # 3. Modify non_tip_vertices
            # Remove the useless vertex from non_tip_vertices set
            vY, vX = self.vertex_to_coord_map[vertex_to_clear]
            self.non_tip_vertices.discard((int(vY), int(vX)))
            # 2. Modify edge_to_coord_map
            self.edge_to_coord_map[kept_edge] = self.edge_to_coord_map[kept_edge].union(self.edge_to_coord_map[lost_edge]).union([(int(vY), int(vX))])

            # 4. Modify vertex_to_coord_map
            # Remove the useless vertex from vertex_to_coord_map
            self.vertex_to_coord_map.pop(vertex_to_clear)
        for lost_edge in np.unique(lost_edges):
            # Remove the corresponding edge length from the map
            self.edge_to_length_map.pop(lost_edge)
            # Remove the removed edge from the edge_to_vertices_map
            self.edge_to_vertices_map.pop(lost_edge)
            self.edge_to_coord_map.pop(lost_edge)

        # Sometimes, clearing vertices connecting 2 edges can create edge duplicates, so:
        self.clear_edge_duplicates()
        self.edges_coord = dict_to_coord_table(self.edge_to_coord_map)

    def _remove_padding(self):
        """
        Removes padding from various coordinate arrays.

        This method adjusts the coordinates of edge pixels, tips,
        and non-tip vertices by subtracting 1 from their x and y values.
        It also removes padding from the skeleton, distances, and vertices
        using the `remove_padding` function.
        """
        if not self.padding_removed:
            if self.edges_coord.shape[0] > 0:
                self.edges_coord[:, :2] -= 1

            self.edge_to_coord_map = unpad_edge_to_coord_map(self.edge_to_coord_map)

            self.tips_coord = unpad_coord_set(self.tips_coord)
            self.non_tip_vertices = unpad_coord_set(self.non_tip_vertices)
            self.vertex_to_coord_map = unpad_coord_dict_values(self.vertex_to_coord_map)

            self.skeleton, self.distances, self.numbered_vertices = remove_padding(
            	[self.pad_skeleton, self.pad_distances, self.numbered_vertices])
            self.padding_removed = True


    def _validate_unpadded_coordinates(self) -> None:
        """Debug helper: ensure coordinates fit inside unpadded arrays."""
        if not self.padding_removed:
            return

        h, w = self.distances.shape

        for name, coords in (
                ("tips_coord", self.tips_coord),
                ("non_tip_vertices", self.non_tip_vertices),
        ):
            bad = [(y, x) for y, x in coords if y < 0 or x < 0 or y >= h or x >= w]
            if bad:
                raise ValueError(f"{name} contains out-of-bounds unpadded coordinates: {bad[:5]}")

        for edge_id, coords in self.edge_to_coord_map.items():
            bad = [(y, x) for y, x in coords if y < 0 or x < 0 or y >= h or x >= w]
            if bad:
                raise ValueError(f"edge_to_coord_map[{edge_id}] contains out-of-bounds coordinates: {bad[:5]}")


    def make_vertex_table(self, origin: NDArray[np.uint8]=None, pseudopod_areas: NDArray=None):
        """
        Generate a table for the vertices.

        This method constructs and returns a 2D NumPy array holding information
        about all vertices. Each row corresponds to one vertex identified either
        by its coordinates in `self.tips_coord` or `self.non_tip_vertices`. The
        array includes additional information about each vertex, including whether
        they are food vertices, growing areas, and connected components.

        Parameters
        ----------
        origin : tuple or ndarray, optional
            Coordinates or binary map to identify food vertices. Default is `None`.
        pseudopod_areas : tuple or ndarray, optional
            Coordinates or binary map to identify growing regions. Default is `None`.

        Notes
        -----
            The method updates the instance attribute `self.vertices_coord` with
            the generated vertex information.
        """
        self._remove_padding()

        tips_arr = coord_set_to_array(self.tips_coord, dtype=np.int64)
        non_tip_arr = coord_set_to_array(self.non_tip_vertices, dtype=np.int64)

        self.vertices_coord = np.zeros((tips_arr.shape[0] + non_tip_arr.shape[0], 6), dtype=np.int64)
        if tips_arr.shape[0] > 0:
            self.vertices_coord[:tips_arr.shape[0], :2] = tips_arr
            self.vertices_coord[:tips_arr.shape[0], 2] = self.numbered_vertices[tips_arr[:, 0], tips_arr[:, 1]]
            self.vertices_coord[:tips_arr.shape[0], 3] = 1
        if non_tip_arr.shape[0] > 0:
            self.vertices_coord[tips_arr.shape[0]:, :2] = non_tip_arr
            self.vertices_coord[tips_arr.shape[0]:, 2] = self.numbered_vertices[non_tip_arr[:, 0], non_tip_arr[:, 1]]

        if origin is not None:
            if isinstance(origin, tuple) or origin.shape[0] == 2:
                food_vertices = self.numbered_vertices[origin[0], origin[1]]
            elif origin.shape[1] == 2:
                food_vertices = self.numbered_vertices[origin[:, 0], origin[:, 1]]
            else:
                food_vertices = self.numbered_vertices[origin > 0]
            food_vertices = food_vertices[food_vertices > 0]
            self.vertices_coord[np.isin(self.vertices_coord[:, 2], food_vertices), 4] = 1

        if pseudopod_areas is not None:
            if isinstance(pseudopod_areas, tuple) or pseudopod_areas.shape[0] == 2:
                growing = self.numbered_vertices[pseudopod_areas[0], pseudopod_areas[1]]
            elif pseudopod_areas.shape[1] == 2:
                growing = self.numbered_vertices[pseudopod_areas[:, 0], pseudopod_areas[:, 1]]
            else:
                growing = self.numbered_vertices[pseudopod_areas > 0]
            growing = growing[growing > 0]
            if len(growing) > 0:
                self.vertices_coord[np.isin(self.vertices_coord[:, 2], growing), 4] = 2

        nb, sh, stats, cent = cv2.connectedComponentsWithStats((self.numbered_vertices > 0).astype(np.uint8))
        for i, v_i in enumerate(np.nonzero(stats[:, 4] > 1)[0][1:]):
            v_labs = self.numbered_vertices[sh == v_i]
            for v_lab in v_labs: # v_lab = v_labs[0]
                self.vertices_coord[self.vertices_coord[:, 2] == v_lab, 5] = 1

    def make_edge_table(self, greyscale: NDArray[np.uint8], compute_BC: bool=False):
        """
        Generate edge table with length and average intensity information.

        This method processes the vertex coordinates, calculates lengths
        between vertices for each edge, and computes average width and intensity
        along the edges. Additionally, it computes edge betweenness centrality
        for each vertex pair.

        Parameters
        ----------
        greyscale : ndarray of uint8
            Grayscale image.
        """
        self._remove_padding()
        self._validate_unpadded_coordinates() # DEBUG
        if not hasattr(self, "vertices_coord"):
            raise RuntimeError("make_vertex_table() must be called before make_edge_table().")
        col_nb = 6
        if compute_BC:
            col_nb += 1
        self.edges_to_vertices = np.zeros((len(self.edge_to_vertices_map), col_nb), float)  # edge_id, vertex1, vertex2, length, average_width, int, BC
        im_mean_int = greyscale.mean()
        im_int_std = greyscale.std()
        non_graph_mask = np.ones_like(greyscale, dtype=np.bool)
        non_graph_mask[self.edges_coord[:, 0], self.edges_coord[:, 1]] = 0
        lighter_background: bool = False
        if non_graph_mask.any() and not non_graph_mask.all():
            lighter_background = greyscale[non_graph_mask].mean() > greyscale[self.edges_coord[:, 0], self.edges_coord[:, 1]].mean()

        for idx, (edge_id, vertices) in enumerate(self.edge_to_vertices_map.items()):
            self.edges_to_vertices[idx, 0] = edge_id
            self.edges_to_vertices[idx, 1:3] = vertices
            v1_id, v2_id = vertices
            edge_pixels = self.edge_to_coord_map.get(edge_id, set())

            edge_coord = coord_set_to_array(edge_pixels)
            edge_length = edge_coord.shape[0]
            self.edges_to_vertices[idx, 3] = edge_length
            if edge_length > 0:
                pix_widths = self.distances[edge_coord[:, 0], edge_coord[:, 1]]
                pix_ints = greyscale[edge_coord[:, 0], edge_coord[:, 1]]
            else:
                pix_widths = np.zeros(0, dtype=np.float64)
                pix_ints = np.zeros(0, dtype=greyscale.dtype)

            v1_coord = self.vertex_to_coord_map[v1_id]
            v2_coord = self.vertex_to_coord_map[v2_id]

            v1_width = self.distances[v1_coord[0], v1_coord[1]]
            v2_width = self.distances[v2_coord[0], v2_coord[1]]

            if not np.isnan(v1_width):
                pix_widths = np.append(pix_widths, v1_width)
            if not np.isnan(v2_width):
                pix_widths = np.append(pix_widths, v2_width)

            self.edges_to_vertices[idx, 4] = pix_widths.mean() if pix_widths.size > 0 else np.nan

            v1_int = greyscale[v1_coord[0], v1_coord[1]]
            v2_int = greyscale[v2_coord[0], v2_coord[1]]
            mean_int = np.append(pix_ints, (v1_int, v2_int)).mean()
            if lighter_background:
                self.edges_to_vertices[idx, 5] = im_mean_int - mean_int / im_int_std
            else:
                self.edges_to_vertices[idx, 5] = mean_int - im_mean_int / im_int_std
        if compute_BC:
            G = nx.Graph()
            G.add_edges_from(self.edge_to_vertices_map.values())
            e_bc = nx.edge_betweenness_centrality(G, seed=0)
            # Map unordered edge -> list of labels
            edge_to_labels = {}
            for label, (u, v) in self.edge_to_vertices_map.items():
                key = frozenset((u, v))  # undirected edge
                edge_to_labels.setdefault(key, []).append(label)

            # Update self.edges_to_vertices
            for (u, v), bc in e_bc.items():
                labels = edge_to_labels.get(frozenset((u, v)), [])

                for label in labels:
                    self.edges_to_vertices[self.edges_to_vertices[:, 0] == label, 6] = bc

    def test_graph_extraction(self):

        vertex_connectivity_message = f"Good vertex connectivity: no vertex is connected to 2 edges"
        if len(self.edge_to_vertices_map) > 2:
            v_labels, v_counts = np.unique(list(self.edge_to_vertices_map.values()), return_counts=True)
            vertices2 = v_labels[v_counts == 2]
            if vertices2.any():
                vertex_connectivity_message = f"Wrong vertex connectivity: at time={self.t}, vertices={vertices2} are connected to 2 edges"
        print(vertex_connectivity_message)

        vertices_to_edges_map = {}
        edges_to_remove = []
        for edge_id, v_names in self.edge_to_vertices_map.items():
            v_names_set = tuple(set(v_names))
            # If the (pair of) vertex is already mapped to one or several edge
            if v_names_set in vertices_to_edges_map:
                # Compare the edge coordinates with the coordinates of every edge associated with this vertex
                edge_i_coord = self.edge_to_coord_map.get(edge_id, set())
                for edge_j in vertices_to_edges_map[v_names_set]:
                    edge_j_coord = self.edge_to_coord_map.get(edge_j, set())
                    if edge_i_coord == edge_j_coord:
                        # Set them as removed when the coordinates match
                        edges_to_remove.append(edge_id)
                # Always add the current edge to the vertices_to_edges_map to not miss any comparison
                vertices_to_edges_map[v_names_set].append(edge_id)
            else:
                vertices_to_edges_map[v_names_set] = [edge_id]
        same_vertices_different_paths = {}
        for vertices, edges in vertices_to_edges_map.items():
            if len(edges) > 1:
                same_vertices_different_paths[vertices] = edges
        edges_duplicates_message = f"Good edge mapping: none of them are true duplicates, {len(same_vertices_different_paths)} are false duplicate (different paths). False duplicate edges to vertex pair: {same_vertices_different_paths}"
        if len(edges_to_remove) > 0:
            edges_duplicates_message = f"Wrong edge mapping: {len(edges_to_remove)} are true duplicates, {len(same_vertices_different_paths)} are false duplicate (different paths). \nTrue duplicates: {edges_to_remove} \nFalse duplicate edges to vertex pair: {same_vertices_different_paths}"
        print(edges_duplicates_message)

def _find_closest_vertices(skeleton: NDArray[np.uint8], all_vertices_coord: CoordSet, starting_vertices_coord: CoordSet) -> Tuple[dict[Coord, Coord], dict[Coord, float], dict[int, CoordSet]]:
    """
    Find the closest vertices in a skeleton graph.

    This function performs a breadth-first search (BFS) from each starting vertex to find the nearest branching
    vertex in a skeleton graph. It returns the coordinates of the ending vertices, edge lengths,
    and the coordinates of all pixels along each edge.

    Parameters
    ----------
    skeleton : ndarray of uint8
        The skeleton graph represented as a binary image.
    all_vertices_coord : CoordSet
        Coordinates of all branching vertices in the skeleton.
    starting_vertices_coord : CoordSet
        Coordinates of the starting vertices from which to search.

    Returns
    -------
    ending_vertices : dict[Coord, Coord]
        Mapping: start_coord -> end_coord.
    edge_lengths : dict[Coord, float]
        Mapping: start_coord -> edge length. Missing/lone vertices get np.nan.
    edge_pixels : dict[int, CoordSet]
        Mapping: edge_id -> set of edge pixel coordinates, excluding both endpoint vertices.

    Examples
    --------
    >>> skeleton=cropped_skeleton; all_vertices_coord=cropped_non_tip_vertices
    >>> skeleton = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0]])
    >>> all_vertices_coord = np.array([[1, 1], [3, 1]])
    >>> starting_vertices_coord = np.array([[1, 1]])
    >>> ending_vertices, edge_lengths, edge_pixels = _find_closest_vertices(skeleton, all_vertices_coord, starting_vertices_coord)
    >>> print(ending_vertices)
    [[3 1 1]]
    >>> print(edge_lengths)
    [2.]
    >>> print(edge_pixels)
    [[2 1 1]]
    """
    if not isinstance(all_vertices_coord, set):
        all_vertices_coord = coord_array_to_set(all_vertices_coord)
    if not isinstance(starting_vertices_coord, set):
        starting_vertices_coord = coord_array_to_set(starting_vertices_coord)

    # Convert branching vertices to set for quick lookup
    branch_set = all_vertices_coord
    ending_vertices: dict[Coord, Coord] = {}
    edge_lengths: dict[Coord, float] = {}
    edge_pixels: dict[int, CoordSet] = {}

    visited = np.zeros(skeleton.shape, dtype=np.uint64)
    visit_id = 0
    edge_i = 0

    previous_connections: set[tuple[frozenset[Coord], frozenset[Coord]]] = set()

    for start in sorted(starting_vertices_coord):
        tip_y, tip_x = start
        parent: dict[Coord, Coord | None] = {}
        q = deque()

        q.append(start)
        visit_id += 1
        visited[tip_y, tip_x] = visit_id
        parent[start] = None
        found_vertex = None

        while q:
            r, c = q.popleft()
            current = (r, c)

            if current in branch_set and current != start:
                found_vertex = current
                break

            for dr, dc in neighbors_8:
                nr, nc = r + dr, c + dc
                if (
                        0 <= nr < skeleton.shape[0]
                        and 0 <= nc < skeleton.shape[1]
                        and visited[nr, nc] != visit_id
                        and skeleton[nr, nc] > 0
                ):
                    neighbor = (nr, nc)
                    visited[nr, nc] = visit_id
                    parent[neighbor] = current
                    q.append(neighbor)

        if found_vertex is None:
            edge_lengths[start] = np.nan
            continue

        path = []
        current = found_vertex
        while current is not None:
            path.append(current)
            current = parent[current]

        path_pixels = set(path[1:-1])
        connection_key = (frozenset((start, found_vertex)), frozenset(path_pixels))
        if connection_key in previous_connections:
            edge_lengths[start] = 0.0
            continue

        previous_connections.add(connection_key)
        edge_i += 1
        ending_vertices[start] = found_vertex
        edge_pixels[edge_i] = path_pixels
        edge_lengths[start] = float(len(path) - 1)

    return ending_vertices, edge_lengths, edge_pixels



def _add_central_contour(pad_skeleton: NDArray[np.uint8], pad_distances: NDArray[np.float64], pad_origin: NDArray[np.uint8], pad_network: NDArray[np.uint8], pad_origin_centroid: NDArray[np.int64]) -> Tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.uint8]]:
    """
    Add a central contour to the skeleton while preserving distances.

    This function modifies the input skeleton and distance arrays by adding a
    central contour around an initial shape, updating the skeleton to include this new contour, and
    preserving the distance information.

    Parameters
    ----------
    pad_skeleton : ndarray of uint8
        The initial skeleton.
    pad_distances : ndarray of float64
        The distance array corresponding to the input skeleton.
    pad_origin : ndarray of uint8
        Array representing origin points in the image.
    pad_network : ndarray of uint8
        Network structure array used to find contours in the skeleton.
    pad_origin_centroid : ndarray
        Centroids of origin points.

    Returns
    -------
    out : tuple(ndarray of uint8, ndarray of float64, ndarray of uint8)
        Tuple containing the new skeleton, updated distance array,
        and origin contours.
    """
    pad_net_contour = get_contours(pad_network)

    # Make a hole at the skeleton center and find the vertices connecting it
    holed_skeleton = pad_skeleton * (1 - pad_origin)
    pad_vertices, pad_tips = get_vertices_and_tips_from_skeleton(pad_skeleton)
    ite = 20
    dil_origin = cv2.dilate(pad_origin, rhombus_55, iterations=ite)
    im_border = 1 - image_borders(pad_network.shape)
    while np.any(dil_origin * im_border):
        ite -= 1
        dil_origin = cv2.dilate(pad_origin, rhombus_55, iterations=ite)
    pad_vertices *= dil_origin
    connecting_pixels = np.transpose(np.array(np.nonzero(pad_vertices)))

    skeleton_without_vertices = pad_skeleton.copy()
    skeleton_without_vertices[pad_vertices > 0] = 0

    # Previously was connected to the center of the shape.
    line_coordinates = get_all_line_coordinates(pad_origin_centroid, connecting_pixels)
    with_central_contour = holed_skeleton.copy()
    for vertex, new_edge in zip(connecting_pixels, line_coordinates): # nei = 65; new_edge=line_coordinates[nei]
        new_edge_im = np.zeros_like(pad_origin)
        new_edge_im[new_edge[:, 0], new_edge[:, 1]] = 1
        if not np.any(new_edge_im * pad_net_contour) and not np.any(new_edge_im * skeleton_without_vertices):# and not np.any(new_edge_im * holed_skeleton):
            with_central_contour[new_edge[:, 0], new_edge[:, 1]] = 1
    # Add dilated contour
    pad_origin_contours = get_contours(pad_origin)
    with_central_contour *= (1 - pad_origin)
    with_central_contour += pad_origin_contours
    if np.any(with_central_contour == 2):
        with_central_contour[with_central_contour > 0] = 1

    # show(dil_origin * with_central_contour)
    # Capture only the new contour and its neighborhood, get its skeleton and update the final skeleton
    new_contour = dil_origin * with_central_contour
    dil_im_border = cv2.dilate(im_border, cross_33, iterations=1)
    if not np.any(new_contour * dil_im_border):
        new_contour = cv2.morphologyEx(new_contour, cv2.MORPH_CLOSE, square_33)
    new_contour = medial_axis(new_contour).astype(np.uint8)
    new_skeleton = with_central_contour * (1 - dil_origin)
    new_skeleton += new_contour
    new_pixels = np.logical_and(pad_distances == 0, new_skeleton == 1)
    new_pix_coord = np.transpose(np.array(np.nonzero(new_pixels)))
    dist_coord = np.transpose(np.array(np.nonzero(pad_distances)))

    dist_from_dist = cdist(new_pix_coord[:, :], dist_coord)
    for np_i, dist_i in enumerate(dist_from_dist): # dist_i=dist_from_dist[0]
        close_i = dist_i.argmin()
        pad_distances[new_pix_coord[np_i, 0], new_pix_coord[np_i, 1]] = pad_distances[dist_coord[close_i, 0], dist_coord[close_i, 1]]

    # Update distances
    pad_distances *= new_skeleton

    dil_pad_origin_contours = cv2.dilate(pad_origin_contours, cross_33, iterations=1)
    new_pad_origin_contours = dil_pad_origin_contours * new_skeleton
    new_pad_origin_contours += pad_origin
    new_pad_origin_contours[new_pad_origin_contours > 0] = 1
    new_pad_origin_contours = get_contours(new_pad_origin_contours)
    nb, sh = cv2.connectedComponents(new_pad_origin_contours)

    new_skeleton[new_pad_origin_contours > 0] = 1
    if nb > 2:
        new_pad_origin_contours = cv2.morphologyEx(new_pad_origin_contours, cv2.MORPH_CLOSE, square_33, iterations=1)
        nb, sh = cv2.connectedComponents(new_pad_origin_contours)
        current_contour_coord = np.argwhere(new_pad_origin_contours)
        cnv4, cnv8 = get_neighbor_comparisons(new_pad_origin_contours)
        potential_tips = get_terminations_and_their_connected_nodes(new_pad_origin_contours, cnv4, cnv8)
        tips_coord = np.transpose(np.array(np.nonzero(potential_tips)))
        ending_vertices_coord, edge_lengths, edge_pixels = _find_closest_vertices(pad_origin, current_contour_coord, tips_coord)
        edges_coords = dict_to_coord_table(edge_pixels)
        if edges_coords.shape[0] > 0:
            new_potentials = np.unique(edges_coords[:, 2])
            for new_pot in new_potentials:
                edge_coord = edges_coords[edges_coords[:, 2] == new_pot, :2]
                test = new_pad_origin_contours.copy()
                test[edge_coord[:, 0], edge_coord[:, 1]] = 1
                new_nb, sh = cv2.connectedComponents(test)
                if new_nb < nb:
                    new_pad_origin_contours[edge_coord[:, 0], edge_coord[:, 1]] = 1

    pad_origin_contours = new_pad_origin_contours
    pad_distances[pad_origin_contours > 0] = np.nan

    return new_skeleton, pad_distances, pad_origin_contours

def window_on_edge(dims, edges, vertices, edge_id=None, vertex_id=None, padding: int = 5):
    """Shows the neighborhood of particular edges or vertices in a zoomed matrix"""
    # edges, vertices=e_t.copy(), v_t.copy()
    # edges, vertices=self.edge_to_coord_map.copy(), vertex_to_coord_map.copy()
    if isinstance(vertices, dict):
        vertices = dict_to_coord_table(vertices)
    if isinstance(edges, dict):
        edges = dict_to_coord_table(edges)
    dim_nb = 2
    if isinstance(edges, pd.DataFrame):
        if 't' in edges.columns:
            dim_nb += 1
        edges = np.array(edges.iloc[:, :dim_nb + 1])
        vertices = np.array(vertices.iloc[:, :dim_nb + 1])
    edge_coord = {}
    vertex_coord = {}
    graph_im = np.zeros(dims, dtype=np.uint32)
    if edge_id is not None:
        edge_coord = edges[edges[:, dim_nb] == edge_id, :]
        graph_im[edge_coord[:, 0], edge_coord[:, 1]] = edge_id
    if vertex_id is not None:
        if np.isscalar(vertex_id):
            vertex_coord = vertices[vertices[:, dim_nb] == vertex_id, :]
        else:
            vertex_coord = vertices[vertices[:, dim_nb] == vertex_id[0], :]
            for v_id in vertex_id[1:]:
                vertex_coord = np.vstack((vertex_coord, vertices[vertices[:, dim_nb] == v_id, :]))
        graph_im[vertex_coord[:, 0], vertex_coord[:, 1]] = vertex_coord[:, dim_nb]
    if not graph_im.any():
        print(f'Empty image')
        win_coord = np.zeros(4, np.uint8)
    else:
        win_coord = zoom_on_nonzero(graph_im, padding=padding)
        graph_im[edges[:, 0], edges[:, 1]] = edges[:, dim_nb]
        graph_im[vertices[:, 0], vertices[:, 1]] = vertices[:, dim_nb]
        if edge_id is not None:
            graph_im[edges[:, 0], edges[:, 1]] = 111
            graph_im[edge_coord[:, 0], edge_coord[:, 1]] = edge_coord[:, dim_nb]
        if vertex_id is not None:
            graph_im[vertices[:, 0], vertices[:, 1]] = 222
            graph_im[vertex_coord[:, 0], vertex_coord[:, 1]] = vertex_coord[:, dim_nb]
    return graph_im[win_coord[0]:win_coord[1], win_coord[2]:win_coord[3]]

def print_unknown_and_unused_vertices(edges_to_vertices, vertices, info: str=''):
    """Check whether each vertex label exists in both tables"""
    if isinstance(edges_to_vertices, pd.DataFrame):
        used_vertices = set(edges_to_vertices["vertex1"]) | set(edges_to_vertices["vertex2"])
    else:
        used_vertices = set(edges_to_vertices[:, 1]) | set(edges_to_vertices[:, 2])
    if isinstance(vertices, pd.DataFrame):
        known_vertices = set(vertices["vertex_id"])
    else:
        known_vertices = set(vertices[:, 2])
    unknown = used_vertices - known_vertices
    if unknown:
        print(f"{info}vertices table misses vertices: {list(unknown)[:10]}")
    unused = known_vertices - used_vertices
    if unused:
        print(f"{info}edges_to_vertices table misses vertices: {list(unused)[:10]}")

def print_unknown_and_unused_edges(edges_to_vertices, edges, info: str=''):
    """Check whether each edge label exists in both tables"""
    e_coord = edges.copy()
    if isinstance(edges_to_vertices, pd.DataFrame):
        used_edge = set(edges_to_vertices['edge_id'])
    else:
        used_edge = set(edges_to_vertices[:, 0])
    if isinstance(e_coord, pd.DataFrame):
        if 't' in e_coord.columns:
            del e_coord['t']
        known_edge = set(e_coord.iloc[:, 2])
    else:
        known_edge = set(e_coord[:, 2])
    unknown = used_edge - known_edge
    if unknown:
        if isinstance(edges_to_vertices, pd.DataFrame):
            null_len = set(edges_to_vertices.loc[edges_to_vertices['length'] == 0, 'edge_id'])
        else:
            null_len = set(edges_to_vertices[edges_to_vertices[:, 3] == 0, 0])
        unknown -= null_len
        if unknown:
            print(f"{info}edges table misses edges: {list(unknown)[:10]}")
    unused = known_edge - used_edge
    if unused:
        print(f"{info}edges_to_vertices table misses edges: {list(unused)[:10]}")

def print_graph_disconnections(dims, edges, vertices, edges_to_vertices, info: str=''):
    """Look for disconnections in a graph and print neighboring edge labels"""
    v_coord = vertices.copy()
    e_coord = edges.copy()
    if e_coord.shape[0] > 0:
        if isinstance(e_coord, pd.DataFrame):
            if 't' in e_coord.columns:
                del e_coord['t']
            e_coord = np.array(e_coord.iloc[:, :3])
        if isinstance(v_coord, pd.DataFrame):
            if 't' in v_coord.columns:
                del v_coord['t']
            v_coord = np.array(v_coord.iloc[:, :3])
        graph_im = np.zeros(dims, dtype=np.uint8)
        graph_im[e_coord[:, 0], e_coord[:, 1]] = 1
        graph_im[v_coord[:, 0], v_coord[:, 1]] = 1
        nb, c_im = cv2.connectedComponents(graph_im)
        if nb == 0:
            print(f'{info}Empty image')
        elif nb > 2:
            edges_im = np.zeros(dims, dtype=np.uint32)
            edges_im[e_coord[:, 0], e_coord[:, 1]] = e_coord[:, 2]
            edges_labels = []
            for _i in range(2, nb):
                edges_labels.append(edges_im[c_im == _i][0])
            print(f'{info}Using edges and vertices tables, the graph is not connected, potential edges near disconnections are: {edges_labels}')
    if edges_to_vertices.shape[0] > 0:
        if isinstance(edges_to_vertices, pd.DataFrame):
            vertex1, vertex2 = edges_to_vertices["vertex1"], edges_to_vertices["vertex2"]
        else:
            vertex1, vertex2 = edges_to_vertices[:, 1], edges_to_vertices[:, 2]
        adjacency = defaultdict(set)
        for u, v in zip(vertex1, vertex2):
            adjacency[u].add(v)
            adjacency[v].add(u)
        used_vertices = set(vertex1) | set(vertex2)
        seen = set()
        stack = [next(iter(used_vertices))]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(adjacency[u] - seen)

        if seen != used_vertices:
            disconnected_vertices = used_vertices - seen
            print(f'{info}Using edges_to_vertices table, the graph is not connected, disconnected vertices are: {list(disconnected_vertices)[:10]}')


def print_wrong_edge_to_vertex_connections(edges_to_vertices, coord_by_edge, coord_by_vertex, info: str=''):
    """Browse the graph and check whether edges really are connected to their assigned vertices"""
    e2v = edges_to_vertices.copy()
    # This functions tests whether the two endpoints of each edge are connected to the vertex(ices)
    if len(coord_by_edge) > 0:
        if isinstance(e2v, pd.DataFrame):
            if 't' in e2v.columns:
                del e2v['t']
            e2v = np.array(e2v.iloc[:, :4])
        loop_bool = e2v[:, 1] == e2v[:, 2]
        for row_i in range(e2v.shape[0]):
            edge_i = e2v[row_i, :]
            edge_id = edge_i[0]
            vertex1 = edge_i[1]
            vertex2 = edge_i[2]
            v1_coord = coord_by_vertex[vertex1]
            v2_coord = coord_by_vertex[vertex2]
            if len(v1_coord) == 3:
                raise ValueError(f'{info}coord_by_edge and coord_by_vertex should not include time dimension.')
            if edge_i[3] == 0:
                # If edge length is null, check that its vertices are connected together
                if not is_8_connected(v1_coord, v2_coord):
                    print(f'{info}The vertices of edge {edge_id} of length 0 are not connected together')
            else:
                edge_pix_i = coord_by_edge[edge_id]
                if loop_bool[row_i]:
                    if not np.array_equal(v1_coord, v2_coord):
                        print(f'{info}Edge {edge_id} is labelled as a loop but its vertices are different')
                    else:
                        if not is_8_connected(v1_coord, edge_pix_i):
                            print(f'{info}Loop edge {edge_id} is not connected to vertex {vertex1}')

                if not is_8_connected(v1_coord, edge_pix_i):
                    print(f'{info}Edge {edge_id} is not connected to vertex {vertex1}')

                if not is_8_connected(v2_coord, edge_pix_i):
                    print(f'{info}Edge {edge_id} is not connected to vertex {vertex2}')

