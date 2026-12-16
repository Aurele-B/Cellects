#!/usr/bin/env python3
"""
Cellects GUI module implementing threaded image/video analysis workflows.

This module provides a Qt-based interface for analyzing biological motion and growth through color space combinations,
segmentation strategies, arena delineation, and video processing. Uses QThreaded workers to maintain UI responsiveness
during computationally intensive tasks like segmentation, motion tracking, network detection, oscillation and fractal
analysis.

Main Components
LoadDataToRunCellectsQuicklyThread : Loads necessary data asynchronously for quick Cellects execution.
FirstImageAnalysisThread : Analyzes first image with automatic color space selection and segmentation.
LastImageAnalysisThread : Processes last frame analysis for optimized color space combinations.
CropScaleSubtractDelineateThread : Handles cropping, scaling, and arena boundary detection.
VideoTrackingThread : Performs complete motion analysis on a single arena or full batch analysis across multiple
arenas/experiments.

Notes
Uses QThread for background operations to maintain UI responsiveness. Key workflows include automated color space
optimization, adaptive segmentation algorithms, multithreaded video processing, and arena delineation via geometric
analysis or manual drawing. Implements special post-processing for Physarum polycephalum network detection and oscillatory
activity tracking.
"""

import logging
from multiprocessing import Queue, Process, Manager
import os
import time
from timeit import default_timer
import cv2
from numba.typed import Dict as TDict
import numpy as np
from math import prod
import traceback
from PySide6 import QtCore
from cellects.core.program_organizer import ProgramOrganizer
from cellects.image.morphological_operations import cross_33, create_mask, draw_img_with_mask, get_contours, keep_one_connected_component, cc, CompareNeighborsWithValue, box_counting_dimension, prepare_box_counting
from cellects.image.image_segmentation import convert_subtract_and_filter_video
from cellects.io.save import video_writing_decision, write_video, remove_h5_key, write_h5
from cellects.io.load import create_empty_videos, read_one_arena, read_and_rotate, read_rotate_crop_and_reduce_image, read_h5, get_h5_keys
from cellects.utils.formulas import bracket_to_uint8_image_contrast, get_contour_width_from_im_shape, scale_coordinates
from cellects.utils.utilitarian import PercentAndTimeTracker, reduce_path_len, smallest_memory_array, insensitive_glob
from cellects.video.graph_tracking import GraphTracking
from cellects.video.motion_analysis import MotionAnalysis
from cellects.video.network_tracking import NetworkTracking
from cellects.video.oscillations_tracking import OscillationsTracking
from psutil import virtual_memory


class BaseThread(QtCore.QThread):
    """
    Wrapper of QtCore.QThread, allowing to run computational-demanding tasks on threads different from the GUI.
    This wrapper allows all python errors to be transmitted to the GUI through message_from_thread.

    Signals
    -------
    error_message : Signal(str)

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    error_message = QtCore.Signal(str, str)

    def run(self):
        try:
            self.work()
        except Exception as exc:
            self.error_message.emit(str(exc), traceback.format_exc())


class LoadDataToRunCellectsQuicklyThread(BaseThread):
    """
    Load data to run Cellects quickly in a separate thread.

    This class is responsible for loading necessary data asynchronously
    in order to speed up the process of running Cellects.

    Signals
    -------
    message_when_thread : Signal(str)
        Emitted when the thread finishes execution, indicating whether data loading was successful.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for quickly loading data to run Cellects.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(LoadDataToRunCellectsQuicklyThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Execute the data loading and preparation process for running cellects without setting all parameters in the GUI.

        This method triggers the parent object's methods to look for data and load it,
        then checks if the first experiment is ready. If so, it emits a message.
        """
        self.po.look_for_data()
        self.po.load_data_to_run_cellects_quickly()
        if self.po.first_exp_ready_to_run:
            self.message_from_thread.emit("Data found, Video tracking window and Run all directly are available")
        else:
            self.message_from_thread.emit("")


class LookForDataThreadInFirstW(BaseThread):
    """
    Find and process data in a separate thread.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    def __init__(self, po, parent=None):

        """
        Initialize the worker thread for finding data to run Cellects.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(LookForDataThreadInFirstW, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Run the data lookup process.
        """
        self.po.look_for_data()


class LoadFirstFolderIfSeveralThread(BaseThread):
    """
    Thread for loading data from the first folder if there are several folders.

    Signals
    -------
    message_when_thread_finished : Signal(bool)
        Emitted when the thread finishes execution, indicating whether data loading was successful.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_when_thread_finished = QtCore.Signal(bool)
    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for loading data and parameters to run Cellects when analyzing several folders.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(LoadFirstFolderIfSeveralThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Run the data lookup process.
        """
        self.po.load_data_to_run_cellects_quickly()
        if not self.po.first_exp_ready_to_run:
            self.po.get_first_image()
        self.message_when_thread_finished.emit(self.po.first_exp_ready_to_run)


class GetFirstImThread(BaseThread):
    """
    Thread for getting the first image.

    Signals
    -------
    message_when_thread_finished : Signal(bool)
        Emitted when the thread finishes execution, indicating whether data loading was successful.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_when_thread_finished = QtCore.Signal(np.ndarray)
    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for loading the first image of one folder.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(GetFirstImThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Run the first image reading task in the parent process and emit a signal when it finishes.
        """
        self.po.get_first_image()
        self.message_when_thread_finished.emit(self.po.first_im)


class GetLastImThread(BaseThread):
    """
    Thread for getting the last image.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for loading the last image of one folder.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(GetLastImThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Run the last image reading task in the parent process.
        """
        self.po.get_last_image()


class UpdateImageThread(BaseThread):
    """
    Thread for updating GUI image.

    Signals
    -------
    message_from_thread : Signal(str)
        Signal emitted when the thread successfully starts.
    image_from_thread : Signal(dict)
        Signal emitted during the image update.
    message_when_thread_finished : Signal(bool)
        Emitted when the thread finishes execution, indicating whether image displaying was successful.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)
    image_from_thread = QtCore.Signal(dict)
    message_when_thread_finished = QtCore.Signal(bool)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for updating the image displayed in GUI

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(UpdateImageThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Execute the image display process, including user input handling and mask application.

        This method performs several steps to analyze an image based on user input
        and saved mask coordinates. It updates the drawn image with segmentation masks,
        back masks, bio masks, and video contours.
        """
        # I/ If this thread runs from user input, get the right coordinates
        # and convert them to fit the displayed image size
        user_input = len(self.po.user_saved_coord) > 0 or len(self.po.temporary_mask_coord) > 0
        image = None
        dims = self.po.drawn_image.shape
        minmax = 0, dims[0], 0, dims[1]
        if user_input:
            if len(self.po.temporary_mask_coord) > 0:
                idx = self.po.temporary_mask_coord
            else:
                idx = self.po.user_saved_coord
            if len(idx) < 2:
                user_input = False
            else:
                idx = np.asarray(idx)
                # Convert coordinates:
                max_y, max_x = idx.max(0)
                min_y, min_x = idx.min(0)
                minmax = min_y, max_y, min_x, max_x

        if len(self.po.temporary_mask_coord) == 0:
            # not_load
            # II/ If this thread aims at saving the last user input and displaying all user inputs:
            # Update the drawn_image according to every saved masks
            # 1) The segmentation mask
            # 2) The back_mask and bio_mask
            # 3) The automatically detected video contours
            # (re-)Initialize drawn image
            self.po.drawn_image = self.po.current_image.copy()
            contour_width = get_contour_width_from_im_shape(dims)
            # 1) Add the segmentation mask to the image
            if self.po.is_first_image_flag:
                im_combinations = self.po.first_image.im_combinations
                im_mean = self.po.first_image.image.mean()
            else:
                im_combinations = self.po.last_image.im_combinations
                im_mean = self.po.last_image.image.mean()
            # If there are image combinations, get the current corresponding binary image
            if im_combinations is not None and len(im_combinations) != 0:
                binary_idx = im_combinations[self.po.current_combination_id]["binary_image"]
                # If it concerns the last image, only keep the contour coordinates
                binary_idx = cv2.dilate(get_contours(binary_idx), kernel=cross_33, iterations=contour_width)
                binary_idx = np.nonzero(binary_idx)
                # Color these coordinates in magenta on bright images, and in pink on dark images
                if im_mean > 126:
                    # Color the segmentation mask in magenta
                    self.po.drawn_image[binary_idx[0], binary_idx[1], :] = np.array((20, 0, 150), dtype=np.uint8)
                else:
                    # Color the segmentation mask in pink
                    self.po.drawn_image[binary_idx[0], binary_idx[1], :] = np.array((94, 0, 213), dtype=np.uint8)
            if user_input:# save
                if self.po.drawing_mode == "free_hand":
                    mask = np.zeros(dims, dtype=np.uint8)
                    pts = np.array(self.po.free_hand_points, dtype=np.int32)
                    pts = pts[:, ::-1]
                    pts = pts.reshape((-1, 1, 2))
                    cv2.fillPoly(mask, [pts], 1)
                    mask = np.nonzero(mask)
                else:
                    if self.po.arena0_back1_bio2 == 0:
                        if self.po.target_flag:
                            mask_shape = self.po.all['target_shape']
                        else:
                            mask_shape = self.po.vars['arena_shape']
                    elif self.po.arena0_back1_bio2 == 1:
                        mask_shape = "rectangle"
                    else:
                        mask_shape = self.po.all['starting_blob_shape']
                        if mask_shape is None:
                            mask_shape = 'circle'
                    # Save the user drawn mask
                    mask = create_mask(dims, minmax, mask_shape)
                    mask = np.nonzero(mask)

                if self.po.arena0_back1_bio2 == 1:
                    self.po.back_masks_number += 1
                    self.po.back_mask[mask[0], mask[1]] = self.po.available_back_names[0]
                elif self.po.arena0_back1_bio2 == 2:
                    self.po.bio_masks_number += 1
                    self.po.bio_mask[mask[0], mask[1]] = self.po.available_bio_names[0]
                elif self.po.manual_delineation_flag or self.po.target_flag:
                    self.po.arena_masks_number += 1
                    self.po.arena_mask[mask[0], mask[1]] = self.po.available_arena_names[0]
                # Apply all these masks to the drawn image:

            back_coord = np.nonzero(self.po.back_mask)

            bio_coord = np.nonzero(self.po.bio_mask)

            if self.po.arena_mask is not None:
                arena_coord = np.nonzero(self.po.arena_mask)
                self.po.drawn_image[arena_coord[0], arena_coord[1], :] = np.repeat(self.po.vars['contour_color'], 3).astype(np.uint8)

            self.po.drawn_image[back_coord[0], back_coord[1], :] = np.array((224, 160, 81), dtype=np.uint8)

            self.po.drawn_image[bio_coord[0], bio_coord[1], :] = np.array((17, 160, 212), dtype=np.uint8)

            image = self.po.drawn_image.copy()
            # 3) The automatically detected video contours
            if self.po.delineation_done:  # add a mask of the video contour
                if self.po.vars['contour_color'] == 255:
                    arena_contour_col = (240, 232, 202)
                else:
                    arena_contour_col = (138, 95, 18)
                # Draw the delineation mask of each arena
                for _i, (min_cy, max_cy, min_cx, max_cx) in enumerate(zip(self.po.top, self.po.bot, self.po.left, self.po.right)):
                    position = (min_cx + 25, min_cy + (max_cy - min_cy) // 2)
                    image = cv2.putText(image, f"{_i + 1}", position, cv2.FONT_HERSHEY_SIMPLEX, 1,  arena_contour_col + (255,),2)
                    if (max_cy - min_cy) < 0 or (max_cx - min_cx) < 0:
                        self.message_from_thread.emit("Error: the shape number or the detection is wrong")
                    if self.po.target_flag:
                        mask_shape = self.po.all['target_shape']
                    else:
                        mask_shape = self.po.vars['arena_shape']
                    image = draw_img_with_mask(image, dims, (min_cy, max_cy - 1, min_cx, max_cx - 1),
                                               mask_shape, arena_contour_col, True, contour_width)
        else: #load
            if user_input:
                # III/ If this thread runs from user input: update the drawn_image according to the current user input
                # Just add the mask to drawn_image as quick as possible
                # Add user defined masks
                # Take the drawn image and add the temporary mask to it
                image = self.po.drawn_image.copy()
                if self.po.arena0_back1_bio2 == 2:
                    color = (17, 160, 212)
                elif self.po.arena0_back1_bio2 == 1:
                    color = (224, 160, 81)
                else:
                    color = (0, 0, 0)
                if self.po.drawing_mode == "free_hand":
                    mask = np.array(self.po.free_hand_points, dtype=np.int32)
                    image[mask[:, 0], mask[:, 1], :] = color
                else:
                    if self.po.arena0_back1_bio2 == 2:
                        mask_shape = self.po.all['starting_blob_shape']
                        if mask_shape is None:
                            mask_shape = 'circle'
                    elif self.po.arena0_back1_bio2 == 1:
                        mask_shape = "rectangle"
                    else:
                        if self.po.target_flag:
                            mask_shape = self.po.all['target_shape']
                        else:
                            mask_shape = self.po.vars['arena_shape']
                    image = draw_img_with_mask(image, dims, minmax, mask_shape, color)
        self.image_from_thread.emit({"current_image": image})
        self.message_when_thread_finished.emit(True)


class FirstImageAnalysisThread(BaseThread):
    """
    Thread for analyzing the first image of a given folder.

    Signals
    -------
    message_from_thread : Signal(str)
        Signal emitted when progress messages are available.
    message_when_thread_finished : Signal(bool)
        Signal emitted upon completion of the thread's task.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)
    message_when_thread_finished = QtCore.Signal(bool)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for analyzing the first image of a given folder

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(FirstImageAnalysisThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Perform image analysis and segmentation based on the current state of the application.

        This function handles both bio-mask and background mask processing, emits status messages,
        computes average pixel size if necessary, and performs image segmentation or generates
        analysis options.

        Parameters
        ----------
        self : object
            The instance of the class containing this method. Should have attributes:
            - parent: Reference to the parent object
            - message_from_thread.emit: Method to emit messages from the thread
            - message_when_thread_finished.emit: Method to signal thread completion

        Returns
        -------
        None
            This method does not return a value but emits messages and modifies the state of
            self.parent objects.
        Notes
        -----
        This method performs several complex operations involving image segmentation and
        analysis generation. It handles both bio-masks and background masks, computes average
        pixel sizes, and updates various state attributes on the parent object.
        """
        tic = default_timer()
        if self.po.visualize or len(self.po.first_im.shape) == 2:
            self.message_from_thread.emit("Image segmentation... Do not close until it is finished.")
        else:
            self.message_from_thread.emit("Generating segmentation options... Do not close until it is finished.")
        self.po.full_first_image_segmentation(not self.po.asking_first_im_parameters_flag,
                                                       self.po.bio_mask, self.po.back_mask)

        logging.info(f" image analysis lasted {np.floor((default_timer() - tic) / 60).astype(int)} minutes {np.round((default_timer() - tic) % 60).astype(int)} secondes")
        self.message_when_thread_finished.emit(True)


class LastImageAnalysisThread(BaseThread):
    """
    Thread for analyzing the last image of a given folder.

    Signals
    -------
    message_from_thread : Signal(str)
        Signal emitted when progress messages are available.
    message_when_thread_finished : Signal(bool)
        Signal emitted upon completion of the thread's task.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)
    message_when_thread_finished = QtCore.Signal(bool)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for analyzing the last image of a given folder

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(LastImageAnalysisThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Summary:
        Run the image processing and analysis pipeline based on current settings.

        Extended Description:
        This function initiates the workflow for image processing and analysis,
        including segmenting images, generating analysis options, and handling
        various masks and settings based on the current state of the parent object.

        Returns:
        --------
        None
            This method does not return a value. It emits signals to indicate the
            progress and completion of the processing tasks.

        Notes:
        ------
        This function uses various attributes from the parent class to determine
        how to process and analyze images. The specific behavior is heavily
        dependent on the state of these attributes.
        """
        if self.po.visualize or (len(self.po.first_im.shape) == 2 and not self.po.network_shaped):
            self.message_from_thread.emit("Image segmentation... Do not close until it is finished.")
        else:
            self.message_from_thread.emit("Generating analysis options... Do not close until it is finished.")
        self.po.full_last_image_segmentation(self.po.bio_mask, self.po.back_mask)
        self.message_when_thread_finished.emit(True)


class CropScaleSubtractDelineateThread(BaseThread):
    """
    Thread for detecting crop and arena coordinates.

    Signals
    -------
    message_from_thread : Signal(str)
        Signal emitted when progress messages are available.
    message_when_thread_finished : Signal(dict)
        Signal emitted upon completion of the thread's task.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)
    message_when_thread_finished = QtCore.Signal(dict)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for detecting crop and arena coordinates in the first image

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(CropScaleSubtractDelineateThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po
        self.status = {"continue": True, "message": ""}

    def work(self):
        """
        Start cropping if required, perform initial processing,
        and handle subsequent operations based on configuration.

        Extended Description
        --------------------
        This method initiates the cropping process if necessary,
        performs initial processing steps, and manages subsequent operations
        depending on whether multiple blobs are detected per arena.

        Notes
        -----
        This method uses several logging operations to track its progress.
        It interacts with various components of the parent object
        to perform necessary image processing tasks.
        """
        logging.info("Start cropping if required")
        self.status = {"continue": True, "message": ""}
        self.po.first_image.get_setup_boundaries()
        self.po.cropping(is_first_image=True)
        self.po.get_average_pixel_size()
        if os.path.isfile('cellects_settings.json'):
            os.remove('cellects_settings.json')
        logging.info("Save data to run Cellects quickly")
        self.po.save_data_to_run_cellects_quickly()
        if not self.po.vars['several_blob_per_arena']:
            logging.info("Check whether the detected shape number is ok")
            nb, shapes, stats, centroids = cv2.connectedComponentsWithStats(self.po.first_image.validated_shapes)
            y_lim = self.po.first_image.y_boundaries
            if (nb - 1) != self.po.sample_number or np.any(stats[:, 4] == 1):
                self.status['message'] = "Image analysis failed to detect the right cell(s) number: restart the analysis."
                self.status['continue'] = False
            elif y_lim is None:
                self.status['message'] = "The shapes detected in the image did not allow automatic arena delineation."
                self.status['continue'] = False
            elif (y_lim == - 1).sum() != (y_lim == 1).sum():
                self.status['message'] = "Automatic arena delineation cannot work if one cell touches the image border."
                self.po.first_image.y_boundaries = None
                self.status['continue'] = False
        if self.status['continue']:
            if os.path.isfile(f'ind_{1}.h5') and 'target_coord' in get_h5_keys(f'ind_{1}.h5'):
                ind_files = insensitive_glob(f'ind_*.h5')
                for ind_file in ind_files:
                    remove_h5_key(ind_file, 'target_coord')
            self.po.save_first_image()
            self.po.save_masks()
            logging.info("Start automatic video delineation")
            self.status = self.po.delineate_each_arena()
        else:
            self.po.first_image.validated_shapes = np.zeros(self.po.first_image.image.shape[:2], dtype=np.uint8)
            logging.info(self.status['message'])
        self.message_when_thread_finished.emit(self.status)


class SaveManualDrawingsThread(BaseThread):
    """
    Thread for saving user's defined arena delineation or specimen target through the GUI.

    Signals
    -------
    message_from_thread : Signal(str)
        Signal emitted from the thread to the user.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)
    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for saving the coordinates when the user draw them manually

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(SaveManualDrawingsThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Do save the coordinates.
        """
        if self.po.target_flag:
            arena_im = np.zeros(self.po.first_image.binary_image.shape, dtype=np.uint32)
            arenas = np.arange(self.po.sample_number)
            for i in arenas:
                arena_im[self.po.top[i]:self.po.bot[i], self.po.left[i]:self.po.right[i]] = i + 1

            remaining_arenas = list(arenas + 1)
            message = ""
            for i in arenas:
                im_i = (self.po.arena_mask == (i + 1)) * arena_im
                coord = np.transpose(np.array(np.nonzero(im_i)))
                if not coord.any():
                    message = "One target area contains no pixel."
                    break
                arena_label = arena_im[coord[0, 0], coord[0, 1]]
                if arena_label in remaining_arenas:
                    remaining_arenas.remove(arena_label)
                else:
                    message = "There are several target areas per arena. Restart and draw only one per arena."
                    break
                coord[:, 0] -= self.po.top[arena_label - 1]
                coord[:, 1] -= self.po.left[arena_label - 1]
                write_h5(f"ind_{arena_label}.h5", coord, 'target')
            if len(message) == 0 and len(remaining_arenas) > 0:
                message = "Not all arenas have a target area. Restart and draw one per arena."
            if len(message) > 0:
                self.po.target_flag = False
                logging.error(message)
                self.message_from_thread.emit(message)

        else:
            self.po.left = []
            self.po.right = []
            self.po.top = []
            self.po.bot = []
            for arena_i in np.arange(self.po.sample_number):
                y, x = np.nonzero(self.po.arena_mask == arena_i + 1)
                self.po.left.append(int(np.min(x)))
                self.po.right.append(int(np.max(x)))
                self.po.top.append(int(np.min(y)))
                self.po.bot.append(int(np.max(y)))
            self.po.save_coordinates()
            self.po.save_data_to_run_cellects_quickly()

            logging.info("Save manual video delineation")
            self.po.vars['analyzed_individuals'] = list(range(1, self.po.sample_number + 1))


class GetExifDataThread(BaseThread):
    """
    Thread for loading exif data from images.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for looking for the exif data.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(GetExifDataThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Do extract exif data.
        """
        self.po.save_exif()


class CompleteImageAnalysisThread(BaseThread):
    """
    Thread for completing the last image analysis.

    Signals
    -------
    message_when_thread_finished : Signal(bool)
        Signal emitted upon completion of the thread's task.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_when_thread_finished = QtCore.Signal(bool)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for completing the last image analysis

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(CompleteImageAnalysisThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        self.po.get_background_to_subtract()
        self.po.save_origins_and_backgrounds_lists()
        self.po.save_data_to_run_cellects_quickly()
        self.po.bio_mask_coord = None
        self.po.back_mask_coord = None
        if self.po.bio_masks_number != 0:
            self.po.bio_mask_coord = np.array(np.nonzero(self.po.bio_mask))
        if self.po.back_masks_number != 0:
            self.po.back_mask_coord = np.array(np.nonzero(self.po.back_mask))
        if not self.isInterruptionRequested():
            self.po.complete_image_analysis()
            self.message_when_thread_finished.emit(True)


class PrepareVideoAnalysisThread(BaseThread):
    """
    Thread for preparing video analysis.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for ending up the last image analysis and preparing video analysis.

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(PrepareVideoAnalysisThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Run the image processing pipeline for the last image of the current folder.

        This method handles background subtraction,
        image segmentation, and data saving.
        """
        self.po.get_background_to_subtract()
        self.po.save_origins_and_backgrounds_lists()
        if self.po.last_image is None:
            self.po.get_last_image()
            self.po.fast_last_image_segmentation()
        self.po.find_if_lighter_background()
        logging.info("The current (or the first) folder is ready to run")
        self.po.first_exp_ready_to_run = True
        self.po.save_data_to_run_cellects_quickly()


class SaveAllVarsThread(BaseThread):
    """
    Thread for saving the GUI parameters and updating current folder.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for saving the GUI parameters and updating current folder

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(SaveAllVarsThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Execute a sequence of operations to save data and update the current folder.

        This method performs several steps:
            1. Save variable dictionary.
            2. Set the current folder.
            3. Save data to run Cellects quickly without creating a new one if it doesn't exist.
        """
        self.po.save_masks(remove_unused_masks=False)
        self.po.save_variable_dict()
        self._set_current_folder()
        self.po.save_data_to_run_cellects_quickly(new_one_if_does_not_exist=False)

    def _set_current_folder(self):
        """
        Set the current folder based on conditions.

        Sets the current folder to the first one in the list if there are multiple
        folders, otherwise sets it to a reduced global pathway.
        """
        if self.po.all['folder_number'] > 1: # len(self.po.all['folder_list']) > 1:  # len(self.po.all['folder_list']) > 0:
            logging.info(f"Use {self.po.all['folder_list'][0]} folder")
            self.po.update_folder_id(self.po.all['sample_number_per_folder'][0],
                                              self.po.all['folder_list'][0])
        else:
            curr_path = reduce_path_len(self.po.all['global_pathway'], 6, 10)
            logging.info(f"Use {curr_path} folder")
            self.po.update_folder_id(self.po.all['first_folder_sample_number'])


class VideoTrackingThread(BaseThread):
    """
    Thread for processing the complete motion analysis.

    Signals
    -------
    message_from_thread : Signal(str)
        Signal emitted when the thread successfully starts.
    image_from_thread : Signal(dict)
        Signal emitted during the video reading or analysis to display images of the current status to the GUI.
    when_loading_finished : Signal(bool)
        Signal emitted when the video is completely loaded.
    when_detection_finished : Signal(str)
        Signal emitted when the video analysis is finished.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(str)
    image_from_thread = QtCore.Signal(dict)
    when_loading_finished = QtCore.Signal(bool)
    when_detection_finished = QtCore.Signal(str)

    def __init__(self, po: ProgramOrganizer, parent=None):
        """
        Initialize the worker thread

        Parameters
        ----------
        po: ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(VideoTrackingThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po
        self.status = {"continue": True, "folder": "", "message": ""}
        self.videos_in_ram = None
        self.setStackSize(8 * 1024 * 1024)

    def work(self):
        self.status = {"continue": True, "folder": reduce_path_len(self.po.all['global_pathway'], 6, 10), "message": ""}
        if self.po.video_task == 'all':
            self.run_all()
        elif self.po.video_task == 'one_arena':
            self.run_one_arena()
        elif self.po.video_task == 'change_one_arena_result':
            self.change_one_arena_result()

    def update_status(self, cont: bool=None, mess: str=None):
        if cont is not None:
            self.status['continue'] = cont
        if mess is not None:
            self.status['message'] = mess

    def can_continue(self):
        current_avail_mem = virtual_memory().available / (1024 ** 3)
        if current_avail_mem < .1:
            self.update_status(False, f"Interruption: High RAM usage, close other tasks and restart.")
        if self.isInterruptionRequested():
            self.update_status(False, f"Was waiting for thread interruption.")
        return self.status['continue']

    def run_all(self):
        """
        Run the analysis process for video writing and motion analysis.

        This method manages the overall flow of the analysis including setting up
        folders, loading data, writing videos from images, and performing motion
        analysis. It handles various conditions like checking if the specimen number
        matches expectations or if multiple experiments are ready to run.

        Returns
        -------
        dict
            A dictionary containing:
            - 'continue': bool indicating if the analysis should continue.
            - 'message': str with a relevant message about the current status.
        Notes
        -----
        This method uses several internal methods like `set_current_folder`,
        `run_video_writing`, and `run_motion_analysis` to perform the analysis steps.
        It also checks various conditions based on parent object attributes.
        """
        self.po.all['compute_all_options'] = False
        self.po.load_quick_full = 2
        starting_folder_id: int = 0
        self.set_current_folder(starting_folder_id)
        if self.po.first_exp_ready_to_run:
            self.message_from_thread.emit(f"{self.status['folder']}, Writing videos")
            if not self.po.vars['several_blob_per_arena'] and self.po.sample_number != len(
                    self.po.bot):
                self.update_status(False, f"Wrong specimen number: restart the image analysis.")
            else:
                self.init_avail_mem = virtual_memory().available / (1024 ** 3)
                self.run_video_writing()
                if self.status['continue']:
                    self.message_from_thread.emit(f"{self.status['folder']}, Analysing all videos")
                    self.run_motion_analysis()
                if self.can_continue():
                    if self.po.all['folder_number'] > 1:
                        starting_folder_id += 1
        else:
            self.po.look_for_data()

        if self.status['continue'] and (
                not self.po.first_exp_ready_to_run or self.po.all['folder_number'] > 1):
            folder_number = np.max((len(self.po.all['folder_list']), 1))

            for exp_i in range(starting_folder_id, folder_number):
                self.set_current_folder(exp_i)
                logging.info(self.status['folder'])
                if exp_i > 0:
                    self.po.first_im = None
                    self.po.first_image = None
                    self.po.last_im = None
                    self.po.last_image = None
                    self.po.top = None
                    self.po.load_data_to_run_cellects_quickly()

                self.message_from_thread.emit(f"{self.status['folder']}, Pre-processing")
                self.pre_processing()
                if self.status['continue']:
                    self.message_from_thread.emit(f"{self.status['folder']}, Writing videos")
                    if not self.po.vars[
                        'several_blob_per_arena'] and self.po.sample_number != len(self.po.bot):
                        self.status['continue'] = False
                        self.status['message'] = f"Wrong specimen number: first image analysis is mandatory."
                    else:
                        self.run_video_writing()
                        if self.status['continue']:
                            self.message_from_thread.emit(f"{self.status['folder']}, Analysing all videos")
                            self.run_motion_analysis()
                if not self.can_continue():
                    break
        if self.status['continue']:
            if self.po.all['folder_number'] > 1:
                self.message_from_thread.emit(
                    f"Exp {self.po.all['folder_list'][0]} to {self.po.all['folder_list'][-1]} analyzed")
            else:
                curr_path = reduce_path_len(self.po.all['global_pathway'], 6, 10)
                self.message_from_thread.emit(f'Exp {curr_path} analyzed')
        else:
            if self.status['message'] == 'Was waiting for thread interruption.':
                logging.info(f"{self.status['folder']}, {self.status['message']}")
            else:
                logging.error(f"{self.status['folder']}, {self.status['message']}")
                self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}")

    def run_one_arena(self):
        """

        Run analysis on one arena.

        This method prepares and initiates the analysis process for a video by setting up required folders,
        loading necessary data, and performing pre-processing steps. It manages the state of running analysis and
        handles memory allocation for efficient processing.

        Notes
        -----
        - This method uses threading to handle long-running operations without blocking the main UI.
        - The memory allocation is dynamically adjusted based on available system resources.

        Attributes
        ----------
        self.po.vars['convert_for_motion'] : dict
            Dictionary containing variables related to motion conversion.
        self.po.first_exp_ready_to_run : bool
            Boolean indicating if the first experiment is ready to run.
        self.po.cores : int
            Number of cores available for processing.
        self.po.motion : object
            Object containing motion-related data and methods.
        self.po.load_quick_full : int
            Number of arenas to load quickly for full detection.
        """

        self.message_from_thread.emit(f"{self.status['folder']}, Video loading, wait...")
        #Need a look for data when cellects_settings.json and 1 folder selected amon several
        self.pre_processing()
        if self.can_continue():
            memory_diff = self.po.update_available_core_nb()
            if self.po.cores == 0:
                self.status['message'] = f"Analyzing one arena requires {memory_diff}GB of additional RAM to run"
                self.status['continue'] = False
            else:
                if self.po.motion is None or self.po.load_quick_full == 0:
                    self.load_one_arena()
                if self.status['continue'] and self.po.load_quick_full > 0:
                    logging.info("One arena detection has started")
                    self.one_detection()
                    if self.status['continue']:
                        if self.po.load_quick_full > 1:
                            logging.info("One arena post-processing has started")
                            self.post_processing()
                        else:
                            self.when_detection_finished.emit("Detection done, read to see the result")

        if not self.status['continue']:
            if self.status['message'] == 'Was waiting for thread interruption.':
                logging.info(f"{self.status['folder']}, {self.status['message']}")
            else:
                self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}")
                logging.error(f"{self.status['folder']}, {self.status['message']}")

    def set_current_folder(self, exp_i: int=1):
        """

        Sets the current folder based on conditions.

        This method determines which folder to use and updates the current
        folder ID accordingly. If there are multiple folders, it uses the first folder
        from the list; otherwise, it uses a reduced global pathway as the current.
        """
        if self.po.all['folder_number'] > 1:
            logging.info(f"Use {self.po.all['folder_list'][exp_i]} folder")
            self.status["folder"] = f"{str(self.po.all['global_pathway'])[:6]} ... {self.po.all['folder_list'][exp_i]}"
            self.po.update_folder_id(self.po.all['sample_number_per_folder'][exp_i],
                                              self.po.all['folder_list'][exp_i])
        else:
            self.status["folder"] = reduce_path_len(self.po.all['global_pathway'], 6, 10)
            logging.info(f"Use {self.status['folder']} folder")
            self.po.update_folder_id(self.po.all['first_folder_sample_number'])

    def pre_processing(self):
        """
        Pre-processes the video data for further analysis.

        This method performs several preprocessing steps for the video tracking, including
        image segmentation, validating specimen numbers, cropping, background subtraction, and origin detection.
        It also handles errors related to image analysis and manual delineation.

        Returns
        -------
        bool
            Returns True if pre-processing completed successfully; False otherwise.
        """
        if len(self.po.data_list) == 0:
            self.po.look_for_data()
        if not self.po.first_exp_ready_to_run:
            logging.info("Pre-processing has started")
            self.po.load_data_to_run_cellects_quickly()
            if len(self.po.data_list) > 0:
                self.po.get_first_image()
                self.po.load_masks()
                self.po.fast_first_image_segmentation()
                if len(self.po.vars['analyzed_individuals']) != self.po.first_image.shape_number:
                    self.status['message'] = f"Wrong specimen number: (re)do the complete analysis."
                    self.status['continue'] = False
                else:
                    self.po.cropping(is_first_image=True)
                    self.po.get_average_pixel_size()
                    status = self.po.delineate_each_arena()
                    self.status['message'] = status['message']
                    self.status['continue'] = status['continue']

                    if self.status['continue']:
                        self.po.save_exif()
                        self.po.save_data_to_run_cellects_quickly()
                        self.po.get_background_to_subtract()
                        if len(self.po.vars['analyzed_individuals']) != len(self.po.top):
                            self.status['message'] = f"Wrong specimen number: (re)do the complete analysis."
                            self.status['continue'] = False
                        elif self.po.top is None and self.po.video_task == 'one_arena' and self.po.manual_delineation_flag:
                            self.status['message'] = f"Auto video delineation failed, use manual delineation tool"
                            self.status['continue'] = False
                        else:
                            self.po.save_origins_and_backgrounds_lists()
                            self.po.get_last_image()
                            self.po.fast_last_image_segmentation()
                            self.po.find_if_lighter_background()
                            logging.info("The current (or the first) folder is ready to run")
                            self.po.first_exp_ready_to_run = True
            else:
                self.status['message'] = f"Wrong folder or parameters"
                self.status['continue'] = False
        else:
            if len(self.po.vars['analyzed_individuals']) != self.po.sample_number:
                self.po.set_analyzed_individuals()

    def run_video_writing(self):
        """
        Initiate the process of writing videos from image data.

        Raises
        ------
        FileNotFoundError
            If an image file specified in `data_list` does not exist.
        OSError
            If there is an issue writing to disk, such as when the disk is full.

        Notes
        -----
        This function manages video writing in batches, checking available memory
        and handling errors related to file sizes or missing images
        """
        do_write_videos = video_writing_decision(len(self.po.vars['analyzed_individuals']),
                                                 self.po.all['im_or_vid'],
                                                 self.po.all['overwrite_unaltered_videos'])
        if not do_write_videos:
            logging.info(f"{self.status['folder']}, Writing videos is not necessary")
        else:
            logging.info(f"Starting video writing")
            in_colors = not self.po.vars['already_greyscale']
            self.po.first_image.shape_number = self.po.sample_number
            bunch_nb, video_nb_per_bunch, sizes, video_bunch, vid_names, rom_memory_required, analysis_status, remaining, use_list_of_vid, is_landscape = self.po.prepare_video_writing(
                self.po.data_list, self.po.vars['min_ram_free'], in_colors)
            if self.status['continue']:
                # Check that there is enough available RAM for one video par bunch and ROM for all videos
                if video_nb_per_bunch > 0 and rom_memory_required is None:
                    pat_tracker1 = PercentAndTimeTracker(bunch_nb * self.po.vars['img_number'])
                    im_percent = 0
                    for bunch in np.arange(bunch_nb):
                        # Update the labels of arenas and the video_bunch to write
                        if bunch == (bunch_nb - 1) and remaining > 0:
                            arena = np.arange(bunch * video_nb_per_bunch, bunch * video_nb_per_bunch + remaining)
                        else:
                            arena = np.arange(bunch * video_nb_per_bunch, (bunch + 1) * video_nb_per_bunch)
                        if use_list_of_vid:
                            video_bunch = [np.zeros(sizes[i, :], dtype=np.uint8) for i in arena]
                        else:
                            video_bunch = np.zeros(np.append(sizes[0, :], len(arena)), dtype=np.uint8)
                        prev_img = None
                        images_done = bunch * self.po.vars['img_number']
                        for image_i, image_name in enumerate(self.po.data_list):
                            image_percentage, remaining_time = pat_tracker1.get_progress(image_i + images_done)
                            im_percent = np.round(image_percentage, 2)
                            self.message_from_thread.emit(f"{self.status['folder']}, Writing videos ({im_percent}%), bunch n°{bunch + 1}/{bunch_nb}")
                            if not os.path.exists(image_name):
                                raise FileNotFoundError(image_name)
                            img = read_and_rotate(image_name, prev_img, self.po.all['raw_images'],
                                                  is_landscape, self.po.first_image.crop_coord)
                            prev_img = img.copy()
                            if self.po.vars['already_greyscale'] and self.po.reduce_image_dim:
                                img = img[:, :, 0]

                            for arena_i, arena_name in enumerate(arena):
                                try:
                                    sub_img = img[self.po.top[arena_name]: self.po.bot[arena_name],
                                    self.po.left[arena_name]: self.po.right[arena_name], ...]
                                    if use_list_of_vid:
                                        video_bunch[arena_i][image_i, ...] = sub_img
                                    else:
                                        if len(video_bunch.shape) == 5:
                                            video_bunch[image_i, :, :, :, arena_i] = sub_img
                                        else:
                                            video_bunch[image_i, :, :, arena_i] = sub_img
                                except ValueError:
                                    analysis_status[
                                        "message"] = f"Some images have incorrect size, reset all settings in advanced parameters"
                                    self.status['continue'] = False
                                    logging.info(f"Reset all settings in advanced parameters")
                                if not self.can_continue():
                                    return
                        if self.status['continue']:
                            pat_tracker2 = PercentAndTimeTracker(len(arena))
                            for arena_i, arena_name in enumerate(arena):
                                try:
                                    arena_percentage, eta = pat_tracker2.get_progress()
                                    self.message_from_thread.emit(f"{self.status['folder']}, Writing videos ({im_percent}%), Saving bunch n°{bunch + 1}/{bunch_nb} ({np.round(arena_percentage, 2)}%)")
                                    if use_list_of_vid:
                                        write_h5(vid_names[arena_name], video_bunch[arena_i], 'video')
                                    else:
                                        if len(video_bunch.shape) == 5:
                                            write_h5(vid_names[arena_name], video_bunch[:, :, :, :, arena_i], 'video')
                                        else:
                                            write_h5(vid_names[arena_name], video_bunch[:, :, :, arena_i], 'video')
                                except OSError:
                                    self.status['message'] = f"Disk memory full: clear space and retry"
                                    self.status['continue'] = False
                                if not self.can_continue():
                                    return
                            self.message_from_thread.emit(f"{self.status['folder']}, Writing videos: Bunch {bunch + 1} over {bunch_nb} saved")
                            logging.info(f"{self.status['folder']}, Writing videos: Bunch {bunch + 1} over {bunch_nb} saved.")
                            logging.info("When they exist, do not overwrite unaltered video")
                            self.po.all['overwrite_unaltered_videos'] = False
                            self.po.save_variable_dict()
                            self.po.save_data_to_run_cellects_quickly()
                        del video_bunch
                else:
                    self.status['continue'] = False
                    ram_message = ''
                    rom_message = ''
                    if video_nb_per_bunch == 0:
                        memory_diff = self.po.update_available_core_nb()
                        ram_message = f"{memory_diff}GB of additional RAM"
                    if rom_memory_required is not None:
                        rom_message = f"at least {rom_memory_required}GB of free ROM"

                    if video_nb_per_bunch == 0 and rom_memory_required is not None:
                        self.status['message'] = f"Requires {ram_message} and {rom_message} to run"
                        # self.message_from_thread.emit(f"Analyzing {message} requires {ram_message} and {rom_message} to run")
                    elif video_nb_per_bunch == 0:
                        self.status['message'] = f"Requires {ram_message} to run"
                        # self.message_from_thread.emit(f"Analyzing {message} requires {ram_message} to run")
                    elif rom_memory_required is not None:
                        self.status['message'] = f"Requires {rom_message} to run"
                        # self.message_from_thread.emit(f"Analyzing {message} requires {rom_message} to run")
                    logging.info(f"Cellects is not writing videos: insufficient memory")

    def run_motion_analysis(self):
        """
        Run motion analysis on analyzed individuals with optional multiprocessing.

        This method processes video frames to analyze motion attributes of individuals.
        It can operate in either sequential or parallel mode based on available system
        resources and configuration settings. Analysis results are saved in multiple
        output formats.

        Raises
        ------
        MemoryError
            If there is insufficient memory to perform the analysis in parallel.

        Notes
        -----
        Sequential mode is used when multiprocessing is disabled or only one core
        is available. Parallel mode utilizes multiple CPU cores for faster processing.
        """
        logging.info(f"Starting motion analysis with the detection method n°{self.po.all['video_option']}")
        self.po.instantiate_tables()
        try:
            self.po.set_analyzed_individuals()
            arena_nb = len(self.po.vars['analyzed_individuals'])
            memory_diff = self.po.update_available_core_nb()
            if self.po.cores > 0:  # i.e. enough memory
                if not self.po.all['do_multiprocessing']:
                    self.status['message'] = f"Starting sequential analysis of {arena_nb} arena(s)"
                    self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}")
                    logging.info(f"{self.status['folder']}, {self.status['message'] }")
                    tii = default_timer()
                    pat_tracker = PercentAndTimeTracker(arena_nb)
                    for i, arena in enumerate(self.po.vars['analyzed_individuals']):
                        l = [i, arena, self.po.vars, False, False, False, None]
                        self.po.motion = MotionAnalysis(l)
                        if not self.can_continue():
                            return
                        self.po.motion.assess_motion_detection()
                        if not self.can_continue():
                            return
                        self.po.motion.detection()
                        if not self.can_continue():
                            return
                        self.po.motion.initialize_post_processing()
                        if not self.can_continue():
                            return
                        self.po.motion.t = self.po.motion.start
                        current_percentage, eta = pat_tracker.get_progress()
                        while self.can_continue() and self.po.motion.t < self.po.motion.dims[0]:  #200:
                            self.po.motion.update_shape(False)
                            t = self.po.motion.t - 1
                            contours = np.nonzero(get_contours(self.po.motion.binary[t, ...]))
                            if self.po.motion.visu is not None:
                                im_to_display = self.po.motion.visu[t, ...].copy()
                                im_to_display[contours[0], contours[1], ...] = self.po.vars['contour_color']
                            else:
                                im_to_display = self.po.motion.binary[t, :, :] * 255
                            self.image_from_thread.emit({"current_image": im_to_display,
                                                         "message": f"{self.status['folder']}, Analyzing arena n°{arena}/{arena_nb} ({current_percentage}%, {eta}), frame: {self.po.motion.t}/{self.po.motion.dims[0]}"})
                        self.status['message'] = f"Arena n°{arena}/{arena_nb} ({current_percentage}%{eta})"
                        if self.can_continue():
                            self.analyze_post_processing_results()
                            if self.can_continue():
                                self.message_from_thread.emit(f"{self.status['folder']}, Analyzing arena n°{arena}/{arena_nb} ({current_percentage}%, {eta}), Saving results")
                                logging.info(f"{self.status['folder']}, Analyzing arena n°{arena}/{arena_nb} ({current_percentage}%, {eta}), Saving results")
                                self.po.motion.save_results()
                                if not self.po.vars['several_blob_per_arena']:
                                    # Save basic statistics
                                    self.po.update_one_row_per_arena(i, self.po.motion.one_descriptor_per_arena)

                                    # Save descriptors in long_format
                                    self.po.update_one_row_per_frame(i * self.po.vars['img_number'],
                                                                              arena * self.po.vars['img_number'],
                                                                              self.po.motion.one_row_per_frame)

                                # Save efficiency visualization
                                self.po.add_analysis_visualization_to_first_and_last_images(i,
                                                                                                     self.po.motion.efficiency_test_1,
                                                                                                     self.po.motion.efficiency_test_2)
                                # Emit message to the interface
                                if not self.isInterruptionRequested():
                                    self.image_from_thread.emit({"current_image": self.po.last_image.bgr,
                                                                 "message": f"{self.status['folder']}, Analyzed {arena}/{len(self.po.vars['analyzed_individuals'])} arenas ({current_percentage}%){eta}"})
                            self.po.motion = None
                        if not self.can_continue():
                            return
                    duration = np.round((default_timer() - tii) / 60, 2)
                    self.status['message'] = f"Sequential analysis lasted {duration} minutes"
                    logging.info(f"{self.status['folder']}, {self.status['message'] }")
                else:
                    self.status['message'] = f"Starting parallel analysis of {arena_nb} arena(s) using {self.po.cores} cores..."
                    self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message'] }")
                    logging.info(f"{self.status['folder']}, {self.status['message'] }")

                    tii = default_timer()
                    arena_number = len(self.po.vars['analyzed_individuals'])

                    fair_core_workload = arena_number // self.po.cores
                    cores_with_1_more = arena_number % self.po.cores
                    EXTENTS_OF_SUBRANGES = []
                    bound: int = 0
                    parallel_organization = [fair_core_workload + 1 for _ in range(int(cores_with_1_more))] + [
                        fair_core_workload for _ in range(int(self.po.cores - cores_with_1_more))]
                    # Emit message to the interface
                    self.image_from_thread.emit({"current_image": self.po.last_image.bgr,
                                                 "message": f"{self.status['folder']}, Analysis running on {self.po.cores} CPU cores"})
                    for i, extent_size in enumerate(parallel_organization):
                        EXTENTS_OF_SUBRANGES.append((bound, bound := bound + extent_size))

                    try:
                        PROCESSES = []
                        subtotals = Manager().Queue()  # Queue()
                        started_processes: int = 0
                        for extent in EXTENTS_OF_SUBRANGES:
                            if self.isInterruptionRequested():
                                break
                            p = Process(target=motion_analysis_process,
                                        args=(int(extent[0]), int(extent[1]), self.po.vars, subtotals))
                            p.start()
                            PROCESSES.append(p)
                            started_processes += 1

                        finished_processes: int = 0
                        while finished_processes < started_processes:
                            do_proceed = self.can_continue()
                            if not do_proceed:
                                for p in PROCESSES:
                                    if p.is_alive():
                                        p.terminate()
                                for p in PROCESSES:
                                    p.join(timeout=1)
                                return

                            for p in PROCESSES:
                                if hasattr(p, "_counted"):
                                    continue
                                if not p.is_alive():
                                    p.join(timeout=0)
                                    p._counted = True
                                    finished_processes += 1
                            self.msleep(50)
                        self.message_from_thread.emit(f"{self.status['folder']},  Saving all results")
                        for _ in range(finished_processes):
                            grouped_results = subtotals.get()
                            for j, results_i in enumerate(grouped_results):
                                if not self.po.vars['several_blob_per_arena']:
                                    # Save basic statistics
                                    self.po.update_one_row_per_arena(results_i['i'],
                                                                              results_i['one_row_per_arena'])
                                    # Save descriptors in long_format
                                    self.po.update_one_row_per_frame(
                                        results_i['i'] * self.po.vars['img_number'],
                                        (results_i['i'] + 1) * self.po.vars['img_number'],
                                        results_i['one_row_per_frame'])

                                self.po.add_analysis_visualization_to_first_and_last_images(results_i['i'],
                                                                                                     results_i[
                                                                                                         'efficiency_test_1'],
                                                                                                     results_i[
                                                                                                         'efficiency_test_2'])
                            del grouped_results
                        del subtotals
                        duration = np.round((default_timer() - tii) / 60, 2)
                        self.image_from_thread.emit(
                            {"current_image": self.po.last_image.bgr,
                             "message": f"{self.status['folder']}, Analyzed {len(self.po.vars['analyzed_individuals'])}/{len(self.po.vars['analyzed_individuals'])} arenas (100%), Parallel analysis took {duration} minutes"})
                        logging.info(f"Parallel analysis lasted {duration} minutes")
                    except MemoryError:
                        self.update_status(False, f"Not enough memory, reduce the core number for parallel analysis")
                if self.status['continue']:
                    self.po.save_tables()
            else:
                self.update_status(False, f"Requires an additional {memory_diff}GB of RAM to run")
        except MemoryError:
            self.update_status(False, f"Requires additional memory to run")

    def load_one_arena(self):
        """
        Load a single arena from images or video to perform motion analysis.
        """
        if self.po.first_im is None:
            self.pre_processing()
        if self.status['continue']:
            arena = self.po.all['arena']
            i = np.nonzero(np.array(self.po.vars['analyzed_individuals']) == arena)[0][0]
            true_frame_width = self.po.right[i] - self.po.left[i]
            if self.po.all['overwrite_unaltered_videos'] and os.path.isfile(f'ind_{arena}.h5'):
                remove_h5_key(f'ind_{arena}.h5', 'video')
            background = None
            background2 = None
            if self.po.vars['subtract_background']:
                background = read_h5(f'ind_{arena}.h5', 'background')
                if self.po.vars['convert_for_motion']['logical'] != 'None':
                    background2 = read_h5(f'ind_{arena}.h5', 'background2')
            vid_name = None
            if self.po.vars['video_list'] is not None:
                vid_name = self.po.vars['video_list'][i]
            visu, converted_video, converted_video2 = read_one_arena(self.po.all['arena'],
                self.po.vars['already_greyscale'], self.po.vars['convert_for_motion'],
                None, true_frame_width, vid_name, background, background2)

            save_loaded_video: bool = False
            if visu is None or (self.po.vars['already_greyscale'] and converted_video is None):
                logging.info(f"{self.status['folder']}, Starting to load arena n°{arena} from images")
                cr = [self.po.top[i], self.po.bot[i],
                      self.po.left[i], self.po.right[i]]
                vids = create_empty_videos(self.po.data_list, cr,
                    self.po.vars['lose_accuracy_to_save_memory'], self.po.vars['already_greyscale'],
                    self.po.vars['convert_for_motion'])
                self.po.visu, self.po.converted_video, self.po.converted_video2 = vids

                prev_img = None
                pat_tracker = PercentAndTimeTracker(self.po.vars['img_number'])
                is_landscape = self.po.first_image.image.shape[0] < self.po.first_image.image.shape[1]
                img = self.po.first_image.image
                for image_i, image_name in enumerate(self.po.data_list):
                    current_percentage, eta = pat_tracker.get_progress()
                    reduce_image_dim = self.po.vars['already_greyscale'] and self.po.reduce_image_dim
                    img, prev_img = read_rotate_crop_and_reduce_image(image_name, prev_img,
                        self.po.first_image.crop_coord, cr, self.po.all['raw_images'], is_landscape,
                        reduce_image_dim)
                    self.image_from_thread.emit(
                        {"message": f"{self.status['folder']}, Loading arena n°{arena} ({current_percentage}%{eta})", "current_image": img})
                    if self.po.vars['already_greyscale']:
                        self.po.converted_video[image_i, ...] = img
                    else:
                        self.po.visu[image_i, ...] = img

                    if not self.can_continue():
                        return
                if not self.po.vars['already_greyscale']:
                    msg = "Starting: video conversion"
                    if background is not None :
                        msg += ", background subtraction"
                    if self.po.vars['filter_spec'] is not None:
                        msg += ", filtering"
                    msg += "..."
                    self.image_from_thread.emit({"message": f"{self.status['folder']}, {msg}", "current_image": img})
                    converted_videos = convert_subtract_and_filter_video(self.po.visu,
                                                                            self.po.vars['convert_for_motion'],
                                                                            background, background2,
                                                                            self.po.vars['lose_accuracy_to_save_memory'],
                                                                            self.po.vars['filter_spec'])
                    self.po.converted_video, self.po.converted_video2 = converted_videos

                save_loaded_video = True
                if self.po.vars['already_greyscale']:
                    self.videos_in_ram = self.po.converted_video
                else:
                    if self.po.vars['convert_for_motion']['logical'] == 'None':
                        self.videos_in_ram = [self.po.visu, self.po.converted_video.copy()]
                    else:
                        self.videos_in_ram = [self.po.visu, self.po.converted_video.copy(),
                                              self.po.converted_video2.copy()]
            else:
                logging.info(f"{self.status['folder']}, Starting to load arena n°{arena} from .h5 saved file")
                self.videos_in_ram = None
            l = [i, arena, self.po.vars, False, False, False, self.videos_in_ram]
            self.po.motion = MotionAnalysis(l)

            if self.videos_in_ram is None:
                self.po.converted_video = self.po.motion.converted_video.copy()
                if self.po.vars['convert_for_motion']['logical'] != 'None':
                    self.po.converted_video2 = self.po.motion.converted_video2.copy()
            if not self.can_continue():
                return
            self.po.motion.assess_motion_detection()
            self.when_loading_finished.emit(save_loaded_video)

            if self.po.motion.visu is None:
                visu = bracket_to_uint8_image_contrast(self.po.motion.converted_video)
                if len(visu.shape) == 3:
                    visu = np.stack((visu, visu, visu), axis=3)
                self.po.motion.visu = visu

    def one_detection(self):
        """
        Perform quick video segmentation and update motion detection parameters.

        This method is responsible for initiating a quick video segmentation process and updating the motion detection
        parameters accordingly. It handles duplicate video conversion based on certain logical conditions and computes
        video options.
        """
        if self.po.motion is None:
            self.load_one_arena()
        if self.status['continue']:
            self.message_from_thread.emit(f"{self.status['folder']}, Arena n°{self.po.all['arena']}: Video segmentation")
            self.po.motion.converted_video = self.po.converted_video.copy()
            if self.po.vars['convert_for_motion']['logical'] != 'None':
                self.po.motion.converted_video2 = self.po.converted_video2.copy()
            self.po.motion.detection(compute_all_possibilities=self.po.all['compute_all_options'])
            if self.po.all['compute_all_options']:
                self.po.computed_video_options = np.ones(5, bool)
            else:
                self.po.computed_video_options = np.zeros(5, bool)
                self.po.computed_video_options[self.po.all['video_option']] = True

    def post_processing(self):
        """
        Handle post-processing operations for motion analysis and video processing.

        Extended Description
        --------------------
        This method is responsible for managing various post-processing steps,
        including video segmentation, contour detection, and updating motion analysis
        parameters. It processes different video options based on the configuration
        settings and handles motion detection failures by emitting appropriate signals.

        Notes
        -----
        This method performs a series of operations that are computationally intensive.
        It leverages NumPy and OpenCV for image processing tasks. The method assumes
        that the parent object has been properly initialized with all required attributes
        and configurations.

        Attributes
        ----------
        self.po.vars['already_greyscale'] : bool
            Indicates if the video is already in greyscale format.
        self.po.vars['convert_for_motion']['logical'] : str
            Indicates the logical conversion method for motion analysis.
        self.po.converted_video : ndarray
            The converted video data for motion analysis.
        self.po.converted_video2 : ndarray
            Another converted video data for motion analysis.
        self.po.visu : ndarray
            The visual representation of the video data.
        self.videos_in_ram : list or tuple
            The videos currently in RAM, either a single video or multiple.
        self.po.vars['color_number'] : int
            The number of colors in the video.
        self.po.all['compute_all_options'] : bool
            Indicates if all options should be computed.
        self.po.all['video_option'] : int
            The current video option to be processed.
        self.po.motion.start : int
            The start frame for motion analysis.
        self.po.motion.step : int
            The step interval in frames for motion analysis.
        self.po.motion.lost_frames : int
            The number of lost frames during motion analysis.
        self.po.motion.substantial_growth : int
            The substantial growth threshold for motion detection.
        self.po.all['arena'] : int
            The arena identifier used in motion analysis.
        self.po.vars['specimen_activity'] : str
            Indicates if fading effects should be applied.
        self.po.motion.dims : tuple
            The dimensions of the motion data.
        """
        if self.po.vars['color_number'] > 2:
            analyses_to_compute = [0]
        else:
            if self.po.all['compute_all_options']:
                logging.info(f"{self.status['folder']}, Arena n°{self.po.all['arena']}: Computing all options")
                analyses_to_compute = np.arange(5)
            else:
                logging.info(f"{self.status['folder']}, Arena n°{self.po.all['arena']}: Computing option n°{self.po.all['video_option']}")
                analyses_to_compute = [self.po.all['video_option']]
        time_parameters = [self.po.motion.start, self.po.motion.step,
                           self.po.motion.lost_frames, self.po.motion.substantial_growth]

        args = [self.po.all['arena'] - 1, self.po.all['arena'], self.po.vars,
                False, False, False, self.videos_in_ram]
        mask = [[], [], []]
        for seg_i in analyses_to_compute:
            if self.status['continue']:
                analysis_i = MotionAnalysis(args)
                analysis_i.segmented = np.zeros(analysis_i.converted_video.shape[:3], dtype=np.uint8)
                if self.po.all['compute_all_options']:
                    if seg_i == 0:
                        analysis_i.segmented = self.po.motion.segmented
                    else:
                        if seg_i == 1:
                            mask = self.po.motion.luminosity_segmentation
                        elif seg_i == 2:
                            mask = self.po.motion.gradient_segmentation
                        elif seg_i == 3:
                            mask = self.po.motion.logical_and
                        elif seg_i == 4:
                            mask = self.po.motion.logical_or
                        if mask is not None:
                            analysis_i.segmented[mask[0], mask[1], mask[2]] = 1
                else:
                    if self.po.computed_video_options[self.po.all['video_option']]:
                        if self.po.motion is None:
                            self.load_one_arena()
                        if self.status['continue']:
                            if self.po.motion.segmented is None:
                                self.one_detection()
                            if self.status['continue']:
                                analysis_i.segmented = self.po.motion.segmented
                if self.status['continue']:
                    analysis_i.start = time_parameters[0]
                    analysis_i.step = time_parameters[1]
                    analysis_i.lost_frames = time_parameters[2]
                    analysis_i.substantial_growth = time_parameters[3]
                    analysis_i.origin_idx = self.po.motion.origin_idx
                    analysis_i.initialize_post_processing()
                    analysis_i.t = analysis_i.start

                    while not self.isInterruptionRequested() and analysis_i.t < analysis_i.binary.shape[0]:
                        analysis_i.update_shape(False)
                        contours = np.nonzero(get_contours(analysis_i.binary[analysis_i.t - 1, :, :]))
                        current_image = self.po.motion.visu[analysis_i.t - 1, :, :, :].copy()
                        current_image[contours[0], contours[1], :] = self.po.vars['contour_color']
                        self.image_from_thread.emit(
                            {"message": f"{self.status['folder']}, Arena n°{self.po.all['arena']}, Option n°{seg_i + 1}, Frame n°{analysis_i.t}/{analysis_i.binary.shape[0]}",
                             "current_image": current_image})
                    if self.can_continue():
                        if analysis_i.start is None:
                            analysis_i.binary = np.repeat(np.expand_dims(analysis_i.origin, 0),
                                                       analysis_i.converted_video.shape[0], axis=0)
                            if self.po.vars['color_number'] > 2:
                                self.message_from_thread.emit(
                                    f"{self.status['folder']}, Arena n°{self.po.all['arena']}, Failed to detect motion. Redo image analysis (with only 2 colors?)")
                            else:
                                self.message_from_thread.emit(f"{self.status['folder']}, Arena n°{self.po.all['arena']}, Option n°{seg_i + 1} failed to detect motion")

                        if self.po.all['compute_all_options']:
                            if seg_i == 0:
                                self.po.motion.segmented = analysis_i.binary
                            elif seg_i == 1:
                                self.po.motion.luminosity_segmentation = np.nonzero(analysis_i.binary)
                            elif seg_i == 2:
                                self.po.motion.gradient_segmentation = np.nonzero(analysis_i.binary)
                            elif seg_i == 3:
                                self.po.motion.logical_and = np.nonzero(analysis_i.binary)
                            elif seg_i == 4:
                                self.po.motion.logical_or = np.nonzero(analysis_i.binary)
                        else:
                            self.po.motion.segmented = analysis_i.binary
        if self.status['continue']:
            self.when_detection_finished.emit(f"{self.status['folder']}, Arena n°{self.po.all['arena']}, Post processing done: read, save or run all arenas")

    def change_one_arena_result(self):
        """
        Modify the motion and results of an arena.

        Extended Description
        --------------------
        This method performs various operations on the motion data of an arena,
        including binary mask creation, descriptor computation, and transition
        detection. It also handles optional computations like fading effects and
        segmentation based on different video options.
        """
        self.status['message'] = f"Analyze and save Arena n°{self.po.all['arena']}"
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}")
        if self.po.motion.start is None:
            self.po.motion.binary = np.repeat(np.expand_dims(self.po.motion.origin, 0),
                                                     self.po.motion.converted_video.shape[0], axis=0).astype(np.uint8)
        else:
            if self.po.all['compute_all_options']:
                mask = [[], [], []]
                if self.po.all['video_option'] == 0:
                    self.po.motion.binary = self.po.motion.segmented
                else:
                    if self.po.all['video_option'] == 1:
                        mask = self.po.motion.luminosity_segmentation
                    elif self.po.all['video_option'] == 2:
                        mask = self.po.motion.gradient_segmentation
                    elif self.po.all['video_option'] == 3:
                        mask = self.po.motion.logical_and
                    elif self.po.all['video_option'] == 4:
                        mask = self.po.motion.logical_or
                    self.po.motion.binary = np.zeros(self.po.motion.dims, dtype=np.uint8)
                    if mask is not None:
                        self.po.motion.binary[mask[0], mask[1], mask[2]] = 1
            else:
                self.po.motion.binary = np.zeros(self.po.motion.dims[:3], dtype=np.uint8)
                if self.po.computed_video_options[self.po.all['video_option']]:
                    self.po.motion.binary = self.po.motion.segmented
        self.analyze_post_processing_results()
        if not self.can_continue():
            return
        self.status['message'] = f"Arena n°{self.po.all['arena']}: (Over)writing results"
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}")
        self.po.motion.change_results_of_one_arena()
        self.po.motion = None
        self.status['message'] = f"Arena n°{self.po.all['arena']}: analysis done and saved"
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}")

    def analyze_post_processing_results(self):
        """
        Analyze post-processing results for motion data by performing a sequence of operations if no interruption is requested.

        Extended Description
        --------------------
        This method performs several post-processing steps on motion data, including descriptor extraction,
        growth transition detection, network analysis, Oscillation study, fractal descriptions, and updating results.
        Each step is conditional on the absence of an interruption request.
        """
        true_mem_use = self.po.motion.init_avail_mem - virtual_memory().available / (1024 ** 3)
        self.po.motion.bit_usage['images'] += 8 * 8 + 3 * 8
        expected_mem_use = ((self.po.motion.bit_usage['images']) * prod(self.po.motion.dims[1:]) + (self.po.motion.bit_usage['videos']) * prod(self.po.motion.dims)) * 1.16415e-10
        logging.info(f"Post processing memory usage: {true_mem_use} Go (forecast: {expected_mem_use} Go). Images: {self.po.motion.bit_usage['images']} bit, Videos: {self.po.motion.bit_usage['videos']} bit.")
        self.po.motion.bit_usage['images'] -= 8 * 8 + 3 * 8

        self.po.motion.dict_signal = self.image_from_thread.emit
        if not self.can_continue():
            return
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Computing descriptors")
        self.po.motion.get_descriptors_from_binary(release_memory=self.po.video_task != 'change_one_arena_result')
        if not self.can_continue():
            return
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Detecting growth transitions")
        self.po.motion.detect_growth_transitions()
        true_mem_use = self.po.motion.init_avail_mem - virtual_memory().available / (1024 ** 3)
        self.po.motion.bit_usage['images'] += 2 * 8
        expected_mem_use = ((self.po.motion.bit_usage['images']) * prod(self.po.motion.dims[1:]) + self.po.motion.bit_usage['videos'] * prod(self.po.motion.dims)) * 1.16415e-10
        logging.info(f"Growth transitions memory usage: {true_mem_use} Go (forecast: {expected_mem_use} Go). Images: {self.po.motion.bit_usage['images']} bit, Videos: {self.po.motion.bit_usage['videos']} bit.")
        self.po.motion.bit_usage['images'] -= 2 * 8

        if not self.can_continue():
            return
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Detecting network")
        self.detect_network_dynamics()
        if not self.can_continue():
            return
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Extracting graph")
        self.extract_graph_dynamics()
        if not self.can_continue():
            return
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Detecting oscillatory patterns")
        self.detect_oscillations_dynamics()
        if not self.can_continue():
            return
        self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Computing fractal dimension")
        self.fractal_descriptions()

    def detect_network_dynamics(self):
        """
        Detects and tracks dynamic features (e.g., pseudopods) in a biological network over time from video data.

        Analyzes spatiotemporal dynamics of a network structure using binary masks and grayscale video data. Processes each frame to detect network components, optionally identifies pseudopods, applies temporal smoothing, and generates visualization overlays. Saves coordinate data for detected networks if enabled.

        Notes
        -----
        - Memory-intensive operations on large arrays may require system resources.
        - Temporal smoothing effectiveness depends on network dynamics consistency between frames.
        - Pseudopod detection requires sufficient contrast with the background in grayscale images.
        """
        if not self.po.vars['several_blob_per_arena'] and self.po.vars['save_coord_network']:
            self.po.motion.bit_usage['images'] += (9 + 12) * 8 * 2 + 14 * 8
            self.po.motion.bit_usage['videos'] += 2 * 2 + 8
            expected_mem_use = ((self.po.motion.bit_usage['images']) * prod(self.po.motion.dims[1:]) + (self.po.motion.bit_usage['videos']) * prod(self.po.motion.dims)) * 1.16415e-10
            net_track = NetworkTracking(self.po.motion)
            net_track.init_tracking()
            for t in np.arange(net_track.starting_time, net_track.dims[0]):  # 20):#
                if self.isInterruptionRequested():
                    return False
                complete_network = net_track.segment_frame(t)
                self.image_from_thread.emit({
                                    'message': f"{self.status['folder']}, {self.status['message']}: Detecting network, step 1/2: rough detection, {round(t / net_track.dims[0] * 100, 2)}%",
                                    'current_image': complete_network})
            if net_track.dims[0] == 1:
                net_track.network_dynamics = complete_network
            else:
                for t in np.arange(net_track.starting_time, net_track.dims[0]):  # 20):#
                    if self.isInterruptionRequested():
                        return False
                    imtoshow = net_track.post_process(t)
                    self.image_from_thread.emit({
                                        'message': f"{self.status['folder']}, {self.status['message']}: Detecting network, step 2/2: final detection, {round(t / net_track.dims[0] * 100, 2)}%",
                                        'current_image': imtoshow})
            self.po.motion.coord_network, self.po.motion.pseudopod_coord = net_track.save_network()
            true_mem_use = self.po.motion.init_avail_mem - virtual_memory().available / (1024 ** 3)
            logging.info(f"Network detection memory usage: {true_mem_use} Go (forecast: {expected_mem_use} Go). Images: {self.po.motion.bit_usage['images']} bit, Videos: {self.po.motion.bit_usage['videos']} bit.")
            self.po.motion.bit_usage['images'] -= (9 + 12) * 8 * 2 + 14 * 8
            self.po.motion.bit_usage['videos'] -= 2 * 2 + 8
            del net_track

    def extract_graph_dynamics(self):
        """
        Extracts dynamic graph data from video frames based on network dynamics.

        This function processes time-series binary network structures to extract evolving vertices and edges over time. It computes spatial relationships between networks and an origin point through image processing steps including contour detection, padding for alignment, skeleton extraction, and morphological analysis. Vertex and edge attributes like position, connectivity, width, intensity, and betweenness are compiled into tables saved as CSV files.

        Notes
        ---
        Output CSVs use NumPy arrays converted to pandas DataFrames with columns:
        - Vertex table includes timestamps (t), coordinates (y,x), and connectivity flags.
        - Edge table contains betweenness centrality calculated during skeleton processing.
        Origin contours are spatially aligned through padding operations to maintain coordinate consistency across time points.
        """
        if not self.po.vars['several_blob_per_arena'] and self.po.vars['save_graph']:
            self.po.motion.bit_usage['images'] += 5*8 + 64 + 3*32 + 3*8
            self.po.motion.bit_usage['videos'] += 8
            expected_mem_use = ((self.po.motion.bit_usage['images']) * prod(
                self.po.motion.dims[1:]) + (self.po.motion.bit_usage['videos']) * prod(
                self.po.motion.dims)) * 1.16415e-10
            if self.po.motion.coord_network is None:
                self.po.motion.coord_network = np.array(np.nonzero(self.po.motion.binary))
            graph_track = GraphTracking(self.po.motion.converted_video, self.po.motion.coord_network,
                                        self.po.motion.one_descriptor_per_arena['arena'],
                                        self.po.motion.origin, self.po.motion.pseudopod_coord)
            for t in np.arange(graph_track.starting_time, graph_track.dims[0]):  # t=35 t=15  Y, X = 866, 733
                graph = graph_track.extract_graph(t)
                if self.isInterruptionRequested():
                    return False
                self.image_from_thread.emit(
                    {'message': f"{self.status['folder']}, {self.status['message']}: Detecting graph, {round(t / graph_track.dims[0] * 100, 2)}%",
                     'current_image': graph})
            graph_track.save_graph()
            true_mem_use = self.po.motion.init_avail_mem - virtual_memory().available / (1024 ** 3)
            logging.info(f"Graph tracking memory usage: {true_mem_use} Go (forecast: {expected_mem_use} Go). Images: {self.po.motion.bit_usage['images']} bit, Videos: {self.po.motion.bit_usage['videos']} bit.")
            self.po.motion.bit_usage['images'] -= 5*8 + 64 + 3*32 + 3*8
            self.po.motion.bit_usage['videos'] -= 8
            del graph_track

    def detect_oscillations_dynamics(self):
        """
        Detects oscillatory dynamics in a labeled arena from processed video data

        Notes
        -----
        - Processes video data by calculating intensity gradients to detect directional oscillations
        - Memory-intensive operations use float16 when available RAM would otherwise be exceeded
        - Saves coordinate arrays if requested, which may consume significant disk space for large datasets
        """
        if (self.po.vars['save_coord_thickening_slimming'] or self.po.vars['oscilacyto_analysis']) and self.po.motion.converted_video.shape[0] > 1:
            self.po.motion.bit_usage['images'] += 3*8 + 2*32
            self.po.motion.bit_usage['videos'] += 16
            expected_mem_use = ((self.po.motion.bit_usage['images']) * prod(
                self.po.motion.dims[1:]) + (self.po.motion.bit_usage['videos']) * prod(
                self.po.motion.dims)) * 1.16415e-10
            osci_track = OscillationsTracking(self.po.motion)
            osci_track.init_tracking()
            for t in np.arange(osci_track.starting_time, osci_track.dims[0]):
                if self.isInterruptionRequested():
                    return False
                oscillations_image = osci_track.find_oscillations_in_frame(t)
                self.image_from_thread.emit(
                    {'message': f"{self.status['folder']}, {self.status['message']}: Detecting oscillating areas, {round(t / osci_track.dims[0] * 100, 2)}%",
                     'current_image': oscillations_image})
            osci_track.save_oscillations()
            true_mem_use = self.po.motion.init_avail_mem - virtual_memory().available / (1024 ** 3)
            logging.info(f"Oscillations analysis memory usage: {true_mem_use} Go (forecast: {expected_mem_use} Go). Images: {self.po.motion.bit_usage['images']} bit, Videos: {self.po.motion.bit_usage['videos']} bit")
            self.po.motion.bit_usage['images'] -= 3*8 + 2*32
            self.po.motion.bit_usage['videos'] -= 16
            del osci_track


    def fractal_descriptions(self):
        """
        Method for analyzing fractal patterns in binary data.

        Fractal analysis is performed on the binary representation of the data,
        optionally considering network dynamics if specified. The results
        include fractal dimensions, R-values, and box counts for the data.

        If network analysis is enabled, additional fractal dimensions,
        R-values, and box counts are calculated for the inner network.
        If 'output_in_mm' is True, then values in mm can be obtained.
        """
        if self.po.vars['fractal_analysis']:
            logging.info(f"{self.status['message']}. Starting fractal analysis.")

            if self.po.motion.coord_network is not None:
                box_counting_dimensions = np.zeros((self.po.motion.dims[0], 7), dtype=np.float64)
            else:
                box_counting_dimensions = np.zeros((self.po.motion.dims[0], 3), dtype=np.float64)

            for t in np.arange(self.po.motion.dims[0]):
                if self.isInterruptionRequested():
                    return False
                if self.po.motion.coord_network is not None:
                    current_network = np.zeros(self.po.motion.dims[1:], dtype=np.uint8)
                    net_t = self.po.motion.coord_network[1:, self.po.motion.coord_network[0, :] == t]
                    current_network[net_t[0], net_t[1]] = 1
                    box_counting_dimensions[t, 0] = current_network.sum()
                    zoomed_binary, side_lengths = prepare_box_counting(self.po.motion.binary[t, ...], min_mesh_side=self.po.vars[
                        'fractal_box_side_threshold'], zoom_step=self.po.vars['fractal_zoom_step'], contours=True)
                    box_counting_dimensions[t, 1], box_counting_dimensions[t, 2], box_counting_dimensions[
                        t, 3] = box_counting_dimension(zoomed_binary, side_lengths)
                    zoomed_binary, side_lengths = prepare_box_counting(current_network,
                                                                       min_mesh_side=self.po.vars[
                                                                           'fractal_box_side_threshold'],
                                                                       zoom_step=self.po.vars['fractal_zoom_step'],
                                                                       contours=False)
                    box_counting_dimensions[t, 4], box_counting_dimensions[t, 5], box_counting_dimensions[
                        t, 6] = box_counting_dimension(zoomed_binary, side_lengths)
                else:
                    zoomed_binary, side_lengths = prepare_box_counting(self.po.motion.binary[t, ...],
                                                                       min_mesh_side=self.po.vars['fractal_box_side_threshold'],
                                                                       zoom_step=self.po.vars['fractal_zoom_step'], contours=True)
                    box_counting_dimensions[t, :] = box_counting_dimension(zoomed_binary, side_lengths)

                self.message_from_thread.emit(f"{self.status['folder']}, {self.status['message']}: Computing box-counting dimension, {round(t / self.po.motion.dims[0] * 100, 2)}%")

            if self.po.motion.coord_network is not None:
                self.po.motion.one_row_per_frame["inner_network_size"] = box_counting_dimensions[:, 0]
                self.po.motion.one_row_per_frame["fractal_dimension"] = box_counting_dimensions[:, 1]
                self.po.motion.one_row_per_frame["fractal_r_value"] = box_counting_dimensions[:, 2]
                self.po.motion.one_row_per_frame["fractal_box_nb"] = box_counting_dimensions[:, 3]
                self.po.motion.one_row_per_frame["inner_network_fractal_dimension"] = box_counting_dimensions[:, 4]
                self.po.motion.one_row_per_frame["inner_network_fractal_r_value"] = box_counting_dimensions[:, 5]
                self.po.motion.one_row_per_frame["inner_network_fractal_box_nb"] = box_counting_dimensions[:, 6]
                if self.po.vars['output_in_mm']:
                    self.po.motion.one_row_per_frame["inner_network_size"] *= self.po.vars['average_pixel_size']
            else:
                self.po.motion.one_row_per_frame["fractal_dimension"] = box_counting_dimensions[:, 0]
                self.po.motion.one_row_per_frame["fractal_box_nb"] = box_counting_dimensions[:, 1]
                self.po.motion.one_row_per_frame["fractal_r_value"] = box_counting_dimensions[:, 2]
            logging.info(f"Fractal estimation memory usage: {self.po.motion.init_avail_mem - virtual_memory().available / (1024 ** 3)}")
            if self.po.vars['save_coord_network']:
                del self.po.motion.coord_network

class VideoReaderThread(BaseThread):
    """
    Thread for reading a video in the GUI.

    Signals
    --------
    message_from_thread : Signal(dict)
        Signal emitted during the video reading to display images to the GUI.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    message_from_thread = QtCore.Signal(dict)

    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for reading a video in the GUI

        Parameters
        ----------
        po : ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(VideoReaderThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Summary
        -------
        Run the video analysis process, applying segmentation and contouring to each frame.

        Extended Description
        --------------------
        This method performs video analysis by segmenting frames based on selected options and overlaying contours.
        It also updates the UI with progress messages.

        Notes
        -----
        This method emits signals to update the UI with progress messages and current images.
        It uses OpenCV for morphological operations on video frames.
        """
        video_analysis = self.po.motion.visu.copy()
        self.message_from_thread.emit(
            {"current_image": video_analysis[0, ...], "message": f"Video preparation... Do not close until it is finished."})
        video_mask = np.zeros(self.po.motion.dims[:3], dtype=np.uint8)
        mask = [[], [], []]
        if self.po.load_quick_full > 0:
            if self.po.all['compute_all_options']:
                if self.po.all['video_option'] == 0:
                    video_mask = self.po.motion.segmented
                else:
                    if self.po.all['video_option'] == 1:
                        mask = self.po.motion.luminosity_segmentation
                    elif self.po.all['video_option'] == 2:
                        mask = self.po.motion.gradient_segmentation
                    elif self.po.all['video_option'] == 3:
                        mask = self.po.motion.logical_and
                    elif self.po.all['video_option'] == 4:
                        mask = self.po.motion.logical_or
                    video_mask[mask[0], mask[1], mask[2]] = 1
            else:
                if self.po.computed_video_options[self.po.all['video_option']]:
                    video_mask = self.po.motion.segmented

        frame_delay = (8 + np.log10(self.po.motion.dims[0])) / self.po.motion.dims[0]
        current_image = video_analysis[0, ...]
        for t in np.arange(self.po.motion.dims[0]):
            if self.isInterruptionRequested():
                break
            mask = cv2.morphologyEx(video_mask[t, ...], cv2.MORPH_GRADIENT, cross_33)
            mask = np.stack((mask, mask, mask), axis=2)
            current_image = video_analysis[t, ...].copy()
            current_image[mask > 0] = self.po.vars['contour_color']
            self.message_from_thread.emit(
                {"current_image": current_image, "message": f"Reading in progress... Image number: {t}"}) #, "time": timings[t]
            time.sleep(frame_delay)
        self.message_from_thread.emit({"current_image": current_image, "message": ""})#, "time": timings[t]


class WriteVideoThread(BaseThread):
    """
    Thread for writing one video per arena in the current folder.

    Notes
    -----
    This class uses `QThread` to manage the process asynchronously.
    """
    def __init__(self, po, parent=None):
        """
        Initialize the worker thread for writing the video corresponding to the current arena

        Parameters
        ----------
        po : ProgramOrganizer
            The object containing current analysis parameters and connecting all methods of the software.
        parent : QObject, optional
            The parent object of this thread instance. In use, an instance of CellectsMainWidget class. Default is None.
        """
        super(WriteVideoThread, self).__init__(parent)
        self.setParent(parent)
        self.po: ProgramOrganizer = po

    def work(self):
        """
        Run the visualization or converted video for a specific arena and save it as an .h5 file.

        Parameters
        ----------
        self : object
            The instance of the class containing this method.

        Raises
        ------
        FileNotFoundError
            When the path to write the video is not specified.
        """
        arena = self.po.all['arena']
        if not self.po.vars['already_greyscale']:
            write_video(self.po.visu, f'ind_{arena}.h5')
        else:
            write_video(self.po.converted_video, f'ind_{arena}.h5', is_color=False)

def motion_analysis_process(lower_bound: int, upper_bound: int, vars_dict: dict, subtotals: Queue) -> None:
    """
    Motion Analysis Process for parallel computing

    Process a group of motion analysis results and store them in a queue.

    Parameters
    ----------
    lower_bound : int
        The lower bound index for the range of analysis.
    upper_bound : int
        The upper bound index (exclusive) for the range of analysis.
    vars_dict : dict
        Dictionary containing variables and configurations for the motion analysis process.
    subtotals : Queue
        A queue to store intermediate results.
    Notes
    -----
    This function processes a range of motion analysis results based on the provided configuration variables and
    stores the intermediate results in a queue.
    """
    grouped_results = []
    for i in range(lower_bound, upper_bound):
        analysis_i = MotionAnalysis([i, i + 1, vars_dict, True, True, False, None])
        results_i = dict()
        results_i['arena'] = analysis_i.one_descriptor_per_arena['arena']
        results_i['i'] = analysis_i.one_descriptor_per_arena['arena'] - 1
        if not vars_dict['several_blob_per_arena']:
            # Save basic statistics
            results_i['one_row_per_arena'] = analysis_i.one_descriptor_per_arena
            # Save descriptors in long_format
            results_i['one_row_per_frame'] = analysis_i.one_row_per_frame

        results_i['first_move'] = analysis_i.one_descriptor_per_arena["first_move"]
        # Save efficiency visualization
        results_i['efficiency_test_1'] = analysis_i.efficiency_test_1
        results_i['efficiency_test_2'] = analysis_i.efficiency_test_2
        grouped_results.append(results_i)
        del analysis_i

    subtotals.put(grouped_results)