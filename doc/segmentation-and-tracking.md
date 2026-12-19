# Segmentation and tracking in Cellects

!!! abstract "Scope & Approach"
    Cellects is a **classical image-processing pipeline** (not deep learning) for 2D fixed-camera timelapse experiments where organisms grow or move on an immobile surface.

## Algorithms at a glance

<div class="grid cards algo-cards" markdown>

-   **1. One-image segmentation** · `OneImageAnalysis`

    ---
    Segments the first and last frames using color-space conversions (`BGR`, `LAB`, `HSV`, `LUV`, `HLS`, `YUV`), weighted channel sums, PCA, background subtraction, filtering, **Otsu thresholding**, **k-means clustering** (>2 classes), **rolling-window thresholding**, and logical mask ops (`AND` / `OR` / `XOR`).

-   **2. Auto-exploration** *(optional)* · `OneImageAnalysis`

    ---
    Scores candidate filters (`find_potential_filters`) or color-space combinations (`find_color_space_combinations`) to find the best projection automatically.

-   **3. Video segmentation** · `MotionAnalysis`

    ---
    Segments the full timelapse via **frame-by-frame**, **dynamic luminance threshold**, **dynamic temporal slope**, or logical `AND` / `OR` combinations.

-   **4. Post-processing** · `MotionAnalysis.update_shape`

    ---
    Cleans binary masks with sliding-window consensus, growth-jump rejection, morphological opening/closing, hole filling, fading/retraction removal, peripheral growth suppression, and fragment connection (`ProgressivelyAddDistantShapes`).

-   **5. Tracking** · `MotionAnalysis` / `ConnectedComponentsTracking`

    ---
    Follows specimen(s) over time via single-specimen temporal continuity (union with previous mask) **or** multi-blob **connected-component tracking**.

-   **6. Optional analysis** · `NetworkTracking` / `GraphTracking` / `OscillationsTracking`

    ---
    Two-step network & pseudopod detection, skeleton/graph extraction, intensity-gradient oscillation detection, and box-counting fractal dimension.

</div>

## Will the algorithms work on my data?

The pipeline works best when the specimen can be separated from the background by intensity, color, gradient, or a combination of these cues—with a stable or slowly changing background, sufficient signal-to-noise ratio, and a frame rate fast enough for the specimen movement.

!!! tip "Good fit"
    2D fixed-camera timelapse or endpoint images with distinct contrast, single growing/moving specimens (e.g., *Physarum* or cells), or separable colonies.

!!! warning "Higher risk / limits"
    Rapidly changing illumination, heavy occlusion/merging in multi-blob colonies, multi-class (>2) needs outside frame-by-frame segmentation, or motion too fast for the sampling interval.

!!! tip "Handling non-ideal backgrounds and drift"
    - **Inhomogeneous background:** Use background subtraction, masks, or rolling-window thresholding.
    - **Drift-corrected images:** Restrict analysis to the valid pixels.

### Specimen modes and temporal assumptions

=== "One specimen per arena"
    Deliberately strong on continuity: unions the current shape with the previous shape, connects nearby fragments, fills holes, removes faded or retracted pixels, and can suppress unrealistic growth near the arena boundary.

=== "Several blobs per arena"
    Tracks connected components over time—useful for colonies, but more sensitive when objects merge, split, or touch.

### Practical validation before a full run

The best practical test is to validate three stages using the software's visual feedback and efficiency tests to decide whether the methods are suitable before running a full experiment:

1. First-image segmentation
2. Last-image segmentation
3. One-arena video preview

??? note "Where each step lives in the documentation"
    | `index.md` location | What the user does there | Algorithmic role |
    |---|---|---|
    | Getting Started | Installs Cellects and reads the basics | prerequisite only |
    | First analysis: Data localisation | Selects folders, images/videos, sample number, and arena shape | defines arenas, crops, and expected specimen count |
    | First analysis: Image analysis window | Adjusts first/last image segmentation, masks, color space, filters, and uses automatic exploration or a fixed configuration | runs one-image projection, filtering, segmentation, shape validation, and optional automatic search |
    | First analysis: Video tracking window | Chooses one of five segmentation methods, validates one arena, then runs all arenas | runs video conversion, motion assessment, video segmentation, temporal post-processing, and tracking |
    | Improving the analysis: Advanced parameters | Exposes detailed controls (color number, filters, rolling window, origin state, fading, shape connection, memory flags) | exposes the internal algorithmic switches in detail |
    | Improving the analysis: Required outputs | Chooses CSV, video, network, graph, oscillation, or fractal outputs | determines which descriptors and tables are computed and saved |
    | API Reference | Gives programmatic access to the core classes | exposes `OneImageAnalysis`, `MotionAnalysis`, and related tools |

    The **Use Cases** and **Contributing** pages do not change the core algorithms; they provide examples and development guidance.

---

## Technical description

!!! info "Architecture overview"
    The implementation is built mainly around NumPy, OpenCV, NetworkX, SciPy, and pandas:

    - `OneImageAnalysis` processes single frames and evaluates candidate segmentation pipelines during automatic search.
    - `MotionAnalysis` processes videos.
    - `cellects_threads` and `program_organizer` bridge the GUI to all segmentation and tracking tools.

### 1. One-image segmentation

For a single image, Cellects first builds one or two projected images from the original frame. For color input, the BGR image is converted into a set of color spaces, including BGR, LAB, HSV, LUV, HLS, and YUV. A projection is a single-channel representation defined by a selected channel, a weighted sum of channels, or a principal component. A background estimate can also be subtracted before projection, and a filter can be applied to the projected image.

Segmentation of the projected image is then performed using:

- Otsu thresholding
- k-means clustering (when more than two classes are requested)
- Rolling-window thresholding (for non-uniform backgrounds)

If two projected images are present, their binary masks can be combined using logical AND, OR, or XOR operations—useful when different parts of the same object are best visible in two different color-space projections. The resulting mask is validated using connected-component analysis and shape-selection rules that can use the expected number of specimens, size, shape, arena mask, biological mask, background mask, and a mask from a previous frame.

#### Automatic exploration vs. fixed configuration

When the user requests automatic exploration in the image analysis window, Cellects scores candidate projections:

- **Grayscale images:** `find_potential_filters` searches through available filters.
- **Color images:** `find_color_space_combinations` searches through single channels, simple channel combinations, PCA, removal of redundant channels, and logical pairs of masks.

Candidates are scored using blob number, total area, spatial regularity, overlap with arena or biological/background masks, and agreement with a reference image. The best candidates are stored and displayed so that the user can inspect and select them.

- **First image:** Search is guided by the expected origin shapes.
- **Last image:** The first-image mask can be used as a reference, and arena masks can constrain the search.

In the image analysis window, the **Basic** button triggers this exploratory search, while **Apply current config** applies a user-defined fixed configuration—accessible in advanced mode.

### 2. Video segmentation

Once the image settings are accepted, Cellects converts the video using the same color-space projection, background subtraction, and filtering. It then determines an origin shape and estimates whether substantial motion has occurred. If the origin is invisible, Cellects segments a user-specified detection frame and, for single-specimen arenas, keeps either the largest or the most central component. It searches for a substantial growth or movement event and estimates a temporal step from intensity curves. If no motion is detected, the pipeline falls back to frame-by-frame segmentation.

The video tracking window offers five segmentation strategies:

1. **Frame-by-frame:** Applies the one-image pipeline to every frame, using the previous frame’s binary mask to help determine whether the object is bright or dark.
2. **Dynamic threshold:** Calibrates a luminance threshold from the early growth event and applies it over time using background quantiles.
3. **Dynamic slope:** Smooths the intensity signal in time, computes a temporal gradient, optionally squares the signal, and thresholds the resulting gradient.
4. **Logical AND combination:** Combines the threshold and slope masks using logical AND.
5. **Logical OR combination:** Combines the threshold and slope masks using logical OR.

When a second projection is active, each strategy can also combine the two projections logically. Drift-corrected images are handled by restricting processing to the valid pixel window.

!!! info "Multi-class k-means and previews"
    For multi-class k-means mode, the practical video path is mainly the frame-by-frame strategy because the adaptive luminance and slope methods are designed for two-class masks. Users can also compute several options for one arena and compare them visually before running the full dataset.

### 3. Post-processing & tracking

`MotionAnalysis.update_shape` refines the preliminary segmented video into a final binary mask video. It can apply a sliding window (requiring repeated pixel detection), reject frames with implausibly many new pixels, enforce arena borders, apply morphological opening/closing, and combine the current shape with the previous shape.

- **Single specimen:** Can connect nearby disconnected fragments (`ProgressivelyAddDistantShapes`), fill holes, detect fading or retraction, suppress unrealistic growth near the arena periphery, and fall back to the static origin mask if no motion is detected.
- **Several blobs per arena:** Passes the final binary video to `ConnectedComponentsTracking`, assigning identities over time and exporting per-colony coordinates and centroids.

### 4. Descriptors, optional modules & execution

From the final masks, Cellects computes per-frame descriptors, first-move detection, and growth-transition analysis (`growth_features`). Optional modules include:

- **`NetworkTracking`:** Two-step network detection (rough segmentation followed by temporal smoothing) with optional pseudopod detection.
- **`GraphTracking`:** Skeleton and graph extraction into evolving vertex and edge CSV tables.
- **`OscillationsTracking`:** Detection of oscillatory/thickening–slimming dynamics from intensity gradients.
- **Fractal analysis:** Box-counting dimension on binary contours (and on the inner network when network tracking is enabled).

Outputs include annotated videos, efficiency test images, CSV tables, and optional coordinate files. The video-running thread monitors available RAM and can process arenas sequentially or in parallel, with memory-saving options for large datasets.

