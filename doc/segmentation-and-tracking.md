# Segmentation and tracking in Cellects

This page gives a single reference point for the segmentation and tracking algorithms in Cellects. It is divided into:

- A **user-oriented section**, helping you decide whether the methods are likely to work on a given dataset.
- A **technical section**, describing the processing chain.

## Will the algorithms work on my data?

Cellects is a classical image-processing pipeline (color-space projections, thresholding/k-means, temporal change detection, morphological post-processing, and connected-component tracking) rather than a deep-learning model. It is intended for fixed-camera timelapse experiments in which organisms grow or move on an immobile surface. The algorithms are expected to work best when the specimen can be separated from the background by intensity, color, gradient, or a combination of these cues. A stable or slowly changing background, sufficient signal-to-noise ratio, and a frame rate that is fast enough for the specimen movement are all important.

- **Good fit:** 2D fixed-camera timelapse or endpoint images with distinct contrast, single growing/moving specimens (e.g., *Physarum* or cells), or separable colonies.
- **Higher risk / limits:** Rapidly changing illumination, heavy occlusion/merging in multi-blob colonies, multi-class (>2) needs outside frame-by-frame segmentation, or motion too fast for the sampling interval.

### Specimen modes and temporal assumptions

Cellects supports both one specimen per arena and several blobs per arena, with different temporal assumptions:

=== "One specimen per arena"
    The pipeline is deliberately strong on continuity: it unions the current shape with the previous shape, connects nearby fragments, fills holes, removes faded or retracted pixels, and can suppress unrealistic growth near the arena boundary.

=== "Several blobs per arena"
    It tracks connected components, which is useful for colonies but can be more sensitive when objects merge, split, or touch.

### Practical validation before a full run

The best practical test is to validate three stages using the software's visual feedback and efficiency tests to decide whether the methods are suitable before running a full experiment:

1. First-image segmentation
2. Last-image segmentation
3. One-arena video preview

### Documentation-to-pipeline mapping

| `index.md` location | What the user does there | Algorithmic role |
|---|---|---|
| Getting Started | Installs Cellects and reads the basics | prerequisite only |
| First analysis: Data localisation | Selects folders, images/videos, sample number, and arena shape | defines arenas, crops, and expected specimen count |
| First analysis: Image analysis window | Adjusts first/last image segmentation, masks, color space, filters, and uses either automatic exploration or a fixed configuration | runs one-image projection, filtering, segmentation, shape validation, and optional automatic search |
| First analysis: Video tracking window | Chooses one of five segmentation methods, validates one arena, then runs all arenas | runs video conversion, motion assessment, video segmentation, temporal post-processing, and tracking |
| Improving the analysis: Advanced parameters | Exposes detailed controls such as color number, filters, rolling window, origin state, fading, shape connection, and memory flags | exposes the internal algorithmic switches in detail |
| Improving the analysis: Required outputs | Chooses CSV, video, network, graph, oscillation, or fractal outputs | determines which descriptors and tables are computed and saved |
| API Reference | Gives programmatic access to the core classes | exposes `OneImageAnalysis`, `MotionAnalysis`, and related tools |

!!! note "Non-algorithmic pages"
    The Use Cases and Contributing pages do not change the core algorithms; they provide examples and development guidance.

## Technical description

The implementation is built mainly around NumPy, OpenCV, SciPy, and pandas:

- `OneImageAnalysis` processes single frames and evaluates candidate segmentation pipelines during automatic search.
- `MotionAnalysis` processes videos.
- `cellects_threads` and `program_organizer` bridge the GUI to all segmentation and tracking tools.

### One-image segmentation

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

### Video segmentation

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

### Post-processing, tracking, and descriptors

The preliminary segmented video is refined in `MotionAnalysis` by `update_shape` into a final binary mask video. This step can use a sliding window to require that a pixel is detected repeatedly, reject frames with implausibly many new pixels, apply arena borders, and use morphological smoothing. For growing or moving specimens, the current shape is combined with the previous shape. For a single specimen, Cellects can connect nearby disconnected fragments, fill holes, detect fading or retraction, and suppress unrealistic growth near the arena periphery. For several blobs per arena, the final binary video is passed to connected-component tracking, which assigns identities over time.

From the final masks, Cellects computes per-frame descriptors, first-move detection, growth-transition analysis, and optional network tracking, graph extraction, oscillation analysis, and fractal dimension. The pipeline can save annotated videos, efficiency test images, CSV tables, and optional coordinate files. The video-running thread monitors available RAM and can process arenas sequentially or in parallel, with memory-saving options available for large datasets.
