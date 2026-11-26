# Digital Image Processing

**Course:** Digital Image Processing (0613-CSE-4414)

[IHC_Tissue_Segmentation.ipynb](IHC_Tissue_Segmentation.ipynb) runs a full image processing pipeline that finds and measures tissue glands in an immunohistochemistry (IHC) microscopy image, [ihc_tissue.png](ihc_tissue.png).

## Pipeline

1. **Preprocessing:** grayscale conversion and a 5×5 Gaussian blur.
2. **Morphological operations:** erosion, dilation and the morphological gradient, using a 5×5 elliptical structuring element.
3. **Thresholding and segmentation:** adaptive Gaussian thresholding (block sizes compared from 51 to 511), mask cleaning and connected components, then distance transform and **watershed** to split touching glands.
4. **Feature extraction:** contour area, pixel count and centroid (from image moments) for each object.
5. **Visualisation:** original, preprocessed and segmented images side by side, plus an image annotated with each object's area and centroid.

## Result

The notebook detects 5 glands, covering 54.1% of the image. The largest is 52,352 px and the smallest is 2,124 px.

Requirements: `opencv-python`, `numpy`, `pandas`, `matplotlib`, `pillow`, `scikit-image`. Keep `ihc_tissue.png` in the same folder as the notebook.
