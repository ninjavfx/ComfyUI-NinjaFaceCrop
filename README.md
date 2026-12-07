# ComfyUI-NinjaFaceCrop
Detect faces with RetinaFace and crop them, either the classic auto way or with a fixed custom crop region.

Combines [ComfyUI-AutoCropFaces](https://github.com/liusida/ComfyUI-AutoCropFaces) and `face_crop_region` into a single node.

Forked from [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)

## Installation

Clone the repository into your ComfyUI `custom_nodes` directory:

```bash
git clone https://github.com/ninjavfx/ComfyUI-NinjaFaceCrop.git
```

Restart ComfyUI and refresh the browser. The RetinaFace weights are included. The node uses PyTorch, torchvision, NumPy and Pillow from the ComfyUI environment.

## Custom Nodes

### Ninja Face Crop

Detect faces and focus on one of them.

* `number_of_faces`: How many faces would you like to detect in total? (default: 5, min: 1, max: 100)

* `start_index`: Which face would you like to start with? (default: 0). Wraps around circularly if out of bounds.

* `scale_factor`: How much padding would you like to add? 1 for no padding. (default: 1.5, min: 0.5, max: 10)

* `shift_factor`: Where would you like the face to be placed in the output image? 0 for top edge, 0.5 centered, 1.0 bottom edge. (default: 0.45, min: 0, max: 1)

* `max_faces_per_image`: Maximum faces selected and shown per image, starting at `start_index` in the detected face order. The detector considers up to 50 candidate faces per image. (default: 50, min: 1, max: 1000)

* `aspect_ratio`: The aspect ratio for cropping, specified as `width` : `height`. (default: 1:1)

* `enable_preview`: Show the input image with colored, zero-based face indices and automatic crop dimensions. Indices follow `start_index` across the input batch. The boxes show automatic crops before custom cropping; dimensions are the original crop-data dimensions even when a box extends beyond an image edge. Each image in a batch gets its own preview. (default: off)

  When custom crop is enabled, the thicker green boxes show the resulting custom crop regions, including the size and offset adjustments.

* `custom_crop`: When enabled, apply a fixed region centered on the automatic crop, matching Auto Crop Faces followed by Face Crop Region. The automatic crop still uses `scale_factor`, `shift_factor`, and `aspect_ratio`. (default: off)

* `width`: Crop width when `custom_crop` is enabled, rounded to the nearest multiple of 32 and limited to the image width. (default: 512)

* `height`: Crop height when `custom_crop` is enabled, rounded to the nearest multiple of 32 and limited to the image height. (default: 512)

* `x_offset`: Shift the crop left by this many pixels. (default: 0)

* `y_offset`: Shift the crop down by this many pixels. (default: 0)

The `crop_data` output is updated to describe the actual cropped region `((width, height), (left, top, right, bottom))` so it stays compatible with `CROP_DATA` consumers such as the WAS node suite.

For a single detected face this is a single tuple. Multiple selected faces produce a list of tuples; WAS paste nodes expect a single tuple, so select one face for those workflows. If no faces are detected, the original image and its full-image crop data are returned. For input batches, the output does not record which source image each face came from; use one image at a time for crop-and-paste workflows.

This node contains code from ComfyUI-AutoCropFaces; its MIT license is included in `LICENSE`.
