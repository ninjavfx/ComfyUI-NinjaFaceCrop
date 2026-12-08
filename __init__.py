import torch
import comfy.utils
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from nodes import PreviewImage
from .Pytorch_Retinaface.pytorch_retinaface import Pytorch_RetinaFace
from comfy.model_management import get_torch_device


class NinjaFaceCrop:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "number_of_faces": (
                    "INT",
                    {
                        "default": 5,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                    },
                ),
                "scale_factor": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 0.5,
                        "max": 10,
                        "step": 0.1,
                        # "display": "slider",
                    },
                ),
                "shift_factor": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0,
                        "max": 1,
                        "step": 0.01,
                        # "display": "slider",
                    },
                ),
                "start_index": ("INT", {"default": 0, "step": 1, "display": "number"}),
                "max_faces_per_image": (
                    "INT",
                    {
                        "default": 50,
                        "min": 1,
                        "max": 1000,
                        "step": 1,
                    },
                ),
                "aspect_ratio": (
                    ["9:16", "2:3", "3:4", "4:5", "1:1", "5:4", "4:3", "3:2", "16:9"],
                    {
                        "default": "1:1",
                    },
                ),
                "custom_crop": ("BOOLEAN", {"default": False}),
                "width": ("INT", {"default": 512, "min": 32, "max": 16384, "step": 32}),
                "height": ("INT", {"default": 512, "min": 32, "max": 16384, "step": 32}),
                "x_offset": ("INT", {"default": 0, "min": -99999, "max": 99999, "step": 1}),
                "y_offset": ("INT", {"default": 0, "min": -99999, "max": 99999, "step": 1}),
                "enable_preview": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "CROP_DATA")
    RETURN_NAMES = ("face", "crop_data")

    FUNCTION = "auto_crop_faces"
    OUTPUT_NODE = True

    CATEGORY = "Faces"

    def aspect_ratio_string_to_float(self, str_aspect_ratio="1:1"):
        a, b = map(float, str_aspect_ratio.split(":"))
        return a / b

    def auto_crop_faces_in_image(
        self,
        image,
        max_number_of_faces,
        scale_factor,
        shift_factor,
        aspect_ratio,
        method="lanczos",
    ):
        image_255 = image * 255
        rf = Pytorch_RetinaFace(
            top_k=50, keep_top_k=max_number_of_faces, device=get_torch_device()
        )
        dets = rf.detect_faces(image_255)
        cropped_faces, bbox_info = rf.center_and_crop_rescale(
            image,
            dets,
            scale_factor=scale_factor,
            shift_factor=shift_factor,
            aspect_ratio=aspect_ratio,
        )

        # Add a batch dimension to each cropped face
        cropped_faces_with_batch = [face.unsqueeze(0) for face in cropped_faces]
        return cropped_faces_with_batch, bbox_info, bbox_info

    def auto_crop_faces_custom_in_image(
        self,
        image,
        max_number_of_faces,
        scale_factor,
        shift_factor,
        aspect_ratio,
        width,
        height,
        x_offset,
        y_offset,
    ):
        image_255 = image * 255
        rf = Pytorch_RetinaFace(
            top_k=50, keep_top_k=max_number_of_faces, device=get_torch_device()
        )
        dets = rf.detect_faces(image_255)
        _, auto_bbox_info = rf.center_and_crop_rescale(
            image, dets, scale_factor=scale_factor,
            shift_factor=shift_factor, aspect_ratio=aspect_ratio,
        )
        cropped_faces, bbox_info = rf.custom_crop(
            image,
            dets,
            scale_factor=scale_factor,
            shift_factor=shift_factor,
            aspect_ratio=aspect_ratio,
            width=width,
            height=height,
            x_offset=x_offset,
            y_offset=y_offset,
        )

        # Add a batch dimension to each cropped face
        cropped_faces_with_batch = [face.unsqueeze(0) for face in cropped_faces]
        return cropped_faces_with_batch, bbox_info, auto_bbox_info

    def make_preview(self, image, boxes, custom_boxes=()):
        preview = Image.fromarray(np.clip(image.detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)).convert("RGB")
        preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        sx = preview.width / image.shape[1]
        sy = preview.height / image.shape[0]
        draw = ImageDraw.Draw(preview)
        font_size = 2 * max(12, min(preview.size) // 35)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default(size=font_size)
        colors = ("#ff5252", "#00e5ff", "#ffdc40", "#69f06c", "#ef82ff", "#ff9f43")
        for _, (x1, y1, x2, y2) in custom_boxes:
            left, top = max(0, x1 * sx), max(0, y1 * sy)
            right, bottom = min(preview.width - 1, x2 * sx), min(preview.height - 1, y2 * sy)
            if left <= right and top <= bottom:
                draw.rectangle((left, top, right, bottom), outline="#00ff00", width=8)
        for index, ((width, height), (x1, y1, x2, y2)) in boxes:
            color = colors[index % len(colors)]
            left, top = max(0, x1 * sx), max(0, y1 * sy)
            right, bottom = min(preview.width - 1, x2 * sx), min(preview.height - 1, y2 * sy)
            if left > right or top > bottom:
                continue
            draw.rectangle((left, top, right, bottom), outline=color, width=3)
            label = f"#{index}  {width}x{height}"
            bounds = draw.textbbox((0, 0), label, font=font)
            label_width, label_height = bounds[2] - bounds[0] + 6, bounds[3] - bounds[1] + 6
            label_x = max(0, min(left, preview.width - label_width))
            label_y = max(0, min(top, preview.height - label_height))
            draw.rectangle((label_x, label_y, label_x + label_width, label_y + label_height), fill=color)
            draw.text((label_x + 3, label_y + 3 - bounds[1]), label, font=font, fill="black")
        return torch.from_numpy(np.array(preview).copy()).float().div(255)

    def auto_crop_faces(
        self,
        image,
        number_of_faces,
        start_index,
        max_faces_per_image,
        scale_factor,
        shift_factor,
        aspect_ratio,
        custom_crop,
        width,
        height,
        x_offset,
        y_offset,
        enable_preview=False,
        method="lanczos",
    ):
        """
        "image" - Input can be one image or a batch of images with shape (batch, width, height, channel count)
        "number_of_faces" - This is passed into PyTorch_RetinaFace which allows you to define a maximum number of faces to look for.
        "start_index" - The starting index of which face you select out of the set of detected faces.
        "scale_factor" - How much crop factor or padding do you want around each detected face.
        "shift_factor" - Pan up or down relative to the face, 0.5 should be right in the center.
        "aspect_ratio" - When we crop, you can have it crop down at a particular aspect ratio.
        "custom_crop" - Apply the fixed region to the calculated automatic crop.
        "width" - Crop width when custom_crop is enabled, rounded to the nearest multiple of 32.
        "height" - Crop height when custom_crop is enabled, rounded to the nearest multiple of 32.
        "x_offset" - When custom_crop is enabled, shift the crop left by this many pixels.
        "y_offset" - When custom_crop is enabled, shift the crop down by this many pixels.
        "method" - Scaling pixel sampling interpolation method.
        """

        # Turn aspect ratio to float value
        aspect_ratio = self.aspect_ratio_string_to_float(aspect_ratio)

        selected_faces, detected_cropped_faces = [], []
        selected_crop_data, detected_crop_data = [], []
        original_images = []
        previews = []
        automatic_crop_data = []
        face_image_indices = []

        # Loop through the input batches. Even if there is only one input image, it's still considered a batch.
        for i in range(image.shape[0]):
            original_images.append(
                image[i].unsqueeze(0)
            )  # Temporarily the image, but insure it still has the batch dimension.
            # Detect the faces in the image, this will return multiple images and crop data for it.
            if custom_crop:
                cropped_images, infos, auto_infos = self.auto_crop_faces_custom_in_image(
                    image[i],
                    max(50, max_faces_per_image),
                    scale_factor,
                    shift_factor,
                    aspect_ratio,
                    width,
                    height,
                    x_offset,
                    y_offset,
                )
            else:
                cropped_images, infos, auto_infos = self.auto_crop_faces_in_image(
                    image[i],
                    max(50, max_faces_per_image),
                    scale_factor,
                    shift_factor,
                    aspect_ratio,
                    method,
                )

            detected_cropped_faces.extend(cropped_images)
            detected_crop_data.extend(infos)
            automatic_crop_data.extend(auto_infos)
            face_image_indices.extend([i] * len(infos))

        # Face indices refer to the full detection order, before per-image limits.
        count = len(detected_cropped_faces)
        ordered_indices = list(range(count))
        if count:
            start = start_index % count
            ordered_indices = ordered_indices[start:] + ordered_indices[:start]
        per_image = [0] * len(original_images)
        visible_indices = []
        for index in ordered_indices:
            image_index = face_image_indices[index]
            if per_image[image_index] < max_faces_per_image:
                visible_indices.append(index)
                per_image[image_index] += 1

        if enable_preview:
            for i in range(len(original_images)):
                indices = [index for index in visible_indices if face_image_indices[index] == i]
                boxes = [(index, automatic_crop_data[index]) for index in indices]
                custom_boxes = [detected_crop_data[index] for index in indices] if custom_crop else ()
                previews.append(self.make_preview(image[i], boxes, custom_boxes))

        def result(images, crop_data):
            ui = {"images": []}
            if enable_preview:
                # Each image can have a different aspect ratio; save them separately.
                for preview in previews:
                    ui["images"].extend(PreviewImage().save_images(preview.unsqueeze(0), "NinjaFaceCrop")["ui"]["images"])
            return {"ui": ui, "result": (images, crop_data)}

        # If we haven't detected anything, just return the original images, and default crop data.
        if not detected_cropped_faces or len(detected_cropped_faces) == 0:
            selected_crop_data = [
                ((img.shape[2], img.shape[1]), (0, 0, img.shape[2], img.shape[1]))
                for img in original_images
            ]
            return result(image, selected_crop_data[0] if len(selected_crop_data) == 1 else selected_crop_data)

        selected_indices = visible_indices[:number_of_faces]
        selected_faces = [detected_cropped_faces[index] for index in selected_indices]
        selected_crop_data = [detected_crop_data[index] for index in selected_indices]

        # If we haven't selected anything, then return original images.
        if len(selected_faces) == 0:
            # selected_crop_data = [(0, 0, img.shape[3], img.shape[2]) for img in original_images]
            return result(image, None)

        # If there is only one detected face in batch of images, just return that one.
        elif len(selected_faces) <= 1:
            out = selected_faces[0]
            crop_data = selected_crop_data[0]  # to be compatible with WAS
            return result(out, crop_data)

        # Determine the index of the face with the maximum width
        max_width_index = max(
            range(len(selected_faces)), key=lambda i: selected_faces[i].shape[1]
        )

        # Determine the maximum width
        max_width = selected_faces[max_width_index].shape[1]
        max_height = selected_faces[max_width_index].shape[2]
        shape = (max_height, max_width)

        out = None
        # All images need to have the same width/height to fit into the tensor such that we can output as image batches.
        for face_image in selected_faces:
            if (
                shape != face_image.shape[1:3]
            ):  # Determine whether cropped face image size matches largest cropped face image.
                face_image = comfy.utils.common_upscale(  # This method expects (batch, channel, height, width)
                    face_image.movedim(
                        -1, 1
                    ),  # Move channel dimension to width dimension
                    max_height,  # Height
                    max_width,  # Width
                    method,  # Pixel sampling method.
                    "",  # Only "center" is implemented right now, and we don't want to use that.
                ).movedim(1, -1)
            # Append the fitted image into the tensor.
            if out is None:
                out = face_image
            else:
                out = torch.cat((out, face_image), dim=0)

        # TODO: WAS doesn't not support multiple faces, so this won't work with WAS.
        return result(out, selected_crop_data)


NODE_CLASS_MAPPINGS = {"NinjaFaceCrop": NinjaFaceCrop}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {"NinjaFaceCrop": "Ninja Face Crop"}

WEB_DIRECTORY = "./web"
