# Fine-grained animal recognition dataset

This dataset contains **17,264 images** of birds, cats, and dogs across **225 bird species and pet breeds**. Each image has a parent class, a species or breed label, and a binary foreground mask. Every bird image also has a bounding box. The [CSV manifest](dataset_manifest.csv) contains one row per image.

## Dataset composition

| Parent class | Species or breeds | JPEG images | PNG masks | Bounding box files | Images per species or breed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Birds | 195 | 11,431 | 11,431 | 11,431 | 40–60 |
| Cats | 9 | 1,714 | 1,714 | 0 | 177–194 |
| Dogs | 21 | 4,119 | 4,119 | 0 | 186–198 |
| **Total** | **225** | **17,264** | **17,264** | **11,431** | |

## Reading one sample

Compare the [Blue Jay image](Birds/images/Blue_Jay/Blue_Jay_0002_62657.jpg), its [segmentation mask](Birds/masks/Blue_Jay/Blue_Jay_0002_62657.png), and its [bounding box file](Birds/bboxes/Blue_Jay/Blue_Jay_0002_62657.txt). All three share the filename stem `Blue_Jay_0002_62657`. The parent folder `Birds` gives the general class, and `Blue_Jay` gives the species.

- **Image.** The original photograph is 500 pixels wide and 400 pixels high.
- **Mask.** White pixels (255) mark the bird, and black pixels (0) mark the background. Keep the original image pixels wherever the mask is white to obtain the bird in its original colors.
- **Bounding box.** The file contains `151 127 347 332`, in `xmin ymin xmax ymax` order. Coordinates are zero-based pixels measured from the top left. Both endpoints are inclusive. In NumPy, the corresponding crop is `image[ymin:ymax + 1, xmin:xmax + 1]`.

All three parent classes use `images/<subclass>/` and `masks/<subclass>/`. Birds also use `bboxes/<subclass>/`. To assemble a four-class segmentation target, assign background pixels a common label and map foreground pixels to the bird, cat, or dog label using the parent class.

## CSV data dictionary

All paths in the manifest are relative to the `CVDatasetFall26/` directory. Resolve them against that directory, not the repository root. The CSV uses UTF-8, comma delimiters, and empty fields for annotations that do not apply.

| Column | Meaning |
| --- | --- |
| `parent_class` | Top-level category. Values are `Birds`, `Cats`, and `Dogs`. |
| `subclass` | Bird species or pet breed, spelled exactly as in the source folder. |
| `image_path` | Path to the original JPEG. This uniquely identifies the sample. |
| `mask_path` | Path to the corresponding binary PNG mask. |
| `bbox_path` | Path to the bird's bounding box text file. Empty for cats and dogs. |
| `width_px`, `height_px` | Dimensions of the image and its corresponding mask, in pixels. |
| `image_mode` | Original image mode. `RGB` means color and `L` means grayscale. |
| `foreground_pixels` | Number of pixels labeled 255 in the mask. |
| `empty_mask` | `1` if the mask contains only background, otherwise `0`. |
| `xmin`, `ymin`, `xmax`, `ymax` | Inclusive pixel coordinates from the bird's annotation file. All four fields are empty for cats and dogs. |

## Data quality and training splits

- Every image has a mask with the same dimensions and filename stem. Every bird box matches the outermost foreground pixels of its mask.
- **13 masks contain only background**, including 5 cat masks and 8 dog masks. Filter the manifest on `empty_mask = 1` to review them before using them for segmentation. The original images and breed labels are included.
- **8 bird images are grayscale.** Filter on `image_mode = L` to find them. Convert these images to RGB at load time if the model expects three channels.
- The source is organized by class and subclass. There is no predefined training or validation split. When creating a split, keep each image, its mask, its box, and any derived crops in the same partition.
