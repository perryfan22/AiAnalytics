# Object detection benchmark and thumbnail crop analysis

Compare two pretrained Torchvision models on the same photos and measure how much of each photo a centered square thumbnail would discard. The benchmark uses Faster R-CNN ResNet-50 FPN and SSD300 VGG16 with their `COCO_V1` weights. You can run this small evaluation on a CPU.

## Choose the images

- Start with **10–20 representative photos**. The included benchmark used exactly 10, with five sparse scenes and five crowded scenes. A folder with one image also works for a quick setup check.
- Mix portrait and landscape views, small and large objects, and straightforward and crowded scenes. For a business workflow, include the kinds of backgrounds, camera angles, and lighting the team actually sees. Keep original image dimensions to make the crop results meaningful.
- Use JPEG, PNG, WebP, BMP, or single-frame TIFF. Put the files directly in one folder. Both models detect categories from [COCO](https://cocodataset.org/#explore), such as people, cars, bicycles, and common household objects.
- For a scored comparison, choose the images before running either model and supply reference boxes. A folder of unlabelled images still produces predictions, timings, and crop measurements.

## Set up

Use 64-bit Python 3.12. Run these commands from the directory containing `benchmark.py` on Windows or Linux. A virtual environment is optional and keeps the project packages together.

```text
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the examples. The following versions reproduce the CPU software used for the sample.

```text
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install Pillow==11.3.0
```

The first run retrieves both sets of pretrained weights from PyTorch and caches them. Allow roughly 310 MB for the weights and about 5 GB of free space for setup on Windows. To run on a compatible GPU, install a CUDA build and pass `--device cuda`. [PyTorch version-specific instructions](https://pytorch.org/get-started/previous-versions/)

If pip reports a path-length error on Windows, point both `TEMP` and `TMP` to a short, writable folder for that PowerShell session, then retry the installation.

## Run a folder of your own photos

```text
python benchmark.py --images "my-photos" --out "results"
```

Point `--images` at your folder and choose a destination with `--out`. Reusing a destination replaces the five named result files after a successful run. For a scored comparison, add `--annotations "my-instances.json"`. The JSON must use COCO instance format with `images`, `annotations`, and `categories`, exact image filenames and pixel dimensions, and COCO category names. Boxes use `[left, top, width, height]` in original image pixels. Annotate all visible supported objects you intend to score. A negative image with no target objects still needs an image entry.

Defaults are CPU, four CPU threads, one warmup run, ten timed runs per image and model, and a confidence cutoff of 0.50. Use `python benchmark.py --help` to see all options.

## Read the results

| File | What it contains |
| --- | --- |
| `comparison.csv` | One row per image and model, including median time, reported labels and counts, confidence range, and reference-based counts when available |
| `detections.csv` | One row per reported box, with its label, confidence, pixel coordinates, and match outcome when available |
| `timings.csv` | All timed trials in milliseconds |
| `crops.csv` | Image dimensions, square thumbnail side length, fraction cropped away as a percentage, and the reference-derived percentage when available |
| `environment.json` | Hardware, package versions, weights, and settings |

The timer starts with a decoded RGB image and includes the model's transforms, device transfer, inference, and confidence filtering through the returned CPU outputs. Each image is processed on its own. Model order alternates across images. The median uses ten runs by default and excludes the warmup, file reading, and model loading. Compare timings on the same device and settings.

Reference scoring matches predictions in descending confidence order to the best available same-class reference box with intersection over union of at least 0.50. A reference box can count once. Unmatched predictions are false detections and unmatched eligible references are missed objects. An otherwise unmatched prediction can be ignored when it overlaps a same-class crowd or ignored region. For crowd regions, the overlap denominator is the prediction area. Confidence scores describe the models' own predictions. Use the reference counts to compare correctness.

The crop measurement is the percentage of original pixel area removed to form the largest centered square. For example, a 1200 × 800 photo loses about 33% of its area. Use high values to prioritize a visual review of square thumbnails.

## Reproduce the published sample

Extract the [sample results archive](sample-results.zip) beside `benchmark.py`. It contains `sample/sample_manifest.csv` with image IDs, original download URLs, and scene groups, `sample/sample_annotations.json` with the published reference records for these ten images, and the measured `results/` files. The original JPEG files are available through the manifest. Run the following PowerShell commands to download just those ten photos and use the same settings.

```powershell
New-Item -ItemType Directory -Force sample/images | Out-Null
Import-Csv sample/sample_manifest.csv | ForEach-Object {
    Invoke-WebRequest -Uri $_.image_url -OutFile (Join-Path sample/images $_.file_name)
}
python benchmark.py --images sample/images --annotations sample/sample_annotations.json --out rerun
```

The manifest was fixed before inference. Images were drawn from COCO val2017 with seed 2026, sampling from lists ordered by image ID. Each scene group contains three landscape and two portrait images. Sparse images contain 1–3 eligible reference boxes and crowded images contain 8–12. Timings may vary when you rerun the benchmark. [Word report](Object%20Detection%20Benchmark.docx)

For GitHub, upload `benchmark.py`, this `README.md`, and the Word report. Add `sample-results.zip` to make the reported measurements and references available. Keep your local environment, model cache, and private input photos out of the repository.

The original data and scoring definitions come from COCO, and the model weights come from Torchvision. [COCO 2017 detection dataset](https://cocodataset.org/dataset/detection-2017.htm) · [COCO validation annotation archive](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) · [COCO evaluation documentation](https://cocodataset.org/dataset/detection-eval.htm) · [Torchvision pretrained weights](https://docs.pytorch.org/vision/stable/models.html)
