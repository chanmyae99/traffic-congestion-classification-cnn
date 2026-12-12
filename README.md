# Traffic Congestion Classification with CNN

A computer vision project that classifies fixed-camera traffic images of the Causeway into **Light Traffic** and **Heavy Traffic** using scene-specific image preprocessing and a custom convolutional neural network (CNN).

The project investigates how image quality, region-of-interest selection, structural feature representation, training dynamics and regularization affect binary image classification with limited labeled data.

| Baseline inference accuracy | Final reported inference accuracy | Development images | Inference images |
| :---: | :---: | :---: | :---: |
| 78% | **98%** | 100 | 50 |

> Results are recorded notebook outputs, not a newly reproduced benchmark. The inference set was reused during model development, and the final printed scores contain inconsistencies that require a clean rerun before the 98% result can be treated as verified model performance.

## 1. Problem definition and engineering approach

Traffic camera images contain vehicles, road infrastructure, adjacent roads, buildings and variable illumination. The task is to predict a single congestion category from an image rather than detect individual vehicles, estimate vehicle counts or forecast traffic conditions.

A scene-specific preprocessing pipeline was selected to reduce irrelevant visual context before learning. A shallow CNN trained from scratch provides an explicit experimental baseline with relatively few convolutional stages. This approach allows the effects of preprocessing and training configurations to be investigated without introducing a pretrained backbone. No comparison against transfer learning or an unprocessed RGB baseline was recorded, so their relative performance remains unknown.

**Technology stack:** Python, OpenCV, NumPy, TensorFlow/Keras, scikit-learn, Matplotlib, Google Colab and Jupyter Notebook.

## 2. System pipeline

```mermaid
flowchart TD
    A[Raw traffic camera images] --> B[Training image quality analysis]
    B --> C[Scene-specific ROI mask]
    C --> D[Resize to 224 x 224]
    D --> E[HSV value channel]
    D --> F[Gaussian smoothing and Canny edges]
    E --> G[Stack V, edges, V]
    F --> G
    G --> H[Scale pixel values and export]
    H --> I[Development dataset]
    H --> J[Separate inference dataset]
    I --> K[Stratified training-validation split]
    K --> L[Custom CNN training]
    K --> M[Validation monitoring]
    L --> M
    M --> N[Model optimization and selection]
    N --> O[Save and reload model]
    O --> P[Inference evaluation]
    J --> P
```

The diagram follows the batch preprocessing function rather than the notebook's intermediate visualization sequence. The inference evaluation is separate from gradient-based training but was repeatedly consulted during experimentation.

## 3. Dataset design

| Partition | Light | Heavy | Total |
| --- | ---: | ---: | ---: |
| Original development pool | 50 | 50 | 100 |
| Training partition | 40 | 40 | 80 |
| Validation partition | 10 | 10 | 20 |
| Separate inference pool | 25 | 25 | 50 |

Light traffic is encoded as class `0` and heavy traffic as class `1`. The training notebook uses an 80/20 stratified split with `random_state=42`. Stratification maintains class balance and the fixed split seed provides a consistent partition for comparing configurations. TensorFlow's random seed is also set to 42, although file ordering, augmentation randomness and all sources of nondeterminism are not fully controlled.

The raw images are stored privately in Google Drive. The images, capture timestamps, annotation rules, and model weight files were not supplied with these notebooks. Consequently, temporal independence, label consistency, dataset provenance and duplicate or near-duplicate overlap cannot be independently established here.

## 4. Image quality analysis

**Notebook:** [01_image_quality_analysis.ipynb](notebooks/01_image_quality_analysis.ipynb)

Before preprocessing, the notebook inspects only the development image folders to identify characteristics that may affect feature extraction. The analysis combines visual inspection with simple quantitative image statistics.

### 4.1 Visual inspection and spatial context

Randomly sampled images are converted from OpenCV's BGR channel order to RGB for visualization. The notebook identifies adjacent expressway lanes (including BKE), buildings, sky, haze and other infrastructure as non-target scene elements. These regions can introduce spurious correlations: a CNN may learn background appearance or lighting instead of congestion-related features.

The observation motivates a fixed polygonal region of interest (ROI) around the Causeway lanes. It is a scene-specific inductive bias, not a learned segmentation model.

### 4.2 Sharpness, illumination and intensity variation

| Analysis | Method | Light sample range | Heavy sample range |
| --- | --- | ---: | ---: |
| Sharpness proxy | Variance of grayscale Laplacian | 183.65–316.16 | 114.72–152.91 |
| Mean brightness | Mean grayscale pixel intensity | 120.39–125.60 | 124.63–129.75 |
| Intensity variability | Standard deviation of grayscale pixels | 37.07–50.50 | 29.70–39.54 |

These ranges summarize the five saved observations per class, not the full population. The notebook also displays grayscale histograms to examine contrast and intensity distributions.

- **Laplacian variance:** measures the strength of second-order intensity changes and is a useful heuristic for sharpness. The lower heavy-traffic scores indicate weaker high-frequency variation in these samples, but do not establish motion blur as the cause; scene content, haze and compression can also affect the metric.
- **Brightness:** mean grayscale values overlap between classes. Using brightness as a direct congestion indicator would risk learning illumination rather than traffic density.
- **Intensity variability:** global grayscale standard deviation captures contrast, texture, shadows and noise together. It is not an isolated sensor-noise estimate. The observed variability motivates examining structural features, rather than assuming all variation is undesirable noise.
- **Histogram analysis:** provides qualitative evidence of differences in global contrast, but does not locate vehicles or explain the cause of those differences.

The analysis is exploratory. Some saved cells print five samples per class although a preceding cell reloads one sample; a clean sequential rerun is needed to reproduce the exact sample statistics.

### 4.3 Resolution analysis

A folder-level shape scan reports the same dimensions, `1080 × 1920 × 3`, for all successfully decoded development images. Resizing is therefore motivated by computational efficiency and model input design, not by observed inconsistent source resolution. The notebook skips unreadable files in this scan without reporting their count; a production ingestion pipeline should validate every file explicitly.

## 5. Scene-specific preprocessing

**Notebook:** [02_image_preprocessing.ipynb](notebooks/02_image_preprocessing.ipynb)

The pipeline prioritizes spatially relevant structure over raw color information. The same batch function is used to produce processed development and inference images.

### 5.1 Region of interest masking

The code constructs a polygon using coordinates relative to image width and height:

| Vertex | x / width | y / height |
| --- | ---: | ---: |
| Top left | 0.30 | 0.40 |
| Top right | 0.85 | 0.30 |
| Bottom right | 0.95 | 0.96 |
| Bottom left | 0.55 | 0.96 |

OpenCV `fillPoly` creates a binary mask; `bitwise_and` preserves the selected region and sets the surrounding pixels to zero. This is **masking, not cropping**: the original canvas and spatial coordinates are retained.

The design suppresses irrelevant background and preserves the road geometry. Its trade-off is dependence on a stable camera viewpoint; a shifted or different camera may require a new ROI. Hard mask boundaries can also generate artificial edges during downstream edge detection.

### 5.2 Resizing

The batch pipeline resizes the masked image to `224 × 224` before extracting structural channels. This reduces the number of spatial pixels from 2,073,600 to 50,176, approximately a 41-fold reduction, and makes batched CNN training feasible.

Resizing a 16:9 frame directly to a square distorts aspect ratio and may remove small vehicle details. Aspect-ratio-preserving letterboxing, cropping around the road, or alternative resolutions would be useful comparison experiments. These alternatives were not evaluated.

### 5.3 HSV intensity representation

The RGB image is converted to HSV and the V channel is extracted. V represents the maximum RGB component at each pixel. It retains intensity-related structure while discarding explicit hue and saturation information.

This choice reduces the model's direct dependence on vehicle colors and color variation. It does not make the representation illumination invariant: shadows, glare and exposure still influence V. Explicit histogram equalization, brightness correction and sharpening were not applied because they may alter naturally occurring camera characteristics or introduce artifacts.

The helper computes a Gaussian-smoothed V channel but returns the original `v`, not `v_blur`. Thus the intensity channels used in the saved batch pipeline are unsmoothed.

### 5.4 Edge-based representation

The Canny edge detector uses thresholds of 25 and 70, preceded by Gaussian filtering with a `5 × 5` kernel and sigma 1.0. The intention is to emphasize vehicle contours, lane boundaries and other local intensity transitions while reducing spurious texture responses.

Canny provides a structural prior, but it does not identify vehicles semantically. The thresholds are fixed and may be sensitive to illumination, scene texture and resolution; threshold sensitivity was not measured.

**Implementation distinction:** the demonstration calls `compute_edges(v)` on the intensity channel, while the final batch function calls `compute_edges(img)` on the resized RGB image. The exported representation therefore uses edges from the resized image rather than the explicitly extracted V channel. This discrepancy should be resolved and benchmarked before standardizing the preprocessing function.

### 5.5 Channel construction and normalization

The model input is a three-channel engineered representation, not ordinary RGB:

```text
Channel 0: HSV V intensity
Channel 1: Canny edge map
Channel 2: HSV V intensity (repeated)
```

Repeating V maintains a three-channel tensor while giving the model both intensity and edge structure. It does not add independent information. A two-channel representation would be a possible alternative for a CNN trained from scratch.

The final batch function is reproduced below to make the actual processing order explicit:

```python
def preprocess_for_cnn(img):
    img = apply_causeway_roi(img)
    img = resize_image(img)
    v = get_v_channel(img)
    edges = compute_edges(img)
    img = np.stack([v, edges, v], axis=-1).astype(np.float32)
    return normalise_image(img)
```

Pixel values are divided by 255 to scale them to `[0, 1]`. This standardizes numerical range rather than equalizing brightness or contrast. The batch exporter converts the result back to 8-bit values for disk storage, and the training and inference loaders divide by 255 when reading it again.

The exporter preserves original filenames, including JPEG extensions, which can introduce lossy compression artifacts into the engineered edge representation. Lossless PNG or direct array storage would be preferable for controlled experiments. The training loader converts BGR to RGB but the inference loader does not; because the intended first and third channels are identical this difference is partly mitigated, but lossy encoding can break exact symmetry. A common loader should be used for both paths.

## 6. CNN architecture

**Notebook:** [03_cnn_training.ipynb](notebooks/03_cnn_training.ipynb)

The baseline consists of two convolutional blocks and a dense classification head. The final configuration keeps the same trainable layer dimensions and adds dropout and L2 regularization.

```mermaid
flowchart TD
    A[224 x 224 x 3 engineered image] --> B[Conv2D 32 filters, 3 x 3, ReLU]
    B --> C[MaxPool 2 x 2]
    C --> D[Conv2D 64 filters, 3 x 3, ReLU]
    D --> E[MaxPool 2 x 2]
    E --> F[Flatten 186624 features]
    F --> G[Dropout 0.7]
    G --> H[Dense 64, ReLU]
    H --> I[Dropout 0.6]
    I --> J[Dense 1, sigmoid]
    J --> K[Light or Heavy Traffic]
```

| Layer | Output shape | Trainable parameters |
| --- | --- | ---: |
| Conv2D, 32 filters | 222 × 222 × 32 | 896 |
| Max pooling | 111 × 111 × 32 | 0 |
| Conv2D, 64 filters | 109 × 109 × 64 | 18,496 |
| Max pooling | 54 × 54 × 64 | 0 |
| Flatten | 186,624 | 0 |
| Dense, 64 units | 64 | 11,944,000 |
| Dense, sigmoid | 1 | 65 |
| **Total** | | **11,963,457** |

Dropout has no trainable parameters and is omitted from the parameter table.

### Design rationale

- Small `3 × 3` convolution kernels learn local spatial patterns while sharing weights across positions. Increasing filter count from 32 to 64 increases representational capacity in the second block.
- ReLU introduces nonlinear feature transformations; `2 × 2` max pooling reduces spatial dimensions and retains strong local activations.
- The shallow feature extractor was chosen to establish a straightforward binary-classification baseline, particularly given the engineered inputs and limited data. No depth comparison was performed.
- A single sigmoid unit produces a score for the heavy-traffic class. Binary cross-entropy is appropriate for the mutually exclusive binary labels; the decision threshold is 0.5.

**Capacity trade-off:** although the CNN has only two convolutional layers, it is not a small-parameter model. The first dense layer contains about 99.84% of its nearly 12 million parameters because the large feature map is flattened. This creates substantial memorization risk with only 80 training samples. Global average pooling, stronger spatial downsampling or transfer learning with a compact head should be evaluated as alternatives.

## 7. Training methodology

The notebooks use Keras `Sequential`, `compile` and `fit` to optimize the network with Adam and binary cross-entropy. Accuracy and loss are tracked on training and validation partitions. Each experimental configuration initializes a separate CNN rather than continuing training from the previous experiment's weights.

The baseline uses a batch size of 32 and 10 epochs. Subsequent runs reduce batch size to 8, use a learning rate of `0.0005`, and introduce validation-loss-based early stopping and regularization.

Validation images are not used for gradient updates. For the final run, augmentation is applied only through the training generator; the validation generator does not apply random transformations. Model weights are saved as HDF5 files and reloaded for evaluation, demonstrating model persistence within the notebook. The files themselves are not included in the supplied artifacts.

## 8. Iterative optimization and experimental rationale

The experiments progressively address different observed limitations. The inference accuracy values below are saved reports, and the validation peaks are extracted from saved epoch logs.

| Configuration | Batch | LR | Epochs run | Peak validation accuracy | Inference accuracy |
| --- | ---: | --- | ---: | ---: | ---: |
| Baseline | 32 | Adam default | 10 | 90% | 78% |
| Smaller batch | 8 | Adam default | 10 | 95% | 82% |
| Lower learning rate | 8 | 0.0005 | 10 | 90% | 86% |
| Early stopping | 8 | 0.0005 | 28 | 95% | 84% |
| Dropout + L2 | 8 | 0.0005 | 36 | 100% | 92% |
| Revised regularization + augmentation | 8 | 0.0005 | 26 | 90% | 98% (reported) |

### 8.1 Baseline and error analysis

The initial model obtains 78% inference accuracy. Light-traffic recall is 56% and heavy-traffic recall is 100%, indicating a tendency to predict heavy traffic on this set. Accuracy alone would obscure this asymmetry. Learning curves and class-level errors motivated investigation of the optimization configuration.

### 8.2 Batch-size reduction

The batch size is reduced from 32 to 8 while keeping the 10-epoch budget and default Adam configuration. With 80 training examples, this increases optimizer updates per epoch from 3 to 10, potentially providing more frequent adaptation at the expense of noisier gradient estimates. Reported inference accuracy increases from 78% to 82%.

### 8.3 Learning-rate adjustment

Adam is configured with `0.0005` while retaining batch size 8 and 10 epochs. The aim is to reduce the magnitude of updates and improve optimization stability. Inference accuracy increases to 86%, while peak validation accuracy decreases from 95% to 90%. This illustrates that the small validation set and the inference set do not necessarily rank configurations identically.

### 8.4 Early stopping

A maximum training budget of 100 epochs is combined with `EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)`. The callback terminates training after eight epochs without validation-loss improvement and restores the best weights. The run stops at epoch 28 and restores epoch 20.

Inference accuracy decreases to 84%, so early stopping alone did not improve the recorded result. Its role is to control training duration and select weights by validation loss, not to guarantee higher accuracy on another dataset.

### 8.5 Dropout and L2 regularization

To address the model's high capacity, the next configuration uses convolutional L2 coefficients of `1e-4`, a dense-layer coefficient of `5e-5`, dropout of 0.6 after flattening and 0.7 after the dense layer. Dropout randomly disables activations during training, while L2 adds a penalty for large kernel weights. Both aim to constrain reliance on specific learned patterns.

Early stopping is retained. Training stops at epoch 36 and restores epoch 28. The recorded inference accuracy rises to 92%, with precision, recall and F1 of 0.92 for each class. These results are consistent with improved performance on the benchmark, but do not isolate the contribution of either regularizer.

### 8.6 Soft data augmentation and revised regularization

The final model uses convolutional L2 of `1e-4`, dense L2 of `1e-6`, dropout of 0.7 after flattening and 0.6 after the dense layer. The training generator additionally applies:

```python
train_datagen = ImageDataGenerator(
    rotation_range=4,
    horizontal_flip=True
)
```

Small rotations are intended to simulate minor camera tilt, while flipping introduces alternative spatial arrangements. Transformations are applied to the already engineered images. They provide variation without collecting additional independent scenes. Horizontal flipping may change the fixed road geometry and directional cues, so its suitability should be tested rather than assumed.

The validation generator remains unaugmented. Training stops at epoch 26 and restores epoch 18, the epoch with the lowest recorded validation loss (0.3314). The final report records 98% inference accuracy. Because dropout rates and dense L2 also changed, the improvement cannot be attributed to augmentation alone.

## 9. Inference and evaluation

The inference function loads processed images, resizes to `224 × 224`, scales values to `[0, 1]`, obtains sigmoid scores and assigns heavy traffic when the score is at least 0.5. Predictions from both labeled folders are concatenated for scikit-learn evaluation.

The saved final classification report is:

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Light traffic | 0.96 | 1.00 | 0.98 | 25 |
| Heavy traffic | 1.00 | 0.96 | 0.98 | 25 |
| Macro average | 0.98 | 0.98 | 0.98 | 50 |

The saved confusion matrix shows 25 correctly classified light images, 24 correctly classified heavy images, one heavy image classified as light and no light images classified as heavy.

| Actual / Predicted | Light | Heavy |
| --- | ---: | ---: |
| Light | 25 | 0 |
| Heavy | 1 | 24 |

Compared with the baseline's 39/50 correct predictions, the final report records 49/50, a 20 percentage-point difference.

### Evaluation integrity

The final report and saved confusion matrix agree, but five printed class/score pairs conflict with the declared 0.5 threshold (for example, a score of 0.73 printed as Light Traffic). The final notebook output therefore cannot be fully reconciled with the inference code without rerunning it. The printed score is also the heavy-class sigmoid output, not confidence in whichever class is predicted. A clean evaluation should regenerate predictions, labels, classification report and confusion matrix from the same model and array, and assert threshold consistency.

The inference set was consulted for every optimization experiment. It should be treated as a development benchmark, not an untouched test set. The validation set contains just 20 images, so one prediction changes validation accuracy by five percentage points; one inference prediction changes accuracy by two points. These results do not establish generalization to new cameras, weather conditions or capture dates.

## 10. Repository organization and execution

Repository layout (private datasets and model weights excluded):

```text
traffic-congestion-classification-cnn/
├── notebooks/
│   ├── 01_image_quality_analysis.ipynb
│   ├── 02_image_preprocessing.ipynb
│   └── 03_cnn_training.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

### Private dataset setup

The source images, processed images, individual filenames, embedded notebook outputs and trained weights are not distributed. Aggregate results in this README were transcribed from the original saved notebook outputs. The notebooks have been stripped of outputs and personal Drive references for publication; no new training or evaluation run has been performed.

Supply your own authorized labeled dataset with the following structure outside the repository, or under the ignored local `data/` folder:

```text
data/
├── raw/
│   ├── training/{light,heavy}/
│   └── inference/{light,heavy}/
└── processed/   # Created by preprocessing notebook
```

Install the dependencies using `pip install -r requirements.txt`. Exact original versions were not captured; this is a dependency list, not a tested lockfile. Start Jupyter from the repository or notebooks directory, or use Colab with an accelerator. Set `TRAFFIC_DATA_ROOT` to the absolute path of your private dataset before running the notebooks (in Colab, mount your own Drive first if necessary). Run notebooks in numerical order. Training expects the processed class folders and writes HDF5 model files locally. The original experiment logic is retained for traceability, including the documented preprocessing and inference issues; correcting those issues requires rerunning the benchmark.

## 11. Engineering limitations and next steps

- **Reproducibility:** rerun all notebooks sequentially, verify the preprocessing helpers, standardize RGB/BGR loading, capture exact environment versions and use deterministic file ordering and seeds.
- **Evaluation:** reconcile inconsistent predictions, audit near-duplicates, and split by capture date or sequence where timestamps exist. Reserve an untouched test set and evaluate across different weather and traffic conditions.
- **Feature representation:** compare raw RGB, masked RGB, V-only, V-plus-edge and aspect-ratio-preserving inputs to measure the value of each preprocessing decision. Use lossless exports and tune Canny thresholds on development data only.
- **Architecture efficiency:** compare flattening with global average pooling or a compact pretrained CNN, reporting parameter count, latency and generalization rather than accuracy alone.
- **Experiment design:** vary one factor at a time, repeat with multiple seeds and report variability. Separate augmentation effects from regularization changes.
- **Deployment:** package preprocessing, class mapping and the saved model as a single inference pipeline; test input validation, camera alignment, distribution shift and calibration before using it for operational traffic monitoring.

This project demonstrates an evidence-driven workflow from exploratory image analysis through engineered input representations, CNN training, iterative optimization and critical evaluation. Its recorded outcomes motivate further validation rather than a claim of production readiness.
