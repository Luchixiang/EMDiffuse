# EMDiffuse

This repository contains the official Pytorch implementation of our paper: **EMDiffuse: A Diffusion-based Deep Learning Method Augmenting Ultrastructural Imaging and Volume Electron Microscopy** accepted by [Nature Communications](https://www.nature.com/articles/s41467-024-49125-z).

EMDiffuse offers a toolkit for applying diffusion models to electron microscopy (EM) images, designed to enhance ultrastructural imaging in EM and extend the capabilities of volume electron microscopy (vEM). We have tailored the diffusion model for EM applications, developing **EMDiffuse-n** for EM denoising, **EMDiffuse-r** for EM super-resolution, and **vEMDiffuse-i** and **vEMDiffuse-a** for generating isotropic resolution data from anisotropic volumes in vEM.  

A selection of model weights is available at  [EMDiffuse_model_weight](https://connecthkuhk-my.sharepoint.com/:f:/g/personal/u3590540_connect_hku_hk/EtSvqrIyrNREim5dJfabx2ABMLNhwk2Z9EsJDD4w6mls8g?e=OdP4Vq). Download them and place them in the `./experiments` folder.  The vEMDiffuse-i model was trained on the  [Openorgnelle liver dataset](https://doi.org/10.25378/janelia.16913047.v1). And vEMDiffuse-a was trained on the [MICrONS multi-area dataset](https://www.microns-explorer.org/). 

All results, including training and inference, will be stored in a newly created folder under `./experiments`. 

Running the diffusion process on a **GPU** is highly recommended for both training and testing.

For more information, please visit our webpage: https://www.haibojianglab.com/emdiffuse.

Should you have any questions regarding the code, please do not hesitate to contact us.

### Update:

1. Experiments on anisotropic volumes with fewer layers (e.g., 128 layers) are now possible. Given our input size 256, we duplicate the anisotropic volume along the axial axis before proceeding with vEMDiffuse-a training. (15/08/2023)
2. **Data Audit & Open Test Outputs**: We have openly released all reconstructed test images and updated per-slice quantitative metric CSVs on Zenodo (https://zenodo.org/records/25378000, DOI: `10.5281/zenodo.25378000`), which can be used directly to reproduce the updated source data. Please refer to [Data Audit and Reproducibility for vEMDiffuse](#data-audit-and-reproducibility-for-vemdiffuse-supplementary-figs-15c-20bc-and-23c) below for details.

### Dependency

Please install PyTorch (=1.13) before you run the code. We strongly recommend you install Anaconda3, where we use Python 3.8.  

```
conda create --name emdiffuse python=3.8
conda activate emdiffuse
pip install -r requirements.txt
```

## Jupyter notebooks 

Explore our Jupyter notebooks for step-by-step tutorials:

- [2D EM denoising](https://github.com/Luchixiang/EMDiffuse/tree/master/example/denoise)
- [2D EM super-resolution](https://github.com/Luchixiang/EMDiffuse/tree/master/example/super-res)
- [Isotropic vEM reconstruction with isotropic training data](https://github.com/Luchixiang/EMDiffuse/tree/master/example/vEMDiffuse-i)
- [Isotropic vEM reconstruction without isotropic training data](https://github.com/Luchixiang/EMDiffuse/tree/master/example/vEMDiffuse-a)

In order to run the notebooks, install jupyter in your conda environment or use [Google Colab](https://colab.research.google.com/). 

```
pip install jupyter
```

## Instructions for EMDiffuse-n (2D EM denoising)

### Training:
#### Step 1: Download the Dataset
Download the dataset from https://zenodo.org/records/10205819.
#### Step 2:  Align and Crop
Register and crop patches for model training. For our dataset with multiple noise levels:

```python
cd RAFT/core
python register.py --path /data/EMDiffuse_dataset/brain_train --tissue Brain --patch_size 256 --overlap 0.125
```

Replace the `path` with your dataset's file path. `patch_size` should be a power of two or divisible by 8, and `overlap` sets the overlap ratio of adjacent patches. 

For transfer learning on other samples, replace ``tissue`` with the target, such as the `Liver`, `Heart`, or `BM`. 

For your own denoise dataset with file structure:

```
Denoise_dataset
	img
		1.tif
		2.tif
		3.tif
		...
	gt
		1.tif
		2.tif
		3.tif
		...
```

```
cd RAFT/core
python register_custom.py --path /data/EMDiffuse_dataset/brain_train --patch_size 256 --overlap 0.125
```

Replace the `path` with your dataset's file path.

#### Step 3: Model Training

```python
cd ../..
python run.py -c config/EMDiffuse-n.json -b 16 --gpu 0,1,2,3 --port 20022 --path /data/EMDiffuse_dataset/brain_train/denoise/train_wf --lr 5e-5
```

`gpu` denotes the GPU devices to be used during training. Multiple GPU training is supported. 

Both the model's state and its training metrics are automatically saved within a newly created directory, `./experiments/train_EMDiffuse-r_time`. Here, `time` is a placeholder for the actual timestamp when the training session begins. 

### Inference

#### Step 1: Download the Dataset

Download the dataset from https://zenodo.org/records/10205819.

#### Step 2: Crop Image

```python
python test_pre.py --path /data/EMDiffuse_dataset/brain_test --task denoise
```

#### Step 3: Testing

Download the [model weight](https://connecthkuhk-my.sharepoint.com/:f:/g/personal/u3590540_connect_hku_hk/EtSvqrIyrNREim5dJfabx2ABMLNhwk2Z9EsJDD4w6mls8g?e=OdP4Vq) and place them in the `./experiments` folder. 

```python
python run.py -p test -c config/EMDiffuse-n.json --gpu 0 -b 60 --path /data/EMDiffuse_dataset/brain_test/denoise_test_crop_patches --resume ./experiments/EMDiffuse-n/best --mean 1 --step 1000
```

The diffusion model samples one plausible solution from the learned solution distribution. `mean` denotes the number of outputs to generate and averaging (each output and averaged output will be saved). `resume` indicates the path to the model's weight file. `step` controls the number of diffusion steps, with more steps generally leading to higher image quality.

## Instructions for EMDiffuse-r (2D EM super-resolution)

### Training:

#### Step 1: Download the Dataset

Download the dataset from https://zenodo.org/records/10205819.

#### Step 2: Align and Crop

```python
cd RAFT/core
python super_res_register.py --path /data/EMDiffuse_dataset/brain_train --patch_size 128 --overlap 0.125
```

#### Step 3: Model Training

```python
cd ../..
python run.py -c config/EMDiffuse-r.json -b 16 --gpu 0,1,2,3 --port 20022 --path /data/EMDiffuse_dataset/brain_train/zoom/train_wf --lr 5e-5
```

### Inference

#### Step 1: Download the Dataset

Download the dataset from https://zenodo.org/records/10205819.

#### Step 2 Crop Images

```python
python test_pre.py --path /data/EMDiffuse_dataset/brain_test --task super
```

#### Step 3 Testing

Download the [model weight](https://connecthkuhk-my.sharepoint.com/:f:/g/personal/u3590540_connect_hku_hk/EtSvqrIyrNREim5dJfabx2ABMLNhwk2Z9EsJDD4w6mls8g?e=OdP4Vq) and place them in the `./experiments` folder. 

```python
python run.py -p test -c config/EMDiffuse-r.json --gpu 0 -b 60 --path /data/EMDiffuse_dataset/brain_test/super_test_crop_patches --resume ./experiments/EMDiffuse-r/best --mean 1 --step 1000
```

## Instructions for EMDiffuse-n and EMDiffuse-r Inference with Your Own EM Dataset

**These instructions are tailored for our denoising and super-resolution datasets. For your own dataset, you may need to adjust the cropping and registration codes to suit your data format. Here's a simple demonstration for performing inference on a dataset with the following file structure:**

```bash
test_images:
		image1.tif
		image2.tif
		....
```

#### Step1: Crop Image

```python
python crop_single_file.py --path ./test_images --task denoise 
```
#### Step 2: Testing

```python
python run.py -p test -c config/EMDiffuse-n.json --gpu 0 -b 60 --path ./test_images/denoise_test_crop_patches/ --resume ./experiments/EMDiffuse-n/best --mean 1 --step 1000
```

## Instructions for vEMDiffuse (Isotropic Reconstruction in vEM)

### Training

#### Data Preparation

Download or prepare your vEM training data. The training file structure should be like:

```
vEM_data
	0.tif // The first layer
	1.tif // The second layer
	...
	n.tif // The (n+1)th layer
```

#### Training vEMDiffuse-i with Isotropic Training Data
```
python run.py -c config/vEMDiffuse-i.json -b 16 --gpu 0,1,2,3 --port 20022 --path ./vEM_data -z 6 --lr 5e-5
```

``-z`` means the subsampling factor of the Z axis. For example, to reconstruct an 8 nm x 8 nm x 8 nm volume from an 8 nm x 8 nm x 48 nm volume, the subsampling factor should be 6. 

####  Training vEMDiffuse-a w/o Isotropic Training Data

Slice along YZ view:
 ```
 python vEMa_pre.py --path ./vEM_data
 ```

Training

```
python run.py -c config/vEMDiffuse-a.json -b 16 --gpu 0,1,2,3 --port 20022 --path ./vEM_data/transposed -z 6 --lr 5e-5
```

### Testing 

To test, prepare an anisotropic volume. Execute the model using the appropriate configuration and model weights for isotropic reconstruction.

```
vEM_test_data
	0.tif // The first layer
	1.tif // The second layer
	...
	n.tif // The (n+1)th layer
```

```
python run.py -p test -c config/vEMDiffuse-i.json --gpu 0 -b 16 --path ./vEM_test_data/ -z 6 --resume ./experiments/vEMDiffuse-i/best --mean 1 --step 200
```

Adjust the model weight directory to where your best model weights are saved. 

## Data Audit and Reproducibility for vEMDiffuse (Supplementary Figs. 15c, 20b–c, and 23c)

During a post-publication audit of the Source Data files, we identified an error in the source data and plots for Supplementary Figs. 15c, 20b–c, and 23c (`supp15.csv`, `supp20.csv`, and `supp23.csv`). We have recomputed these tables and replotted the corresponding panels directly from the per-slice evaluation measurements on the reconstructed test images.

All evaluation image sets (`256 × 256` 8-bit TIFF, `n = 1,000` slices per condition) and the updated per-slice quantitative metric CSV files are publicly archived on Zenodo at https://zenodo.org/records/25378000 (DOI: `10.5281/zenodo.25378000`):

| Supplementary Figure | Zenodo Archive | Dataset | Evaluated Conditions | Metrics Included |
| ----- | ----- | ----- | ----- | ----- |
| **Supplementary Fig. 15c** | `Supplementary_Fig15_Kidney.zip` | OpenOrganelle mouse kidney (`jrc_mus-kidney`) | `ITK-cubic` interpolation, `3D-SRU-Net`, `vEMDiffuse-i` | Resolution ratio, FSIM, LPIPS (`n = 1,000` slices/method) |
| **Supplementary Fig. 20b–c** | `supp_20_raw_image.zip` | OpenOrganelle mouse liver (`jrc_mus-liver`) | `vEMDiffuse-i` from `48, 56, 64, 72, 96 nm` axial resolutions | Uncertainty (panel b), FSIM (panel c) (`n = 1,000` slices/resolution) |
| **Supplementary Fig. 23c** | `Supplementary_Fig23_Kidney.zip` | OpenOrganelle mouse kidney (`jrc_mus-kidney`) | `ITK-cubic` interpolation, `CARE`, `vEMDiffuse-a` | Resolution ratio, FSIM, LPIPS (`n = 1,000` slices/method) |

The `vEMDiffuse-i`, `vEMDiffuse-a`, and ground-truth (`GT`) test reconstructions were retrieved from our original 2023 project archives, while the baseline reconstructions (`ITK-cubic` interpolation, `3D-SRU-Net`, and `CARE`) on the `jrc_mus-kidney` test regions were regenerated using our publicly released baseline code (`./3D-SR-Unet` and `CSBDeep/CARE`) and the hyperparameters documented in the Supplementary Information. Direct per-slice evaluation across all conditions reproduces the same metric rankings, trends, and conclusions reported in the paper.

### Updated Quantitative Panels

* **Supplementary Fig. 15c (`jrc_mus-kidney`, supervised isotropic reconstruction):**

  <img src="assets/data_audit/supp15c_quantitative.png" alt="Supplementary Fig. 15c quantitative panels" width="850" />

* **Supplementary Fig. 20b–c (`jrc_mus-liver`, reliability across 48–96 nm axial resolutions; b: Uncertainty value, c: FSIM):**

  <img src="assets/data_audit/supp20bc_quantitative.png" alt="Supplementary Fig. 20b-c quantitative panels" width="680" />

* **Supplementary Fig. 23c (`jrc_mus-kidney`, unsupervised isotropic reconstruction):**

  <img src="assets/data_audit/supp23c_quantitative.png" alt="Supplementary Fig. 23c quantitative panels" width="850" />

### Reproducing the `jrc_mus-kidney` Comparisons from Scratch

Below are the complete steps to reproduce the comparisons between `vEMDiffuse-i`, `vEMDiffuse-a`, `3D-SRU-Net`, `CARE`, and `ITK-cubic` interpolation on `jrc_mus-kidney` (Supplementary Figs. 15 and 23) from scratch.

#### Step 1: Download, Crop, and Preprocess `jrc_mus-kidney`

Use [`prepare_kidney_audit_data.py`](prepare_kidney_audit_data.py) to stream the isotropic OpenOrganelle mouse kidney dataset (`jrc_mus-kidney`, `8 nm × 8 nm × 8 nm` voxel size, [DOI: 10.25378/janelia.16913035.v1](https://doi.org/10.25378/janelia.16913035.v1)), crop strictly non-overlapping test and training subvolumes, and convert them into the input formats required by each model:

```bash
pip install s3fs zarr tifffile numpy
python prepare_kidney_audit_data.py --output_dir ./kidney_data --num_train 50000 --z_factor 6
```

What this script generates:

* **Raw test set (`./kidney_data/raw/test/test_{0..4}.tif`):** Crops 5 isotropic test subvolumes (`8 nm` ground truth): 4 subvolumes of size `1024 × 1024 × 100` (`X × Y × Z`, centered and surrounding offsets `±1000` in X/Y and `±300` in Z), plus 1 subvolume of size `2048 × 2048 × 2048` at `s0[3750:3750 + 2048, 4550:4550 + 2048, 3450:3450 + 2048]`.

* **Raw training set (`./kidney_data/raw/train/{0..49999}.tif`):** Randomly crops 50,000 isotropic training subvolumes of size `256 × 256 × 12` (`X × Y × Z`) with no spatial overlap with the test subvolumes.

* **Model-specific preprocessed inputs:**

  * **`vEMDiffuse-i`:** 2D slice folders `./kidney_data/vemdiffuse/train/{0..49999}/{0..11}.tif` (for `vEMDiffuseTrainingDatasetPatches`) and 6× Z-downsampled 2D slice folders `./kidney_data/vemdiffuse/test/test_{0..4}/` (for `vEM_test_pre.recon_pre`).

  * **`3D-SRU-Net`:** Directly uses the 3D TIFFs in `./kidney_data/raw/train/{0..49999}.tif` for training (`KidneySRUData`) and the 6× Z-downsampled 3D TIFFs in `./kidney_data/test_downsampled_6x/test_{0..4}.tif` for testing.

  * **`CARE`:** 6× Z-downsampled anisotropic 3D TIFFs (`8 nm × 8 nm × 48 nm`) in `./kidney_data/care/train/{0..49999}.tif` for training and `./kidney_data/test_downsampled_6x/test_{0..4}.tif` for testing.

*(You can also run `--stage download` and `--stage preprocess --models vemdiffuse srunet care` separately.)*

#### Step 2: Model Training

Train each method on the prepared training set with a 6× axial subsampling factor:

* **`vEMDiffuse-i`:** Set `datasets.train.which_dataset.name` in `config/vEMDiffuse-i.json` to `["data.dataset", "vEMDiffuseTrainingDatasetPatches"]` (for subvolume folders), then run:

```bash
python run.py -c config/vEMDiffuse-i.json -b 16 --gpu 0,1,2,3 --port 20022 --path ./kidney_data/vemdiffuse/train -z 6 --lr 5e-5
```

*(For the unsupervised `vEMDiffuse-a` comparison in Supplementary Fig. 23, preprocess with `vEMa_pre.py` and train using `config/vEMDiffuse-a.json` as described in the `vEMDiffuse` section above.)*

* **`3D-SRU-Net`:** Use our PyTorch implementation in [`./3D-SR-Unet`](https://github.com/Luchixiang/EMDiffuse/tree/master/3D-SR-Unet). Update `data_root` in `3D-SR-Unet/main.py` to `./kidney_data/raw/train` (and update `range(2000)` in `3D-SR-Unet/data.py` to `range(50000)` to load all 50,000 subvolumes), then run:

```bash
python 3D-SR-Unet/main.py --b 16 --epoch 100 --lr 1e-4 --gpus 0,1,2,3 --output ./experiments/3D-SR-Unet
```

* **`CARE`:** Install and train `CARE` using the official [CSBDeep](https://github.com/CSBDeep/CSBDeep) GitHub repository (3D isotropic reconstruction pipeline) on the 6× Z-downsampled training volumes in `./kidney_data/care/train`. Apply the official anisotropic transform with `subsample = 6` and the PSF kernel fixed to `1` (network depth `2`, MAE loss, initial learning rate `4e-4`).

#### Step 3: Downsample Test Set (6×), Run Inference, and Evaluate

1. **Downsample the test volumes:** `prepare_kidney_audit_data.py` downsamples each of the 5 isotropic test volumes (`8 nm × 8 nm × 8 nm`) by 6× along the Z-axis (`subvol[::6, :, :]`), changing the Z voxel size from `8 nm` to `48 nm` (`8 nm × 8 nm × 48 nm` anisotropic input).

2. **Inference and quantitative evaluation:** Run inference with the trained `vEMDiffuse-i`, `vEMDiffuse-a`, `3D-SRU-Net`, and `CARE` models (alongside `ITK-cubic` interpolation) on the 6× downsampled anisotropic test volumes to reconstruct `8 nm` isotropic volumes, and evaluate against the `8 nm` isotropic ground truth (`./kidney_data/raw/test/test_{0..4}.tif`) using LPIPS, FSIM, and resolution ratio. For example, to run `vEMDiffuse-i` inference on `test_0`:

```bash
python run.py -p test -c config/vEMDiffuse-i.json --gpu 0 -b 16 --path ./kidney_data/vemdiffuse/test/test_0 -z 6 --resume ./experiments/vEMDiffuse-i/best --mean 1 --step 200
```

### Reproducing the Supplementary Fig. 20b–c Uncertainty Analysis (`jrc_mus-liver`)

To reproduce the reliability and uncertainty quantification across axial resolutions from `48 nm` to `96 nm` on the OpenOrganelle mouse liver dataset (`jrc_mus-liver`, `8 nm × 8 nm × 8 nm`, [DOI: 10.25378/janelia.16913047.v1](https://doi.org/10.25378/janelia.16913047.v1)):

1. **Train `vEMDiffuse-i` with different Z-step subsampling factors (`-z` from `6` to `12`):**
   Train separate `vEMDiffuse-i` models for axial subsampling factors `z ∈ {6, 7, 8, 9, 12}` (corresponding to `48, 56, 64, 72, 96 nm` axial resolutions):

   ```bash
   for z in 6 7 8 9 12; do
     python run.py -c config/vEMDiffuse-i.json -b 16 --gpu 0,1,2,3 --port 20022 --path ./liver_train -z ${z} --lr 5e-5
   done
   ```

2. **Run multiple stochastic diffusion samples during testing:**
   Downsample the held-out isotropic liver test volume along Z by each factor `z`, and run `vEMDiffuse-i` inference with multiple independent stochastic runs (e.g., `--mean 2` or higher, as each individual run output is saved):

   ```bash
   python run.py -p test -c config/vEMDiffuse-i.json --gpu 0 -b 16 --path ./liver_test_z${z}/ -z ${z} --resume ./experiments/vEMDiffuse-i_z${z}/best --mean 2 --step 200
   ```

3. **Compute slice-wise uncertainty (99th percentile of cross-run standard deviation) and FSIM:**
   Normalize each reconstructed slice from each stochastic run to `[0, 1]`, compute the pixel-wise standard deviation across runs, and take the **99th percentile** of the standard deviation map as the slice's uncertainty value (Supplementary Fig. 20b). Evaluate FSIM between the reconstructed slice and the `8 nm` isotropic ground truth (Supplementary Fig. 20c).

   ```python
   import numpy as np
   
   # runs: list of 2D reconstructed slices (uint8) from different stochastic runs for the same input
   norm_runs = np.stack(runs, axis=0).astype(np.float32) / 255.0  # normalize to [0, 1]
   pixel_std = np.std(norm_runs, axis=0)                          # pixel-wise std across runs
   uncertainty = float(np.percentile(pixel_std, 99))              # 99th percentile as uncertainty
   ```
