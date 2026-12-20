"""Download, crop, and preprocess the OpenOrganelle jrc_mus-kidney dataset
for the vEMDiffuse data audit comparisons (vEMDiffuse-i, 3D-SRU-Net, and CARE).

Outputs under --output_dir (default: ./kidney_data):
  raw/
    test/test_{0..3}.tif             # 4 isotropic 3D TIFFs, (100, 1024, 1024), 8 nm
    test/test_4.tif                  # 1 isotropic 3D TIFF, (2048, 2048, 2048), 8 nm
                                     #   s0[3750:5798, 4550:6598, 3450:5498]
    train/{0..49999}.tif             # 50,000 isotropic 3D TIFFs, (12, 256, 256), 8 nm
                                     #   -> directly usable by 3D-SR-Unet (KidneySRUData)
  test_downsampled_6x/
    test_{0..4}.tif                  # 5 anisotropic 3D TIFFs (6x Z-downsampled), 8x8x48 nm
                                     #   -> directly usable by 3D-SR-Unet & CARE inference
  vemdiffuse/
    train/{0..49999}/{0..11}.tif     # 2D slice folders for vEMDiffuseTrainingDatasetPatches
    test/test_{0..4}/{0..N}.tif      # 2D slice folders (6x Z-downsampled) for vEM_test_pre.recon_pre
  care/
    train/{0..49999}.tif             # 50,000 anisotropic 3D TIFFs, (2, 256, 256), 8x8x48 nm
                                     #   -> directly usable by CSBDeep/CARE isotropic training
"""

import argparse
import os
import numpy as np
import tifffile


S3_KIDNEY_ZARR = (
    "janelia-cosem-datasets/jrc_mus-kidney/"
    "jrc_mus-kidney.zarr/recon-1/em/fibsem-uint8/s0"
)


def overlaps_any(box, boxes):
    z0, z1, y0, y1, x0, x1 = box
    for tz0, tz1, ty0, ty1, tx0, tx1 in boxes:
        if (z0 < tz1 and z1 > tz0) and (y0 < ty1 and y1 > ty0) and (x0 < tx1 and x1 > tx0):
            return True
    return False


def download_and_crop(output_dir, num_train=50000, seed=42):
    import s3fs
    import zarr

    fs = s3fs.S3FileSystem(anon=True)
    store = s3fs.S3Map(root=S3_KIDNEY_ZARR, s3=fs, check=False)
    vol = zarr.open(store, mode="r")  # shape: (Z, Y, X) = (22199, 7976, 12287), 8 nm isotropic
    Z, Y, X = vol.shape
    print(f"Connected to jrc_mus-kidney s0: shape={vol.shape}, dtype={vol.dtype}")

    raw_test_dir = os.path.join(output_dir, "raw", "test")
    raw_train_dir = os.path.join(output_dir, "raw", "train")
    os.makedirs(raw_test_dir, exist_ok=True)
    os.makedirs(raw_train_dir, exist_ok=True)

    # 1. Crop 5 test subvolumes:
    #    - 4 subvolumes of size 1024 x 1024 x 100 (X x Y x Z): center + surrounding
    #      offsets (X/Y ±1000, Z ±300)
    #    - 1 subvolume of size 2048 x 2048 x 2048 at s0[3750:3750+2048, 4550:4550+2048, 3450:3450+2048]
    test_z, test_y, test_x = 100, 1024, 1024
    cz, cy, cx = (Z - test_z) // 2, (Y - test_y) // 2, (X - test_x) // 2
    test_offsets = [
        (0, 0, 0),
        (-300, -1000, -1000),
        (-300, 1000, 1000),
        (300, -1000, 1000),
    ]

    test_boxes = [
        (cz + dz, cz + dz + test_z, cy + dy, cy + dy + test_y, cx + dx, cx + dx + test_x)
        for dz, dy, dx in test_offsets
    ]
    test_boxes.append((3750, 3750 + 2048, 4550, 4550 + 2048, 3450, 3450 + 2048))

    for i, box in enumerate(test_boxes):
        z0, z1, y0, y1, x0, x1 = box
        assert 0 <= z0 and z1 <= Z, f"Test box {i} Z out of bounds"
        assert 0 <= y0 and y1 <= Y, f"Test box {i} Y out of bounds"
        assert 0 <= x0 and x1 <= X, f"Test box {i} X out of bounds"

        subvol = np.asarray(vol[z0:z1, y0:y1, x0:x1])
        out_path = os.path.join(raw_test_dir, f"test_{i}.tif")
        tifffile.imwrite(out_path, subvol, bigtiff=subvol.nbytes >= 2**31)
        print(f"Saved test volume {i}/{len(test_boxes) - 1}: {out_path} box={box} shape={subvol.shape}")

    # 2. Randomly crop training subvolumes: 256 x 256 x 12 (X x Y x Z),
    #    strictly non-overlapping with the test subvolumes
    rng = np.random.default_rng(seed)
    train_z, train_y, train_x = 12, 256, 256
    saved = 0

    while saved < num_train:
        z0 = int(rng.integers(0, Z - train_z + 1))
        y0 = int(rng.integers(0, Y - train_y + 1))
        x0 = int(rng.integers(0, X - train_x + 1))
        box = (z0, z0 + train_z, y0, y0 + train_y, x0, x0 + train_x)
        if overlaps_any(box, test_boxes):
            continue

        subvol = np.asarray(vol[z0:z0 + train_z, y0:y0 + train_y, x0:x0 + train_x])
        tifffile.imwrite(os.path.join(raw_train_dir, f"{saved}.tif"), subvol)
        saved += 1
        if saved % 5000 == 0 or saved == num_train:
            print(f"Saved {saved}/{num_train} training subvolumes")


def save_2d_slices(volume_zyx, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for z in range(volume_zyx.shape[0]):
        tifffile.imwrite(os.path.join(out_dir, f"{z}.tif"), volume_zyx[z])


def preprocess_for_models(output_dir, models, z_factor=6, num_test=5, num_train=50000):
    raw_test_dir = os.path.join(output_dir, "raw", "test")
    raw_train_dir = os.path.join(output_dir, "raw", "train")

    # Downsample the 5 test volumes by z_factor along Z (8 nm -> 48 nm)
    ds_test_dir = os.path.join(output_dir, f"test_downsampled_{z_factor}x")
    os.makedirs(ds_test_dir, exist_ok=True)

    for i in range(num_test):
        raw_path = os.path.join(raw_test_dir, f"test_{i}.tif")
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Missing raw test volume: {raw_path}")
        vol = tifffile.imread(raw_path)
        vol_ds = vol[::z_factor, :, :]   # 6x Z-downsampled: 8 nm x 8 nm x 48 nm
        tifffile.imwrite(
            os.path.join(ds_test_dir, f"test_{i}.tif"),
            vol_ds,
            bigtiff=vol_ds.nbytes >= 2**31,
        )

        if "vemdiffuse" in models:
            # vEM_test_pre.recon_pre expects a folder of 2D slices: 0.tif, 1.tif, ...
            vem_test_vol_dir = os.path.join(output_dir, "vemdiffuse", "test", f"test_{i}")
            save_2d_slices(vol_ds, vem_test_vol_dir)

    print(f"Prepared {z_factor}x Z-downsampled test volumes in {ds_test_dir}")

    # Preprocess training subvolumes for vEMDiffuse-i and/or CARE
    # (3D-SR-Unet directly reads 3D TIFFs from raw/train/{0..N-1}.tif)
    need_vem = "vemdiffuse" in models
    need_care = "care" in models
    if not (need_vem or need_care):
        return

    care_train_dir = os.path.join(output_dir, "care", "train")
    if need_care:
        os.makedirs(care_train_dir, exist_ok=True)

    for idx in range(num_train):
        raw_path = os.path.join(raw_train_dir, f"{idx}.tif")
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Missing raw training volume: {raw_path}")
        subvol = tifffile.imread(raw_path)  # (12, 256, 256)

        if need_vem:
            # vEMDiffuseTrainingDatasetPatches expects subfolders <idx>/0.tif .. 11.tif
            vem_sub_dir = os.path.join(output_dir, "vemdiffuse", "train", str(idx))
            save_2d_slices(subvol, vem_sub_dir)

        if need_care:
            # CARE 3D isotropic training uses 6x Z-downsampled anisotropic volumes (8x8x48 nm)
            subvol_ds = subvol[::z_factor, :, :]  # (2, 256, 256)
            tifffile.imwrite(os.path.join(care_train_dir, f"{idx}.tif"), subvol_ds)

        if (idx + 1) % 5000 == 0 or (idx + 1) == num_train:
            print(f"Preprocessed {idx + 1}/{num_train} training subvolumes")


def main():
    parser = argparse.ArgumentParser(
        description="Download, crop, and preprocess jrc_mus-kidney for vEMDiffuse data audit."
    )
    parser.add_argument("--output_dir", type=str, default="./kidney_data")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["all", "download", "preprocess"],
        default="all",
        help="Run download+crop, model preprocessing, or both.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["all", "vemdiffuse", "srunet", "care"],
        default=["all"],
        help="Target models to generate preprocessed formats for.",
    )
    parser.add_argument("--num_train", type=int, default=50000)
    parser.add_argument("--z_factor", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models = {"vemdiffuse", "srunet", "care"} if "all" in args.models else set(args.models)

    if args.stage in ("all", "download"):
        download_and_crop(
            output_dir=args.output_dir,
            num_train=args.num_train,
            seed=args.seed,
        )

    if args.stage in ("all", "preprocess"):
        preprocess_for_models(
            output_dir=args.output_dir,
            models=models,
            z_factor=args.z_factor,
            num_test=5,
            num_train=args.num_train,
        )


if __name__ == "__main__":
    main()
