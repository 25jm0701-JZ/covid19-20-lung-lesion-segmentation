"""Recover the original NIfTI index grid and measure 3D GT components."""

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from PIL import Image
from scipy import ndimage


RAS = nib.orientations.axcodes2ornt(("R", "A", "S"))


def read_pair(raw_dir, case_id):
    ct = nib.load(raw_dir / f"{case_id}_ct.nii.gz")
    gt = nib.load(raw_dir / f"{case_id}_seg.nii.gz")
    if len(ct.shape) != 3 or len(gt.shape) != 3:
        raise ValueError(f"{case_id}: CT and GT must be 3D")
    return ct, gt


def orientation_to_ras(image):
    return nib.orientations.ornt_transform(nib.orientations.io_orientation(image.affine), RAS)


def on_same_grid(image, reference):
    return image.shape == reference.shape and np.allclose(
        image.affine, reference.affine, rtol=0, atol=1e-4
    )


def to_original_gt(prediction, ct, gt):
    canonical_ct = nib.as_closest_canonical(ct)
    nx, ny, nz = canonical_ct.shape
    if prediction.shape != (nz, 256, 256):
        raise ValueError(f"Prediction shape {prediction.shape} does not match RAS z={nz}")
    xyz = np.empty((nx, ny, nz), dtype=np.uint8, order="F")
    for z, plane in enumerate(prediction):
        resized = Image.fromarray(plane.astype(np.uint8)).resize(
            (nx, ny), resample=Image.Resampling.NEAREST
        )
        xyz[:, :, z] = np.asarray(resized).T
    ras_to_ct = nib.orientations.ornt_transform(RAS, nib.orientations.io_orientation(ct.affine))
    original_ct = nib.orientations.apply_orientation(xyz, ras_to_ct)
    if on_same_grid(ct, gt):
        return original_ct.astype(bool)
    source = nib.Nifti1Image(original_ct, ct.affine)
    return np.asanyarray(resample_from_to(source, (gt.shape, gt.affine), order=0).dataobj) > 0


def voxel_volume_mm3(image):
    unit = image.header.get_xyzt_units()[0]
    # The shared project cache records unspecified NIfTI spatial units as mm.
    mm = {"mm": 1, "unknown": 1, "meter": 1000, "micron": 0.001}[unit]
    volume = abs(np.linalg.det(image.affine[:3, :3])) * mm ** 3
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("NIfTI affine must describe a finite, nonzero voxel volume")
    return float(volume)


def component_grid(gt, connectivity=26):
    mask = np.asanyarray(gt.dataobj) > 0
    bounds = []
    for axis in range(3):
        present = np.flatnonzero(mask.any(axis=tuple(other for other in range(3) if other != axis)))
        bounds.append(slice(int(present[0]), int(present[-1]) + 1) if present.size else slice(0, 0))
    bounds = tuple(bounds)
    # The foreground bounding box preserves every component while reducing label memory.
    cropped = mask[bounds]
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    labels, count = ndimage.label(cropped, structure=structure)
    sizes = np.bincount(labels[cropped], minlength=count + 1)
    return bounds, labels, sizes


def component_location(component, object_box, labels, bounds, gt):
    coordinates = np.argwhere(labels[object_box] == component)
    offset = np.array([crop.start + box.start for crop, box in zip(bounds, object_box)])
    coordinates += offset
    orientation = orientation_to_ras(gt)
    ras_to_voxel = nib.orientations.inv_ornt_aff(orientation, gt.shape)
    canonical = nib.affines.apply_affine(np.linalg.inv(ras_to_voxel), coordinates).astype(int)
    positions, areas = np.unique(canonical[:, 2], return_counts=True)
    z = int(positions[areas.argmax()])
    x, y = canonical[canonical[:, 2] == z, :2].mean(axis=0)
    return {"ras_z": z, "ras_center_x": float(x), "ras_center_y": float(y)}


def display_planes(ct, gt, z):
    # Figure planes use the canonical view of the GT grid, as do component locations.
    target = nib.as_closest_canonical(gt)
    truth = np.asanyarray(target.dataobj)[:, :, z].T > 0
    ras_ct = nib.as_closest_canonical(ct)
    if on_same_grid(ras_ct, target):
        return np.asanyarray(ras_ct.dataobj[:, :, z]).T, truth
    aligned = resample_from_to(ras_ct, (target.shape, target.affine), order=1)
    return np.asanyarray(aligned.dataobj[:, :, z]).T, truth
