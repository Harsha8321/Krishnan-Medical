import nibabel as nib
import numpy as np

def create_synthetic_nifti(filename="synthetic_brain.nii.gz", shape=(64, 64, 64), voxel_size=(1.0, 1.0, 1.0)):
    """
    Generates a synthetic 3D NIfTI file with random data.

    Args:
        filename (str): The name of the output NIfTI file.
        shape (tuple): The dimensions of the 3D volume (e.g., (x, y, z)).
        voxel_size (tuple): The size of each voxel in mm (e.g., (dx, dy, dz)).
    """
    # Create random data for the 3D volume
    data = np.random.rand(*shape) * 255  # Scale to 0-255 for intensity
    data = data.astype(np.uint8) # Use uint8 for typical brain intensity range

    # Create a simple affine transformation matrix
    # This matrix describes the orientation and voxel size
    affine = np.diag(list(voxel_size) + [1])
    # You might want a more complex affine for real-world orientation,
    # but for a synthetic file, a diagonal matrix is sufficient.

    # Create the NIfTI image object
    nifti_img = nib.Nifti1Image(data, affine)

    # Save the NIfTI file
    nib.save(nifti_img, filename)
    print(f"Synthetic NIfTI file '{filename}' created successfully with shape {shape}.")

if __name__ == "__main__":
    # You'll need to install nibabel: pip install nibabel
    create_synthetic_nifti()
    # You can change the shape or filename:
    # create_synthetic_nifti(filename="smaller_brain.nii.gz", shape=(32, 32, 33))