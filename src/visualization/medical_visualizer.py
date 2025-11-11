import matplotlib.pyplot as plt
import streamlit as st

def plot_slices(image, mask=None, title="Image"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    slices = [image.shape[0]//2, image.shape[1]//2, image.shape[2]//2]
    axes[0].imshow(image[slices[0], :, :], cmap="gray")
    axes[0].set_title("Axial")
    axes[1].imshow(image[:, slices[1], :], cmap="gray")
    axes[1].set_title("Coronal")
    axes[2].imshow(image[:, :, slices[2]], cmap="gray")
    axes[2].set_title("Sagittal")
    if mask is not None:
        for i, ax in enumerate(axes):
            if i == 0:
                ax.imshow(mask[slices[0], :, :], alpha=0.3, cmap="Reds")
            elif i == 1:
                ax.imshow(mask[:, slices[1], :], alpha=0.3, cmap="Reds")
            else:
                ax.imshow(mask[:, :, slices[2]], alpha=0.3, cmap="Reds")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
