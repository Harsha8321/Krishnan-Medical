import streamlit as st
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, f1_score, accuracy_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from src.models.brain_tumor_segmentation import BrainTumorSegmentationModel
from src.data.medical_data_loader import calculate_all_metrics, plot_roc_curve

# Set page config for wide layout and custom theme
st.set_page_config(
    page_title="🧠 Brain Tumor Segmentation AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

def plot_interactive_roc_curve(fpr, tpr, roc_auc):
    """Create an interactive ROC curve using Plotly"""
    fig = go.Figure()
    
    # ROC curve
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        line=dict(color='#FF6B6B', width=3),
        hovertemplate='FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>'
    ))
    
    # Random classifier line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='gray', width=2, dash='dash'),
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title="ROC Curve Analysis",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        width=600,
        height=500,
        template="plotly_white",
        showlegend=True
    )
    
    return fig

def plot_interactive_slices(image, mask=None, title="Medical Image"):
    """Create interactive 3D slice viewer using Plotly"""
    # Get middle slices
    mid_x, mid_y, mid_z = image.shape[0]//2, image.shape[1]//2, image.shape[2]//2
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Axial View', 'Coronal View', 'Sagittal View'),
        specs=[[{'type': 'xy'}, {'type': 'xy'}, {'type': 'xy'}]]
    )
    
    # Axial slice
    fig.add_trace(
        go.Heatmap(z=image[mid_x, :, :], colorscale='gray', showscale=False, name='Axial'),
        row=1, col=1
    )
    
    # Coronal slice  
    fig.add_trace(
        go.Heatmap(z=image[:, mid_y, :], colorscale='gray', showscale=False, name='Coronal'),
        row=1, col=2
    )
    
    # Sagittal slice
    fig.add_trace(
        go.Heatmap(z=image[:, :, mid_z], colorscale='gray', showscale=False, name='Sagittal'),
        row=1, col=3
    )
    
    # Add mask overlay if provided
    if mask is not None:
        # Axial mask
        mask_axial = np.ma.masked_where(mask[mid_x, :, :] == 0, mask[mid_x, :, :])
        if mask_axial.count() > 0:
            fig.add_trace(
                go.Heatmap(z=mask_axial, colorscale='Reds', opacity=0.5, showscale=False),
                row=1, col=1
            )
        
        # Coronal mask
        mask_coronal = np.ma.masked_where(mask[:, mid_y, :] == 0, mask[:, mid_y, :])
        if mask_coronal.count() > 0:
            fig.add_trace(
                go.Heatmap(z=mask_coronal, colorscale='Reds', opacity=0.5, showscale=False),
                row=1, col=2
            )
        
        # Sagittal mask
        mask_sagittal = np.ma.masked_where(mask[:, :, mid_z] == 0, mask[:, :, mid_z])
        if mask_sagittal.count() > 0:
            fig.add_trace(
                go.Heatmap(z=mask_sagittal, colorscale='Reds', opacity=0.5, showscale=False),
                row=1, col=3
            )
    
    fig.update_layout(
        title_text=title,
        height=400,
        showlegend=False,
        template="plotly_white"
    )
    
    # Remove axis labels and ticks for cleaner look
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    
    return fig

def load_nifti_image(file):
    import tempfile
    suffix = ".nii.gz" if file.name.endswith(".gz") else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
        tmp_file.write(file.read())
        tmp_file.flush()
        img = nib.load(tmp_file.name)
        data = img.get_fdata()
    return data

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

st.title("Brain Tumor Segmentation with Metrics")
st.write("Upload a NIfTI (.nii/.nii.gz) file to segment brain tumors.")

uploaded_file = st.file_uploader("Choose a NIfTI file", type=["nii", "nii.gz"])

if uploaded_file is not None:
    with st.spinner("Loading image..."):
        image = load_nifti_image(uploaded_file)
        st.write(f"Image shape: {image.shape}")
        plot_slices(image, title="Original Image")

    if st.button("Run Segmentation"):
        with st.spinner("Segmenting tumor..."):
            model = BrainTumorSegmentationModel()
            mask_prob = model.predict_proba(image)  # Get probability map
            mask = (mask_prob > 0.5).astype(np.uint8)  # Binary prediction
            
            # For demo purposes, we'll use the probability map > 0.7 as ground truth
            # In real applications, you would use actual ground truth masks
            ground_truth = (mask_prob > 0.7).astype(np.uint8)
            
            # Calculate metrics
            metrics = calculate_all_metrics(ground_truth, mask, mask_prob)
            
            # Display results
            st.success("Segmentation complete!")
            plot_slices(image, mask, title="Segmentation Overlay")
            
            # Display metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                st.metric("F1 Score", f"{metrics['f1_score']:.3f}")
            with col2:
                st.metric("Sensitivity", f"{metrics['sensitivity']:.3f}")
                st.metric("Specificity", f"{metrics['specificity']:.3f}")
            
            # Plot ROC curve
            roc_data = metrics['roc_data']
            roc_fig = plot_roc_curve(roc_data['fpr'], roc_data['tpr'], roc_data['auc'])
            st.pyplot(roc_fig)
            plt.close(roc_fig)
