import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms
from gradcam import GradCAM, GradCAMpp, ScoreCAM, GradCAMpp, AblationCAM, XGradCAM, CAM

# Image transform used for model input
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

# Compute entropy of softmax probabilities (uncertainty measure)
def compute_entropy(probs):
    """probs: numpy array or torch tensor of shape (num_classes,)"""
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    # Avoid log(0)
    eps = 1e-7
    entropy = -np.sum(probs * np.log(probs + eps))
    return entropy

# Grad-CAM heatmap generation
def generate_grad_cam(model, input_tensor, target_layer, device='cpu'):
    """
    input_tensor: preprocessed image tensor of shape (1, 3, 224, 224)
    target_layer: nn.Module target layer for Grad-CAM (e.g., model.layer4[-1].conv3)
    Returns: heatmap as numpy array (H, W) scaled to [0, 1]
    """
    # Use GradCAM from grad-cam package
    grad_cam = GradCAM(model=model, target_layers=[target_layer], use_cuda=(device=='cuda'))
    # Input should be a batch of one
    grayscale_cam = grad_cam(input_tensor=input_tensor, targets=None)[0]
    # grayscale_cam shape: (H, W)
    # Scale to 0-1
    grad_cam_heatmap = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min() + 1e-7)
    return grad_cam_heatmap

# Overlay heatmap on original image
def overlay_heatmap(original_img_pil, heatmap, colormap=cv2.COLORMAP_JET):
    """
    original_img_pil: PIL Image (original uploaded image, resized to 224x224)
    heatmap: numpy array (H, W) in [0,1]
    Returns: overlayed image as numpy array (H, W, 3) in BGR format for display
    """
    # Resize heatmap to original size if needed
    heatmap_resized = cv2.resize(heatmap, (original_img_pil.width, original_img_pil.height))
    # Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    # Convert PIL to numpy BGR
    original_np = np.array(original_img_pil)[:,:,:3]
    if original_np.shape[2] == 4:
        original_np = original_np[:,:,:3]
    # BGR to RGB conversion for display
    original_np = original_np[:,:,::-1]
    # Blend
    overlay = cv2.addWeighted(original_np, 0.6, colored_heatmap, 0.4, 0)
    return overlay

# Decision agent: maps prediction & uncertainty to Accept / Rework / Reject / Human Review
def decide_accept(reclass_name, confidence, entropy, entropy_threshold=1.2, confidence_high=0.9, confidence_medium=0.7):
    """
    Returns one of: 'Accept', 'Rework', 'Reject', 'Human Review'
    Logic:
    - If confidence > confidence_high and class == 'normal': Accept
    - If confidence between confidence_medium and confidence_high: Rework (minor defect)
    - If confidence < confidence_medium: Reject
    - If entropy > entropy_threshold: Human Review (uncertain)
    """
    # Human review overrides
    if entropy > entropy_threshold:
        return 'Human Review'
    if reclass_name == 'normal':
        if confidence >= confidence_high:
            return 'Accept'
        else:
            # Even normal with low confidence -> Human Review
            return 'Human Review'
    else:
        # Defect class
        if confidence >= confidence_high:
            # High confidence defect -> Reject
            return 'Reject'
        elif confidence >= confidence_medium:
            return 'Rework'
        else:
            return 'Reject'  # low confidence defect also reject but could be Human Review
    return 'Human Review'