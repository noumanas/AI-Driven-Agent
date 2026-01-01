import torch
import numpy as np
from app.config import MODEL_PATH
from app.models.torch_model import AutoEncoder

def predict_anomaly(values: list[float]):
    checkpoint = torch.load(MODEL_PATH)
    scaler = checkpoint['scaler']
    features = checkpoint.get('features', ['sales'])
    num_features = len(features)
    
    # Statistical Thresholding parameters
    mean_error = checkpoint.get('mean_error', 0.0)
    std_error = checkpoint.get('std_error', 0.25) # fallback std
    threshold = mean_error + 2 * std_error

    model = AutoEncoder(input_dim=num_features)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    # Reshape values based on the number of features
    # If a single row is provided as a flat list, reshape to (1, num_features)
    try:
        values_arr = np.array(values).reshape(-1, num_features)
    except ValueError as e:
        return {"error": f"Input size mismatch. Expected multiple of {num_features} values. {str(e)}"}

    values_scaled = scaler.transform(values_arr)
    tensor = torch.tensor(values_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        recon = model(tensor)
    
    # Calculate reconstruction error (MSE per sample)
    errors = torch.mean((tensor - recon) ** 2, dim=1)
    
    if tensor.shape[0] == 1:
        error_val = float(errors.item())
        is_viral = error_val > threshold
        return {
            "reconstruction_error": error_val,
            "threshold": threshold,
            "is_viral": is_viral,
            "explanation": "🔥 Viral growth detected!" if is_viral else "Normal patterns.",
            "features_used": features
        }
    else:
        error_list = errors.tolist()
        viral_list = [e > threshold for e in error_list]
        return {
            "reconstruction_errors": error_list,
            "threshold": threshold,
            "viral_statuses": viral_list,
            "features_used": features
        }
