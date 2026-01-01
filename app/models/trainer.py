import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from app.models.torch_model import AutoEncoder 
from app.config import BASE_DIR, MODEL_PATH
from typing import List

def train_model(epochs: int, data_file: str, features: List[str]):
    csv_path = BASE_DIR / "data" / data_file
    df = pd.read_csv(csv_path)
    
    # Select features and handle NaNs
    values = df[features].fillna(0).values

    scaler = StandardScaler()
    values = scaler.fit_transform(values)

    data_tensor = torch.tensor(values, dtype=torch.float32)
    
    # Use DataLoader for batch training
    dataset = TensorDataset(data_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    input_dim = len(features)
    model = AutoEncoder(input_dim=input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            inputs = batch[0]
            outputs = model(inputs)
            loss = loss_fn(outputs, inputs)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
    # Calculate Statistical Thresholding (mean + 2*std)
    model.eval()
    with torch.no_grad():
        reconstructed = model(data_tensor)
        errors = torch.mean((data_tensor - reconstructed) ** 2, dim=1).numpy()
        mean_error = float(np.mean(errors))
        std_error = float(np.std(errors))

    torch.save({
            "model": model.state_dict(),
            "scaler": scaler,
            "features": features,
            "mean_error": mean_error,
            "std_error": std_error
        }, MODEL_PATH)

    return {
        "status": "Model Trained Successfully",
        "final_loss": float(epoch_loss / len(loader)),
        "mean_error": mean_error,
        "std_error": std_error,
        "suggested_threshold": mean_error + 2 * std_error
    }
