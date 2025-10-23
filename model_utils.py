"""
Utilities for finding and loading trained models
"""
import os
import glob
from pathlib import Path

def find_latest_model(models_dir="./rl_models", model_prefix="rl_model"):
    """
    Find the latest trained model in the models directory.
    
    Args:
        models_dir: Directory containing training runs
        model_prefix: Prefix of model files
        
    Returns:
        Path to latest model file or None if not found
    """
    if not os.path.exists(models_dir):
        return None
    
    # Look for models in subdirectories
    all_models = []
    
    for root, dirs, files in os.walk(models_dir):
        for file in files:
            if file.endswith('.zip') and model_prefix in file:
                full_path = os.path.join(root, file)
                all_models.append(full_path)
    
    if not all_models:
        return None
    
    # Sort by modification time
    all_models.sort(key=os.path.getmtime, reverse=True)
    return all_models[0]

def find_latest_vecnorm(models_dir="./rl_models"):
    """
    Find the latest VecNormalize stats file.
    
    Args:
        models_dir: Directory containing training runs
        
    Returns:
        Path to vec_normalize.pkl or None if not found
    """
    if not os.path.exists(models_dir):
        return None
    
    # Look for vec_normalize.pkl files
    all_vecnorm = []
    
    for root, dirs, files in os.walk(models_dir):
        if 'vec_normalize.pkl' in files:
            full_path = os.path.join(root, 'vec_normalize.pkl')
            all_vecnorm.append(full_path)
    
    if not all_vecnorm:
        return None
    
    # Sort by modification time
    all_vecnorm.sort(key=os.path.getmtime, reverse=True)
    return all_vecnorm[0]

def list_all_models(models_dir="./rl_models"):
    """
    List all available models with their timestamps.
    
    Returns:
        List of (path, timestamp) tuples
    """
    if not os.path.exists(models_dir):
        return []
    
    models = []
    for root, dirs, files in os.walk(models_dir):
        for file in files:
            if file.endswith('.zip'):
                full_path = os.path.join(root, file)
                timestamp = os.path.getmtime(full_path)
                models.append((full_path, timestamp))
    
    models.sort(key=lambda x: x[1], reverse=True)
    return models