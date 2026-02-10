
"""
Visualization Utilities for Fragility Analysis
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional

def plot_fragility_heatmap(feature_names, sensitivity_scores, title="Fragility Heatmap", save_path: Optional[str] = None):
    """
    Plots a heatmap showing the sensitivity of different features.
    
    Args:
        feature_names: List of feature names.
        sensitivity_scores: Corresponding sensitivity scores (Sf).
        title: Title of the plot.
        save_path: Optional path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    
    # Sort by sensitivity score (MFI)
    df = pd.DataFrame({'feature': feature_names, 'mfi_score': sensitivity_scores})
    df = df.sort_values(by='mfi_score', ascending=False)
    
    sns.heatmap(df.mfi_score.values.reshape(-1, 1), 
                yticklabels=df.feature, 
                annot=True, 
                cmap="Reds", 
                linewidths=.5)
    plt.xlabel("Fragility Index")
    plt.ylabel("Features")
    plt.title(title)

    if save_path:
        plt.savefig(save_path)
        print(f"Heatmap saved to {save_path}")
    else:
        plt.show()

def plot_sensitivity_curves(epsilon_range: np.ndarray, mean_mfi: np.ndarray, std_mfi: Optional[np.ndarray] = None, save_path: Optional[str] = None):
    """
    Plots how the MFI changes with increasing perturbation magnitude (epsilon).
    
    Args:
        epsilon_range: Array of epsilon values.
        mean_mfi: Mean MFI score per epsilon.
        std_mfi: Optional std dev of MFI.
        save_path: Optional path to save the plot.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(epsilon_range, mean_mfi, marker='o', label='Mean MFI')
    
    if std_mfi is not None:
        plt.fill_between(epsilon_range, mean_mfi - std_mfi, mean_mfi + std_mfi, alpha=0.2, label='Variation')
        
    plt.xlabel("Noise Level ($\epsilon$)")
    plt.ylabel("Model Fragility Index (MFI)")
    plt.title("Model Sensitivity vs Input Noise")
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path)
        print(f"Sensitivity curve saved to {save_path}")
    else:
        plt.show()

def plot_geospatial_fragility(lat: np.ndarray, lon: np.ndarray, mfi_score: np.ndarray, save_path: Optional[str] = None):
    """
    Plots geospatial coordinates colored by MFI.
    
    Args:
        lat: Latitude values.
        lon: Longitude values.
        mfi_score: MFI score for each point.
        save_path: Optional path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    sc = plt.scatter(lon, lat, c=mfi_score, cmap='viridis', alpha=0.6, s=10)
    plt.colorbar(sc, label='Fragility Index ($MFI$)')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Geospatial Fragility Map')
    if save_path:
        plt.savefig(save_path)
        print(f"Geospatial map saved to {save_path}")
    else:
        plt.show()

