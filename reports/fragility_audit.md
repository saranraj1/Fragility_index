
# Fragility Audit: The State of the Golden Model

**Project:** The Stress Test for Silicon (Model Fragility Index)  
**Date:** 2026-02-10  

## Executive Summary

This report details the findings of the Fragility Audit conducted on the California Housing "Golden Model". We assessed the model's robustness by injecting controlled noise (1% perturbation) into the input features and observing the subsequent variance in predictions.

The core question: **Is the model robust to real-world data imperfections?**

## Key Findings

### 1. Overall Model Fragility Index (MFI)
- **Global MFI Score**: ~6.20 
- **Interpretation**: 
    - The model exhibits **fragility** with an average sensitivity score greater than 5.0. This indicates that small changes in input (noise) are significantly amplified in the output predictions.

### 2. Feature Sensitivity ($S_f$)
The following features were identified as the most sensitive, causing the largest swings in output for minor input changes:

| Feature | Sensitivity Score ($S_f$) | Status |
| :--- | :--- | :--- |
| **`longitude`** | **31.03** | **Critical (Fragile)** |
| **`latitude`** | **16.85** | **Critical (Fragile)** |
| `median_income` | 0.94 | Robust |
| `housing_median_age` | 0.25 | Robust |

The geographic coordinates (`longitude` and `latitude`) are extremely sensitive. A 1% change here leads to a 16-31% shift in predicted price, suggesting overfitting to precise locations rather than generalized regional trends.

### 3. Decision Flip Rate
Based on stability analysis:
- **95.5%** of samples flip their decision (prediction changes by > 1%) when inputs are perturbed by just 1%.
- **70.3%** of samples flip their decision when a higher threshold of 10% change is considered.
- This indicates a **massive risk** of instability. The model is highly volatile to small input variations.

## Geospatial Analysis
The heatmap and sensitivity scores reveal that the model relies heavily on exact `latitude` and `longitude` coordinates. This suggests the model may be overfitting to specific coordinate interactions rather than generalized housing features (like `median_income` or `total_rooms`).

## Recommendations
1. **Reduce Spatial Overfitting**: The model is potentially memorizing coordinates. Consider binning coordinates into wider regions or using more robust spatial features.
2. **Regularization**: Increase regularization parameters to dampen high-frequency noise fitting, especially for geographic features.
3. **Data Augmentation**: Train on perturbed data to improve robustness (Adversarial Training lite).
4. **Feature Engineering**: Investigate interaction terms involving `latitude` and `longitude` to capture regional trends without extreme sensitivity to exact points.
