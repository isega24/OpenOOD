"""Core STOOD-X implementation for OpenOOD.

STOOD-X (Statistical Test for Out-Of-Distribution with Explainability)
Uses Wilcoxon-Mann-Whitney nonparametric test for OOD detection.
"""

import torch
import pandas as pd
from scipy import stats
import numpy as np


class STOODX:
    """STOOD-X OOD Detector.
    
    Uses nonparametric statistical testing on feature-space distances
    to identify out-of-distribution samples without restrictive 
    distributional assumptions.
    
    Args:
        model: Feature extractor model
        distance: Distance function for comparing features
        k_neighbors: Number of nearest neighbors for comparison (default: 500)
        k_NNs: Number of nearest neighbors for Wilcoxon test (default: 50)
        quantile: Feature selection quantile (default: 0.99)
        whole_test: Whether to use full test vs paired comparison (default: True)
    """
    
    def __init__(self, model, distance, k_neighbors=500, k_NNs=50, 
                 quantile=0.99, whole_test=True):
        self.model = model
        self.distance = distance
        self.k_neighbors = k_neighbors
        self.k_NNs = k_NNs
        self.quantile = quantile
        self.whole_test = whole_test
        
        self.feats = None
        self.classes = None
        self.feats_list = []
        self.classes_list = []
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        return self.model(x)
    
    def addFeatures(self, x: torch.Tensor):
        """Extract and store features from input batch.
        
        Args:
            x: Input tensor of shape (B, ...)
        """
        feats = self.model.features(x).squeeze()
        classes = self(x).argmax(1).detach()
        self.feats_list.append(feats)
        self.classes_list.append(classes)
    
    def finalizeFeatures(self):
        """Concatenate all collected features and classes."""
        if self.feats_list:
            self.feats = torch.cat(self.feats_list, dim=0)
            self.classes = torch.cat(self.classes_list, dim=0)
            self.feats_list = []
            self.classes_list = []
    
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from input.
        
        Args:
            x: Input tensor
            
        Returns:
            Extracted features of shape (B, F)
        """
        return self.model.features(x)
    
    def test(self, x: torch.Tensor, intraclass: bool = True) -> pd.DataFrame:
        """Test if input is OOD using Wilcoxon test.
        
        Args:
            x: Input tensor to test
            intraclass: Whether to compare against same-class samples
            
        Returns:
            DataFrame with p-values from Wilcoxon tests
        """
        # Extract features and predict class
        x_features = self.features(x.unsqueeze(0)).squeeze(0).detach().flatten()
        x_class = torch.argmax(self.model(x.unsqueeze(0)).squeeze(0), dim=0)
        
        # Select feature subset based on class
        if intraclass:
            feat_subset = self.feats[self.classes == x_class]
        else:
            feat_subset = self.feats
        
        # Feature selection based on presence
        sum_abs_features = torch.sum(torch.abs(feat_subset), dim=0)
        quantile_value = torch.quantile(sum_abs_features, self.quantile).item()
        n_features = torch.sum(sum_abs_features >= quantile_value).item()
        
        # Zero out least present features
        least_present_idx = torch.argsort(sum_abs_features, descending=True)[n_features:]
        feat_subset[:, least_present_idx] = 0
        x_features[least_present_idx] = 0
        
        # Compute distances to validation features
        x_distances = self.distance(x_features, feat_subset)
        
        # Get k nearest neighbors
        if self.k_neighbors == -1:
            sorted_idx = torch.argsort(x_distances)
        else:
            sorted_idx = torch.argsort(x_distances)[:self.k_neighbors]
        
        # Compute distances for each KNN to all validation features
        distances_knns = torch.zeros(
            (len(sorted_idx), len(feat_subset)), 
            device=feat_subset.device
        )
        for i in range(len(sorted_idx)):
            distances_knns[i] = self.distance(
                feat_subset[sorted_idx[i]], feat_subset
            )
        
        # Perform Wilcoxon test for each KNN
        df_p_values = pd.DataFrame(
            columns=["p_value"], 
            index=range(len(sorted_idx))
        )
        distances_top_ks = torch.sort(distances_knns, dim=0).values[0:len(sorted_idx)]
        
        x_distances_np = x_distances[sorted_idx][:len(sorted_idx)].detach().cpu().numpy()
        
        for i in range(len(sorted_idx[:self.k_NNs])):
            distances_i = distances_top_ks[:, i].detach().cpu().numpy()
            
            if self.whole_test:
                if np.sum(np.abs(x_distances_np - distances_i)) > 0:
                    wilcoxon_test = stats.wilcoxon(
                        x_distances_np,
                        distances_i,
                        alternative="greater",
                        nan_policy="omit",
                    )
                else:
                    # Dummy test with p_value=1 when distances are identical
                    wilcoxon_test = stats.wilcoxon(
                        x_distances_np,
                        distances_i + 1,
                        alternative="greater",
                        nan_policy="omit",
                    )
            else:
                wilcoxon_test = stats.wilcoxon(
                    x_distances_np - distances_i,
                    alternative="greater",
                    nan_policy="omit",
                )
            
            df_p_values.iloc[i] = wilcoxon_test.pvalue
        
        return df_p_values
