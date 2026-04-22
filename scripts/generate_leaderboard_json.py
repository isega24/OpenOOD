#!/usr/bin/env python3
"""
Generate leaderboard submission JSON for OpenOOD.

This script extracts results from OpenOOD evaluation and formats them
according to the leaderboard submission requirements.

Usage:
    python scripts/generate_leaderboard_json.py \
        --results-dir results/stoodx/cifar10_resnet18 \
        --method stoodx \
        --dataset cifar10 \
        --model resnet18 \
        --output leaderboard_results.json

Reference: https://github.com/Jingkang50/OpenOOD/wiki/Leaderboard-Submission
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path


def parse_results_file(results_dir):
    """Parse OpenOOD results files."""
    results = {}
    
    # Look for CSV files with metrics
    csv_files = list(Path(results_dir).glob('**/*.csv'))
    
    for csv_file in csv_files:
        with open(csv_file, 'r') as f:
            lines = f.readlines()
            if len(lines) > 1:
                # Parse header and data
                header = lines[0].strip().split(',')
                data = lines[1].strip().split(',')
                
                for i, key in enumerate(header):
                    if i < len(data):
                        try:
                            results[key] = float(data[i])
                        except ValueError:
                            results[key] = data[i]
    
    # Also check for txt files with metrics
    txt_files = list(Path(results_dir).glob('**/*.txt'))
    
    for txt_file in txt_files:
        with open(txt_file, 'r') as f:
            content = f.read()
            
            # Extract AUROC
            auroc_match = re.search(r'AUROC[:\s]+([\d.]+)', content, re.IGNORECASE)
            if auroc_match:
                results['auroc'] = float(auroc_match.group(1))
            
            # Extract FPR95
            fpr95_match = re.search(r'FPR95[:\s]+([\d.]+)', content, re.IGNORECASE)
            if fpr95_match:
                results['fpr95'] = float(fpr95_match.group(1))
            
            # Extract AUPR
            aupr_match = re.search(r'AUPR[:\s]+([\d.]+)', content, re.IGNORECASE)
            if aupr_match:
                results['aupr'] = float(aupr_match.group(1))
    
    return results


def generate_leaderboard_json(args):
    """Generate leaderboard submission JSON."""
    
    # Parse results
    metrics = parse_results_file(args.results_dir)
    
    # Build submission JSON
    submission = {
        "method_name": "STOOD-X",
        "method_category": "Post-Hoc",  # or "Training", "Training + Extra Data"
        "paper_title": "STOOD-X: Explainable out-of-distribution detection via nonparametric statistical testing on large-scale datasets",
        "paper_link": "https://doi.org/10.1016/j.patcog.2026.113254",
        "arxiv_link": "https://arxiv.org/abs/2504.02685",
        "code_link": "https://github.com/ari-dasci/S-STOOD-X",
        "authors": [
            "Iván Sevillano-García",
            "Julián Luengo",
            "Francisco Herrera"
        ],
        "affiliation": "University of Granada, Spain",
        "dataset": args.dataset,
        "model": args.model,
        "metrics": {
            "auroc": metrics.get('auroc', None),
            "fpr95": metrics.get('fpr95', None),
            "aupr": metrics.get('aupr', None),
        },
        "hyperparameters": {
            "k_neighbors": args.k_neighbors if hasattr(args, 'k_neighbors') else 500,
            "k_NNs": args.k_NNs if hasattr(args, 'k_NNs') else 50,
            "quantile": args.quantile if hasattr(args, 'quantile') else 0.99,
            "distance": args.distance if hasattr(args, 'distance') else 'euclidean',
            "feature_name": args.feature_name if hasattr(args, 'feature_name') else 'layer4',
            "intraclass": True,
        },
        "computational_resources": {
            "gpu": args.gpu if hasattr(args, 'gpu') else "NVIDIA GPU",
            "training_time": args.training_time if hasattr(args, 'training_time') else "N/A",
            "inference_time": args.inference_time if hasattr(args, 'inference_time') else "N/A",
        },
        "description": "STOOD-X uses the Wilcoxon-Mann-Whitney nonparametric statistical test on feature-space distances to identify OOD samples without restrictive distributional assumptions. It provides built-in explainability through concept-based visualizations.",
        "tags": [
            "nonparametric",
            "statistical-test",
            "explainable",
            "post-hoc",
            "wilcoxon",
            "feature-space"
        ],
        "timestamp": datetime.now().isoformat(),
        "openood_version": "1.5+",
    }
    
    # Add detailed results if available
    if os.path.exists(os.path.join(args.results_dir, 'results.csv')):
        submission['detailed_results'] = args.results_dir + '/results.csv'
    
    # Write JSON
    output_path = args.output
    with open(output_path, 'w') as f:
        json.dump(submission, f, indent=2)
    
    print(f"✅ Leaderboard JSON generated: {output_path}")
    print(f"\nSummary:")
    print(f"  Method: {submission['method_name']}")
    print(f"  Dataset: {submission['dataset']}")
    print(f"  Model: {submission['model']}")
    print(f"  AUROC: {submission['metrics']['auroc']}")
    print(f"  FPR95: {submission['metrics']['fpr95']}")
    print(f"  AUPR: {submission['metrics']['aupr']}")
    
    return submission


def main():
    parser = argparse.ArgumentParser(description='Generate OpenOOD leaderboard submission JSON')
    
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory with evaluation results')
    parser.add_argument('--method', type=str, default='stoodx',
                        help='Method name')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (e.g., cifar10, imagenet)')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name (e.g., resnet18, vit)')
    parser.add_argument('--output', type=str, default='leaderboard_results.json',
                        help='Output JSON file path')
    
    # Optional hyperparameters
    parser.add_argument('--k-neighbors', type=int, default=500,
                        help='Number of neighbors (k_neighbors)')
    parser.add_argument('--k-nns', type=int, default=50,
                        help='Number of nearest neighbors for test (k_NNs)')
    parser.add_argument('--quantile', type=float, default=0.99,
                        help='Feature selection quantile')
    parser.add_argument('--distance', type=str, default='euclidean',
                        help='Distance function')
    parser.add_argument('--feature-name', type=str, default='layer4',
                        help='Feature layer name')
    
    # Optional metadata
    parser.add_argument('--gpu', type=str, default='NVIDIA GPU',
                        help='GPU used for evaluation')
    parser.add_argument('--training-time', type=str, default='N/A',
                        help='Training time')
    parser.add_argument('--inference-time', type=str, default='N/A',
                        help='Inference time per sample')
    
    args = parser.parse_args()
    generate_leaderboard_json(args)


if __name__ == '__main__':
    main()
