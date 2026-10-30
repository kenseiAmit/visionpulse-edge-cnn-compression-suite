"""
VisionPulse Project: Visualization Utilities Module

This module provides functions for creating visualizations of model performance metrics,
training history, and model comparisons.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from typing import Dict, Any, List, Tuple, Optional, Union
import torch
import torch.nn as nn

from visionpulse.utils import MAX_ALLOWED_ACCURACY_DROP, TARGET_INFERENCE_SPEEDUP, TARGET_MODEL_COMPRESSION 


# Set default style for consistent visualizations
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#34495e', '#e67e22']


# ------ ACCURACY VISUALIZATION FUNCTIONS ------ #

def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    normalize: bool = True,
    cmap: str = 'Blues',
    dpi: int = 200
) -> plt.Figure:
    """Plot a confusion matrix.
    
    Args:
        confusion_matrix: NumPy array containing the confusion matrix
        class_names: List of class names
        output_path: Path to save the plot (optional)
        figsize: Figure size as (width, height)
        normalize: Whether to normalize the confusion matrix
        cmap: Colormap to use
        dpi: Resolution for saved figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalize the confusion matrix if requested
    if normalize:
        row_sums = confusion_matrix.sum(axis=1)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        cm = np.around(
            confusion_matrix.astype('float') / row_sums[:, np.newaxis] * 100, 
            decimals=1
        )
        title = 'Normalized Confusion Matrix (%)'
        fmt = '.1f'
    else:
        cm = confusion_matrix
        title = 'Confusion Matrix (Count)'
        fmt = 'd'
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap, 
                xticklabels=class_names, yticklabels=class_names,
                cbar=True, ax=ax)
    
    # Set labels and title
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    # Rotate x-axis labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Adjust layout
    fig.tight_layout()
    
    # Save the figure if output_path is provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        print(f"Confusion matrix saved to {output_path}")
    
    # Plot figure
    plt.figure(fig)
    plt.show()
    
    return fig


def plot_per_class_accuracy(
    per_class_accuracy: Dict[str, float],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
    sort_values: bool = True,
    color: str = '#3498db',
    dpi: int = 200
) -> plt.Figure:
    """Plot per-class accuracy.
    
    Args:
        per_class_accuracy: Dictionary mapping class names to accuracy values
        output_path: Path to save the plot (optional)
        figsize: Figure size as (width, height)
        sort_values: Whether to sort classes by accuracy
        color: Bar color
        dpi: Resolution for saved figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Convert to pandas Series for easier manipulation
    accuracy_series = pd.Series(per_class_accuracy)
    
    # Sort if requested
    if sort_values:
        accuracy_series = accuracy_series.sort_values(ascending=False)
    
    # Create horizontal bar chart
    accuracy_series.plot(kind='barh', ax=ax, color=color)
    
    # Set labels and title
    ax.set_xlabel('Accuracy (%)')
    ax.set_ylabel('Class')
    ax.set_title('Per-Class Accuracy')
    
    # Add values at the end of each bar
    for i, value in enumerate(accuracy_series):
        ax.text(value + 1, i, f"{value:.1f}%", va='center')
    
    # Add a vertical line for mean accuracy
    mean_accuracy = accuracy_series.mean()
    ax.axvline(mean_accuracy, color='red', linestyle='--')
    ax.text(mean_accuracy + 1, len(accuracy_series) - 1, 
            f"Mean: {mean_accuracy:.1f}%", color='red', va='center')
    
    # Adjust layout
    fig.tight_layout()
    
    # Save the figure if output_path is provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        print(f"Per-class accuracy plot saved to {output_path}")
    
    # Plot figure
    plt.figure(fig)
    plt.show()
    
    return fig

# ------ TRAINING HISTORY VISUALIZATION FUNCTIONS ------ #

def plot_training_history(
    training_stats: Dict[str, List],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 6),
    metrics: List[str] = ['loss', 'accuracy'],
    dpi: int = 200
) -> plt.Figure:
    """
    Plot training history metrics.
    
    Args:
        training_stats: Dictionary containing training statistics
        output_path: Path to save the plot (optional)
        figsize: Figure size as (width, height)
        metrics: List of metrics to plot ('loss', 'accuracy', 'lr')
        dpi: Resolution for saved figure
        
    Returns:
        Matplotlib figure
    """
    available_metrics = {
        'loss': ('train_loss', 'test_loss', 'Loss'),
        'accuracy': ('train_accuracy', 'test_accuracy', 'Accuracy (%)'),
        'lr': ('lr', None, 'Learning Rate')
    }
    
    # Calculate number of subplots needed
    num_plots = sum(1 for m in metrics if m in available_metrics)
    fig, axes = plt.subplots(1, num_plots, figsize=figsize)
    
    # Handle single subplot case
    if num_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    for metric in metrics:
        if metric not in available_metrics:
            continue
            
        ax = axes[plot_idx]
        train_key, test_key, ylabel = available_metrics[metric]
        
        # Plot training metric if available
        if train_key in training_stats and len(training_stats[train_key]) > 0:
            ax.plot(training_stats['epoch'], training_stats[train_key], 
                   marker='o', markersize=4, linestyle='-', linewidth=2,
                   color=COLORS[0], label=f'Train {metric.title()}')
        
        # Plot test/validation metric if available
        if test_key and test_key in training_stats and len(training_stats[test_key]) > 0:
            ax.plot(training_stats['epoch'], training_stats[test_key], 
                   marker='s', markersize=4, linestyle='-', linewidth=2,
                   color=COLORS[1], label=f'Test {metric.title()}')
        
        # Set labels and title
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(f'Training {metric.title()}')
        
        # Add grid and legend
        ax.grid(True, linestyle='--', alpha=0.7)
        if train_key in training_stats or (test_key and test_key in training_stats):
            ax.legend()
        
        plot_idx += 1
    
    # Overall title
    fig.suptitle('Training History', fontsize=16)
    
    # Adjust layout
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for the suptitle
    
    # Save the figure if output_path is provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        print(f"Training history plot saved to {output_path}")
        
    # Plot figure
    plt.figure(fig)
    plt.show()
    
    return fig

def plot_multiple_training_histories(
    histories: Dict[str, Dict[str, List]],
    metric: str,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6),
    use_train: bool = False,
    dpi: int = 200
) -> plt.Figure:
    """
    Plot a comparison of training histories for multiple models.
    
    Args:
        histories: Dictionary mapping model names to training statistics
        metric: Metric to plot ('loss', 'accuracy', 'lr')
        output_path: Path to save the plot (optional)
        figsize: Figure size as (width, height)
        use_train: Whether to use training metrics (True) or test metrics (False)
        dpi: Resolution for saved figure
        
    Returns:
        Matplotlib figure
    """
    metric_keys = {
        'loss': ('train_loss', 'test_loss', 'Loss'),
        'accuracy': ('train_accuracy', 'test_accuracy', 'Accuracy (%)'),
        'lr': ('lr', None, 'Learning Rate')
    }
    
    # Get the appropriate metric key and label
    train_key, test_key, ylabel = metric_keys.get(metric, (metric, None, metric.title()))
    key_to_use = train_key if use_train else test_key
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot each model's history
    for i, (model_name, history) in enumerate(histories.items()):
        if 'epoch' not in history or key_to_use not in history:
            continue
            
        ax.plot(history['epoch'], history[key_to_use], 
               marker='o' if i % 2 == 0 else 's', markersize=4, 
               linestyle='-', linewidth=2,
               color=COLORS[i % len(COLORS)], label=model_name)
    
    # Set labels and title
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    data_type = 'Training' if use_train else 'Validation'
    ax.set_title(f'{data_type} {metric.title()} Comparison')
    
    # Add grid and legend
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()
    
    # Adjust layout
    fig.tight_layout()
    
    # Save the figure if output_path is provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        print(f"Comparison plot saved to {output_path}")
        
    # Plot figure
    plt.figure(fig)
    plt.show()
    
    return fig

# ------ MODEL COMPARISON VISUALIZATION FUNCTIONS ------ #

def plot_model_comparison(
    comparison_results: Dict[str, Dict[str, Any]],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12),
    device_priority: str = 'cpu',
    dpi: int = 200
) -> plt.Figure:
    """
    Create a visual comparison of baseline and optimized models with support for multi-device inference times.
    
    Args:
        comparison_results: Results from evaluation.compare_models function
        output_path: Path to save the plot (optional)
        figsize: Figure size as (width, height)
        device_priority: Which device to prioritize for visualization ('cpu' or 'cuda')
        dpi: Resolution for saved figure
        
    Returns:
        Matplotlib figure
    """
    baseline = comparison_results['baseline']
    optimized = comparison_results['optimized']
    improvements = comparison_results['improvements']
    
    # Check for device availability
    has_cuda_support = (baseline['timing'].get('cuda') and 
                optimized['timing'].get('cuda'))
    has_cpu_support = (baseline['timing'].get('cpu') and 
                optimized['timing'].get('cpu'))
    
    # Calculate layout dimensions
    num_plots = 5
    num_rows = (num_plots + 1) // 2  # Round up to nearest integer
    num_cols = 2
    
    # Create figure with subplots
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    
    # Flatten axes for easier indexing
    axes = axes.flatten()
    
    # Track current subplot index
    plot_idx = 0
    
    # 1. Model Size (MB)
    ax = axes[plot_idx]
    plot_idx += 1
    sizes = [baseline['size']['model_size_mb'], optimized['size']['model_size_mb']]
    ax.bar(['Baseline', 'Optimized'], sizes, color=[COLORS[0], COLORS[1]])
    ax.set_title('Model Size (MB)')
    ax.set_ylabel('Size (MB)')
    
    # Add value labels
    for i, v in enumerate(sizes):
        ax.text(i, v, f"{v:.2f} MB", ha='center', va='bottom')
    
    # Add improvement text
    size_reduction = improvements['size_reduction'] * 100
    ax.text(0.5, 0.9, f"{size_reduction:.1f}% reduction", 
            transform=ax.transAxes, ha='center', fontsize=12, color='black',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
    
    # 2. Parameter Count
    ax = axes[plot_idx]
    plot_idx += 1
    params = [
        baseline['size']['trainable_params'] / 1e6, 
        optimized['size']['trainable_params'] / 1e6
    ]
    ax.bar(['Baseline', 'Optimized'], params, color=[COLORS[0], COLORS[1]])
    ax.set_title('Parameters (millions)')
    ax.set_ylabel('Parameters (M)')
    
    # Add value labels
    for i, v in enumerate(params):
        ax.text(i, v, f"{v:.2f}M", ha='center', va='bottom')
    
    # Add improvement text
    param_reduction = improvements['params_reduction'] * 100
    ax.text(0.5, 0.9, f"{param_reduction:.1f}% reduction", 
            transform=ax.transAxes, ha='center', fontsize=12, color='black',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
    
    # Handle inference time plots based on available data
    
    # 3a. CUDA Inference Time (ms) - if available
    if has_cuda_support:
        ax = axes[plot_idx]
        plot_idx += 1
        
        cuda_times = [
            baseline['timing']['cuda']['avg_time_ms'],
            optimized['timing']['cuda']['avg_time_ms']
        ]
        ax.bar(['Baseline', 'Optimized'], cuda_times, color=[COLORS[0], COLORS[1]])
        ax.set_title('CUDA Inference Time (ms)')
        ax.set_ylabel('Time (ms)')
        
        # Add value labels
        for i, v in enumerate(cuda_times):
            ax.text(i, v, f"{v:.2f} ms", ha='center', va='bottom')
        
        # Add improvement text
        cuda_speedup = improvements['inference']['cuda']['speedup']
        ax.text(0.5, 0.9, f"{cuda_speedup:.1f}x speedup",
                transform=ax.transAxes, ha='center', fontsize=12, color='black',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
    else:
        ax = axes[plot_idx]
        plot_idx += 1
        ax.text(0.5, 0.5, "CUDA inference not available",
                ha='center', va='center', fontsize=14, color='gray')
        ax.set_title('CUDA Inference Time (ms)')
        ax.axis('off')
    

    if has_cpu_support:
        # 3a. CPU Inference Time (ms)
        ax = axes[plot_idx]
        plot_idx += 1
        cpu_times = [
            baseline['timing']['cpu']['avg_time_ms'], 
            optimized['timing']['cpu']['avg_time_ms']
        ]
        ax.bar(['Baseline', 'Optimized'], cpu_times, color=[COLORS[0], COLORS[1]])
        ax.set_title('CPU Inference Time (ms)')
        ax.set_ylabel('Time (ms)')

        # Add value labels
        for i, v in enumerate(cpu_times):
            ax.text(i, v, f"{v:.2f} ms", ha='center', va='bottom')

        # Add improvement text
        if 'cpu' in improvements['inference']:
            cpu_speedup = improvements['inference']['cpu']['speedup']
            ax.text(0.5, 0.9, f"{cpu_speedup:.1f}x speedup", 
                    transform=ax.transAxes, ha='center', fontsize=12, color='black',
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
    else:
        ax = axes[plot_idx]
        plot_idx += 1
        ax.text(0.5, 0.5, "CPU inference not available",
                ha='center', va='center', fontsize=14, color='gray')
        ax.set_title('CPU Inference Time (ms)')
        ax.axis('off')

    # 4. Accuracy
    ax = axes[plot_idx]
    plot_idx += 1
    accs = [
        baseline['accuracy']['top1_acc'], 
        optimized['accuracy']['top1_acc']
    ]
    ax.bar(['Baseline', 'Optimized'], accs, color=[COLORS[0], COLORS[1]])
    ax.set_title('Top-1 Accuracy (%)')
    ax.set_ylabel('Accuracy (%)')
    
    # Add value labels
    for i, v in enumerate(accs):
        ax.text(i, v, f"{v:.2f}%", ha='center', va='bottom')
    
    # Add improvement text
    acc_change = improvements['accuracy_change'] * 100
    color = 'green' if acc_change >= 0 else 'red'
    ax.text(0.5, 0.9, f"{acc_change:+.2f}% points", 
            transform=ax.transAxes, ha='center', fontsize=12, color=color,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
    
    # Hide any unused subplots
    for i in range(plot_idx, len(axes)):
        fig.delaxes(axes[i])
    
    # Overall title
    fig.suptitle('Model Optimization Results', fontsize=16)
    
    # Adjust layout
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for suptitle
    
    # Save the figure if output_path is provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        print(f"Model comparison plot saved to {output_path}")
    
    # Plot figure
    plt.figure(fig)
    plt.show()
    
    return fig

def plot_multiple_models_comparison(
    models_data: Dict[str, Dict[str, Any]],
    metrics: List[str] = ['accuracy', 'size', 'cpu_inference_time', 'cuda_inference_time', 'parameters'],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 10),
    normalize: bool = True,
    dpi: int = 200
) -> plt.Figure:
    """
    Create a bar chart comparing multiple models across different metrics.
    Supports multi-device inference times.
    
    Args:
        models_data: Dictionary mapping model names to metric dictionaries
        metrics: List of metrics to compare
        output_path: Path to save the plot (optional)
        figsize: Figure size as (width, height)
        normalize: Whether to normalize metrics (1.0 = best model for each metric)
        dpi: Resolution for saved figure
        
    Returns:
        Matplotlib figure
    """
    # Extract metric values for each model
    metric_values = {}
    model_names = list(models_data.keys())
    
    for metric in metrics:
        metric_values[metric] = []
        
        # Extract value based on metric type
        for model_name in model_names:
            model = models_data[model_name]
            
            if metric == 'accuracy':
                value = model.get('accuracy', {}).get('top1_acc', 0)
            elif metric == 'size':
                value = model.get('size', {}).get('model_size_mb', 0)
            elif metric == 'parameters':
                value = model.get('size', {}).get('trainable_params', 0) / 1e6  # In millions
            elif metric == 'cpu_inference_time':
                # Get CPU inference time
                value = model.get('timing', {}).get('cpu', {}).get('avg_time_ms', 0)
            elif metric == 'cuda_inference_time':
                # Get CUDA inference time
                value = model.get('timing', {}).get('cuda', {}).get('avg_time_ms', 0)
            elif metric == 'inference_time':
                # Try to get from either multi-device or legacy format
                value = model.get('timing', {}).get('cpu', {}).get('avg_time_ms', 0)
            else:
                # Try to get the value directly
                value = model.get(metric, 0)
                
            metric_values[metric].append(value)
    
    # Normalize if requested
    if normalize:
        for metric in metrics:
            values = metric_values[metric]
            
            # Skip if all values are zero
            if all(v == 0 for v in values):
                continue
                
            # Determine if higher is better
            higher_is_better = metric in ['accuracy']
            
            if higher_is_better:
                best_value = max(values)
                metric_values[metric] = [v / best_value if best_value > 0 else 0 for v in values]
            else:
                best_value = min(v for v in values if v > 0) if any(v > 0 for v in values) else 1
                metric_values[metric] = [best_value / v if v > 0 else 0 for v in values]
    
    # Create figure
    num_metrics = len(metrics)
    num_cols = min(3, num_metrics)
    num_rows = (num_metrics + num_cols - 1) // num_cols
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    
    # Handle single axis case
    if num_metrics == 1:
        axes = np.array([axes])
    
    # Flatten axes for easier indexing
    axes = axes.flatten()
    
    # Create a bar plot for each metric
    for i, metric in enumerate(metrics):
        if i < len(axes):
            ax = axes[i]
            
            # Create bar chart
            x_pos = np.arange(len(model_names))
            ax.bar(x_pos, metric_values[metric], color=[COLORS[j % len(COLORS)] for j in range(len(model_names))])
            
            # Set labels and title
            ax.set_xticks(x_pos)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            
            # Set title and y-label based on metric
            if metric == 'accuracy':
                title = 'Accuracy'
                ylabel = 'Top-1 Accuracy (%)' if not normalize else 'Normalized Accuracy'
            elif metric == 'size':
                title = 'Model Size'
                ylabel = 'Size (MB)' if not normalize else 'Normalized Size'
            elif metric == 'cpu_inference_time':
                title = 'CPU Inference Time'
                ylabel = 'Time (ms)' if not normalize else 'Normalized Speed'
            elif metric == 'cuda_inference_time':
                title = 'CUDA Inference Time'
                ylabel = 'Time (ms)' if not normalize else 'Normalized Speed'
            elif metric == 'inference_time':
                title = 'Inference Time'
                ylabel = 'Time (ms)' if not normalize else 'Normalized Speed'
            elif metric == 'parameters':
                title = 'Model Parameters'
                ylabel = 'Parameters (M)' if not normalize else 'Normalized Parameters'
            else:
                title = metric.replace('_', ' ').title()
                ylabel = metric.replace('_', ' ').title()
            
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            
            # Add value labels
            for j, v in enumerate(metric_values[metric]):
                if normalize:
                    ax.text(j, v, f"{v:.2f}", ha='center', va='bottom')
                else:
                    # Format based on metric
                    if metric == 'accuracy':
                        label = f"{v:.1f}%"
                    elif metric == 'size':
                        label = f"{v:.1f} MB"
                    elif 'inference_time' in metric:
                        label = f"{v:.1f} ms"
                    elif metric == 'parameters':
                        label = f"{v:.1f}M"
                    else:
                        label = f"{v:.2f}"
                    
                    ax.text(j, v, label, ha='center', va='bottom')
            
            # Add grid
            ax.grid(True, linestyle='--', alpha=0.7, axis='y')
