"""
VisionPulse Project: Evaluation Metrics Module

This module provides functions for evaluating models and generating comprehensive metrics
including accuracy, inference time, model size, and memory usage.
"""

import copy
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Any, List, Tuple, Optional, Union


# ------ ACCURACY EVALUATION FUNCTIONS ------ #

def evaluate_accuracy(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    topk: Tuple[int, ...] = (1, 5)
) -> Dict[str, float]:
    """Evaluate model accuracy on a dataset.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on
        topk: Tuple of k values for top-k accuracy
        
    Returns:
        Dictionary of accuracy metrics
    """
    model.eval()
    
    model = model.to(device)
    
    # Initialize counters
    corrects = {k: 0 for k in topk}
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating accuracy"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            
            # Calculate top-k accuracy
            _, preds = outputs.topk(max(topk), 1, True, True)
            preds = preds.t()
            correct = preds.eq(labels.view(1, -1).expand_as(preds))
            
            # Update counters
            batch_size = inputs.size(0)
            total += batch_size
            
            for i, k in enumerate(topk):
                corrects[k] += correct[:k].reshape(-1).float().sum(0).item()
    
    # Calculate accuracy
    accuracy = {f'top{k}_acc': 100.0 * corrects[k] / total for k in topk}
    
    return accuracy


def evaluate_per_class_accuracy(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """Evaluate per-class accuracy on a dataset.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on
        num_classes: Number of classes in the dataset
        class_names: List of class names (optional)
        
    Returns:
        Dictionary of per-class accuracy percentages
    """
    model.eval()
    class_correct = [0.0] * num_classes
    class_total = [0.0] * num_classes
    
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Evaluating per-class accuracy"):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            # Ensure predicted and targets are on the same device
            if predicted.device != targets.device:
                predicted = predicted.to(targets.device)
                
            c = (predicted == targets).squeeze()
            
            # Handle single-element batches
            if c.dim() == 0:
                c = c.unsqueeze(0)
                
            for i in range(targets.size(0)):
                label = targets[i].item()
                class_correct[label] += c[i].item()
                class_total[label] += 1
    
    # Calculate per-class accuracy
    per_class_accuracy = {}
    for i in range(num_classes):
        if class_total[i] > 0:
            accuracy = 100.0 * class_correct[i] / class_total[i]
            if class_names is not None and i < len(class_names):
                per_class_accuracy[class_names[i]] = accuracy
            else:
                per_class_accuracy[f'class_{i}'] = accuracy
    
    return per_class_accuracy


def calculate_confusion_matrix(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int
) -> np.ndarray:
    """Calculate confusion matrix for a model.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on
        num_classes: Number of classes in the dataset
        
    Returns:
        numpy.ndarray: Confusion matrix of shape [num_classes, num_classes]
    """
    model.eval()
    confusion_matrix = np.zeros((num_classes, num_classes))
    
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Calculating confusion matrix"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            # Make sure both tensors are on CPU before converting to NumPy
            targets_cpu = targets.cpu()
            predicted_cpu = predicted.cpu()
            
            for t, p in zip(targets_cpu.numpy(), predicted_cpu.numpy()):
                confusion_matrix[t, p] += 1
    
    return confusion_matrix


# ------ PERFORMANCE MEASUREMENT FUNCTIONS ------ #

def measure_inference_time(
    model: nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 32, 32),
    num_warmup: int = 10,
    num_runs: int = 100
) -> Dict[str, Dict[str, float]]:
    """Measure model inference time on both CPU and CUDA (if available).
    
    Args:
        model: PyTorch model
        input_size: Shape of input tensor
        num_warmup: Number of warmup runs
        num_runs: Number of timed runs
        
    Returns:
        Dictionary of timing metrics for CPU and CUDA (if available):
        {
            'cpu': {
                'total_time_ms': float,
                'avg_time_ms': float,
                'fps': float
            },
            'cuda': {  # Only present if CUDA is available
                'total_time_ms': float,
                'avg_time_ms': float,
                'fps': float
            }
        }
    """
    results = {}
    
    # Test on CPU
    try:
        cpu_device = torch.device('cpu')
        try:
            model_cpu = copy.deepcopy(model).to(cpu_device)
        except Exception:
            model_cpu = model.to(cpu_device)
        model_cpu.eval()

        ## Create dummy input for CPU
        dummy_input_cpu = torch.randn(input_size, device=cpu_device)

        ## Warmup runs on CPU
        for _ in range(num_warmup):
            with torch.no_grad():
                _ = model_cpu(dummy_input_cpu)

        ## Measure inference time on CPU
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model_cpu(dummy_input_cpu)

        end_time = time.time()
        
        ## Calculate CPU timing metrics
        total_time = end_time - start_time
        avg_time = total_time / num_runs * 1000  # Convert to milliseconds

        results['cpu'] = {
            'total_time_ms': total_time * 1000,
            'avg_time_ms': avg_time,
            'fps': 1000 / avg_time  # Frames per second
        }
    except Exception as e:
        results['cpu'] = {}
        print(f"WARNING: Model does not support inference with cpu ({e}). Skipping latency evaluation for CPU.")

    # Test on CUDA if available
    if torch.cuda.is_available():
        try:
            cuda_device = torch.device('cuda')
            model_cuda = copy.deepcopy(model).to(cuda_device)

            ## Create dummy input for CUDA
            dummy_input_cuda = torch.randn(input_size, device=cuda_device)

            ## Warmup runs on CUDA
            for _ in range(num_warmup):
                with torch.no_grad():
                    _ = model_cuda(dummy_input_cuda)
                    torch.cuda.synchronize()

            ## Measure inference time on CUDA
            torch.cuda.synchronize()
            start_time = time.time()
            with torch.no_grad():
                for _ in range(num_runs):
                    _ = model_cuda(dummy_input_cuda)
                    torch.cuda.synchronize()

            end_time = time.time()

            ## Calculate CUDA timing metrics
            total_time = end_time - start_time
            avg_time = total_time / num_runs * 1000  # Convert to milliseconds

            results['cuda'] = {
                'total_time_ms': total_time * 1000,
                'avg_time_ms': avg_time,
                'fps': 1000 / avg_time  # Frames per second
            }
        except:
            results['cuda'] = {}
            print("WARNING: Model does not support inference with cuda. Skipping latency evaluation for GPU.")
    
    return results


def measure_model_size(
    model: nn.Module,
    save_path: Optional[str] = None,
) -> Dict[str, Union[int, float]]:
    """Measure model size metrics with support for various model types.
    
    Args:
        model: PyTorch model, TorchScript model, or FX GraphModule
        save_path: Path to save the model before measuring (if None, uses a temporary file)
        
    Returns:
        Dictionary of size metrics (total_params, trainable_params, model_size_bytes, model_size_mb)
    """
    import tempfile
    import os
    
    # Torchscript models require slightly different handling
    is_torchscript = isinstance(model, torch.jit.ScriptModule)
    is_quantized_model = any(
        any(tag in m.__class__.__name__ for tag in ('Quantized', 'Int8', 'QFunctional'))
        or hasattr(m, '_packed_params')
        for m in model.modules()
    )
    
    # Default values
    total_params = 0
    trainable_params = 0
    temp_file = None
    
    # Set up save_path
    if save_path is None:
        # Create a temporary file
        temp_dir = tempfile.gettempdir()
        temp_file = os.path.join(temp_dir, f"temp_model{'_ts' if is_torchscript else ''}.pt")
        save_path = temp_file
    parent_dir = os.path.dirname(save_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    
    # Save the model
    if is_torchscript:
        torch.jit.save(model, save_path)
    else:
        torch.save(model.state_dict(), save_path)

    # Get file size
    model_size_bytes = os.path.getsize(save_path)
    model_size_mb = model_size_bytes / (1024 * 1024)  # Convert to MB

    # Count parameters (sum standard FP32 parameters plus packed quantized weights)
    if not is_torchscript:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if is_quantized_model:
            packed_params = 0
            for m in model.modules():
                if hasattr(m, 'weight') and callable(m.weight):
                    try:
                        packed_params += m.weight().numel()
                    except Exception:
                        pass
                if hasattr(m, 'bias') and callable(m.bias):
                    try:
                        b = m.bias()
                        if b is not None:
                            packed_params += b.numel()
                    except Exception:
                        pass
            total_params += packed_params
            trainable_params += packed_params
    else:
        total_params = sum(p.numel() for p in model.parameters())
        if total_params == 0:
            total_params = model_size_bytes // 4
        trainable_params = total_params  # All params in TorchScript are "trainable" 

    # Cleanup temporary file
    if temp_file is not None and save_path == temp_file:
        try:
            os.remove(temp_file)
        except Exception:
            pass
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model_size_bytes': model_size_bytes,
        'model_size_mb': model_size_mb
    }

def measure_memory_usage(
    model: nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 224, 224),
    device: torch.device = torch.device('cuda')
