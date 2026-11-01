"""
VisionPulse Project: Quantization-Aware Training Module

This module provides a quantizable MobileNetV3 model implementation for the household objects 
dataset, along with functions for quantization-aware training and model conversion.
"""

import os
import copy
import time
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.ao.quantization
import torch.ao.quantization.quantize_fx as quantize_fx
from torchvision.models.mobilenetv3 import MobileNet_V3_Small_Weights
from torchvision.models.quantization.mobilenetv3 import _mobilenet_v3_conf, _mobilenet_v3_model
from tqdm import tqdm

from visionpulse.utils.model import get_model_size, save_model, train_single_epoch, validate_single_epoch


class QuantizableMobileNetV3_Household(nn.Module):
    """Quantizable MobileNetV3 model for household objects dataset.
    
    This model is designed to be compatible with PyTorch's quantization features,
    including quantization-aware training (QAT).
    
    Attributes:
        model: The underlying MobileNetV3 model with a modified classifier
    """
    
    def __init__(
        self, 
        num_classes: int = 10, 
        dropout_rate: float = 0.2, 
        quantize: bool = False, 
        pretrained: bool = True
    ):
        """Initialize a quantizable MobileNetV3 model.
        
        Args:
            num_classes: Number of output classes
            dropout_rate: Dropout probability in the classifier
            quantize: Whether to create a quantization-ready model
            pretrained: Whether to load ImageNet pretrained weights
        """
        super().__init__()
        
        # Create a quantizable MobileNetV3 Small
        inverted_residual_setting, last_channel = _mobilenet_v3_conf("mobilenet_v3_small")
        self.model = _mobilenet_v3_model(
            inverted_residual_setting=inverted_residual_setting,
            last_channel=last_channel,
            weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None,
            progress=True,
            quantize=quantize,
        )
        
        # Modify the classifier for the household objects dataset
        last_channel = self.model.classifier[0].in_features
        self.model.classifier = nn.Sequential(
            nn.Linear(last_channel, 1024),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(1024, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Output tensor of shape [B, num_classes]
        """
        # Resize the image to the format expected by MobileNetV3
        x = torch.nn.functional.interpolate(
            x, size=(224, 224), mode='bilinear', align_corners=False
        )
        return self.model(x)
    
    def fuse_model(self, is_qat: bool = False) -> 'QuantizableMobileNetV3_Household':
        """Fuse operations like Conv+BN+ReLU for improved performance.
        
        Args:
            is_qat: Whether the fusion is for quantization-aware training
            
        Returns:
            Self with fused operations
        """
        if hasattr(self.model, "fuse_model"):
            self.model.fuse_model(is_qat=is_qat)
        return self

def _prepare_qat_model(
    model: nn.Module,
    backend: str = "fbgemm",
    example_inputs: Tuple[torch.Tensor, ...] = (torch.randn(1, 3, 32, 32),),
    skip_early_layers: int = 4,
) -> nn.Module:
    """Prepare model for quantization-aware training using FX Graph Mode QAT.
    
    Uses per-channel symmetric weight FakeQuantize + full-range activation FakeQuantize
    while preserving the lightweight high-dynamic-range stem blocks (features.0..3)
    in FP32 and FixedQParamsFakeQuantize on Hardsigmoid gates.
    
    Args:
        model: Model to prepare for QAT
        backend: Quantization backend to use ("fbgemm" or "qnnpack")
        example_inputs: Sample input tuple for FX tracing
        skip_early_layers: Number of early MobileNetV3 stem blocks to keep in FP32
    
    Returns:
        Model prepared for QAT
    """
    torch.backends.quantized.engine = backend
    model_copy = copy.deepcopy(model).cpu()
    model_copy.train()

    qconfig_mapping = torch.ao.quantization.get_default_qat_qconfig_mapping(
        "x86" if backend == "fbgemm" else backend
    )
    qat_qconfig = torch.ao.quantization.QConfig(
        activation=torch.ao.quantization.FakeQuantize.with_args(
            observer=torch.ao.quantization.MovingAverageMinMaxObserver,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            reduce_range=(backend == "fbgemm"),
        ),
        weight=torch.ao.quantization.FakeQuantize.with_args(
            observer=torch.ao.quantization.MovingAveragePerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,
            reduce_range=False,
        ),
    )
    qconfig_mapping = qconfig_mapping.set_global(qat_qconfig)

    # Restore FixedQParamsFakeQuantize on Hardsigmoid / Sigmoid ops
    ref_mapping = torch.ao.quantization.get_default_qat_qconfig_mapping(backend)
    for obj_type, qcfg in ref_mapping.object_type_qconfigs.items():
        if qcfg is not None and "FixedQParams" in str(qcfg):
            qconfig_mapping = qconfig_mapping.set_object_type(obj_type, qcfg)

    if hasattr(model_copy, "model") and hasattr(model_copy.model, "features"):
        for k in range(min(skip_early_layers, len(model_copy.model.features))):
            qconfig_mapping = qconfig_mapping.set_module_name(f"model.features.{k}", None)

    prepared_qat_model = quantize_fx.prepare_qat_fx(
        model_copy, qconfig_mapping, tuple(t.cpu() for t in example_inputs)
    )
    return prepared_qat_model


def _convert_qat_model_to_quantized(model: nn.Module) -> nn.Module:
    """Convert a QAT-prepared FX model to a fully quantized model for CPU inference.
    
    Args:
        model: QAT-trained model
        
    Returns:
        Fully quantized model
    """
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.eval()
    if hasattr(model_cpu, "graph") and hasattr(model_cpu, "_modules"):
        return quantize_fx.convert_fx(model_cpu)
    return torch.ao.quantization.convert(model_cpu, inplace=False)


def train_model_qat(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    training_config: Dict[str, Any],
    checkpoint_path: str,
    backend: str = "fbgemm",
) -> Tuple[nn.Module, Dict[str, Any], float, int]:
    """Train a model using quantization-aware training.
    
    This function implements the complete QAT workflow, including:
    1. Initial training before QAT
    2. QAT activation and fine-tuning
    3. Observer disabling and batch norm freezing
    4. Final conversion to a fully quantized model
    
    Args:
        model: PyTorch model (should support fuse_model method)
        train_loader: Training data loader
        test_loader: Test data loader
        training_config: Dictionary containing training configuration
        checkpoint_path: Path to save the best QAT model
        backend: Quantization backend ("fbgemm" for x86, "qnnpack" for ARM)
        
    Returns:
        Tuple of (quantized_model, training_stats, best_accuracy, best_epoch)
    """
    # Step 1: Define training variables
    
    # Extract training configuration
    num_epochs = training_config.get('num_epochs', 100)
    criterion = training_config.get('criterion')
    optimizer = training_config.get('optimizer')
    scheduler = training_config.get('scheduler')
    patience = training_config.get('patience', 10)
    device = training_config.get('device', 
                                torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    grad_clip_norm = training_config.get('grad_clip_norm', None)
    freeze_bn_epochs = training_config.get('freeze_bn_epochs', 0)  # Default: don't freeze BN
    qat_start_epoch = training_config.get('qat_start_epoch', 0)  # When to start QAT
    
    print(f"Training with quantization-aware training for {num_epochs} epochs")
    print(f"QAT start epoch: {qat_start_epoch}, Finetune BN stats epochs: {freeze_bn_epochs}")
    print(f"QAT will be activated after epoch {qat_start_epoch}")
        
    # Training statistics
    best_accuracy = 0.0
    best_epoch = 0
    best_qat_model = None
    sample_inputs = (next(iter(train_loader))[0][:1].cpu(),)
    training_stats = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
        "epoch_time": [],
        "lr": []
    }
    
    # Early stopping variable
    early_stop_counter = 0   
    
    # Step 2: Train the model with QAT
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        # Make sure model is in train mode
        model.train()
        
        # Prepare model for QAT at the start of QAT epoch
        if epoch == qat_start_epoch:
            print(f"Preparing model for QAT at epoch {epoch + 1} with backend='{backend}'...")
            lr = optimizer.param_groups[0]['lr']
            wd = optimizer.param_groups[0].get('weight_decay', 1e-4)
            model = _prepare_qat_model(model, backend=backend, example_inputs=sample_inputs).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        # Train for one epoch
        train_loss, train_accuracy = train_single_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip_norm=grad_clip_norm, epoch=epoch, num_epochs=num_epochs,
        )
        
        # Disable observers and freeze BN stats in the final freeze_bn_epochs
        if freeze_bn_epochs > 0 and epoch >= max(qat_start_epoch, num_epochs - freeze_bn_epochs):
            model.apply(torch.ao.quantization.disable_observer)
            model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)

        # Evaluate on test set
        if epoch >= qat_start_epoch:
            # IMPORTANT! Move model to CPU for inference
            quantized_model = _convert_qat_model_to_quantized(model)
            
            # Evaluate quantized model
            test_loss, test_accuracy = validate_single_epoch(
                quantized_model, test_loader, criterion, torch.device("cpu"), epoch, num_epochs
            )
        else:
            # Evaluate fp32 model
            test_loss, test_accuracy = validate_single_epoch(
                model, test_loader, criterion, device, epoch, num_epochs
            )
        
        # Update learning rate scheduler
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(test_loss)
            else:
                scheduler.step()
        
        # Record epoch time
        epoch_time = time.time() - epoch_start_time
        
        # Print statistics
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%, "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.2f}%, "
              f"LR: {lr:.6f}, Time: {epoch_time:.2f}s")
        
        # Save best model
        if test_accuracy > best_accuracy and epoch >= qat_start_epoch:
            print(f"New best quantized model! Saving... ({test_accuracy:.2f}%)")
            best_accuracy = test_accuracy
            best_epoch = epoch + 1
            best_qat_model = copy.deepcopy(model).cpu()
            parent = os.path.dirname(checkpoint_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            torch.save(best_qat_model.state_dict(), checkpoint_path)
            early_stop_counter = 0  # Reset early stopping counter
        else:
            early_stop_counter += 1
        
        # Early stopping condition
        if early_stop_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}. No improvement for {patience} epochs.")
            break
        
        # Record statistics
        training_stats["epoch"].append(epoch + 1)
        training_stats["train_loss"].append(train_loss)
        training_stats["train_accuracy"].append(train_accuracy)
        training_stats["test_loss"].append(test_loss)
        training_stats["test_accuracy"].append(test_accuracy)
        training_stats["epoch_time"].append(epoch_time)
        training_stats["lr"].append(lr)
    
    print(f"Training completed. Best accuracy: {best_accuracy:.2f}%")
    print(f"Best QAT model saved as '{checkpoint_path}' at epoch {best_epoch}")
    
    # Step 3: Convert the best QAT model to final quantized model for inference
    print("Converting best QAT model to fully quantized model...")
    target_qat_model = best_qat_model if best_qat_model is not None else model.cpu()
    quantized_model = _convert_qat_model_to_quantized(target_qat_model)
    
    return quantized_model, training_stats, best_accuracy, best_epoch