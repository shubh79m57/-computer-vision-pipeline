"""Inference Engine for Computer Vision Models"""
import torch
import numpy as np
from typing import Union, List, Dict, Optional
from pathlib import Path
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InferenceEngine:
    """General inference engine for computer vision models."""
    
    def __init__(
        self,
        model,
        device: str = 'cuda',
        batch_size: int = 32,
        warmup_iterations: int = 3
    ):
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size
        
        # Warmup
        logger.info("Warming up model...")
        self._warmup(warmup_iterations)
        logger.info("Model ready for inference")
    
    def _warmup(self, iterations: int):
        """Warmup model with dummy inputs."""
        dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
        
        with torch.no_grad():
            for _ in range(iterations):
                _ = self.model(dummy_input)
    
    def infer(
        self,
        inputs: Union[torch.Tensor, np.ndarray],
        return_time: bool = False
    ) -> Union[torch.Tensor, tuple]:
        """
        Run inference on inputs.
        
        Args:
            inputs: Input tensor or numpy array
            return_time: Whether to return inference time
            
        Returns:
            Model outputs (and inference time if requested)
        """
        # Convert to tensor if needed
        if isinstance(inputs, np.ndarray):
            inputs = torch.from_numpy(inputs)
        
        inputs = inputs.to(self.device)
        
        # Time inference
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model(inputs)
        
        inference_time = time.time() - start_time
        
        if return_time:
            return outputs, inference_time
        return outputs
    
    def infer_batch(
        self,
        inputs_list: List[Union[torch.Tensor, np.ndarray]],
        return_times: bool = False
    ) -> Union[List[torch.Tensor], tuple]:
        """
        Run batch inference on multiple inputs.
        
        Args:
            inputs_list: List of input tensors or arrays
            return_times: Whether to return inference times
            
        Returns:
            List of outputs (and times if requested)
        """
        outputs = []
        times = []
        
        for i in range(0, len(inputs_list), self.batch_size):
            batch = inputs_list[i:i + self.batch_size]
            
            # Stack batch
            if isinstance(batch[0], np.ndarray):
                batch_tensor = torch.from_numpy(np.stack(batch))
            else:
                batch_tensor = torch.stack(batch)
            
            # Infer
            batch_outputs, batch_time = self.infer(batch_tensor, return_time=True)
            
            outputs.append(batch_outputs)
            times.append(batch_time)
        
        # Concatenate all outputs
        all_outputs = torch.cat(outputs, dim=0)
        
        if return_times:
            return all_outputs, times
        return all_outputs
    
    def benchmark(
        self,
        input_shape: tuple,
        num_iterations: int = 100,
        warmup: int = 10
    ) -> Dict[str, float]:
        """
        Benchmark model performance.
        
        Args:
            input_shape: Shape of input tensor
            num_iterations: Number of benchmark iterations
            warmup: Number of warmup iterations
            
        Returns:
            Dictionary with performance metrics
        """
        logger.info(f"Benchmarking model with input shape {input_shape}...")
        
        dummy_input = torch.randn(input_shape).to(self.device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(dummy_input)
        
        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start = time.time()
                _ = self.model(dummy_input)
                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                times.append(time.time() - start)
        
        times = np.array(times)
        
        return {
            'mean_ms': float(np.mean(times) * 1000),
            'std_ms': float(np.std(times) * 1000),
            'min_ms': float(np.min(times) * 1000),
            'max_ms': float(np.max(times) * 1000),
            'median_ms': float(np.median(times) * 1000),
            'throughput_fps': float(1.0 / np.mean(times))
        }


class BatchInference:
    """Efficient batch inference with automatic batching."""
    
    def __init__(
        self,
        model,
        batch_size: int = 32,
        device: str = 'cuda'
    ):
        self.model = model
        self.batch_size = batch_size
        self.device = device
        self.queue = []
    
    def add(self, input_data):
        """Add data to inference queue."""
        self.queue.append(input_data)
    
    def process_queue(self) -> List:
        """Process all queued data."""
        if not self.queue:
            return []
        
        results = []
        
        for i in range(0, len(self.queue), self.batch_size):
            batch = self.queue[i:i + self.batch_size]
            
            # Process batch
            batch_results = self._process_batch(batch)
            results.extend(batch_results)
        
        # Clear queue
        self.queue = []
        
        return results
    
    def _process_batch(self, batch: List):
        """Process a single batch."""
        # This is model-specific and should be overridden
        raise NotImplementedError("Subclasses must implement _process_batch")
