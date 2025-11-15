"""Video Processing Utilities"""
import cv2
import numpy as np
from typing import Generator, Optional, Callable
from pathlib import Path


class VideoProcessor:
    """Video processing pipeline."""
    
    def __init__(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        fps: Optional[float] = None
    ):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Output writer
        self.output_path = output_path
        self.fps = fps or self.original_fps
        self.writer = None
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                output_path,
                fourcc,
                self.fps,
                (self.frame_width, self.frame_height)
            )
    
    def __iter__(self) -> Generator[np.ndarray, None, None]:
        """Iterate over video frames."""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame
    
    def process_video(
        self,
        process_fn: Callable[[np.ndarray], np.ndarray],
        save: bool = True,
        display: bool = False
    ) -> int:
        """
        Process entire video with a processing function.
        
        Args:
            process_fn: Function to process each frame
            save: Whether to save processed video
            display: Whether to display video
            
        Returns:
            Number of processed frames
        """
        frame_count = 0
        
        for frame in self:
            # Process frame
            processed_frame = process_fn(frame)
            
            # Save
            if save and self.writer:
                self.writer.write(processed_frame)
            
            # Display
            if display:
                cv2.imshow('Processed Video', processed_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
        
        return frame_count
    
    def extract_frames(
        self,
        output_dir: str,
        sample_rate: int = 1,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ) -> int:
        """
        Extract frames from video.
        
        Args:
            output_dir: Directory to save frames
            sample_rate: Extract every Nth frame
            start_frame: Starting frame index
            end_frame: Ending frame index (None = all frames)
            
        Returns:
            Number of extracted frames
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        end_frame = end_frame or self.total_frames
        frame_count = 0
        extracted_count = 0
        
        for frame in self:
            if frame_count < start_frame:
                frame_count += 1
                continue
            
            if frame_count >= end_frame:
                break
            
            if frame_count % sample_rate == 0:
                output_path = output_dir / f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(str(output_path), frame)
                extracted_count += 1
            
            frame_count += 1
        
        return extracted_count
    
    def get_frame_at(self, frame_idx: int) -> Optional[np.ndarray]:
        """Get specific frame by index."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def release(self):
        """Release video resources."""
        self.cap.release()
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


class VideoAnalyzer:
    """Analyze video content."""
    
    @staticmethod
    def compute_scene_changes(
        video_path: str,
        threshold: float = 30.0
    ) -> list:
        """
        Detect scene changes in video.
        
        Args:
            video_path: Path to video file
            threshold: Threshold for scene change detection
            
        Returns:
            List of frame indices where scenes change
        """
        cap = cv2.VideoCapture(video_path)
        scene_changes = []
        prev_frame = None
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                # Compute difference
                diff = cv2.absdiff(prev_frame, gray)
                mean_diff = np.mean(diff)
                
                if mean_diff > threshold:
                    scene_changes.append(frame_idx)
            
            prev_frame = gray
            frame_idx += 1
        
        cap.release()
        return scene_changes
    
    @staticmethod
    def extract_keyframes(
        video_path: str,
        output_dir: str,
        num_frames: int = 10
    ) -> list:
        """
        Extract key frames from video.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save keyframes
            num_frames: Number of keyframes to extract
            
        Returns:
            List of extracted frame paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate frame indices
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        extracted_paths = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                output_path = output_dir / f"keyframe_{idx:06d}.jpg"
                cv2.imwrite(str(output_path), frame)
                extracted_paths.append(str(output_path))
        
        cap.release()
        return extracted_paths
