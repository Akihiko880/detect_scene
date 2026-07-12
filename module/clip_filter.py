# module/clip_filter.py
import json
from typing import List, Dict


class ClipFilter:
    """
    Lọc videos dựa trên việc có clips hay không
    """
    
    @staticmethod
    def filter_videos(config_file: str, orientation: str, clips_only: bool = False) -> List[Dict]:
        """
        Lọc videos theo điều kiện clips
        
        Args:
            config_file: Đường dẫn file JSON config
            orientation: "horizontal" hoặc "vertical"
            clips_only: 
                - True: Chỉ lấy videos CÓ clips
                - False: Chỉ lấy videos KHÔNG CÓ clips
        
        Returns:
            Danh sách videos đã lọc
        """
        with open(config_file, "r", encoding="utf-8") as f: config = json.load(f)
        
        filtered_videos = []
        
        for video in config["videos"]:
            if video["orientation"] != orientation:
                continue
            
            has_clips = "clips" in video and len(video.get("clips", [])) > 0
            
            # Lọc theo điều kiện
            if clips_only and has_clips:
                filtered_videos.append(video)
            elif not clips_only and not has_clips:
                filtered_videos.append(video)
        
        return filtered_videos
    
    @staticmethod
    def get_clips_info(video_config: Dict, fps: float, total_frames: int) -> List[Dict]:
        """
        Chuyển đổi clips info từ JSON sang format xử lý
        
        Args:
            video_config: Config của video từ JSON
            fps: FPS của video
            total_frames: Tổng số frame
        
        Returns:
            Danh sách clips với frame numbers
        """
        clips_info = []
        
        if "clips" in video_config and len(video_config["clips"]) > 0:
            for clip in video_config["clips"]:
                clips_info.append({ "id": clip["id"], "start_frame": int(clip["start"] * fps), "end_frame": int(clip["end"] * fps), "start_time": clip["start"], "end_time": clip["end"] })
        else:
            # Video không có clips → xử lý toàn bộ
            clips_info = [{ "id": "full_video", "start_frame": 0, "end_frame": total_frames, "start_time": 0.0, "end_time": total_frames / fps }]
        return clips_info