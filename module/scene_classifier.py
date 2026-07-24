# module/scene_classifier.py
from typing import Dict, List, Optional, Tuple, Literal
from transformers import CLIPProcessor, CLIPModel
import torch
import numpy as np
import cv2


class SceneClassifier:
    def __init__( self, threshold: float = 0.3, frame_diff_threshold: float = 0.05, shot_threshold: float = 0.3, ema_alpha: float = 0.4, cache_ttl: int = 5 ):
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.threshold = threshold
        self.frame_diff_threshold = frame_diff_threshold
        self.shot_threshold = shot_threshold
        self.ema_alpha = ema_alpha
        self.cache_ttl = cache_ttl
        
        # Cache state
        self._cache = { "last_frame_hash": None, "last_scores": None, "frames_since_change": 0, "is_new_shot": False }
        self._ema_scores: Optional[Dict[str, Dict[str, float]]] = None

        self.class_label: Dict[str, Dict] = {
            # 1. Môi trường
            "environment": {
                "mode": "single",
                "labels": [
                    "an indoor newsroom or broadcast tv studio with a news anchor desk and led background screen",
                    "an actual outdoor location, natural daylight, open air, public street or real outdoor environment"
                ]
            },
            
            # 2. Bố cục & Chủ thể chính (Làm ngắn prompt Object để tăng điểm Cosine Similarity)
            "composition": {
                "mode": "single",
                "labels": [
                    "a close-up shot focused on objects, machinery, equipment, signs, products or documents without main people",
                    "a shot of landscape, building, architecture or outdoor environment without main people",
                    "a shot of a single main speaker or presenter talking to camera",
                    "a shot of a main speaker in front of a newsroom display screen",
                    "a shot of two main people interviewing or talking together",
                    "a scene with a group of people, crowd or audience",
                    "an abstract, blurry or unrecognizable frame"
                ]
            },

            # 3. Góc quay (Phục vụ bắt Unknown)
            "shot_type": {
                "mode": "single",
                "labels": [
                    "a standard medium shot, waist-up or full body view of people",
                    "an extreme close-up shot focused only on body parts like eyes or hands",
                    "an extreme long shot where people are tiny or barely visible"
                ]
            }
        }
        self.text_embeddings = {}
        self._precompute_embeddings()
    
    def _precompute_embeddings(self):
        """Pre-compute text embeddings cho từng group để tăng tốc độ inference"""
        self.model.eval()
        with torch.no_grad():
            for group, config in self.class_label.items():
                prompts = config["labels"]
                inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
                text_output = self.model.get_text_features(**inputs)
                
                # Xử lý tương thích các phiên bản transformers khác nhau
                if hasattr(text_output, 'pooler_output'):
                    text_features = text_output.pooler_output
                elif hasattr(text_output, 'last_hidden_state'):
                    text_features = text_output.last_hidden_state[:, 0, :]
                else:
                    text_features = text_output
                
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                self.text_embeddings[group] = text_features
    
    def _compute_frame_hash(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 64))
        hist = cv2.calcHist([small], [0], None, [64], [0, 256])
        return cv2.normalize(hist, hist).flatten()
    
    def _compute_frame_diff(self, frame: np.ndarray) -> Tuple[float, bool]:
        current_hash = self._compute_frame_hash(frame)
        
        if self._cache["last_frame_hash"] is None:
            self._cache["last_frame_hash"] = current_hash
            return 1.0, True
        
        diff = np.sum(np.abs(current_hash - self._cache["last_frame_hash"]))
        diff_score = float(diff / 2.0)
        self._cache["last_frame_hash"] = current_hash
        is_new_shot = diff_score > self.shot_threshold
        
        return diff_score, is_new_shot
    
    def _apply_ema(self, new_scores: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        if self._ema_scores is None:
            self._ema_scores = new_scores
            return new_scores
        
        smoothed = {}
        for group, group_scores in new_scores.items():
            config = self.class_label.get(group, {})
            mode = config.get("mode", "multi")
            
            if mode == "single":
                old_scores = self._ema_scores.get(group, {})
                
                # Khởi tạo giá trị trễ nhãn
                # stickiness_factor: 1.0 (mặc định cũ) -> 1.5 (lỳ hơn) -> 2.0 (cực kỳ lỳ)
                # Tăng giá trị này sẽ làm model khó đổi nhãn
                stickiness_factor = 2.0 

                smoothed[group] = {}
                for prompt, new_score in group_scores.items():
                    old_score = old_scores.get(prompt, 0)
                    
                    # Áp dụng cơ chế trễ (Hysteresis): 
                    # Nhãn cũ phải có điểm số cực cao mới được giữ lại
                    # HOẶC nhãn mới phải có điểm số vượt trội (gấp nhiều lần) nhãn cũ mới được đổi.
                    # Công thức này có nghĩa: nhãn mới * stickiness > nhãn cũ thì mới update mạnh
                    weighted_update = self.ema_alpha * (new_score * stickiness_factor)
                    retained_memory = (1 - self.ema_alpha) * old_score
                    
                    smoothed_score = weighted_update + retained_memory
                    smoothed[group][prompt] = smoothed_score
                    
                # Chuẩn hóa lại sau khi áp dụng trễ
                total = sum(smoothed[group].values())
                for prompt in smoothed[group]:
                    smoothed[group][prompt] /= (total + 1e-9)
            else:
                # Multi-label: smooth bình thường
                smoothed[group] = {}
                for prompt, new_score in group_scores.items():
                    old_score = self._ema_scores[group].get(prompt, new_score)
                    smoothed_score = (self.ema_alpha * new_score) + ((1 - self.ema_alpha) * old_score)
                    smoothed[group][prompt] = smoothed_score

        self._ema_scores = smoothed
        return smoothed
    
    def _compute_raw_scores(self, frame: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Compute CLIP scores với HYBRID activation (Softmax cho single, Sigmoid cho multi)"""
        inputs = self.processor(images=frame, return_tensors="pt")
        image_output = self.model.get_image_features(**inputs)
        
        if hasattr(image_output, 'pooler_output'):
            image_features = image_output.pooler_output
        elif hasattr(image_output, 'last_hidden_state'):
            image_features = image_output.last_hidden_state[:, 0, :]
        else:
            image_features = image_output
        
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        results = {}
        with torch.no_grad():
            for group, text_features in self.text_embeddings.items():
                config = self.class_label[group]
                mode = config["mode"]
                prompts = config["labels"]
                
                similarity = (image_features @ text_features.T).squeeze(0)
                
                if mode == "single":
                    probs = torch.softmax(similarity, dim=0).cpu().numpy()
                else:
                    probs = torch.sigmoid(similarity * 2.0).cpu().numpy()
                
                results[group] = { prompt: float(prob) for prompt, prob in zip(prompts, probs) }
        
        return results
    # module/scene_classifier.py

    def classify(self, frame: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Classify frame hiện tại và áp dụng temporal smoothing"""
        raw_scores = self._compute_raw_scores(frame)
        return self._apply_ema(raw_scores)

    def reset(self):
        """
        ⚠️ QUAN TRỌNG: Gọi hàm này khi bắt đầu một scene_id MỚI (dựa trên JSON).
        Giúp xóa trạng thái EMA cũ, tránh việc nhãn của cảnh trước "vương" sang cảnh sau.
        """
        self._ema_scores = None
    
    def get_tags(self, frame: np.ndarray) -> Dict[str, List[str]]:
        """Get tags: single-label trả về [winner], multi-label trả về list > threshold"""
        scores = self.classify(frame)
        tags = {}
        
        for group, group_scores in scores.items():
            config = self.class_label[group]
            mode = config["mode"]
            
            if mode == "single":
                winner = max(group_scores.items(), key=lambda x: x[1])
                tags[group] = [winner[0]]
                tags.setdefault("_winners", {})[group] = { "label": winner[0], "score": winner[1] }
            else:
                filtered = [prompt for prompt, score in group_scores.items() if score >= self.threshold]
                filtered.sort(key=lambda p: group_scores[p], reverse=True)
                tags[group] = filtered
        
        return tags
    def get_dominant_tags(self, frame: np.ndarray, top_k: int = 3) -> Dict[str, List[str]]:
        scores = self.classify(frame)
        
        tags = {}
        for group, group_scores in scores.items():
            if group == "_meta":
                continue
            
            config = self.class_label[group]
            mode = config["mode"]
            
            if mode == "single":
                winner = max(group_scores.items(), key=lambda x: x[1])
                tags[group] = [winner[0]]
            else:
                sorted_prompts = sorted( group_scores.items(), key=lambda x: x[1], reverse=True )[:top_k]
                tags[group] = [prompt for prompt, score in sorted_prompts]
        
        tags["_meta"] = scores.get("_meta", {})
        return tags
    
    def get_flat_tags(self, frame: np.ndarray) -> List[str]:
        tags_dict = self.get_tags(frame)
        flat_tags = []
        for group, group_tags in tags_dict.items():
            if group in ("_meta", "_winners"):
                continue
            flat_tags.extend(group_tags)
        return flat_tags
    
    def get_editorial_summary(self, frame: np.ndarray) -> str:
        """
        Summary dạng: "Indoor Scene | News Broadcast | Single Person | Medium Shot | ..."
        """
        tags = self.get_dominant_tags(frame, top_k=1)
        
        summary_parts = []
        for group in ["environment", "program_type", "composition", 
                      "shot_type", "editorial_purpose"]:
            if tags.get(group):
                # Lấy label đầu (winner cho single-label, top-1 cho multi-label)
                label = tags[group][0]
                summary_parts.append(label.title())
        
        # Scene attributes: top 2 (multi-label nên có thể có nhiều)
        if tags.get("scene_attributes"):
            attrs = tags["scene_attributes"][:2]
            summary_parts.append(" | ".join([a.title() for a in attrs]))
        
        return " | ".join(summary_parts)