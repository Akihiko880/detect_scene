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
        
        # =====================================================================
        # TAXONOMY + MODE (single-label vs multi-label)
        # =====================================================================
        # "single" → softmax → 1 winner duy nhất (không nhảy)
        # "multi"  → sigmoid → nhiều labels có thể cùng đúng
        self.taxonomy: Dict[str, Dict] = {
            # 🔴 SINGLE-LABEL (mutually exclusive)
            "environment": {
                "mode": "single",
                "labels": [
                    "indoor scene", "outdoor scene", "studio setting",
                    "stage performance", "sports field", "street view",
                    "nature landscape", "vehicle interior"
                ]
            },
            "composition": {
                "mode": "single",
                "labels": [
                    "single person", "two persons talking", "group of people",
                    "crowd scene", "no person visible", "object focus",
                    "landscape view", "person from behind", "side profile view"
                ]
            },
            "shot_type": {
                "mode": "single",
                "labels": [
                    "extreme close up face", "close up portrait",
                    "medium close up", "medium shot waist up",
                    "long shot full body", "wide shot environment",
                    "extreme wide shot landscape"
                ]
            },
            
            # 🟢 MULTI-LABEL (có thể cùng đúng)
            "program_type": {
                "mode": "single",
                "labels": [
                    "news broadcast", "interview session", "podcast recording",
                    "conference presentation", "lecture hall", "sports event",
                    "travel vlog", "movie scene", "advertisement",
                    "concert performance", "documentary footage", "game show",
                    "business presentation", "social media content",
                    "cooking show", "fashion show", "political debate",
                    "press conference"
                ]
            },
            "editorial_purpose": {
                "mode": "single",
                "labels": [
                    "person talking speaking", "demonstration showing",
                    "action movement", "reaction response",
                    "celebration moment", "performance stage",
                    "scenery view", "transition scene", "b-roll footage",
                    "interview question", "presentation slide"
                ]
            },
            "scene_attributes": {
                "mode": "single",
                "labels": [
                    "static camera", "moving camera", "fast motion action",
                    "low light dark", "bright lighting", "crowded space",
                    "occluded view", "back view person", "side view person",
                    "high emotion", "professional setting", "casual setting"
                ]
            }
        }
        
        # Pre-compute text embeddings
        self.text_embeddings = {}
        self._precompute_embeddings()
    
    def _precompute_embeddings(self):
        """Pre-compute text embeddings cho từng group"""
        self.model.eval()
        with torch.no_grad():
            for group, config in self.taxonomy.items():
                prompts = config["labels"]
                inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
                text_output = self.model.get_text_features(**inputs)
                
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
        """EMA smoothing - ĐẶC BIỆT cho single-label group: chỉ smooth winner"""
        if self._ema_scores is None or self._cache["is_new_shot"]:
            self._ema_scores = new_scores
            return new_scores
        
        smoothed = {}
        for group, group_scores in new_scores.items():
            config = self.taxonomy.get(group, {})
            mode = config.get("mode", "multi")
            
            if mode == "single":
                # 🔴 SINGLE-LABEL: KHÔNG smooth scores raw, chỉ giữ winner cũ nếu gần bằng
                # Lý do: softmax đã chuẩn hóa, smooth sẽ làm winner bị "dilute"
                old_scores = self._ema_scores.get(group, {})
                if old_scores:
                    old_winner = max(old_scores.items(), key=lambda x: x[1])
                    new_winner = max(group_scores.items(), key=lambda x: x[1])
                    
                    # Nếu winner cũ vẫn có score cao (> 90% của winner mới) → giữ lại
                    # Đây là cơ chế "stickiness" chống nhảy label
                    if old_scores.get(new_winner[0], 0) > new_winner[1] * 0.85:
                        # Winner mới chưa thực sự vượt trội → giữ winner cũ
                        smoothed[group] = old_scores
                        continue
                
                smoothed[group] = group_scores
            else:
                # 🟢 MULTI-LABEL: smooth bình thường
                smoothed[group] = {}
                for prompt, new_score in group_scores.items():
                    old_score = self._ema_scores[group].get(prompt, new_score)
                    smoothed_score = (
                        self.ema_alpha * new_score + 
                        (1 - self.ema_alpha) * old_score
                    )
                    smoothed[group][prompt] = smoothed_score
        
        self._ema_scores = smoothed
        return smoothed
    
    def _compute_raw_scores(self, frame: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Compute CLIP scores với HYBRID activation"""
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
                config = self.taxonomy[group]
                mode = config["mode"]
                prompts = config["labels"]
                
                similarity = (image_features @ text_features.T).squeeze(0)
                
                # 🔴 SINGLE-LABEL: softmax → 1 winner, tổng = 1.0
                if mode == "single":
                    probs = torch.softmax(similarity, dim=0).cpu().numpy()
                # 🟢 MULTI-LABEL: sigmoid → nhiều labels độc lập
                else:
                    # Scale similarity để sigmoid cho giá trị phân biệt rõ hơn
                    # CLIP logits thường trong range [-1, 1], scale lên để sigmoid nhạy hơn
                    probs = torch.sigmoid(similarity * 2.0).cpu().numpy()
                
                results[group] = { prompt: float(prob) for prompt, prob in zip(prompts, probs) }
        
        return results
    
    def classify(self, frame: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Classify với hybrid single/multi-label + temporal consistency"""
        diff_score, is_new_shot = self._compute_frame_diff(frame)
        
        frame_unchanged = diff_score < self.frame_diff_threshold
        cache_valid = ( self._cache["last_scores"] is not None and self._cache["frames_since_change"] < self.cache_ttl )
        
        if is_new_shot:
            self._cache["frames_since_change"] = 0
            self._cache["is_new_shot"] = True
            self._ema_scores = None
        elif frame_unchanged:
            self._cache["frames_since_change"] += 1
            self._cache["is_new_shot"] = False
        else:
            self._cache["frames_since_change"] = 0
            self._cache["is_new_shot"] = False
        
        if frame_unchanged and cache_valid:
            raw_scores = self._cache["last_scores"]
            cache_hit = True
        else:
            raw_scores = self._compute_raw_scores(frame)
            self._cache["last_scores"] = raw_scores
            cache_hit = False
        
        smoothed_scores = self._apply_ema(raw_scores)   
        smoothed_scores["_meta"] = { "frame_diff": float(diff_score), "is_new_shot": is_new_shot, "cache_hit": cache_hit, "frames_since_change": self._cache["frames_since_change"] }       
        return smoothed_scores
    
    def reset(self):
        self._cache = { "last_frame_hash": None, "last_scores": None, "frames_since_change": 0, "is_new_shot": False }
        self._ema_scores = None
    
    def get_tags(self, frame: np.ndarray) -> Dict[str, List[str]]:
        """
        Get tags - HYBRID behavior:
        - single-label groups: trả về [winner] (1 phần tử)
        - multi-label groups: trả về list các labels > threshold
        """
        scores = self.classify(frame)
        tags = {}
        for group, group_scores in scores.items():
            if group == "_meta":
                continue
            
            config = self.taxonomy[group]
            mode = config["mode"]
            
            if mode == "single":
                # 🔴 SINGLE-LABEL: luôn lấy top-1 (không quan tâm threshold)
                winner = max(group_scores.items(), key=lambda x: x[1])
                tags[group] = [winner[0]]
                # Lưu score của winner vào meta để debug
                tags.setdefault("_winners", {})[group] = { "label": winner[0], "score": winner[1] }
            else:
                # 🟢 MULTI-LABEL: filter bằng threshold
                filtered = [
                    prompt for prompt, score in group_scores.items()
                    if score >= self.threshold
                ]
                # Sắp xếp theo score giảm dần
                filtered.sort(key=lambda p: group_scores[p], reverse=True)
                tags[group] = filtered
        
        tags["_meta"] = scores.get("_meta", {})
        return tags
    
    def get_dominant_tags(self, frame: np.ndarray, top_k: int = 3) -> Dict[str, List[str]]:
        scores = self.classify(frame)
        
        tags = {}
        for group, group_scores in scores.items():
            if group == "_meta":
                continue
            
            config = self.taxonomy[group]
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