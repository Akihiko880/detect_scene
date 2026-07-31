# module/scene_aggregator.py
import numpy as np
from typing import List, Dict, Any, Tuple

class SceneAggregator:
    CLASSES = [
        "Class 1: 1 người - Indoor",
        "Class 1: 1 người - Outdoor",
        "Class 2: 2 người - Indoor",
        "Class 2: 2 người - Outdoor",
        "Class 3: Nhóm người - Indoor",
        "Class 3: Nhóm người - Outdoor",
        "Class 4: Vật thể / Cảnh quan",
        "Class 5: Unknown"
    ]

    def __init__(self, stability_threshold: float = 0.65):
        self.stability_threshold = stability_threshold

    def aggregate(self, frame_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not frame_results:
            return { "scene_class": "Class 5: Unknown", "confidence": 0.0, "probabilities": {}, "dominant_person_count": 0 }
        num_classes = len(self.CLASSES)
        
        # BƯỚC 1: KHỞI TẠO PRIOR P(C) - Phân phối đều ban đầu (Uniform Prior)
        prior = np.ones(num_classes) / num_classes
        total_frames = len(frame_results)

        # BƯỚC 2: BAYESIAN UPDATING LOOP (Cập nhật đệ quy qua từng frame)
        for res in frame_results:
            # Tính Likelihood vector P(Frame_t | C_k) cho tất cả các Class
            likelihoods = self._compute_frame_likelihoods(res)
            # Bayes Update Rule: Posterior ~ Likelihood * Prior
            unnormalized_posterior = likelihoods * prior
            # Chuẩn hóa về tổng = 1.0 (Normalization Step)
            sum_posterior = np.sum(unnormalized_posterior)
            if sum_posterior > 0:
                prior = unnormalized_posterior / sum_posterior
            # Prior ở vòng lặp này sẽ thành Prior cho vòng lặp frame tiếp theo (Đệ quy)
        # BƯỚC 3: KẾT QUẢ CUỐI CÙNG (Final Posterior Distribution)
        probabilities = {cls: float(prob) for cls, prob in zip(self.CLASSES, prior)}
        # Argmax
        best_class = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_class]

        # Check Stability
        if confidence < self.stability_threshold: best_class = f"Class 5: Unknown (Low Confidence: {confidence:.2f})"

        person_counts = [len(r.get("all_persons", [])) for r in frame_results]
        dominant_person_count = int(np.median(person_counts))

        return {
            "scene_class": best_class, "confidence": round(confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in probabilities.items()},
            "dominant_person_count": dominant_person_count,
            "total_frames_analyzed": total_frames
        }

    def _compute_frame_likelihoods(self, frame_res: Dict) -> np.ndarray:
        """
        Tính P(Frame_t | Class_k) dựa trên CASE đã được hạ cấp (downgraded) 
        bởi module analyze, thay vì đếm thô số lượng người.
        """
        eps = 0.01
        likelihoods = np.full(len(self.CLASSES), eps)
        
        # 1. Lấy CASE đã được quyết định (có thể đã bị hạ cấp từ 2->1, hoặc 2->0)
        case = frame_res.get("case", "unknown")
        tags = frame_res.get("editorial_tags", {})
        
        env_tags_str = str(tags.get("environment", [])).lower()
        comp_tags_str = str(tags.get("composition", [])).lower()
        
        # Xác định môi trường (mặc định là Outdoor nếu không rõ)
        env_str = "Indoor" if "indoor" in env_tags_str else "Outdoor"
        
        # 2. Xác định Target Class và Confidence Multiplier dựa trên CASE
        if case == "no_person":
            if any(x in comp_tags_str for x in ["abstract", "blurry", "unrecognizable", "black"]):
                target_cls = "Class 5: Unknown"
                conf_multiplier = 0.8
            else:
                # Đây là trường hợp người quá nhỏ (person_too_small_for_crop) 
                # hoặc thực sự không có người -> Ưu tiên Class 4
                target_cls = "Class 4: Vật thể / Cảnh quan"
                conf_multiplier = 0.9
                
        elif case == "one_person":
            target_cls = f"Class 1: 1 người - {env_str}"
            conf_multiplier = 0.9
            
        elif case in ["two_speakers", "two_persons_general"]:
            target_cls = f"Class 2: 2 người - {env_str}"
            # Tăng confidence nếu có dấu hiệu phỏng vấn/nói chuyện
            conf_multiplier = 1.2 if ("two persons talking" in comp_tags_str or "interview" in comp_tags_str) else 1.0
            
        elif case == "multiple_persons":
            target_cls = f"Class 3: Nhóm người - {env_str}"
            conf_multiplier = 0.9
            
        else:
            # Fallback an toàn nếu case bị lỗi hoặc không xác định
            p_count = len(frame_res.get("all_persons", []))
            if p_count == 0: target_cls = "Class 4: Vật thể / Cảnh quan"
            elif p_count == 1: target_cls = f"Class 1: 1 người - {env_str}"
            elif p_count == 2: target_cls = f"Class 2: 2 người - {env_str}"
            else: target_cls = f"Class 3: Nhóm người - {env_str}"
            conf_multiplier = 0.8

        # 3. Gán Likelihood
        if target_cls in self.CLASSES:
            idx = self.CLASSES.index(target_cls)
            
            # Lấy confidence score của người to nhất (nếu có) làm nền tảng
            persons = frame_res.get("all_persons", [])
            base_conf = max((p.get("score", 0.8) for p in persons), default=0.8) if persons else 0.8
            
            # Likelihood cuối cùng = Base Confidence * Multiplier (giới hạn max 1.0)
            likelihoods[idx] = min(1.0, base_conf * conf_multiplier)

        return likelihoods