# module/classify_scene.py

import json
from pathlib import Path
from typing import List, Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


class SceneClassifier:
    def __init__( self, model_name: str = "openai/clip-vit-base-patch32", data_dir: str = "data", device: Optional[str] = None, candidate_labels: Optional[List[str]] = None, ):
        """
        CLIP Scene Classifier

        Args:
            model_name: HuggingFace CLIP model
            data_dir: thư mục chứa video
            device: cuda/cpu
            candidate_labels: danh sách prompt cần phân loại
        """

        self.device = ( device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu") )

        self.data_dir = Path(data_dir)

        print(f"Loading CLIP model ({model_name}) on {self.device}...")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        print("CLIP loaded.\n")

        self.candidate_labels = (
            candidate_labels
            if candidate_labels is not None
            else [
                # 1 người
                "a photo of one person speaking indoors in a studio or room, close up or medium shot",
                "a photo of one person speaking outdoors in an open air environment, medium shot",

                # 2 người
                "a photo of two people interacting or talking together indoors",
                "a photo of two people interacting or talking together outdoors",

                # nhóm người
                "a wide photo of a group of multiple people gathered indoors, no single main person",
                "a wide photo of a group of multiple people gathered outdoors, no single main person",

                # object
                "a photo focusing on objects, products, slides, presentation, text info, or scenery, without clear people",

                # unknown
                "an extreme close-up of a body part or a tiny distant person, low quality or ambiguous frame",
            ]
        )

    def classify_frame(self, frame) -> Dict:
        """
        Phân loại một frame.
        """

        image = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        inputs = self.processor(
            text=self.candidate_labels,
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = (
            outputs.logits_per_image
            .softmax(dim=-1)
            .cpu()
            .numpy()[0]
        )

        best_idx = int(np.argmax(probs))

        return {
            "predicted_class": self.candidate_labels[best_idx],
            "confidence": float(probs[best_idx]),
            "probabilities": probs.tolist(),
        }

    def classify_clip(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start: float,
        end: float,
    ) -> Dict:
        """
        Phân loại một clip bằng frame giữa.
        """

        middle = (start + end) / 2.0

        frame_idx = int(middle * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ret, frame = cap.read()

        if not ret:
            raise RuntimeError(
                f"Cannot read frame at {middle:.2f}s"
            )

        return self.classify_frame(frame)

    def classify_dataset(
        self,
        json_file: str,
        orientation: str,
        save: bool = True,
    ) -> Dict:

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        results = {}

        for video in data["videos"]:

            if video.get("orientation") != orientation:
                continue

            clips = video.get("clips")

            if not clips:
                continue

            video_id = video["id"]

            video_path = (
                self.data_dir
                / orientation
                / f"{video_id}.mp4"
            )

            if not video_path.exists():
                print(f"Missing {video_path}")
                continue

            print(f"\nProcessing {video_id}")

            cap = cv2.VideoCapture(str(video_path))

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 30

            results[video_id] = []

            for clip in clips:

                try:

                    pred = self.classify_clip(
                        cap,
                        fps,
                        clip["start"],
                        clip["end"],
                    )

                    info = {
                        "clip_id": clip["id"],
                        "start": clip["start"],
                        "end": clip["end"],
                        "predicted_class": pred["predicted_class"],
                        "confidence": round(
                            pred["confidence"], 4
                        ),
                    }

                    results[video_id].append(info)

                    print(
                        f'{clip["id"]} -> '
                        f'{info["predicted_class"]} '
                        f'({info["confidence"]:.2f})'
                    )

                except Exception as e:
                    print(e)

            cap.release()

        if save:

            output_dir = Path("output")

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_file = (
                output_dir
                / f"classify_results_{orientation}.json"
            )

            with open(
                output_file,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    results,
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            print(f"\nSaved to {output_file}")

        return results


def classify(json_file: str, orientation: str):
    """
    Giống các module khác để main.py gọi.
    """

    classifier = SceneClassifier()

    return classifier.classify_dataset(
        json_file=json_file,
        orientation=orientation,
    )