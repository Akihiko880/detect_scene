import json
class ShotMetrics:
    def __init__(self, tolerance=3):
        self.tolerance = tolerance

    def load_gt(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f: data = json.load(f)
        return [cut["frame"] for cut in data["shot_cuts"]]

    def load_prediction(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f: data = json.load(f)
        shots = data["shots"]
        cuts = []
        cuts.extend(shot["end_frame"] for shot in shots[:-1])
        return cuts

    def match(self, gt_cuts, pred_cuts):
        matched_pred = set()
        matched_pairs = []
        tp = 0
        for gt in gt_cuts:
            best_idx = None
            best_error = self.tolerance + 1
            for i, pred in enumerate(pred_cuts):
                if i in matched_pred: continue
                error = abs(gt - pred)
                if error <= self.tolerance and error < best_error:
                    best_idx = i
                    best_error = error

            if best_idx is not None:
                matched_pred.add(best_idx)
                tp += 1
                matched_pairs.append({ "gt": gt, "pred": pred_cuts[best_idx], "error": abs(gt - pred_cuts[best_idx]) })
        fp = len(pred_cuts) - tp
        fn = len(gt_cuts) - tp
        return tp, fp, fn, matched_pairs

    def calculate(self, tp, fp, fn):
        precision = 0.0
        recall = 0.0
        f1 = 0.0

        if tp + fp > 0: precision = tp / (tp + fp)
        if tp + fn > 0: recall = tp / (tp + fn)
        if precision + recall > 0: f1 = 2 * precision * recall / (precision + recall)
        return { "TP": tp, "FP": fp, "FN": fn, "Precision": round(precision,4), "Recall": round(recall,4), "F1": round(f1,4), }
    def evaluate(self, gt_json, pred_json):
        gt = self.load_gt(gt_json)
        pred = self.load_prediction(pred_json)
        tp, fp, fn, matched_pairs = self.match(gt, pred)
        metrics = self.calculate(tp, fp, fn)

        metrics["Tolerance"] = self.tolerance
        metrics["Matched"] = matched_pairs
        metrics["GT Cuts"] = len(gt)
        metrics["Predicted Cuts"] = len(pred)

        return metrics