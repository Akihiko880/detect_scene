import cv2
import json
from pathlib import Path
from module.load_data import load_videos
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy.stats import entropy as en
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
DATA_DIR = Path("data")

def video_information(path:str):
    cap = cv2.VideoCapture(str(path))
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return {"num_frames": frame_count, "fps": fps, "width":w, "height":h}

def feature_extraction(frame, prev_frame=None):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    luminance = np.mean(gray_frame)/255
    contrast = np.std(gray_frame)/255
    hist = cv2.calcHist([gray_frame], [0], None, [256], [0, 256])
    hist = hist.ravel()
    hist /= hist.sum()

    entropy = en(hist + 1e-12, base=2)
    sharpness = cv2.Laplacian(gray_frame, cv2.CV_64F).var()
    B, G, R = cv2.split(frame)
    rg = np.abs(R.astype(np.float32) - G.astype(np.float32))
    yb = np.abs( 0.5 * (R.astype(np.float32) + G.astype(np.float32)) - B.astype(np.float32) )
    std_rg = np.std(rg)
    std_yb = np.std(yb)
    mean_rg = np.mean(rg)
    mean_yb = np.mean(yb)
    colorfulness = np.sqrt(std_rg**2 + std_yb**2) + 0.3 * np.sqrt(mean_rg**2 + mean_yb**2) 
    edges = cv2.Canny(gray_frame, 100, 200)
    edge_density = np.count_nonzero(edges) / edges.size

    if prev_frame is None: ssim_score = 1.0
    else:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        ssim_score = ssim( gray_frame, prev_gray)
    return { "luminance": float(luminance), "contrast": float(contrast), "entropy": float(entropy), "sharpness": float(sharpness), "colorfulness": float(colorfulness), "edge_density": float(edge_density), "ssim": float(ssim_score), }

def draw_hsv(ax, frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    colors = ["r", "g", "b"]
    labels = ["Hue", "Sat", "Value"]
    for i in range(3):
        bins = 180 if i == 0 else 256
        rng = [0,180] if i == 0 else [0,256]
        hist = cv2.calcHist( [hsv], [i], None, [bins], rng ).flatten()
        ax.plot(hist, color=colors[i], label=labels[i])
    ax.legend(fontsize=8)
    ax.set_title("HSV Histogram")

def draw_hls(ax, frame):
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    colors = ["r","orange","g"]
    labels = ["Hue","Lightness","Saturation"]
    for i in range(3):
        bins = 180 if i==0 else 256
        rng = [0,180] if i==0 else [0,256]
        hist = cv2.calcHist( [hls], [i], None, [bins], rng ).flatten()
        ax.plot( hist, color=colors[i], label=labels[i] )
    ax.legend(fontsize=8)
    ax.set_title("HLS Histogram")  
    
def visualize_frame( prev_frame, frame, next_frame, features, save_path ):
    fig = plt.figure(figsize=(16,9))
    gs = GridSpec( 3, 3, figure=fig, height_ratios=[3,2,2] )

    titles = [ "Frame i-1", "Frame i", "Frame i+1" ]
    imgs = [ prev_frame, frame, next_frame ]
    for i in range(3):
        ax = fig.add_subplot(gs[0,i])
        if imgs[i] is not None:
            ax.imshow( cv2.cvtColor( imgs[i], cv2.COLOR_BGR2RGB ) )
        ax.set_title(titles[i])
        ax.axis("off")
    ax1 = fig.add_subplot(gs[1,:2])
    draw_hsv(ax1, frame)
    ax2 = fig.add_subplot(gs[1,2])
    draw_hls(ax2, frame)
    ax = fig.add_subplot(gs[2,:])
    ax.axis("off")
    text = f"""
Frame ID      : {features['frame_id']}
Timestamp     : {features['timestamp']:.3f} s

Luminance     : {features['luminance']:.4f}
Contrast      : {features['contrast']:.4f}
Entropy       : {features['entropy']:.4f}
Sharpness     : {features['sharpness']:.2f}
Colorfulness  : {features['colorfulness']:.2f}
Edge Density  : {features['edge_density']:.4f}
SSIM          : {features['ssim']:.4f}
"""

    ax.text( 0.01, 0.95, text, fontsize=12, family="monospace", va="top" )
    Path(save_path).parent.mkdir( parents=True, exist_ok=True )
    plt.tight_layout()
    plt.savefig( save_path, dpi=180, bbox_inches="tight" )
    plt.close(fig)

def analyst_frames(json_file, orientation: str):
    videos= load_videos(json_file)
    videos = [ video for video in videos if video["orientation"] == orientation ]
    for video in videos:
        video_path = DATA_DIR / orientation / f'{video["id"]}.mp4'
        info = video_information(video_path)
        print(f"Video: {video['id']}")
        print(f"Frames   : {info['num_frames']}")
        print(f"FPS      : {info['fps']:.2f}")
        print(f"Size     : {info['width']}x{info['height']}")
        print("-" * 40)
        cap = cv2.VideoCapture(str(video_path))
        output_dir = Path("analysis") / video["id"]
        ret, frame = cap.read()
        prev_frame = None
        frame_id = 0
        while ret:
            ret_next, next_frame = cap.read()
            features = feature_extraction( frame, prev_frame )
            features["frame_id"] = frame_id
            features["timestamp"] = frame_id / info["fps"]
            visualize_frame( prev_frame, frame, next_frame, features, output_dir / f"frame_{frame_id:06d}.jpg" )
            prev_frame = frame.copy()
            frame = next_frame
            ret = ret_next
            frame_id += 1
        cap.release()