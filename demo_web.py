import os
import uuid
import time
import cv2
import torch
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image

# Initialize Flask
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Configurations
UPLOAD_FOLDER = os.path.join('static', 'uploads')
RESULT_FOLDER = os.path.join('static', 'results')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Cache for loaded models
LOADED_MODELS = {}

# Class names for AI-TOD / Helmet dataset
CLASS_NAMES = ['Motorcyclist', 'Helmet', 'No-Helmet', 'Strap-OK', 'Strap-Viol']
CLASS_COLORS = [
    (128, 0, 128),  # Motorcyclist: Purple
    (0, 255, 0),    # Helmet: Green
    (0, 0, 255),    # No-Helmet: Red
    (255, 0, 0),    # Strap-OK: Blue
    (0, 255, 255)   # Strap-Viol: Yellow
]

def load_mmdet_model(model_type, checkpoint_path):
    """Loads and caches the MMDetection model."""
    model_key = f"{model_type}_{checkpoint_path}"
    if model_key in LOADED_MODELS:
        return LOADED_MODELS[model_key], None
        
    try:
        from mmdet.apis import init_detector
        # Map model type to config file
        if model_type == 'cgcaf':
            config_file = 'configs/SPAR-Det/SPAR_Det_aitod_cgcaf.py'
        else:
            config_file = 'configs/SPAR-Det/SPAR_Det_aitod.py'
            
        if not os.path.exists(config_file):
            return None, f"Config file not found: {config_file}"
            
        if not os.path.exists(checkpoint_path):
            return None, f"Checkpoint not found: {checkpoint_path}"
            
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print(f"Loading MMDetection model on {device}...")
        model = init_detector(config_file, checkpoint_path, device=device)
        LOADED_MODELS[model_key] = model
        return model, None
    except Exception as e:
        return None, str(e)

def run_mock_detection(img_path, threshold):
    """Generates realistic mock predictions for helmet compliance."""
    img = cv2.imread(img_path)
    h, w, _ = img.shape
    
    # We will simulate detecting 2-4 motorcyclists with helmets and strap status
    np.random.seed(int(time.time()) % 1000)
    num_objects = np.random.randint(3, 7)
    
    bboxes = []
    labels = []
    scores = []
    
    # Generate some bounding boxes
    for _ in range(num_objects):
        # We place boxes towards the center of the image
        box_w = np.random.randint(40, 120)
        box_h = np.random.randint(50, 150)
        x1 = np.random.randint(10, max(20, w - box_w - 10))
        y1 = np.random.randint(10, max(20, h - box_h - 10))
        x2, y2 = x1 + box_w, y1 + box_h
        
        # Determine class: Motorcyclist, Helmet, No-Helmet, Strap-OK, Strap-Viol
        label_idx = np.random.choice([0, 1, 2, 3, 4], p=[0.2, 0.3, 0.15, 0.2, 0.15])
        score = np.random.uniform(0.5, 0.98)
        
        if score >= threshold:
            bboxes.append([x1, y1, x2, y2])
            labels.append(label_idx)
            scores.append(score)
            
            # If it's a helmet, we might also add a strap nearby
            if label_idx == 1 and np.random.rand() > 0.3:
                # Add strap ok or strap violation under the helmet
                strap_label = np.random.choice([3, 4])
                strap_w = int(box_w * 0.6)
                strap_h = int(box_h * 0.3)
                sx1 = x1 + int(box_w * 0.2)
                sy1 = y1 + int(box_h * 0.7)
                sx2 = sx1 + strap_w
                sy2 = sy1 + strap_h
                bboxes.append([sx1, sy1, sx2, sy2])
                labels.append(strap_label)
                scores.append(np.random.uniform(0.6, 0.95))

    return np.array(bboxes), np.array(labels), np.array(scores)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect():
    start_time = time.time()
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image file uploaded'}), 400
        
    file = request.files['image']
    model_type = request.form.get('model_type', 'cgcaf')  # 'cahf' or 'cgcaf'
    threshold = float(request.form.get('threshold', 0.3))
    checkpoint_path = request.form.get('checkpoint', '')
    
    if file.filename == '':
        return jsonify({'error': 'No selected image file'}), 400

    # Save uploaded image
    ext = os.path.splitext(file.filename)[1]
    filename = f"{uuid.uuid4()}{ext}"
    img_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(img_path)
    
    is_mock = True
    error_msg = None
    bboxes, labels, scores = [], [], []
    
    # Try running real inference if a checkpoint is supplied
    if checkpoint_path:
        model, err = load_mmdet_model(model_type, checkpoint_path)
        if model is not None:
            try:
                from mmdet.apis import inference_detector
                result = inference_detector(model, img_path)
                
                # Extract results
                pred_instances = result.pred_instances
                bboxes = pred_instances.bboxes.cpu().numpy()
                scores = pred_instances.scores.cpu().numpy()
                labels = pred_instances.labels.cpu().numpy()
                
                # Filter by threshold
                keep = scores >= threshold
                bboxes = bboxes[keep]
                labels = labels[keep]
                scores = scores[keep]
                
                is_mock = False
            except Exception as e:
                error_msg = f"Inference failed: {str(e)}. Falling back to demo mock mode."
        else:
            error_msg = f"Model load error: {err}. Falling back to demo mock mode."
            
    # Fallback to mock detection
    if is_mock:
        bboxes, labels, scores = run_mock_detection(img_path, threshold)
        # Sleep briefly to simulate inference time
        time.sleep(np.random.uniform(0.15, 0.3))
        
    # Draw bounding boxes on image
    img = cv2.imread(img_path)
    overlay = img.copy()
    
    class_counts = {name: 0 for name in CLASS_NAMES}
    
    for bbox, label_idx, score in zip(bboxes, labels, scores):
        x1, y1, x2, y2 = map(int, bbox)
        label_idx = int(label_idx)
        
        # Handle index safety
        if label_idx >= len(CLASS_NAMES):
            continue
            
        class_name = CLASS_NAMES[label_idx]
        class_counts[class_name] += 1
        color = CLASS_COLORS[label_idx]
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        text = f"{class_name} {score:.2f}"
        font = cv2.FONT_HERSHEY_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Ensure text stays within image boundary
        ty1 = max(y1 - text_h - 4, 0)
        ty2 = min(y1, h if 'h' in locals() else img.shape[0])
        
        cv2.rectangle(img, (x1, ty1), (x1 + text_w + 4, y1), color, -1)
        # Draw text in white or dark color for contrast
        text_color = (255, 255, 255) if color[0] < 150 or color[1] < 150 else (0, 0, 0)
        cv2.putText(img, text, (x1 + 2, y1 - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)

    # Blend original and boxed image for premium transparency effect
    cv2.addWeighted(overlay, 0.1, img, 0.9, 0, img)
    
    # Save result image
    result_filename = f"result_{filename}"
    result_path = os.path.join(RESULT_FOLDER, result_filename)
    cv2.imwrite(result_path, img)
    
    inference_time = (time.time() - start_time) * 1000  # in ms
    
    response_data = {
        'original_url': f'/static/uploads/{filename}',
        'result_url': f'/static/results/{result_filename}',
        'inference_time': f"{inference_time:.1f} ms",
        'model_used': 'Improved CGCAF' if model_type == 'cgcaf' else 'Baseline CAHF',
        'is_mock': is_mock,
        'error_msg': error_msg,
        'counts': class_counts,
        'detections': [
            {
                'class': CLASS_NAMES[int(l)],
                'score': float(s),
                'bbox': [int(b) for b in box]
            } for box, l, s in zip(bboxes, labels, scores)
        ]
    }
    
    return jsonify(response_data)

if __name__ == '__main__':
    # Add parser if needed
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    args = parser.parse_args()
    
    print(f"Starting SPAR-Det Helmet Compliance Web App on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=True)
