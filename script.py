import os
import sys
import argparse
import glob
import time
import platform

# Defer heavy imports and validate them with helpful messages
def suggest_env_fixes(msg, use_conda=False):
    print('\nERROR: ' + msg + '\n')
    print('Quick fixes:')
    if use_conda:
        print('  conda activate yolo-env')
        print('  conda install -c conda-forge numpy=1.24.3 openblas')
        print('  conda install -c conda-forge -c pytorch pytorch torchvision torchaudio')
        print('  pip install --upgrade ultralytics')
    else:
        print('  pip uninstall -y numpy')
        print('  pip install "numpy<2.0.0"')
        print('  pip install --force-reinstall --no-cache-dir opencv-python ultralytics torch')
    print('\nVerify run (after updating packages):')
    print('  python -c "import sys, numpy, torch; print(sys.executable, numpy.__version__, getattr(torch,\'__version__\',None))"')
    print('Make sure you are running the script in the Python interpreter matching your environment.')
    print('If you use conda, prefer conda for compiled libraries to avoid ABI issues.')
    sys.exit(1)

use_conda = bool(os.environ.get('CONDA_PREFIX') or os.environ.get('CONDA_DEFAULT_ENV'))
try:
    import numpy as np
except Exception as e:
    errstr = str(e)
    if 'libopenblas' in errstr or 'openblas' in errstr.lower():
        suggest_env_fixes('NumPy import failed due to missing OpenBLAS shared library.', use_conda)
    else:
        suggest_env_fixes('NumPy import failed: ' + errstr, use_conda)

try:
    import cv2
except Exception as e:
    suggest_env_fixes('OpenCV import failed: ' + str(e), use_conda)

try:
    from ultralytics import YOLO
except Exception as e:
    suggest_env_fixes('Ultralytics import failed (YOLO/Torch): ' + str(e), use_conda)

# Try auto-detecting defaults for your workspace configuration
default_model_candidates = [
    'Train_YOLO_Models/weights/best.pt',
    'Train_YOLO_Models/my_model.pt',
    'Train_YOLO_Models/weights/last.pt',
    'Train_YOLO_Models/train/weights/best.pt',
    'Train_YOLO_Models/train/weights/last.pt'
]
default_model = next((p for p in default_model_candidates if os.path.exists(p)), None)
default_source = 'Mechatronic project images' if os.path.isdir('Mechatronic project images') else None

# Define and parse user input arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model', help='Path to YOLO model file (example: "runs/detect/train/weights/best.pt")',
                    default=default_model)
parser.add_argument('--source', help='Image source, can be image file ("test.jpg"), \
                    image folder ("test_dir"), video file ("testvid.mp4"), or index of USB camera ("usb0")',
                    default=default_source)
parser.add_argument('--thresh', help='Minimum confidence threshold for displaying detected objects (example: "0.4")',
                    default=0.5, type=float)
parser.add_argument('--resolution', help='Resolution in WxH to display inference results at (example: "640x480"), \
                    otherwise, match source resolution',
                    default=None)
parser.add_argument('--record', help='Record results from video or webcam and save it as "demo1.avi". Must specify --resolution argument to record.',
                    action='store_true')

args = parser.parse_args()

# Parse user inputs
model_path = args.model
img_source = args.source
min_thresh = float(args.thresh) if args.thresh is not None else 0.5
user_res = args.resolution
record = args.record

# Validate defaults and required values
if model_path is None:
    print('ERROR: No model specified and no default model found in workspace.')
    print('Expected model locations (checked):')
    for p in default_model_candidates:
        print(f'  - {p}')
    sys.exit(1)

if img_source is None:
    print('ERROR: No source specified and default source folder "Mechatronic project images" not found.')
    sys.exit(1)

# Check if model file exists and is valid
if not os.path.exists(model_path):
    print(f'ERROR: Model path {model_path} is invalid or model was not found. Make sure the model filename was entered correctly.')
    sys.exit(1)

# Load the model into memory and get labemap
print(f'Loading model: {model_path}')
model = YOLO(model_path, task='detect')
labels = model.names
print(f'Labels: {labels}')

# Parse input to determine if image source is a file, folder, video, or USB camera
img_ext_list = ['.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.bmp','.BMP']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        print(f'File extension {ext} is not supported.')
        sys.exit(1)
elif isinstance(img_source, str) and img_source.startswith('usb'):
    source_type = 'usb'
    try:
        usb_idx = int(img_source[3:])
    except ValueError:
        print('USB camera argument should be of form "usb0", "usb1", ...')
        sys.exit(1)
elif isinstance(img_source, str) and img_source.startswith('picamera'):
    source_type = 'picamera'
    try:
        picam_idx = int(img_source[8:])
    except ValueError:
        picam_idx = 0
else:
    print(f'Input {img_source} is invalid. Please try again.')
    sys.exit(1)

# Parse user-specified display resolution
resize = False
if user_res:
    try:
        resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])
        resize = True
    except Exception as e:
        print('Invalid resolution format, use WxH (e.g., 640x480).')
        sys.exit(1)

# Check if recording is valid and set up recording
recorder = None
if record:
    if source_type not in ['video','usb', 'picamera']:
        print('Recording only works for video and camera sources. Please try again.')
        sys.exit(1)
    if not user_res:
        print('Please specify resolution to record video at.')
        sys.exit(1)

    # Set up recording with timestamped filename
    timestr = time.strftime('%Y%m%d-%H%M%S')
    record_name = f'demo-{timestr}.avi'
    record_fps = 30
    recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (resW,resH))
    print(f'Recording: {record_name} at {resW}x{resH} fps {record_fps}')

# Load or initialize image source
if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = []
    filelist = glob.glob(os.path.join(img_source, '*'))
    for file in sorted(filelist):
        _, file_ext = os.path.splitext(file)
        if file_ext in img_ext_list:
            imgs_list.append(file)
    if not imgs_list:
        print(f'No supported images found in folder {img_source}.')
        sys.exit(1)
elif source_type == 'video' or source_type == 'usb':

    if source_type == 'video':
        cap_arg = img_source
    elif source_type == 'usb':
        cap_arg = usb_idx
    cap = cv2.VideoCapture(cap_arg)

    # If user requested resolution, set it
    if resize:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resW)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resH)

elif source_type == 'picamera':
    # Only import picamera when needed
    from picamera2 import Picamera2
    cap = Picamera2()
    # If no user resolution specified, use a safe default
    if not resize:
        resW, resH = 640, 480
    cap.configure(cap.create_video_configuration(main={"format": 'XRGB8888', "size": (resW, resH)}))
    cap.start()

# Set bounding box colors (using the Tableu 10 color scheme)
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
              (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

# Initialize control and status variables
avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0

print('Starting inference loop. Press "q" to quit, "s" to pause, "p" to save the current frame.')

# Begin inference loop
while True:

    t_start = time.perf_counter()

    # Load frame from image source
    if source_type == 'image' or source_type == 'folder':
        if img_count >= len(imgs_list):
            print('All images have been processed. Exiting program.')
            sys.exit(0)
        img_filename = imgs_list[img_count]
        frame = cv2.imread(img_filename)
        img_count += 1
    
    elif source_type == 'video':
        ret, frame = cap.read()
        if not ret:
            print('Reached end of the video file. Exiting program.')
            break
    
    elif source_type == 'usb':
        ret, frame = cap.read()
        if (frame is None) or (not ret):
            print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    elif source_type == 'picamera':
        frame_bgra = cap.capture_array()
        frame = cv2.cvtColor(np.copy(frame_bgra), cv2.COLOR_BGRA2BGR)
        if (frame is None):
            print('Unable to read frames from the Picamera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    # Resize frame to desired display resolution
    if resize:
        frame = cv2.resize(frame,(resW,resH))

    # Run inference on frame
    results = model(frame, verbose=False)

    # Extract results
    detections = results[0].boxes if results and len(results) > 0 else []

    # Initialize variable for basic object counting example
    object_count = 0

    # Go through each detection and get bbox coords, confidence, and class
    for i in range(len(detections)):

        # Get bounding box coordinates
        # Ultralytics returns results in Tensor format, which have to be converted to a regular Python array
        xyxy_tensor = detections[i].xyxy.cpu() # Detections in Tensor format in CPU memory
        xyxy = xyxy_tensor.numpy().squeeze() # Convert tensors to Numpy array
        xmin, ymin, xmax, ymax = xyxy.astype(int) # Extract individual coordinates and convert to int

        # Get bounding box class ID and name
        classidx = int(detections[i].cls.item())
        classname = labels[classidx] if classidx in labels else str(classidx)

        # Get bounding box confidence
        conf = float(detections[i].conf.item())

        # Draw box if confidence threshold is high enough
        if conf > min_thresh:

            color = bbox_colors[classidx % 10]
            cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), color, 2)

            label = f'{classname}: {int(conf*100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1) # Get font size
            label_ymin = max(ymin, labelSize[1] + 10) # Make sure not to draw label too close to top of window
            cv2.rectangle(frame, (xmin, label_ymin-labelSize[1]-10), (xmin+labelSize[0], label_ymin+baseLine-10), color, cv2.FILLED) # Draw label box
            cv2.putText(frame, label, (xmin, label_ymin-7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1) # Draw label text

            # Basic example: count the number of objects in the image
            object_count += 1

    # Calculate and draw framerate (if using video, USB, or Picamera source)
    if source_type in ('video', 'usb', 'picamera'):
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (10,20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2) # Draw framerate
    
    # Display detection results
    cv2.putText(frame, f'Number of objects: {object_count}', (10,40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2) # Draw total number of detected objects
    cv2.imshow('YOLO detection results',frame) # Display image
    if record and recorder:
        recorder.write(frame)

    # If inferencing on individual images, wait for user keypress before moving to next image. Otherwise, wait 5ms before moving to next frame.
    if source_type in ('image','folder'):
        key = cv2.waitKey()
    else:
        key = cv2.waitKey(5) & 0xFF
    
    if key == ord('q') or key == ord('Q'): # Press 'q' to quit
        break
    elif key == ord('s') or key == ord('S'): # Press 's' to pause inference
        cv2.waitKey()
    elif key == ord('p') or key == ord('P'): # Press 'p' to save a picture of results on this frame
        fname = f'capture_{int(time.time())}.png'
        cv2.imwrite(fname,frame)
        print('Saved', fname)
    
    # Calculate FPS for this frame
    t_stop = time.perf_counter()
    frame_rate_calc = float(1/(t_stop - t_start)) if (t_stop - t_start) > 0 else 0.0

    # Append FPS result to frame_rate_buffer (for finding average FPS over multiple frames)
    if len(frame_rate_buffer) >= fps_avg_len:
        _ = frame_rate_buffer.pop(0)
    frame_rate_buffer.append(frame_rate_calc)

    # Calculate average FPS for past frames
    avg_frame_rate = float(np.mean(frame_rate_buffer))

# Clean up
print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if source_type in ('video', 'usb'):
    cap.release()
elif source_type == 'picamera':
    cap.stop()
if recorder:
    recorder.release()
cv2.destroyAllWindows()