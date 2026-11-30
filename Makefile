PY := .venv/bin/python
UV ?= uv

.PHONY: setup sample demo demo-moto demo-input video track app data subset train eval export clean

setup:
	$(UV) venv --python python3 .venv
	$(UV) pip install --python $(PY) --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1+cpu" "torchvision==0.29.2+cpu"
	$(UV) pip install --python $(PY) -r requirements.txt
	$(UV) pip install --python $(PY) --no-deps "roboflow==1.7.4"
	$(UV) pip install --python $(PY) --no-deps -e .

sample:
	$(PY) scripts/download_sample.py

demo: sample
	$(PY) -m vehicle_detection.cli detect --source assets/sample_traffic.jpg --save-json

demo-moto: sample
	$(PY) -m vehicle_detection.cli detect --source assets/sample_motorbike.jpg --save-json

demo-input: sample
	ffmpeg -y -loglevel error -loop 1 -framerate 20 -i assets/sample_traffic.jpg -t 6 \
		-vf "zoompan=z='min(zoom+0.0015,1.25)':d=1:s=810x1080:fps=20" \
		-c:v mpeg4 -q:v 5 -pix_fmt yuv420p assets/demo_input.mp4

video: demo-input
	$(PY) -m vehicle_detection.cli video --source assets/demo_input.mp4 \
		--save outputs/videos/demo_detected.mp4 --stride 2

track: demo-input
	$(PY) -m vehicle_detection.cli video --source assets/demo_input.mp4 \
		--save outputs/videos/demo_tracked.mp4 --track

app:
	$(PY) -m vehicle_detection.app

data:
	$(PY) -m vehicle_detection.cli download-data

subset:
	$(PY) -m vehicle_detection.cli subset

train:
	$(PY) -m vehicle_detection.cli train --data data/subset/data.yaml --epochs 5

eval:
	$(PY) -m vehicle_detection.cli eval

export:
	$(PY) -m vehicle_detection.cli export

clean:
	rm -rf outputs/* data/subset assets/sample_traffic.jpg assets/sample_motorbike.jpg assets/*.mp4
