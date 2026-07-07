**Overview**



This manual covers the real-time monitoring components of the CSI respiration project. These modules process live UDP data streams from the Intel 5300 NIC and display respiration/heartbeat estimates in real time.



**Project Structure:**

neulog\_project/

├── captures/                  # Recorded CSI+NeuLog session files

├── ml\_dataset/                # ML training/validation/test splits

├── ml\_runs/                   # Model outputs and evaluation results

├── offline\_results/           # FarSense processing outputs

└── \*.py                       # All source files



**Key Modules**



&#x09;Core Acquisition \& Replay

&#x09;lab\_capture\_interface.py		Record CSI UDP packets + NeuLog GT to .npz files

&#x09;lab\_capture\_interface\_new.py	Fixed 300s auto-stop recording variant

&#x09;datacollect.py				Lightweight live collection with ratio preprocessing

&#x09;neulog\_serial\_py3.py			NeuLog serial communication protocol

&#x09;neulog\_reader.py			NeuLog reader with file replay support (NEULOG\_REPLAY\_FILE)



&#x09;Real-time Monitoring

&#x09;csirealtime.py				Basic real-time CSI amplitude viewer (Intel/Nexmon/Picoscenes)

&#x09;realtime\_vital\_\*.py			Breathing/heartbeat monitors with CSI ratio processing

&#x09;dual\_compare\_\*.py			Dual-panel CSI + NeuLog comparison

&#x09;newidea.py / newidea111.py	FarSense-style real-time respiration extraction

&#x09;realtime\_waveform\_monitor.py	Interactive GUI with waveform + gauge visualization

&#x09;

&#x09;Machine Learning Pipeline

&#x09;ml\_features.py				Feature extraction, windowing, dataset building

&#x09;build\_dataset.py			Build BPM-regression dataset

&#x09;train\_cnn.py				Train 1D CNN for BPM regression

&#x09;train\_cnn\_lstm.py			Train CNN+LSTM for BPM regression

&#x09;tune\_cnn\_lstm.py			Hyperparameter tuning for CNN+LSTM

&#x09;finalize\_\*.py				Final training on train+val

&#x09;waveform\_features.py		Waveform-supervision feature extraction

&#x09;build\_waveform\_dataset.py	Build waveform regression dataset

&#x09;train\_waveform\_cnn\_lstm.py	Train CNN+LSTM for waveform reconstruction

&#x09;evaluate\_\*.py				Model evaluation scripts



**Quick Start**



&#x09;1. Record a session

&#x09;# Record with NeuLog (runs until Ctrl+C)

&#x09;python lab\_capture\_interface.py record --output captures/session\_001.npz



&#x09;# Record fixed 300 seconds

&#x09;python lab\_capture\_interface\_new.py record --output captures/session\_001.npz



&#x09;2. Replay captured data

&#x09;# Replay CSI packets to local UDP port 10010

&#x09;python lab\_capture\_interface.py replay --input captures/session\_001.npz



&#x09;# Replay NeuLog GT (in another terminal, or same after setting env)

&#x09;$env:NEULOG\_REPLAY\_FILE="captures/session\_001.npz"

&#x09;python realtime\_vital\_dual.py



&#x09;3. Run real-time monitoring

&#x09;# Basic CSI viewer

&#x09;python csirealtime.py



&#x09;# FarSense-style respiration monitor (expects UDP on port 10010)

&#x09;python newidea.py



&#x09;# Full dual-panel with CSI + NeuLog comparison

&#x09;python realtime\_vital\_dual.py



&#x09;# Interactive GUI with gauge meters

&#x09;python realtime\_waveform\_monitor.py



&#x09;4. Offline analysis

&#x09;# Run FarSense on a capture

&#x09;python farsense\_capture\_breath.py



&#x09;# Visualize raw CSI

&#x09;python rawcsireader.py --input captures/session\_001.npz --show



&#x09;# Plot CSI ratio on best subcarrier

&#x09;python rawcsiratio.py --input captures/session\_001.npz --show



&#x09;5. Train ML models

&#x09;# Build dataset

&#x09;python build\_dataset.py



&#x09;# Train CNN

&#x09;python train\_cnn.py



&#x09;# Train CNN+LSTM

&#x09;python train\_cnn\_lstm.py



&#x09;# Train waveform CNN+LSTM

&#x09;python train\_waveform\_cnn\_lstm.py



**Configuration**

&#x09;UDP Ports

&#x09;CSI UDP receiver: default port 10010



&#x09;NeuLog serial: default COM7



&#x09;NeuLog Sensor IDs (adjust if different)

&#x09;RESP\_TYPE = 36   # Respiration sensor type

&#x09;RESP\_ID = 1      # Respiration sensor ID

&#x09;PULSE\_TYPE = 8   # Pulse sensor type

&#x09;PULSE\_ID = 2     # Pulse sensor ID



**Dependencies**



&#x09;csiread          # Intel CSI parsing

&#x09;matplotlib       # Plotting

&#x09;numpy

&#x09;scipy

&#x09;torch            # For ML models

&#x09;pyserial         # NeuLog serial communication



**Outputs**



&#x09;Directory	Contents

&#x09;captures/	.npz files with raw CSI payloads + NeuLog GT

&#x09;ml\_dataset/	Train/val/test .npz splits

&#x09;ml\_runs/	Model checkpoints, predictions, metrics, figures

&#x09;offline\_results/	FarSense processing outputs

&#x09;capture\_visualizations/	PNG figures from rawcsireader/rawcsiratio



























