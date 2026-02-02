# Qwen-TTS Real-Time Streaming

A robust client-server architecture to stream high-quality AI voice cloning from a Google Colab GPU to a local computer in real-time.

## Features
* **Real-Time Streaming:** Heard sentence-by-sentence as it generates.
* **Robust Networking:** Threaded client handles SSL drops and variable latency.
* **Smart Chunking:** Server logic prevents slurring and robotic artifacts.
* **Free GPU:** Runs entirely on Google Colab (T4 compatible).

## Usage

### Step 1: Start the Server (Google Colab)
1.  Open `server_colab.ipynb` in Google Colab.
2.  Upload your dataset folder (e.g., `jocko_willink_dataset`) to the Colab files.
3.  Paste your **Ngrok Authtoken** in the config section.
4.  Run the cell.
5.  Copy the **Client URL** printed at the bottom (e.g., `https://xyz.ngrok-free.app`).

### Step 2: Run the Client (Local)
1.  Install requirements:
    ```bash
    pip install -r requirements.txt
    ```
2.  Open `client.py` and paste the URL into `BASE_URL`.
3.  Run the client:
    ```bash
    python client.py
    ```
4.  Hear the voice stream!