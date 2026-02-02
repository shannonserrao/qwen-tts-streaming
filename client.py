import requests
import sounddevice as sd
import numpy as np
import urllib3
import queue
import threading
import time
import sys

# Disable SSL warnings for Ngrok
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==========================================
# 👇 PASTE THE URL FROM COLAB HERE 👇
BASE_URL = "https://your-ngrok-url.ngrok-free.app"
# ==========================================

# Configuration (Must match file paths on Server)
API_URL = f"{BASE_URL}/stream_tts"
REF_AUDIO_PATH = "/content/jocko_willink_dataset/wavs/sample_000.wav" 
REF_TEXT = "one of my guys that worked for me he would call me up..."

TEXT_TO_SAY = """
This is a demonstration of real-time voice cloning.
We are streaming high-quality audio from a Google Colab GPU directly to your local speakers.
The system uses threaded buffering to prevent network lag and ensure smooth playback.
"""

# Audio Settings
SAMPLE_RATE = 24000
DTYPE = 'float32'

# Queue for decoupled playback
audio_queue = queue.Queue()
stop_event = threading.Event()

def network_worker():
    """Fetches audio chunks in background to keep connection alive."""
    print(f"🔌 Connecting to {API_URL}...")
    try:
        response = requests.post(
            API_URL, 
            json={
                "text": TEXT_TO_SAY, 
                "ref_audio_path": REF_AUDIO_PATH,
                "ref_text": REF_TEXT
            }, 
            stream=True,
            verify=False, # Ignore SSL certs
            timeout=None  # No timeout (Wait for GPU)
        )
        
        if response.status_code != 200:
            print(f"❌ Server Error: {response.status_code}")
            stop_event.set()
            return

        print("✅ Stream connected! Downloading...")
        
        leftover_bytes = b""
        
        for chunk in response.iter_content(chunk_size=None):
            if not chunk: break
            
            # Align bytes for float32
            data_to_process = leftover_bytes + chunk
            remainder = len(data_to_process) % 4
            
            if remainder != 0:
                current_bytes = data_to_process[:-remainder]
                leftover_bytes = data_to_process[-remainder:]
            else:
                current_bytes = data_to_process
                leftover_bytes = b""
            
            if len(current_bytes) == 0: continue

            # Convert and Queue
            audio_data = np.frombuffer(current_bytes, dtype=DTYPE)
            audio_queue.put(audio_data)

        print("✅ Download complete.")
        
    except Exception as e:
        print(f"⚠️ Network Error: {e}")
    finally:
        stop_event.set()

def main():
    # 1. Start Network Thread
    t = threading.Thread(target=network_worker)
    t.start()

    # 2. Start Playback (Main Thread)
    print("🔊 Waiting for audio...")
    
    try:
        with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype=DTYPE) as stream:
            while not stop_event.is_set() or not audio_queue.empty():
                try:
                    # Wait for data (non-blockingish)
                    data = audio_queue.get(timeout=0.5)
                    stream.write(data)
                except queue.Empty:
                    continue
                    
    except KeyboardInterrupt:
        print("\n🛑 Stopping playback...")
        stop_event.set()
    except Exception as e:
        print(f"❌ Playback Error: {e}")

    t.join()
    print("Done.")

if __name__ == "__main__":
    if BASE_URL == "https://your-ngrok-url.ngrok-free.app":
        print("❌ ERROR: Please update BASE_URL in client.py with your Colab URL.")
    else:
        main()