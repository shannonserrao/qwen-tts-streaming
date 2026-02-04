#!/usr/bin/env python3
"""
🎧 QWEN3-TTS STREAMING CLIENT WITH METRICS
Enhanced client with TTFA, RTF, and latency tracking
"""

import websocket
import json
import numpy as np
import sounddevice as sd
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

# ==========================================
# CONFIGURATION
# ==========================================
# 👇 PASTE YOUR WEBSOCKET URL HERE
BASE_URL = "wss://immunological-irving-unpolemic.ngrok-free.dev"
WS_URL = f"{BASE_URL}/ws/tts"

# Audio settings
SAMPLE_RATE = 24000
DTYPE = "float32"

# Reference audio for voice cloning (matches server)
REF_TEXT = "one of my guys that worked for me he would call me up or pull me aside with some major problem some issue that was going on."

# Text to be "streamed" (simulating LLM generation)
FULL_TEXT = """
In the military, you separate priorities and you execute them relentlessly. 
One element keeps the line alive—quiet, constant, working in the background no matter the friction—while 
the main effort stays focused on the mission at hand. You don't let delays, chaos, or environmental stress 
break the system. You build it to endure. When latency hits, when things start to fail, you don't complain—you 
adapt, restructure, and take ownership. That's how you prevent breakdowns. That's how you keep the mission moving. 
That's how you win.
"""

# ==========================================
# METRICS DATA STRUCTURE
# ==========================================
@dataclass
class SessionMetrics:
    """Track all metrics for a streaming session."""
    session_start: float = 0.0
    first_chunk_time: Optional[float] = None  # TTFA
    text_send_start: Optional[float] = None
    text_send_complete: Optional[float] = None
    
    chunk_receive_times: List[float] = None
    chunk_playback_starts: List[float] = None
    chunk_playback_ends: List[float] = None
    chunk_sizes: List[int] = None
    
    total_samples: int = 0
    total_chunks: int = 0
    
    def __post_init__(self):
        self.chunk_receive_times = []
        self.chunk_playback_starts = []
        self.chunk_playback_ends = []
        self.chunk_sizes = []
    
    @property
    def ttfa_ms(self) -> float:
        """Time To First Audio in milliseconds."""
        if self.first_chunk_time and self.session_start:
            return (self.first_chunk_time - self.session_start) * 1000
        return 0.0
    
    @property
    def text_send_duration_ms(self) -> float:
        """Time to send all text in milliseconds."""
        if self.text_send_complete and self.text_send_start:
            return (self.text_send_complete - self.text_send_start) * 1000
        return 0.0
    
    @property
    def total_audio_duration(self) -> float:
        """Total audio duration in seconds."""
        return self.total_samples / SAMPLE_RATE if SAMPLE_RATE > 0 else 0.0
    
    @property
    def rtf(self) -> float:
        """Real-Time Factor (generation time / audio duration)."""
        if self.first_chunk_time and self.chunk_receive_times:
            total_gen_time = self.chunk_receive_times[-1] - self.session_start
            return total_gen_time / self.total_audio_duration if self.total_audio_duration > 0 else 0.0
        return 0.0
    
    def get_inter_chunk_intervals(self) -> List[float]:
        """Get time between receiving consecutive chunks in milliseconds."""
        if len(self.chunk_receive_times) < 2:
            return []
        return [(self.chunk_receive_times[i] - self.chunk_receive_times[i-1]) * 1000 
                for i in range(1, len(self.chunk_receive_times))]
    
    def get_network_delays(self) -> List[float]:
        """Get delays from receiving to starting playback in milliseconds."""
        if len(self.chunk_receive_times) != len(self.chunk_playback_starts):
            return []
        return [(self.chunk_playback_starts[i] - self.chunk_receive_times[i]) * 1000 
                for i in range(len(self.chunk_receive_times))]
    
    def get_playback_intervals(self) -> List[float]:
        """Get gaps between chunk playbacks in milliseconds."""
        if len(self.chunk_playback_starts) < 2:
            return []
        return [(self.chunk_playback_starts[i] - self.chunk_playback_ends[i-1]) * 1000 
                for i in range(1, len(self.chunk_playback_starts))]
    
    def print_summary(self):
        """Print comprehensive metrics summary."""
        print(f"\n{'='*70}")
        print(f"📊 CLIENT SESSION METRICS")
        print(f"{'='*70}")
        
        # Core metrics
        print(f"\n🎯 CORE METRICS:")
        print(f"   TTFA (Time To First Audio):  {self.ttfa_ms:>8.1f} ms")
        print(f"   RTF (Real-Time Factor):       {self.rtf:>8.2f}x")
        print(f"   Total chunks received:        {self.total_chunks:>8}")
        print(f"   Total audio duration:         {self.total_audio_duration:>8.2f}s")
        
        # Text streaming metrics
        print(f"\n📝 TEXT STREAMING:")
        print(f"   Text send duration:           {self.text_send_duration_ms:>8.1f} ms")
        
        # Inter-chunk metrics
        inter_chunk = self.get_inter_chunk_intervals()
        if inter_chunk:
            print(f"\n⏱️  INTER-CHUNK RECEIVE INTERVALS:")
            print(f"   Mean:                         {np.mean(inter_chunk):>8.1f} ms")
            print(f"   Median:                       {np.median(inter_chunk):>8.1f} ms")
            print(f"   Min:                          {np.min(inter_chunk):>8.1f} ms")
            print(f"   Max:                          {np.max(inter_chunk):>8.1f} ms")
            print(f"   Std Dev:                      {np.std(inter_chunk):>8.1f} ms")
        
        # Network/queue delays
        net_delays = self.get_network_delays()
        if net_delays:
            print(f"\n🌐 NETWORK/QUEUE DELAYS:")
            print(f"   Mean:                         {np.mean(net_delays):>8.1f} ms")
            print(f"   Median:                       {np.median(net_delays):>8.1f} ms")
            print(f"   Min:                          {np.min(net_delays):>8.1f} ms")
            print(f"   Max:                          {np.max(net_delays):>8.1f} ms")
        
        # Playback gaps
        playback_gaps = self.get_playback_intervals()
        if playback_gaps:
            print(f"\n🔊 INTER-CHUNK PLAYBACK GAPS:")
            print(f"   Mean:                         {np.mean(playback_gaps):>8.1f} ms")
            print(f"   Median:                       {np.median(playback_gaps):>8.1f} ms")
            print(f"   Min:                          {np.min(playback_gaps):>8.1f} ms")
            print(f"   Max:                          {np.max(playback_gaps):>8.1f} ms")
            
            # Highlight any significant gaps
            large_gaps = [g for g in playback_gaps if g > 50]
            if large_gaps:
                print(f"\n   ⚠️  Large gaps (>50ms):        {len(large_gaps)} occurrences")
                print(f"   ⚠️  Max gap:                    {max(large_gaps):>8.1f} ms")
        
        # Chunk size statistics
        if self.chunk_sizes:
            chunk_durations = [size / SAMPLE_RATE * 1000 for size in self.chunk_sizes]
            print(f"\n📦 CHUNK STATISTICS:")
            print(f"   Mean chunk size:              {np.mean(self.chunk_sizes):>8.0f} samples")
            print(f"   Mean chunk duration:          {np.mean(chunk_durations):>8.1f} ms")
            print(f"   Min chunk duration:           {np.min(chunk_durations):>8.1f} ms")
            print(f"   Max chunk duration:           {np.max(chunk_durations):>8.1f} ms")
        
        print(f"\n{'='*70}\n")

# ==========================================
# GLOBAL STATE
# ==========================================
audio_queue = queue.Queue()
ws_connected = threading.Event()
eos_received = threading.Event()
text_send_complete = threading.Event()
ws_instance = None
metrics = SessionMetrics()

# ==========================================
# WEBSOCKET HANDLERS
# ==========================================
def on_open(ws):
    """Called when WebSocket connection is established."""
    print("🚀 Connected to server!")
    ws_connected.set()
    
    # Initialize session metrics
    metrics.session_start = time.time()
    
    # Send configuration
    config = {
        "ref_audio_path": "/content/jocko_willink_dataset/wavs/sample_000.wav",
        "ref_text": REF_TEXT
    }
    ws.send(json.dumps(config))
    print("📋 Configuration sent")
    
    # Start streaming text
    threading.Thread(target=stream_text, args=(ws,), daemon=True).start()

def on_message(ws, message):
    """Handle incoming messages from server."""
    # Binary data = audio chunk
    if isinstance(message, bytes):
        if len(message) < 10:  # Ignore tiny keep-alive packets
            return
        
        receive_time = time.time()
        audio = np.frombuffer(message, dtype=DTYPE)
        
        # Track TTFA
        if metrics.first_chunk_time is None:
            metrics.first_chunk_time = receive_time
            print(f"\n⚡ TTFA: {metrics.ttfa_ms:.1f}ms\n")
        
        # Record metrics
        metrics.chunk_receive_times.append(receive_time)
        metrics.chunk_sizes.append(len(audio))
        metrics.total_samples += len(audio)
        metrics.total_chunks += 1
        
        audio_queue.put((audio, receive_time))
        
        audio_duration = len(audio) / SAMPLE_RATE
        print(f"📥 Chunk #{metrics.total_chunks}: {len(audio)} samples ({audio_duration*1000:.0f}ms audio)")
    
    # Text data = control messages
    elif isinstance(message, str):
        if message == "EOS":
            print("\n✅ Server signaled end of stream (EOS received)")
            eos_received.set()
            audio_queue.put((None, None))
        elif "ERROR" in message:
            print(f"❌ Server error: {message}")
            eos_received.set()
            audio_queue.put((None, None))

def on_error(ws, error):
    print(f"⚠️ WebSocket error: {error}")

def on_close(ws, close_status_code, close_msg):
    print(f"🔌 Connection closed (code: {close_status_code})")
    eos_received.set()
    audio_queue.put((None, None))

# ==========================================
# TEXT STREAMING SIMULATION
# ==========================================
def stream_text(ws):
    """Stream text using the JSON protocol."""
    print("⌨️  Starting text stream simulation...")
    
    time.sleep(0.5)
    
    metrics.text_send_start = time.time()
    words = FULL_TEXT.split()
    
    for i, word in enumerate(words):
        if not ws_connected.is_set():
            break
        
        fragment = word + (" " if i < len(words) - 1 else "")
        
        payload = {
            "type": "data",
            "text": fragment
        }
        ws.send(json.dumps(payload))
        
        # Simulate fast LLM token generation
        delay = np.random.uniform(0.01, 0.03)
        time.sleep(delay)
    
    # Send END signal
    end_payload = {"type": "end"}
    ws.send(json.dumps(end_payload))
    
    metrics.text_send_complete = time.time()
    text_send_complete.set()
    
    print(f"🏁 Text streaming complete ({metrics.text_send_duration_ms:.1f}ms)")
    print("📭 END signal sent, waiting for server to finish...")

# ==========================================
# AUDIO PLAYBACK
# ==========================================
def play_audio():
    """Continuously play audio chunks with detailed metrics tracking."""
    print("🔊 Audio playback ready...\n")
    
    try:
        with sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype=DTYPE,
            blocksize=2048
        ) as stream:
            while True:
                item = audio_queue.get()
                
                if item[0] is None:  # End signal
                    break
                
                chunk, receive_time = item
                
                # Record playback start
                playback_start = time.time()
                metrics.chunk_playback_starts.append(playback_start)
                
                # Calculate delays
                network_delay = (playback_start - receive_time) * 1000
                
                # Play the audio
                stream.write(chunk)
                
                # Record playback end
                playback_end = time.time()
                metrics.chunk_playback_ends.append(playback_end)
                
                playback_duration = (playback_end - playback_start) * 1000
                audio_duration = len(chunk) / SAMPLE_RATE
                
                print(f"🔊 Playing chunk #{len(metrics.chunk_playback_starts)}: "
                      f"{audio_duration*1000:.0f}ms audio, "
                      f"{playback_duration:.1f}ms to play, "
                      f"{network_delay:.1f}ms network delay")
                
    except KeyboardInterrupt:
        print("🛑 Playback stopped by user")
    except Exception as e:
        print(f"❌ Playback error: {e}")
        import traceback
        traceback.print_exc()

# ==========================================
# MAIN ENTRY POINT
# ==========================================
def main():
    global ws_instance
    
    print("="*70)
    print("🎧 QWEN3-TTS STREAMING CLIENT WITH METRICS")
    print("="*70)
    print(f"📡 Connecting to: {WS_URL}")
    print("="*70)
    
    # Create WebSocket
    ws_instance = websocket.WebSocketApp(
        WS_URL,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
        header={"ngrok-skip-browser-warning": "true"}
    )
    
    # Start WebSocket thread
    ws_thread = threading.Thread(
        target=lambda: ws_instance.run_forever(
            ping_timeout=15,
            ping_interval=60
        ),
        daemon=True
    )
    ws_thread.start()
    
    # Start audio playback thread
    audio_thread = threading.Thread(
        target=play_audio,
        daemon=True
    )
    audio_thread.start()
    
    try:
        # Wait for text transmission
        print("⏳ Waiting for text transmission to complete...")
        text_send_complete.wait()
        print("✅ Text transmission complete\n")
        
        # Wait for server EOS
        print("⏳ Waiting for server to finish generating audio...")
        eos_received.wait()
        print("✅ EOS received from server\n")
        
        # Wait for audio playback to finish
        print("⏳ Waiting for audio playback to complete...")
        audio_thread.join(timeout=3.0)
        
        # Print metrics summary
        metrics.print_summary()
        
        # Close WebSocket
        print("🔒 Closing WebSocket connection...")
        ws_instance.close()
        
    except KeyboardInterrupt:
        print("\n🛑 Client stopped by user")
        ws_instance.close()
    
    ws_thread.join(timeout=2.0)
    print("✅ Client shutdown complete")

if __name__ == "__main__":
    main()