#!/usr/bin/env python3

"""
Real-time keyword spotting from microphone with sherpa-onnx Python API
"""

import sys
import time
from pathlib import Path

# Try to import required modules
try:
    import sherpa_onnx
    import sounddevice as sd
    import numpy as np
    modules_available = True
except ImportError as e:
    print(f"Missing required module: {e}")
    print("Please install required packages:")
    print("  pip install sherpa-onnx sounddevice numpy")
    sys.exit(-1)


def create_keyword_spotter():
    """
    Create a keyword spotter using the dedicated KWS model.

    Returns:
        A sherpa_onnx.KeywordSpotter instance.
    """
    # # Use the full precision models
    # encoder_model = "./encoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    # decoder_model = "./decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    # joiner_model = "./joiner-epoch-12-avg-2-chunk-16-left-64.onnx"
    
    # Use the int8 precision models
    encoder_model = "./encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    decoder_model = "./decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    joiner_model = "./joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    
    kws = sherpa_onnx.KeywordSpotter(
        tokens="./tokens.txt",
        encoder=encoder_model,
        decoder=decoder_model,
        joiner=joiner_model,
        keywords_file="./shangtai_keywords.txt",
        num_threads=2,
        provider="cpu",
        keywords_score=1.5,
        keywords_threshold=0.25,
        num_trailing_blanks=3,  # Increased for better detection of mixed language keywords
        max_active_paths=8,     # Increased for better search in mixed language keywords
    )
    
    return kws


def main():
    # Check audio devices
    devices = sd.query_devices()
    if len(devices) == 0:
        print("No microphone devices found")
        sys.exit(0)

    print("Available audio devices:")
    for i, device in enumerate(devices):
        print(f"{i}: {device['name']}")
    
    default_input_device_idx = sd.default.device[0]
    print(f'\nUsing default input device: {devices[default_input_device_idx]["name"]}')

    # Create the keyword spotter
    try:
        keyword_spotter = create_keyword_spotter()
        print("Keyword spotter created successfully!")
    except Exception as e:
        print(f"Failed to create keyword spotter: {e}")
        sys.exit(-1)

    print("\nReal-time keyword spotting started")
    print("=" * 50)
    print("Speak into your microphone to test keyword detection")
    print("Press Ctrl+C to exit")
    print()

    # Audio parameters
    sample_rate = 16000
    samples_per_read = int(0.17 * sample_rate)  # 0.1 second = 100 ms
    detection_count = 0
    
    print("Listening... (speak now)")
    
    # Create a single stream and reuse it
    stream = keyword_spotter.create_stream()
    
    try:
        with sd.InputStream(channels=1, dtype="float32", samplerate=sample_rate) as s:
            while True:
                samples, _ = s.read(samples_per_read)  # a blocking read
                samples = samples.reshape(-1)
                stream.accept_waveform(sample_rate, samples)
                
                # Process the stream
                while keyword_spotter.is_ready(stream):
                    # Measure inference time
                    start_time = time.time()
                    keyword_spotter.decode_stream(stream)
                    result = keyword_spotter.get_result(stream)
                    end_time = time.time()
                    
                    if result:
                        detection_count += 1
                        inference_time = (end_time - start_time) * 1000  # Convert to milliseconds
                        print(f"[{detection_count}] Detected keyword: {result} (Inference time: {inference_time:.2f} ms)")
                        # Reset stream after detecting a keyword - this is important for continuous detection
                        keyword_spotter.reset_stream(stream)
                        
    except KeyboardInterrupt:
        print(f"\n\nExiting... Total detections: {detection_count}")
        print("Thanks for testing!")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(-1)


if __name__ == "__main__":
    main()