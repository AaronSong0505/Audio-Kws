#!/usr/bin/env python3

"""
This script demonstrates keyword spotting using a dedicated 
keyword spotting model with sherpa-onnx Python API.
"""

import wave
import numpy as np
import sherpa_onnx
from pathlib import Path
import time


def read_wave(wave_filename: str) -> tuple:
    """
    Read a wave file and return the samples and sample rate.

    Args:
        wave_filename: Path to the wave file.

    Returns:
        Tuple of (samples, sample_rate).
    """
    with wave.open(wave_filename, 'rb') as f:
        assert f.getnchannels() == 1, f.getnchannels()
        assert f.getsampwidth() == 2, f.getsampwidth()  # 16-bit audio
        num_samples = f.getnframes()
        samples = f.readframes(num_samples)
        samples_int16 = np.frombuffer(samples, dtype=np.int16)
        samples_float32 = samples_int16.astype(np.float32)
        samples_float32 = samples_float32 / 32768
        return samples_float32, f.getframerate()


def create_keyword_spotter():
    """
    Create a keyword spotter using the dedicated KWS model.

    Returns:
        A sherpa_onnx.KeywordSpotter instance.
    """
    
    # encoder_model = "./encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    # decoder_model = "./decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    # joiner_model = "./joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"

    encoder_model = "./encoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    decoder_model = "./decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
    joiner_model = "./joiner-epoch-12-avg-2-chunk-16-left-64.onnx"
    
    kws = sherpa_onnx.KeywordSpotter(
        tokens="./tokens.txt",
        encoder=encoder_model,
        decoder=decoder_model,
        joiner=joiner_model,
        keywords_file="./shangtai_keywords.txt",
        num_threads=2,
        provider="cpu",
        keywords_score=1.0,
        keywords_threshold=0.25,
    )
    
    # encoded_texts = text2token(
    #     texts,
    #     tokens=args.tokens,
    #     tokens_type=args.tokens_type,
    #     bpe_model=args.bpe_model,
    # )
    return kws


def main():
    # Create the keyword spotter
    kws = create_keyword_spotter()
    
    # Test with the available wave files
    test_files = [
        "./test_wavs/3.wav",
        "./test_wavs/4.wav",
        "./test_wavs/5.wav",
        "./test_wavs/6.wav"
    ]
    
    print("Keyword spotting for '商泰'")
    print("=" * 50)
    
    for wave_filename in test_files:
        if not Path(wave_filename).exists():
            print(f"Warning: {wave_filename} not found, skipping...")
            continue
            
        print(f"\nProcessing: {wave_filename}")
        
        # Read the wave file
        samples, sample_rate = read_wave(wave_filename)
        
        # Add tail padding (0.66 seconds as in the example)
        tail_paddings = np.zeros(int(0.66 * sample_rate), dtype=np.float32)
        
        # Create a new stream for each file
        s = kws.create_stream()
        
        # Feed the audio data
        s.accept_waveform(sample_rate, samples)
        s.accept_waveform(sample_rate, tail_paddings)
        s.input_finished()
        
        # Process the stream and measure inference time
        start_time = time.time()
        detected = False
        detection_count = 0
        
        while kws.is_ready(s):
            kws.decode_stream(s)
            result = kws.get_result(s)
            if result:
                # Reset stream after detecting a keyword
                kws.reset_stream(s)
                detection_count += 1
                print(f"  Detected keyword: {result}")
                detected = True
                
        end_time = time.time()
        inference_time = (end_time - start_time) * 1000  # Convert to milliseconds
        
        if detected:
            print(f"  Total detections: {detection_count}")
        else:
            print("  No keyword detected")
            
        # Print inference time
        print(f"  Inference time: {inference_time:.2f} ms")


if __name__ == "__main__":
    main()