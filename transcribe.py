#!/usr/bin/env python3
"""Whisper Speech-to-Text optimized for AMD GPUs"""
import torch, argparse, time

def load_model(model_size="base", device="cuda"):
    import whisper
    print(f"Loading Whisper {model_size} on {device}")
    model = whisper.load_model(model_size, device=device)
    return model

def transcribe(model, audio_path, language=None):
    t0 = time.perf_counter()
    result = model.transcribe(audio_path, language=language)
    dt = time.perf_counter() - t0
    print(f"Transcribed in {dt:.2f}s")
    return result["text"]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True, help="Audio file path")
    p.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large"])
    p.add_argument("--language", default=None)
    args = p.parse_args()
    
    model = load_model(args.model)
    text = transcribe(model, args.audio, args.language)
    print(f"\nTranscription:\n{text}")
