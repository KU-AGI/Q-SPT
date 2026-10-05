"""Tokenize an audio file with Q-SPT and reconstruct it from the tokens.

Example:
    python inference.py --input samples/1089-134686-0000.flac --output recon.wav
"""
import argparse

import torch
import torchaudio

from qspt import QSPT


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="input audio file")
    parser.add_argument("--output", default="recon.wav", help="reconstructed 16 kHz wav file")
    parser.add_argument("--model", default="KU-AGI/Q-SPT", help="Hugging Face repo id or local directory")
    parser.add_argument("--num_quantizers", type=int, default=8, help="number of token streams (1-8)")
    parser.add_argument("--save_codes", default=None, help="optional path to save the tokens (.pt)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = QSPT.from_pretrained(args.model).to(device)

    wav, sr = torchaudio.load(args.input)
    codes = codec.encode(wav, sr, num_quantizers=args.num_quantizers)
    print(f"tokens: {tuple(codes.shape)} (batch, streams, frames) at {codec.frame_rate} Hz")
    if args.save_codes:
        torch.save(codes.cpu(), args.save_codes)

    recon = codec.decode(codes)
    torchaudio.save(args.output, recon[0].cpu(), codec.sample_rate)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
