"""Inference entry points for the frozen MR-TRACE readouts."""
from pathlib import Path
from . import integrated, trust_head

def load(checkpoint, readout="block_support", device="cpu", trainable_tokenizer=False):
    """Load a local checkpoint. No network or model download is performed."""
    variants = {"block_support": integrated, "trust": trust_head}
    if readout not in variants:
        raise ValueError("readout must be block_support or trust")
    official = Path(__file__).resolve().parent / "reference"
    return variants[readout].load(official, checkpoint, device=device,
                                  trainable_tokenizer=trainable_tokenizer)
