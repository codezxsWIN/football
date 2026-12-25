"""Event detectors for Touchline. Every event they emit is a *candidate* with a confidence in [0, 1].

Submodules (imported on demand so that heavy optional dependencies stay optional):
whistle, graphics, cards, offside, fouls, spotting, fusion. None of them needs PyTorch.
"""
