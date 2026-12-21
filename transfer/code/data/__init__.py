"""Framework-neutral data side of the follow-up study.

- degradations: test-time degradation models in NumPy (float64 reference, optional float32 output).
- prepare_*: raw data -> fixed 8-bit image pairs, manifests with SHA-256, splits by patient, degraded test sets.
- properties, make_predictions: image properties measured before training, and the table predictions are read from.
- torch_datasets: thin PyTorch Dataset wrappers over the manifests.
- layout: dataset names and where the prepared data live.
"""
