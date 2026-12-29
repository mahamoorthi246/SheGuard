# SheGuard AI — Models Directory

This directory stores model cache files and documentation for the audio intelligence module.

## Pretrained YAMNet Model

SheGuard AI uses Google's pretrained **YAMNet** audio event classifier from TensorFlow Hub (`https://tfhub.dev/google/yamnet/1`), trained on AudioSet (521 classes). We do **not** train YAMNet from scratch and do **not** download the full AudioSet dataset.

### Local Cache (`models/yamnet_cache/`)

To keep the pretrained model cached locally across runs and sessions, the detector configures `TFHUB_CACHE_DIR` to point to `models/yamnet_cache/` (relative to the project root) unless you explicitly override `TFHUB_CACHE_DIR` in your environment.

- **First-time download requirement**: Loading YAMNet for the first time requires internet access to download the SavedModel (~15–20 MB) from TensorFlow Hub and extract it into `models/yamnet_cache/`.
- **Subsequent runs**: Once cached in `models/yamnet_cache/`, YAMNet loads offline from disk without re-downloading.
- **AudioSet class map**: The 521-class label map CSV is bundled inside the downloaded YAMNet SavedModel (`model.class_map_path()`), so no separate download is needed.
- **Version control**: You can safely add `models/yamnet_cache/` to `.gitignore` so large cached binaries are not committed to Git.

## Manual Pre-download

To warm the cache before running offline:

```powershell
.\venv\Scripts\python.exe -c "from audio.yamnet_detector import YAMNetDetector; d = YAMNetDetector(); d.load_model(); print('Loaded', len(d.class_names), 'classes')"
```
