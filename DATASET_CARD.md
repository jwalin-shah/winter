# WINTER — WiSARD Dataset Card & Audit Plan

**Dataset:** WiSARD (Wilderness Search and Rescue Dataset, v1)  
**Creators:** Daniel Broyles, Christopher R. Hayner, Karen Leung (University of Washington Autonomous Flight Systems Lab)  
**Reference:** `arXiv:2309.04453` · `https://sites.google.com/uw.edu/wisard/`

## 1. Archive & Ingestion Status
- **Official archives identified on UW portal:**
  - `WiSARDv1` (~40.54 GB): Visual Only, Thermal Only, and Multi-Modal subsets (`drive.google.com/file/d/1PKjGCqUszHH1nMbXUBTwPSDqRabAt_ht`)
  - `WiSARD Multi-Modal Sample` (~971.6 MB): 1 synchronized flight (`drive.google.com/file/d/1uSgMXuZGVCrWM_151UcykyHejxxaVHOo`)
- **Current status on H200 (`/mnt/scratch/winter_data/wisard/`):** **Awaiting authenticated Google Drive fetch** (anonymous `gdown` hit Google Drive's public download-quota cap). All ingestion, checksumming, manifest generation, registration auditing, and splitting code is implemented and unit-tested in `winter/data/manifest.py` and `winter/data/splits.py`, and validated on real thermal UAV data (`HIT-UAV` on `/mnt/scratch/winter_data/hit_uav`).

## 2. Canonical Manifest Schema (`winter/data/manifest.py`)
Every raw frame (preserved strictly read-only without modification) receives an immutable JSONL record:
- `sample_id`: Deterministic hash of `(dataset, relative_path)`
- `file_path`, `sha256`: Original relative path & byte-exact checksum
- `modality`: `rgb` | `thermal`
- `flight_id`, `sequence_id`, `location_id`, `timestamp_utc`: Parsed from directory/filename/EXIF metadata (explicitly `"unknown"` if absent — never fabricated)
- `pair_id`, `paired_path`, `spatial_registration_status`: Links temporally synced RGB-thermal frames; `spatial_registration_status` defaults to `"temporal_only_unverified"` until homography/IoU alignment is measured
- `width`, `height`, `bit_depth`, `channels`: Actual decoded image header properties (preserving 16-bit radiometric thermal vs 8-bit stretched thermal distinction!)
- `annotations`: List of `[x1, y1, x2, y2]` pixel boxes, `human_count`, `box_areas_px`, `min_box_side_px`, `size_buckets` (`<16`, `16-32`, `32-64`, `>64`)
- `negative_status`: Distinguishes `"positive"` (`human_count > 0`), `"confirmed_negative"` (verified empty label file present in annotated sequence), vs `"unverified_missing_label"` (no label file — NEVER silently treated as a negative!)
- `environment`: Terrain, season, lighting/weather tags where present in flight metadata

## 3. Mandatory Pre-Training Data Audits (Automated in `manifest.py`)
1. **RGB-Thermal Spatial Registration Audit:** Measure cross-modal bounding-box center offset (normalized by frame diagonal) and IoU on paired frames. If median offset > 2% of frame diagonal, early pixel-stacking (`E05-early`) is flagged as **unaligned-input control** and homography/intermediate/late fusion (`E05-interm`, `E05-late`) are prioritized.
2. **Confirmed Negative vs. Missing Annotation Audit:** Separates frames with explicit empty `.txt`/JSON annotation files (`confirmed_negative`) from frames lacking annotation files (`unverified_missing_label`).
3. **Unimodal vs. Multi-Modal Deduplication:** Computes `sha256` + `(flight_id, frame_index)` deduplication across WiSARD's Visual Only, Thermal Only, and Multi-Modal folders so zero duplicate frames cross splits.
