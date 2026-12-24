# models/

Trained emotion-model weights go here.  **No weights were recovered** from
the original project documents -- the original file
`_mini_XCEPTION.106-0.65.hdf5` (named in `PROJECT_CODE.pdf`, page 1) was not
among the uploaded files.

Options:

1. Train your own (recommended): `python train.py --fer2013-csv data/fer2013.csv`
   produces `models/emotion_model.keras` plus `training_metrics.json`.
2. If you find the original `_mini_XCEPTION.106-0.65.hdf5`, drop it in this
   folder -- the app will load it automatically.
3. Until then, the app runs in clearly labelled **DEMO MODE** (you pick the
   emotion manually; recommendation and playback still work).

Model files are git-ignored.  If you want to share weights on GitHub, use a
GitHub Release or Git LFS, and check the dataset licence first.
