# Scripts

The stack itself runs from `snowblind/run_detect_track_predict.py`. These are data and study scripts.

- `data/`: download, ingest and split datasets
- `eval/failures/`: label failing frames
- `eval/misses/`: why the detector misses agents
- `eval/forecast/`: forecast errors and tracking checks on clips
- `eval/kradar/`: K-Radar covered-lidar study
- `eval/zero_shot.py`: detection, tracking and forecasting scores against CADC ground truth
- `viz/`: videos and the film
- `vm/`: set up and clean up rented GPU machines
