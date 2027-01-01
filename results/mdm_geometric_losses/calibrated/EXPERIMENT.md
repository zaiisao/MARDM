# Calibrated MARDM-SiT arm

Gradient calibration used the corrected clean-endpoint raw checkpoint recorded in [](calibration.json). Selected fixed weights: , , . The target weighted gradient ratio is 0.2; independent verification results and five timestep-bin distributions are reported in the calibration JSON and CSV.

Training starts from scratch with seed 3407 and the same model initialization path, architecture, frozen AE, HumanML3D data, batch size 64, optimizer, schedule, EMA, masks, and corrected clean-endpoint objective as the corrected (1,1,1) run. No calibration checkpoint weights or optimizer updates are used for initialization.

Queue status: calibration complete; training launch pending.
