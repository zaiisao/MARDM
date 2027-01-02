# Calibrated MARDM-SiT arm

## Calibration result

Computed from corrected clean-endpoint raw checkpoint update 117198; SHA-256 `80c097a5c3beb132d14ebf830dba59b3135ba963a6d75e76ae1a8c26e90c9c29`. The autoencoder was frozen and no optimizer updates were performed. Calibration used 12 HumanML3D training batches; verification used 8 separate training batches.

Fixed weights: `lambda_pos=0`, `lambda_vel=87.749601`, `lambda_foot=86.001329`. The 0.2 target is a conservative experimental choice, not a proven optimum.

### Overall calibration gradient statistics

| Objective | Gradient norm p10 / p50 / p90 | Ratio to native p10 / p50 / p90 | Median cosine | Negative cosine |
|---|---:|---:|---:|---:|
| native | 0.0668751 / 0.0829587 / 0.0989155 | 1 / 1 / 1 | 1.0000 | 0.0% |
| pos | 0.0939741 / 0.178463 / 0.243198 | 0.983299 / 2.22344 / 2.8731 | 0.0332 | 33.3% |
| vel | 0.000138722 / 0.000193133 / 0.000287605 | 0.00175707 / 0.00227921 / 0.00334667 | 0.1478 | 8.3% |
| foot | 0.000148771 / 0.000185847 / 0.000204053 | 0.00179202 / 0.00232555 / 0.0028175 | -0.0898 | 91.7% |

### Timestep-bin medians

| Bin | Objective | Gradient norm | Ratio | Cosine |
|---|---|---:|---:|---:|
| [0,.2) | native | 0.0460028 | 1 | 1.0000 |
| [0,.2) | pos | 0.182251 | 3.91316 | 0.0322 |
| [0,.2) | vel | 0.000236825 | 0.00573407 | 0.3544 |
| [0,.2) | foot | 0.000344146 | 0.00740199 | 0.1404 |
| [.2,.4) | native | 0.0417579 | 1 | 1.0000 |
| [.2,.4) | pos | 0.167648 | 3.51532 | 0.0472 |
| [.2,.4) | vel | 0.000217602 | 0.00439345 | 0.3630 |
| [.2,.4) | foot | 0.000274059 | 0.00627412 | 0.1206 |
| [.4,.6) | native | 0.0423052 | 1 | 1.0000 |
| [.4,.6) | pos | 0.178717 | 4.27135 | 0.0408 |
| [.4,.6) | vel | 0.000264116 | 0.00605151 | 0.1945 |
| [.4,.6) | foot | 0.000207914 | 0.00505482 | 0.0559 |
| [.6,.8) | native | 0.0565206 | 1 | 1.0000 |
| [.6,.8) | pos | 0.189929 | 3.34321 | 0.0188 |
| [.6,.8) | vel | 0.000201705 | 0.00370771 | 0.0917 |
| [.6,.8) | foot | 0.000160017 | 0.00272492 | 0.0741 |
| [.8,1] | native | 0.353305 | 1 | 1.0000 |
| [.8,1] | pos | 0.180132 | 0.574027 | 0.0027 |
| [.8,1] | vel | 0.000235098 | 0.000627882 | 0.0698 |
| [.8,1] | foot | 0.000137928 | 0.000429105 | -0.1180 |

### Separate-batch verification

| Objective | Weighted gradient ratio p10 / p50 / p90 |
|---|---:|
| pos | 0.0000 / 0.0000 / 0.0000 |
| vel | 0.1171 / 0.2127 / 0.5061 |
| foot | 0.1223 / 0.1501 / 0.2061 |

The calibration medians imply weighted ratios of 0.2 by construction. Separate-batch verification medians were 0.2127 for velocity and 0.1501 for foot contact.

### Conflict and stability notes

- Velocity cosine was positive in 91.7% of calibration batches and every verification batch.
- Foot-contact gradients opposed the native gradient in 91.7% of calibration batches and every verification batch; median cosine was -0.0898. This is a systematic conflict to track during training.
- Calibration ratio p90/p10 dispersion: position 2.92, velocity 1.90, foot 1.57. No per-batch ratio outliers exceeded 10x the median or fell below 0.1x.
- Position loss was measured for diagnostics but is disabled in the arm (`lambda_pos=0`).

Full per-batch gradient norms, ratios and cosine values, including all five timestep bins, are in [`gradient_statistics.csv`](gradient_statistics.csv).

## Training arm

Launched fresh from the seed-3407 initialization path on GPU 1 (PID 3115534), using the same architecture, frozen autoencoder, HumanML3D stream, masking, optimizer, schedule, EMA and corrected clean-endpoint implementation as the `(1,1,1)` run. Only the three fixed coefficients differ. Checkpoints are written to `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model`; logs are at `/disk2/janine/mardm_geometric_calibrated_20270101/logs/train.log`.

The trainer skips position-error computation at zero weight, logs unweighted and weighted objective components, and retains inference checkpoints at updates 2k, 5k, 10k, 20k, 24k and every subsequent 10k milestone.

### Matched validation physical panel, update 2000

Panel items: 256. Checkpoint SHA-256: `157bc31552987c429dc441582ada534c535a3750d432ce74df11c81635095eb1`.
- root_horizontal_speed_m_s: mean 0.591577, median 0.588392
- root_horizontal_path_m: mean 4.21135, median 4.7672
- joint_velocity_mean_m_s: mean 1.52318, median 1.52469
- joint_acceleration_mean_m_s2: mean 36.6313, median 36.6092
- motion_jitter_jerk_rms_m_s3: mean 1449.03, median 1447.42
- foot_sliding_proxy_speed_m_s: mean 1.72128, median 1.7105
- foot_sliding_proxy_edges: mean 11.793, median 11
- geometric_contact_proxy_fraction: mean 0.0420416, median 0.0410256
- geometric_contact_proxy_duration_s_mean: mean 0.0549778, median 0.0538462
- geometric_contact_proxy_episode_count: mean 10.7109, median 10
- joint_center_penetration_fraction: mean 0.0634591, median 0.0625
- ankle_height_m_mean: mean 0.155398, median 0.156001
- distal_foot_height_m_mean: mean 0.090796, median 0.0913847

### Resume and full-test evaluation

The first training process stopped at update 2,681 after the initial FID evaluator exited because its working directory did not expose the repository's GloVe files. Its `latest.tar` contained raw/EMA weights, AdamW and scheduler state. The arm resumed from that checkpoint on GPU 1 in the independent tmux session `mdm_geometric_calibrated_train` (PID 3159984); the resumed log is `/disk2/janine/mardm_geometric_calibrated_20270101/logs/train_resume.log`. RNG and sampler state were not stored, so the resumed data/caption stream is freshly seeded rather than an exact continuation. The architecture, coefficients and optimizer/scheduler state remain fixed.

The update-2k FID run has been relaunched separately on GPU 2 from the correct GloVe working directory. Future physical-panel and full-test evaluations run in an evaluation-only queue, independently of the training tmux session.

### Matched validation physical panel, update 5000

Panel items: 256. Checkpoint SHA-256: `04516e3729a0c6db6452c3fc6bec265d4201f596480280a82f1c95e8c28442c1`.
- root_horizontal_speed_m_s: mean 0.385504, median 0.381016
- root_horizontal_path_m: mean 2.73744, median 3.07655
- joint_velocity_mean_m_s: mean 0.929615, median 0.930054
- joint_acceleration_mean_m_s2: mean 21.2756, median 21.2239
- motion_jitter_jerk_rms_m_s3: mean 833.167, median 835.119
- foot_sliding_proxy_speed_m_s: mean 1.08632, median 1.08157
- foot_sliding_proxy_edges: mean 27.7305, median 30
- geometric_contact_proxy_fraction: mean 0.0978023, median 0.0974359
- geometric_contact_proxy_duration_s_mean: mean 0.0579387, median 0.0571429
- geometric_contact_proxy_episode_count: mean 23.9609, median 24
- joint_center_penetration_fraction: mean 0.051487, median 0.0508078
- ankle_height_m_mean: mean 0.114636, median 0.114536
- distal_foot_height_m_mean: mean 0.0566226, median 0.056195

### Full-test evaluation, update 5000

Checkpoint SHA-256: `04516e3729a0c6db6452c3fc6bec265d4201f596480280a82f1c95e8c28442c1`.
{
  "fid": 80.75269404757574,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.043674698795180725,
    0.08175559380378658,
    0.12327882960413081
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 9.14498419769865,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 1.205605149269104,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.0987134821337877
}

### Matched validation physical panel, update 10000

Panel items: 256. Checkpoint SHA-256: `a66bd54156675bfa384d34ba565ab85141fa53861f7e2af6ef3fe11cb523c463`.
- root_horizontal_speed_m_s: mean 0.194535, median 0.184889
- root_horizontal_path_m: mean 1.34513, median 1.39312
- joint_velocity_mean_m_s: mean 0.408132, median 0.391862
- joint_acceleration_mean_m_s2: mean 7.76664, median 7.49849
- motion_jitter_jerk_rms_m_s3: mean 290.444, median 287.823
- foot_sliding_proxy_speed_m_s: mean 0.444551, median 0.437234
- foot_sliding_proxy_edges: mean 100.516, median 106
- geometric_contact_proxy_fraction: mean 0.346763, median 0.353497
- geometric_contact_proxy_duration_s_mean: mean 0.0788815, median 0.078481
- geometric_contact_proxy_episode_count: mean 63.0195, median 67
- joint_center_penetration_fraction: mean 0.026747, median 0.0238095
- ankle_height_m_mean: mean 0.0826233, median 0.080382
- distal_foot_height_m_mean: mean 0.0259551, median 0.0247409

### Full-test evaluation, update 10000

Checkpoint SHA-256: `a66bd54156675bfa384d34ba565ab85141fa53861f7e2af6ef3fe11cb523c463`.
{
  "fid": 37.729324302232406,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.18093803786574872,
    0.3104561101549053,
    0.41222030981067126
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 6.507293787347265,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 4.228203773498535,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.23142449673194687
}

### Matched validation physical panel, update 20000

Panel items: 256. Checkpoint SHA-256: `f716bb9d618b7d8883fa4af5f37765401b3a9519e5d73555f28b1e2b6d829599`.
- root_horizontal_speed_m_s: mean 0.164661, median 0.105675
- root_horizontal_path_m: mean 1.00918, median 0.796143
- joint_velocity_mean_m_s: mean 0.308554, median 0.256654
- joint_acceleration_mean_m_s2: mean 4.06879, median 3.49479
- motion_jitter_jerk_rms_m_s3: mean 140.004, median 127.863
- foot_sliding_proxy_speed_m_s: mean 0.253529, median 0.206728
- foot_sliding_proxy_edges: mean 182.426, median 190
- geometric_contact_proxy_fraction: mean 0.62691, median 0.66313
- geometric_contact_proxy_duration_s_mean: mean 0.169925, median 0.168451
- geometric_contact_proxy_episode_count: mean 53.3359, median 56.5
- joint_center_penetration_fraction: mean 0.0172997, median 0.0103104
- ankle_height_m_mean: mean 0.095801, median 0.0847712
- distal_foot_height_m_mean: mean 0.030477, median 0.0198147

### Full-test evaluation, update 20000

Checkpoint SHA-256: `f716bb9d618b7d8883fa4af5f37765401b3a9519e5d73555f28b1e2b6d829599`.
{
  "fid": 11.16034899817086,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.30486230636833045,
    0.47117039586919107,
    0.5677710843373494
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 4.698103518986661,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 7.887041091918945,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.44290389169308897
}

### Matched validation physical panel, update 24000

Panel items: 256. Checkpoint SHA-256: `d02e5b60ba7d6a25fc9203ab38cc80163e2c701a4919db5257c858d56b7f4a89`.
- root_horizontal_speed_m_s: mean 0.217512, median 0.132437
- root_horizontal_path_m: mean 1.32407, median 1.01717
- joint_velocity_mean_m_s: mean 0.374275, median 0.312213
- joint_acceleration_mean_m_s2: mean 3.92379, median 3.21091
- motion_jitter_jerk_rms_m_s3: mean 126.564, median 107.775
- foot_sliding_proxy_speed_m_s: mean 0.25473, median 0.207023
- foot_sliding_proxy_edges: mean 193.363, median 190
- geometric_contact_proxy_fraction: mean 0.662975, median 0.691948
- geometric_contact_proxy_duration_s_mean: mean 0.248991, median 0.218157
- geometric_contact_proxy_episode_count: mean 41.3633, median 39
- joint_center_penetration_fraction: mean 0.0135134, median 0.00637755
- ankle_height_m_mean: mean 0.105363, median 0.0908116
- distal_foot_height_m_mean: mean 0.0393195, median 0.0241418

### Full-test evaluation, update 24000

Checkpoint SHA-256: `d02e5b60ba7d6a25fc9203ab38cc80163e2c701a4919db5257c858d56b7f4a89`.
{
  "fid": 4.80096981145455,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.3653184165232358,
    0.5492685025817556,
    0.6557659208261618
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.999818641019155,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 9.372228622436523,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.519859465695084
}

### Matched validation physical panel, update 30000

Panel items: 256. Checkpoint SHA-256: `60ea557fc6a2be699b39fb0c6e476fae334a33f1f918b30a62ab90a589658b94`.
- root_horizontal_speed_m_s: mean 0.309569, median 0.1896
- root_horizontal_path_m: mean 1.88054, median 1.4946
- joint_velocity_mean_m_s: mean 0.488885, median 0.39817
- joint_acceleration_mean_m_s2: mean 4.27543, median 3.33161
- motion_jitter_jerk_rms_m_s3: mean 128.234, median 103.817
- foot_sliding_proxy_speed_m_s: mean 0.289259, median 0.231764
- foot_sliding_proxy_edges: mean 186.926, median 171.5
- geometric_contact_proxy_fraction: mean 0.639103, median 0.652975
- geometric_contact_proxy_duration_s_mean: mean 0.427646, median 0.252087
- geometric_contact_proxy_episode_count: mean 32.2461, median 28.5
- joint_center_penetration_fraction: mean 0.0128127, median 0.00610119
- ankle_height_m_mean: mean 0.11839, median 0.10081
- distal_foot_height_m_mean: mean 0.0520968, median 0.0300879

### Full-test evaluation, update 30000

Checkpoint SHA-256: `60ea557fc6a2be699b39fb0c6e476fae334a33f1f918b30a62ab90a589658b94`.
{
  "fid": 2.218771096392615,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.42362306368330466,
    0.6135972461273667,
    0.7151462994836488
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.66082779675876,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.413237571716309,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.5736709945993866
}

### Matched validation physical panel, update 40000

Panel items: 256. Checkpoint SHA-256: `03fc0768e7cd9d5150d91ba7777d2bca953a6199f22c939f7ffd6dc300a3d348`.
- root_horizontal_speed_m_s: mean 0.39163, median 0.251774
- root_horizontal_path_m: mean 2.44591, median 2.00131
- joint_velocity_mean_m_s: mean 0.604815, median 0.507349
- joint_acceleration_mean_m_s2: mean 4.99094, median 4.00504
- motion_jitter_jerk_rms_m_s3: mean 144.94, median 117.902
- foot_sliding_proxy_speed_m_s: mean 0.31144, median 0.257564
- foot_sliding_proxy_edges: mean 172.195, median 154
- geometric_contact_proxy_fraction: mean 0.586603, median 0.596675
- geometric_contact_proxy_duration_s_mean: mean 0.565187, median 0.246895
- geometric_contact_proxy_episode_count: mean 30.5938, median 26
- joint_center_penetration_fraction: mean 0.0137725, median 0.00702336
- ankle_height_m_mean: mean 0.126871, median 0.103379
- distal_foot_height_m_mean: mean 0.0601945, median 0.0360547

### Full-test evaluation, update 40000

Checkpoint SHA-256: `03fc0768e7cd9d5150d91ba7777d2bca953a6199f22c939f7ffd6dc300a3d348`.
{
  "fid": 1.3244187277799995,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4483648881239243,
    0.6394148020654045,
    0.75
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.53184891280537,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.788585662841797,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6060374269386988
}

### Matched validation physical panel, update 50000

Panel items: 256. Checkpoint SHA-256: `403d192fa7d7b67a0da58ca05e270108b0acdeae9c7f8c29844d282f623b2695`.
- root_horizontal_speed_m_s: mean 0.407174, median 0.28397
- root_horizontal_path_m: mean 2.60597, median 2.0918
- joint_velocity_mean_m_s: mean 0.637494, median 0.548376
- joint_acceleration_mean_m_s2: mean 5.21777, median 3.96225
- motion_jitter_jerk_rms_m_s3: mean 150.132, median 124.952
- foot_sliding_proxy_speed_m_s: mean 0.296234, median 0.255099
- foot_sliding_proxy_edges: mean 166.598, median 151
- geometric_contact_proxy_fraction: mean 0.566316, median 0.561538
- geometric_contact_proxy_duration_s_mean: mean 0.55671, median 0.238516
- geometric_contact_proxy_episode_count: mean 29.6211, median 24.5
- joint_center_penetration_fraction: mean 0.0168483, median 0.00892857
- ankle_height_m_mean: mean 0.131576, median 0.107362
- distal_foot_height_m_mean: mean 0.06544, median 0.0380068

### Full-test evaluation, update 50000

Checkpoint SHA-256: `403d192fa7d7b67a0da58ca05e270108b0acdeae9c7f8c29844d282f623b2695`.
{
  "fid": 1.2276275810222899,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4563253012048193,
    0.6551204819277109,
    0.7530120481927711
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.518713873963348,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.827249526977539,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6105770170175681
}

### Matched validation physical panel, update 60000

Panel items: 256. Checkpoint SHA-256: `957ddc30356061fe59f83397fb2ce416f259871e67550d83c6c4a7a3ae33bb36`.
- root_horizontal_speed_m_s: mean 0.44252, median 0.300641
- root_horizontal_path_m: mean 2.84204, median 2.41443
- joint_velocity_mean_m_s: mean 0.681064, median 0.574748
- joint_acceleration_mean_m_s2: mean 5.54299, median 4.17765
- motion_jitter_jerk_rms_m_s3: mean 160.144, median 123.972
- foot_sliding_proxy_speed_m_s: mean 0.310889, median 0.272706
- foot_sliding_proxy_edges: mean 161.621, median 151
- geometric_contact_proxy_fraction: mean 0.549778, median 0.551282
- geometric_contact_proxy_duration_s_mean: mean 0.530468, median 0.239355
- geometric_contact_proxy_episode_count: mean 29.0195, median 24
- joint_center_penetration_fraction: mean 0.0160231, median 0.00773278
- ankle_height_m_mean: mean 0.136852, median 0.111052
- distal_foot_height_m_mean: mean 0.07154, median 0.0416381

### Full-test evaluation, update 60000

Checkpoint SHA-256: `957ddc30356061fe59f83397fb2ce416f259871e67550d83c6c4a7a3ae33bb36`.
{
  "fid": 1.0487325536345509,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4670826161790017,
    0.6639414802065404,
    0.7637693631669535
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.456556612366038,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.802459716796875,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.617932961647769
}

### Matched validation physical panel, update 70000

Panel items: 256. Checkpoint SHA-256: `a38557ad364500dd17d3d5c06fc93e2794abef8c29eaeee284dbb991de60ae7a`.
- root_horizontal_speed_m_s: mean 0.462856, median 0.329464
- root_horizontal_path_m: mean 3.00105, median 2.57985
- joint_velocity_mean_m_s: mean 0.712639, median 0.613309
- joint_acceleration_mean_m_s2: mean 5.88675, median 4.46085
- motion_jitter_jerk_rms_m_s3: mean 170.793, median 127.502
- foot_sliding_proxy_speed_m_s: mean 0.31391, median 0.268187
- foot_sliding_proxy_edges: mean 157.844, median 146.5
- geometric_contact_proxy_fraction: mean 0.535316, median 0.530025
- geometric_contact_proxy_duration_s_mean: mean 0.512937, median 0.221053
- geometric_contact_proxy_episode_count: mean 28.3516, median 23
- joint_center_penetration_fraction: mean 0.0172732, median 0.00949519
- ankle_height_m_mean: mean 0.140603, median 0.112204
- distal_foot_height_m_mean: mean 0.0755054, median 0.0444834

### Full-test evaluation, update 70000

Checkpoint SHA-256: `a38557ad364500dd17d3d5c06fc93e2794abef8c29eaeee284dbb991de60ae7a`.
{
  "fid": 0.9018563611114843,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.47611876075731496,
    0.6710413080895009,
    0.7682874354561101
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.406109089285084,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.704547882080078,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6216335017586739
}

### Matched validation physical panel, update 80000

Panel items: 256. Checkpoint SHA-256: `285df7cef94e827819fd2a75e8dd222e47409cedbc98097490beb8fd69d6a068`.
- root_horizontal_speed_m_s: mean 0.464221, median 0.327335
- root_horizontal_path_m: mean 3.01694, median 2.48363
- joint_velocity_mean_m_s: mean 0.716653, median 0.617978
- joint_acceleration_mean_m_s2: mean 5.90792, median 4.68737
- motion_jitter_jerk_rms_m_s3: mean 169.56, median 134.903
- foot_sliding_proxy_speed_m_s: mean 0.315007, median 0.268564
- foot_sliding_proxy_edges: mean 155.816, median 143
- geometric_contact_proxy_fraction: mean 0.529509, median 0.508019
- geometric_contact_proxy_duration_s_mean: mean 0.52938, median 0.218538
- geometric_contact_proxy_episode_count: mean 28.2773, median 23
- joint_center_penetration_fraction: mean 0.0159144, median 0.00631378
- ankle_height_m_mean: mean 0.14262, median 0.116932
- distal_foot_height_m_mean: mean 0.077638, median 0.0465725

### Full-test evaluation, update 80000

Checkpoint SHA-256: `285df7cef94e827819fd2a75e8dd222e47409cedbc98097490beb8fd69d6a068`.
{
  "fid": 0.861709524369374,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4791308089500861,
    0.6779259896729777,
    0.773881239242685
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3857287638363864,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.633026123046875,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6263976675713124
}

### Matched validation physical panel, update 90000

Panel items: 256. Checkpoint SHA-256: `72fbcdd908cabe44d13e9ed38da588229cff98faf45e34ccafa0c226f5db1124`.
- root_horizontal_speed_m_s: mean 0.470076, median 0.332111
- root_horizontal_path_m: mean 3.05227, median 2.54085
- joint_velocity_mean_m_s: mean 0.72556, median 0.619992
- joint_acceleration_mean_m_s2: mean 5.95954, median 4.72111
- motion_jitter_jerk_rms_m_s3: mean 169.084, median 137.786
- foot_sliding_proxy_speed_m_s: mean 0.330447, median 0.271346
- foot_sliding_proxy_edges: mean 154.969, median 145
- geometric_contact_proxy_fraction: mean 0.525116, median 0.516313
- geometric_contact_proxy_duration_s_mean: mean 0.516713, median 0.222457
- geometric_contact_proxy_episode_count: mean 27.9609, median 23.5
- joint_center_penetration_fraction: mean 0.0163111, median 0.00532156
- ankle_height_m_mean: mean 0.142875, median 0.116258
- distal_foot_height_m_mean: mean 0.0777313, median 0.048595

### Matched validation physical panel, update 130000

Panel items: 256. Checkpoint SHA-256: `fc72e697d896b0e50fc4c30691f994c3de1b1e2a4c40e720f3b99d67e73301d9`.
- root_horizontal_speed_m_s: mean 0.478081, median 0.341293
- root_horizontal_path_m: mean 3.12641, median 2.57946
- joint_velocity_mean_m_s: mean 0.728938, median 0.633587
- joint_acceleration_mean_m_s2: mean 5.94745, median 4.67859
- motion_jitter_jerk_rms_m_s3: mean 168.987, median 137.253
- foot_sliding_proxy_speed_m_s: mean 0.330791, median 0.26339
- foot_sliding_proxy_edges: mean 153.172, median 143
- geometric_contact_proxy_fraction: mean 0.52157, median 0.518998
- geometric_contact_proxy_duration_s_mean: mean 0.548116, median 0.226637
- geometric_contact_proxy_episode_count: mean 28.7461, median 23
- joint_center_penetration_fraction: mean 0.0165738, median 0.00631378
- ankle_height_m_mean: mean 0.140822, median 0.119503
- distal_foot_height_m_mean: mean 0.0751227, median 0.0491031

### Full-test evaluation, update 90000

Checkpoint SHA-256: `72fbcdd908cabe44d13e9ed38da588229cff98faf45e34ccafa0c226f5db1124`.
{
  "fid": 0.8146602644709873,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.47740963855421686,
    0.6749139414802066,
    0.774526678141136
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3734710951064826,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.685314178466797,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6286949318370393
}

### Matched validation physical panel, update 100000

Panel items: 256. Checkpoint SHA-256: `ac2729dfded5dfc0bbab507a2568b82a0a2ac3759c3e26514570f665589d3c58`.
- root_horizontal_speed_m_s: mean 0.478331, median 0.328029
- root_horizontal_path_m: mean 3.08895, median 2.45766
- joint_velocity_mean_m_s: mean 0.722444, median 0.613964
- joint_acceleration_mean_m_s2: mean 5.83606, median 4.50818
- motion_jitter_jerk_rms_m_s3: mean 165.133, median 134.54
- foot_sliding_proxy_speed_m_s: mean 0.306291, median 0.258531
- foot_sliding_proxy_edges: mean 156.66, median 144
- geometric_contact_proxy_fraction: mean 0.532804, median 0.526962
- geometric_contact_proxy_duration_s_mean: mean 0.554287, median 0.216092
- geometric_contact_proxy_episode_count: mean 27.832, median 22
- joint_center_penetration_fraction: mean 0.0166001, median 0.00637755
- ankle_height_m_mean: mean 0.140181, median 0.114533
- distal_foot_height_m_mean: mean 0.0751073, median 0.0465866

### Full-test evaluation, update 100000

Checkpoint SHA-256: `ac2729dfded5dfc0bbab507a2568b82a0a2ac3759c3e26514570f665589d3c58`.
{
  "fid": 0.8077225997454889,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.48407917383821,
    0.6811531841652324,
    0.7777538726333907
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.366443756320185,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.691588401794434,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6301683672734258
}

### Matched validation physical panel, update 110000

Panel items: 256. Checkpoint SHA-256: `6e91ee19c7599e4bfc5eced1e0839ccccccf031d88f1e5fd6add242f559d4837`.
- root_horizontal_speed_m_s: mean 0.477848, median 0.337612
- root_horizontal_path_m: mean 3.10754, median 2.54642
- joint_velocity_mean_m_s: mean 0.722674, median 0.622808
- joint_acceleration_mean_m_s2: mean 5.85415, median 4.55217
- motion_jitter_jerk_rms_m_s3: mean 166.453, median 137.13
- foot_sliding_proxy_speed_m_s: mean 0.316907, median 0.252896
- foot_sliding_proxy_edges: mean 156.148, median 144
- geometric_contact_proxy_fraction: mean 0.530275, median 0.509674
- geometric_contact_proxy_duration_s_mean: mean 0.587832, median 0.219869
- geometric_contact_proxy_episode_count: mean 28.4648, median 23.5
- joint_center_penetration_fraction: mean 0.0168946, median 0.00765306
- ankle_height_m_mean: mean 0.139093, median 0.117087
- distal_foot_height_m_mean: mean 0.0735083, median 0.0458139

### Full-test evaluation, update 110000

Checkpoint SHA-256: `6e91ee19c7599e4bfc5eced1e0839ccccccf031d88f1e5fd6add242f559d4837`.
{
  "fid": 0.7837038110601071,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4825731497418244,
    0.6792168674698795,
    0.7762478485370051
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3658739141671052,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.736610412597656,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6299206500619701
}

### Full-test evaluation, update 130000

Checkpoint SHA-256: `fc72e697d896b0e50fc4c30691f994c3de1b1e2a4c40e720f3b99d67e73301d9`.
{
  "fid": 0.7288223476230087,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4778399311531842,
    0.6749139414802066,
    0.7756024096385542
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3528151885572686,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.68920612335205,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6311415222548782
}

### Matched validation physical panel, update 120000

Panel items: 256. Checkpoint SHA-256: `fbd817e1d3cb539c30a1db23a28ebac62b96c0a8f09bcb6518d168c9610098cd`.
- root_horizontal_speed_m_s: mean 0.484151, median 0.345794
- root_horizontal_path_m: mean 3.13684, median 2.65087
- joint_velocity_mean_m_s: mean 0.727377, median 0.636953
- joint_acceleration_mean_m_s2: mean 5.87668, median 4.72067
- motion_jitter_jerk_rms_m_s3: mean 165.557, median 138.307
- foot_sliding_proxy_speed_m_s: mean 0.315314, median 0.249246
- foot_sliding_proxy_edges: mean 154.59, median 143.5
- geometric_contact_proxy_fraction: mean 0.525783, median 0.508748
- geometric_contact_proxy_duration_s_mean: mean 0.572022, median 0.214751
- geometric_contact_proxy_episode_count: mean 28.4688, median 22
- joint_center_penetration_fraction: mean 0.0167281, median 0.00666785
- ankle_height_m_mean: mean 0.139678, median 0.117336
- distal_foot_height_m_mean: mean 0.0741823, median 0.0481223

### Full-test evaluation, update 120000

Checkpoint SHA-256: `fbd817e1d3cb539c30a1db23a28ebac62b96c0a8f09bcb6518d168c9610098cd`.
{
  "fid": 0.7518990352677832,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.4823580034423408,
    0.6787865748709122,
    0.7768932874354562
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3512366671570404,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.722892761230469,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6298033816679004
}

### Matched validation physical panel, update 140000

Panel items: 256. Checkpoint SHA-256: `979bb4ce88e82e4473de3bfdddf90281deb3166080a30d745245d314560e0b32`.
- root_horizontal_speed_m_s: mean 0.478894, median 0.341754
- root_horizontal_path_m: mean 3.11899, median 2.7007
- joint_velocity_mean_m_s: mean 0.723319, median 0.623924
- joint_acceleration_mean_m_s2: mean 5.85613, median 4.6681
- motion_jitter_jerk_rms_m_s3: mean 166.722, median 134.649
- foot_sliding_proxy_speed_m_s: mean 0.326189, median 0.267845
- foot_sliding_proxy_edges: mean 154.793, median 141
- geometric_contact_proxy_fraction: mean 0.527359, median 0.532051
- geometric_contact_proxy_duration_s_mean: mean 0.561081, median 0.2235
- geometric_contact_proxy_episode_count: mean 28.7891, median 24.5
- joint_center_penetration_fraction: mean 0.0165261, median 0.00568182
- ankle_height_m_mean: mean 0.13897, median 0.116557
- distal_foot_height_m_mean: mean 0.0732508, median 0.0474775

### Full-test evaluation, update 140000

Checkpoint SHA-256: `979bb4ce88e82e4473de3bfdddf90281deb3166080a30d745245d314560e0b32`.
{
  "fid": 0.6835119436212551,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.47999139414802067,
    0.6785714285714286,
    0.7788296041308089
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3482364910605034,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.700568199157715,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6310410697570972
}

### Matched validation physical panel, update 150000

Panel items: 256. Checkpoint SHA-256: `2157d4ff988e1b9224808fabf56ce930815081e2e1f203808d1074fb890bac38`.
- root_horizontal_speed_m_s: mean 0.477387, median 0.34222
- root_horizontal_path_m: mean 3.10687, median 2.77188
- joint_velocity_mean_m_s: mean 0.726056, median 0.629018
- joint_acceleration_mean_m_s2: mean 5.90194, median 4.58415
- motion_jitter_jerk_rms_m_s3: mean 167.767, median 138.865
- foot_sliding_proxy_speed_m_s: mean 0.330005, median 0.273726
- foot_sliding_proxy_edges: mean 153.965, median 139
- geometric_contact_proxy_fraction: mean 0.523383, median 0.518182
- geometric_contact_proxy_duration_s_mean: mean 0.590671, median 0.215272
- geometric_contact_proxy_episode_count: mean 28.4531, median 24
- joint_center_penetration_fraction: mean 0.0163834, median 0.00658551
- ankle_height_m_mean: mean 0.139995, median 0.117047
- distal_foot_height_m_mean: mean 0.0739646, median 0.0477907

### Full-test evaluation, update 150000

Checkpoint SHA-256: `2157d4ff988e1b9224808fabf56ce930815081e2e1f203808d1074fb890bac38`.
{
  "fid": 0.6468300344076994,
  "r_precision_real": [
    0.5053786574870912,
    0.6992254733218589,
    0.7934595524956971
  ],
  "r_precision_pred": [
    0.48623063683304646,
    0.6854561101549054,
    0.7777538726333907
  ],
  "matching_distance_real": 3.25479854281716,
  "matching_distance_pred": 3.3295392358159446,
  "diversity_real": 10.36208724975586,
  "diversity_pred": 10.664403915405273,
  "clip_score_real": 0.6427824586475983,
  "clip_score_pred": 0.6318158424249409
}
