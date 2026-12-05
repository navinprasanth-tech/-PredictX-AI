# Pretrained Model Attribution & Provenance

- **Artifact:** `models/pretrained/motor_fault_model.pkl`
- **SHA-256:** `bfee7dcaedbf9a8ab781b48d0869e89434d3894bf4185c340db2ace9b7eaf738`
- **Original Author:** Aishik Tokdar
- **License:** MIT License (see [`LICENSE`](LICENSE) in this directory)
- **Upstream Source Repository:** `https://github.com/AishikTokdar/Real-Time-Motor-Health-Monitoring-and-Predictive-Fault-Detection`
- **Original Artifact Location:** `Machine_Learning/motor_fault_model.pkl`
- **Algorithm:** `sklearn.ensemble.RandomForestClassifier` (`n_estimators=100`, `min_samples_leaf=2`, `random_state=42`, serialized under `scikit-learn==1.8.0`)
- **Training Provenance:** Trained on 833 distinct real sensor vectors from `Machine_Learning/dataset.txt` (`dataset_sha256: 66ad6643e293369d362eb2bb5b9492f610a45d624880039bde326af3786bea4e`) without synthetic data augmentation.
