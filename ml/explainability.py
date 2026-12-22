"""Model-specific AI Fault Explanation Engine for the 8-feature Random Forest classifier.

Uses exact tree-path decomposition (Saabas / TreeInterpreter method) across all
decision trees in ``RandomForestClassifier`` when SHAP is unavailable so
positive and negative per-prediction feature contributions sum exactly to
``predict_proba[predicted_class] - base_value`` without fabricating SHAP values.
Global feature importances and rule-based sensor observations are kept separate.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ml.feature_extraction.motor_features import RF_FEATURE_NAMES, features_to_dataframe
from ml.health import MotorBaseline, RPM_MIN_VALID
from ml.inference import InferenceResult, MotorFaultPredictor

SHAP_AVAILABLE = importlib.util.find_spec("shap") is not None

_FEATURE_LABELS: dict[str, str] = {
    "vib_rms": "Vibration RMS",
    "vib_mean": "Vibration Mean",
    "vib_std": "Vibration Dynamic Std",
    "current_rms": "Current RMS",
    "current_mean": "Current Mean",
    "current_std": "Current Std",
    "rpm": "Rotational Speed (RPM)",
    "temp_C": "Surface Temperature",
}

_FEATURE_UNITS: dict[str, str] = {
    "vib_rms": "m/s^2",
    "vib_mean": "m/s^2",
    "vib_std": "m/s^2",
    "current_rms": "A",
    "current_mean": "A",
    "current_std": "A",
    "rpm": "RPM",
    "temp_C": "C",
}

_DEFAULT_ACTION_BY_CLASS: dict[str, str] = {
    "NORMAL": "Continue routine monitoring; motor operating pattern is normal.",
    "OVERCURRENT": "Inspect electrical supply, phase load, and mechanical binding to reduce excessive current draw.",
    "OVERHEAT": "Check cooling airflow, ambient temperature, lubrication, and bearing friction immediately.",
    "STOPPED": "Verify power status and expected operating schedule while rotor speed is near 0 RPM.",
    "UNBALANCE": "Inspect rotor balance, coupling alignment, and mounting fasteners for mechanical looseness.",
}


@dataclass(frozen=True)
class FaultExplanationResult:
    """Complete verified explanation payload for a single Random Forest prediction."""

    predicted_class: str
    confidence: float
    method: str
    shap_available: bool
    base_value: float
    reconstructed_probability: float
    feature_contributions: dict[str, float]
    global_feature_importances: dict[str, float]
    top_features: list[dict[str, Any]]
    sensor_observations: list[str]
    explanation_summary: str
    recommended_next_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "method": self.method,
            "shap_available": self.shap_available,
            "base_value": self.base_value,
            "reconstructed_probability": self.reconstructed_probability,
            "feature_contributions": dict(self.feature_contributions),
            "global_feature_importances": dict(self.global_feature_importances),
            "top_features": list(self.top_features),
            "sensor_observations": list(self.sensor_observations),
            "explanation_summary": self.explanation_summary,
            "recommended_next_action": self.recommended_next_action,
        }


def _collect_sensor_observations(
    features: Mapping[str, float],
    *,
    baseline_cfg: MotorBaseline,
    baseline_stats: Mapping[str, Any] | None = None,
) -> list[str]:
    """Produce factual sensor & baseline observations strictly separate from RF attributions."""
    observations: list[str] = []
    vib_std = float(features["vib_std"])
    vib_rms = float(features["vib_rms"])
    vib_mean = float(features["vib_mean"])
    curr_rms = float(features["current_rms"])
    temp_c = float(features["temp_C"])
    rpm = float(features["rpm"])

    if curr_rms >= baseline_cfg.current_rms_threshold:
        observations.append(
            f"Current RMS is {curr_rms:.3f} A, exceeding the configured threshold ({baseline_cfg.current_rms_threshold:.3f} A)."
        )
    else:
        observations.append(
            f"Current RMS is {curr_rms:.3f} A, within the configured limit ({baseline_cfg.current_rms_threshold:.3f} A)."
        )

    if temp_c >= baseline_cfg.temperature_threshold_c:
        observations.append(
            f"Surface temperature is {temp_c:.1f} C, exceeding the configured thermal threshold ({baseline_cfg.temperature_threshold_c:.1f} C)."
        )
    else:
        observations.append(
            f"Surface temperature is {temp_c:.1f} C, below the thermal threshold ({baseline_cfg.temperature_threshold_c:.1f} C)."
        )

    if vib_std >= baseline_cfg.vib_std_threshold:
        observations.append(
            f"Vibration std is {vib_std:.3f} m/s^2, above the dynamic vibration warning threshold ({baseline_cfg.vib_std_threshold:.3f} m/s^2)."
        )
    else:
        observations.append(
            f"Vibration std is {vib_std:.3f} m/s^2 (RMS {vib_rms:.3f} m/s^2, Mean {vib_mean:.3f} m/s^2)."
        )

    if rpm < RPM_MIN_VALID:
        observations.append(
            f"Rotational speed is {rpm:.1f} RPM, below the {RPM_MIN_VALID:.0f} RPM running threshold (motor stationary/stopped)."
        )
    else:
        observations.append(f"Rotational speed is {rpm:.1f} RPM.")

    if baseline_stats and isinstance(baseline_stats.get("median"), Mapping) and isinstance(baseline_stats.get("scale"), Mapping):
        med = baseline_stats["median"]
        sc = baseline_stats["scale"]
        deviations: list[str] = []
        for fkey in ("vib_std", "vib_rms", "current_rms", "temp_C", "rpm"):
            if fkey in med and fkey in sc and float(sc[fkey]) > 0.0:
                z = (float(features[fkey]) - float(med[fkey])) / float(sc[fkey])
                if abs(z) >= 2.0:
                    direction = "above" if z > 0 else "below"
                    deviations.append(f"{_FEATURE_LABELS[fkey]} ({abs(z):.1f}x scale {direction} motor baseline median)")
        if deviations:
            observations.append("Baseline comparison shifts: " + "; ".join(deviations) + ".")
    return observations


def _build_explanation_summary(
    *,
    predicted_class: str,
    confidence: float,
    final_status: str | None,
    safety_override_triggered: bool,
    top_features: list[dict[str, Any]],
) -> str:
    supporting = [f for f in top_features if float(f["contribution"]) > 0.005][:2]
    opposing = [f for f in top_features if float(f["contribution"]) < -0.005][:1]

    if supporting:
        sup_txt = ", ".join(
            f"{f['label']} ({float(f['value']):.3f} {f['unit']}, {float(f['contribution']):+.3f})"
            for f in supporting
        )
        main_clause = (
            f"The Random Forest classified this window as {predicted_class} ({confidence:.1%} class probability share), "
            f"driven primarily by positive tree-path contributions from {sup_txt}."
        )
    else:
        main_clause = (
            f"The Random Forest classified this window as {predicted_class} ({confidence:.1%} class probability share) "
            f"from the baseline class prior and balanced multi-sensor pattern."
        )

    if opposing:
        opp = opposing[0]
        main_clause += (
            f" The strongest counter-signal was {opp['label']} "
            f"({float(opp['value']):.3f} {opp['unit']}, {float(opp['contribution']):+.3f})."
        )

    if safety_override_triggered and final_status and final_status != predicted_class:
        main_clause += (
            f" Note: Runtime safety rules overrode the classifier output to {final_status} "
            "because a deterministic operating threshold was exceeded."
        )
    return main_clause


class MotorFaultExplainer:
    """Computes exact tree-path attributions for the pretrained 8-feature Random Forest."""

    def __init__(self, predictor: MotorFaultPredictor | None = None) -> None:
        self._predictor = predictor if predictor is not None else MotorFaultPredictor()

    def explain(
        self,
        features: Mapping[str, float],
        *,
        inference: InferenceResult | None = None,
        baseline_cfg: MotorBaseline | None = None,
        baseline_stats: Mapping[str, Any] | None = None,
        final_status: str | None = None,
        safety_override_triggered: bool = False,
        recommended_action: str | None = None,
    ) -> FaultExplanationResult:
        """Compute exact per-feature positive/negative contributions for one 8-feature vector."""
        inf = inference if inference is not None else self._predictor.predict_from_features(features)
        frame = features_to_dataframe(inf.features)
        x_row = frame.to_numpy(dtype=np.float64)

        rf = self._predictor.artifact.estimator
        classes = list(self._predictor.classes)
        target_class = inf.predicted_class
        if target_class not in classes:
            raise ValueError(f"Predicted class {target_class!r} not in model classes {classes}")
        class_idx = classes.index(target_class)

        n_features = len(RF_FEATURE_NAMES)
        contributions = np.zeros(n_features, dtype=np.float64)
        base_sum = 0.0

        estimators = list(getattr(rf, "estimators_", []))
        if not estimators:
            raise RuntimeError("RandomForest estimator has no decision trees for explanation")

        for tree in estimators:
            t = tree.tree_
            path_nodes = tree.decision_path(x_row).indices
            raw_vals = t.value[:, 0, :]
            row_sums = np.sum(raw_vals, axis=1, keepdims=True)
            row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
            node_probs = raw_vals / row_sums

            base_sum += float(node_probs[path_nodes[0], class_idx])
            for parent_node, child_node in zip(path_nodes[:-1], path_nodes[1:]):
                feat_idx = int(t.feature[parent_node])
                if 0 <= feat_idx < n_features:
                    delta = float(node_probs[child_node, class_idx] - node_probs[parent_node, class_idx])
                    contributions[feat_idx] += delta

        n_trees = float(len(estimators))
        base_value = float(base_sum / n_trees)
        contributions = contributions / n_trees
        reconstructed = float(base_value + np.sum(contributions))

        contrib_map = {
            name: float(contributions[idx])
            for idx, name in enumerate(RF_FEATURE_NAMES)
        }

        raw_importances = getattr(rf, "feature_importances_", None)
        if raw_importances is not None and len(raw_importances) == n_features:
            global_imp = {name: float(raw_importances[idx]) for idx, name in enumerate(RF_FEATURE_NAMES)}
        else:
            global_imp = {name: 0.0 for name in RF_FEATURE_NAMES}

        top_features = sorted(
            [
                {
                    "feature": name,
                    "label": _FEATURE_LABELS[name],
                    "unit": _FEATURE_UNITS[name],
                    "value": float(inf.features[name]),
                    "contribution": float(contrib_map[name]),
                    "abs_contribution": float(abs(contrib_map[name])),
                    "direction": "supports" if contrib_map[name] >= 0.0 else "opposes",
                    "global_importance": float(global_imp[name]),
                }
                for name in RF_FEATURE_NAMES
            ],
            key=lambda item: item["abs_contribution"],
            reverse=True,
        )

        cfg = baseline_cfg if baseline_cfg is not None else MotorBaseline()
        sensor_obs = _collect_sensor_observations(
            inf.features,
            baseline_cfg=cfg,
            baseline_stats=baseline_stats,
        )
        summary = _build_explanation_summary(
            predicted_class=target_class,
            confidence=inf.confidence,
            final_status=final_status,
            safety_override_triggered=safety_override_triggered,
            top_features=top_features,
        )
        next_action = (
            recommended_action
            or _DEFAULT_ACTION_BY_CLASS.get(final_status or target_class)
            or _DEFAULT_ACTION_BY_CLASS.get(target_class, "Continue monitoring motor condition.")
        )

        return FaultExplanationResult(
            predicted_class=target_class,
            confidence=float(inf.confidence),
            method="rf_tree_path_decomposition",
            shap_available=SHAP_AVAILABLE,
            base_value=base_value,
            reconstructed_probability=reconstructed,
            feature_contributions=contrib_map,
            global_feature_importances=global_imp,
            top_features=top_features,
            sensor_observations=sensor_obs,
            explanation_summary=summary,
            recommended_next_action=next_action,
        )
