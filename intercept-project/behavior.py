from typing import Dict

def extract_behavioral_features(behavior_data: Dict[str, float]) -> Dict[str, float]:
    """
    Extract and normalize behavioral signals from desktop monitoring.
    Expected signals might include:
    - wpm: Words per minute typed.
    - copy_paste_count: Number of times text was pasted.
    - latency_ms: Delay before answering.
    """
    # Simple normalization/defaults
    return {
        "wpm": float(behavior_data.get("wpm", 0.0)),
        "copy_paste_count": float(behavior_data.get("copy_paste_count", 0)),
        "latency_ms": float(behavior_data.get("latency_ms", 1000.0)),
    }

def merge_features(text_features: Dict[str, float], behavior_features: Dict[str, float]) -> Dict[str, float]:
    """
    Combine linguistic text features with continuous behavioral signals.
    """
    merged = {}
    merged.update(text_features)
    # Prefix behavior features to keep them distinct if needed
    for k, v in behavior_features.items():
        merged[f"behavior_{k}"] = v
    return merged
