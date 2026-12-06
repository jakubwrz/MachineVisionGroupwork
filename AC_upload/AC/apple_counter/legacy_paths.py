"""find address when documents move
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

# old prefix -> new prefix (longest first)
LEGACY_MOVES = [
    ('datasets/yolo_tiled', 'datasets/20261115_002108_yolo_tiled'),
    ('datasets/yolo', 'datasets/20261113_213340_yolo'),
    ('datasets/test_data', 'Apple Dataset/test_data'),
    ('datasets/counting', 'Apple Dataset/counting'),
    ('datasets/detection', 'Apple Dataset/detection'),
    ('yolo_cls/data', 'datasets/20261126_091625_yolo_cls'),
    ('yolo_cls/runs/yolo11n_cls2', 'models/20261126_091826_yolo11n_cls2'),
    ('yolo_cls/runs/yolo11n_cls', 'models/20261126_193023_yolo11n_cls'),
    ('yolo_cls/results', 'results/20261126_193651_yolo_cls'),
    ('yolo_cls/weights', 'models/pretrained'),
    ('runs/counting_pre_audit', 'models/20261113_213315_counting_pre_audit'),
    ('runs/counting', 'models/20261114_025857_counting'),
    ('runs/detector_s_tiled', 'models/20261115_004748_detector_s_tiled'),
    ('runs/detector', 'models/20261113_215225_detector'),
    ('results/detection_validation_1280', 'results/20261114_025932_detection_validation_1280'),
    ('results/detection_validation_960', 'results/20261114_025127_detection_validation_960'),
    ('results/detection', 'results/20261114_030046_detection'),
    ('results/counting', 'results/20261114_030139_counting'),
    ('results/baseline_pre_audit', 'results/20261113_213706_baseline_pre_audit'),
    ('results/baseline', 'results/20261114_025155_baseline'),
    ('results/figures', 'results/20261114_030141_figures'),
    ('results/optimization', 'results/20261115_082319_optimization'),
    ('audits', 'results/20261113_213506_audit'),
    ('demo', 'eval_apples/demo'),
    ('optimization_protocol.json', 'models/20261115_004748_detector_s_tiled/optimization_protocol.json'),
    ('audit_counting_split_policy.json', 'annotations/audit_counting_split_policy.json'),
    ('yolo11n.pt', 'models/pretrained/yolo11n.pt'),
    ('yolo11s.pt', 'models/pretrained/yolo11s.pt'),
]
_ABS_OLD_ROOT = re.compile(r'^[A-Za-z]:[\\/]+AC[\\/]+', re.IGNORECASE)


def translate(value):
    """Map one stored path string to the current layout; other strings are returned unchanged."""
    if not isinstance(value, str) or not value:
        return value
    text = value.replace('\\', '/')
    match = _ABS_OLD_ROOT.match(text)
    if match:
        text = text[match.end():]
    elif Path(value).is_absolute():
        return value
    for old, new in LEGACY_MOVES:
        if text == old or text.startswith(old + '/'):
            text = new + text[len(old):]
            break
    # an old absolute path stays absolute, but under wherever the project lives now
    return (ROOT / text).as_posix() if match else (text if text != value.replace('\\', '/') else value)


def translate_record(obj):
    """Recursively translate path strings inside a loaded JSON record."""
    if isinstance(obj, dict):
        return {key: translate_record(item) for key, item in obj.items()}
    if isinstance(obj, list):
        return [translate_record(item) for item in obj]
    return translate(obj)
