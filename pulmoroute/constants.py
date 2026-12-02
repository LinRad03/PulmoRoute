"""Frozen four-expert protocol constants."""

MODEL = "M2_FULL"
EXPERTS = ("E0", "E1", "E2", "E3")
SEEDS = tuple(range(40, 91, 5))
THRESHOLD = 0.50
CASE_FIELDS = ("case_id", "source_volume_name", "patient_key")

LABELS = (
    'Medical material',
    'Arterial wall calcification',
    'Cardiomegaly',
    'Pericardial effusion',
    'Coronary artery wall calcification',
    'Hiatal hernia',
    'Lymphadenopathy',
    'Emphysema',
    'Atelectasis',
    'Lung nodule',
    'Lung opacity',
    'Pulmonary fibrotic sequela',
    'Pleural effusion',
    'Mosaic attenuation pattern',
    'Peribronchial thickening',
    'Consolidation',
    'Bronchiectasis',
    'Interlobular septal thickening',
)
