#!/usr/bin/env python3
from typing import Dict, List, Any

DATA_DIRECTORY = "./"
FIGURES_DIR = "./figures/"

COLORS = [
    "#F1E6DE",
    "#E6DBD3",
    "#DA6B87",
    "#7D233C",
    "#252224",
]
BG_COLOR = "#F1E6DE"
DENGUE_COLOR = "#DA6B87"
# DENGUE_COLOR = "#7D233C"
CHIKUNGUNYA_ALT_COLOR = "#252224"
CHIKUNGUNYA_COLOR = "#7D233C"

COLUMN_RENAME_MAP: Dict[str, str] = {
    'DT_SIN_PRI': 'date_first_symptoms',
    'COMUNINF': 'infection_municipality',
    'COUFINF': 'infection_state',
    'ID_MN_RESI': 'residence_municipality',
    'SG_UF': 'residence_state',
    'NDUPLIC_N': 'case_id',
    'CLASSI_FIN': 'final_classification',
    'CRITERIO': 'confirmation_criteria'
}

COLUMNS_TO_KEEP: List[str] = list(COLUMN_RENAME_MAP.keys())

DTYPES_MAP: Dict[str, str] = {
    'infection_municipality': 'category',
    'infection_state': 'category',
    'residence_municipality': 'category',
    'residence_state': 'category',
    'case_id': 'string',
    'final_classification': 'category',
    'confirmation_criteria': 'category'
}

CATEGORY_RENAME_MAP: Dict[str, Dict[str, str]] = {
    'final_classification': {
        'Inconclusivo': 'inconclusive',
        'Dengue clássico': 'dengue_uncomplicated',
        'Dengue com complicações': 'dengue_complicated',
        'Descartado': 'discarded',
        'Chikungunya': 'chikungunya'
    },
    'confirmation_criteria': {
        'Clínico epidemiológico': 'clinical-epidemiological',
        'Laboratório': 'laboratory-confirmed',
        'Em investigação': 'under_investigation'
    }
}

# ------------------------------------------------------------


CONFIRMED_COLS = [
    "ID_AGRAVO", # Disease/Aggravation Code and Name
    "CLASSI_FIN", # Final Classification
    "CRITERIO", # Confirmation Criterion
    "SOROTIPO", # Serotype
    "RES_CHIKS1", # Chikungunya IgM Sero 1 Result
    "RES_CHIKS2", # Chikungunya IgM Sero 2 Result
    "RESUL_SORO", # Dengue IgM Result
    "RESUL_PRNT", # PRNT Result
    "RESUL_NS1", # NS1 Result
    "RESUL_VI_N", # Viral Isolation Result
    "RESUL_PCR_", # RT-PCR Result
    "HISTOPA_N", # Histopathology Result
    "IMUNOH_N", # Immunohistochemistry Result
    "LACO", # Tourniquet Test
]

SYMPTOMS = [
    "FEBRE", # Fever
    "MIALGIA", # Myalgia
    "CEFALEIA", # Headache
    "EXANTEMA", # Rash
    "VOMITO", # Vomiting
    "NAUSEA", # Nausea
    "DOR_COSTAS", # Back Pain
    "CONJUNTVIT", # Conjunctivitis
    "ARTRITE", # Arthritis
    "ARTRALGIA", # Arthralgia
    "PETEQUIA_N", # Petechiae
    "LEUCOPENIA", # Leukopenia
    "DOR_RETRO", # Retro-orbital Pain
]

ALARM_SYMPTOMS = [
    "ALRM_HIPOT", # Hypotension
    "ALRM_PLAQ", # Platelet Drop
    "ALRM_VOM", # Persistent Vomiting
    "ALRM_SANG", # Mucosal Bleeding
    "ALRM_HEMAT", # Increased Hematocrit
    "ALRM_ABDOM", # Abdominal Pain
    "ALRM_LETAR", # Lethargy
    "ALRM_HEPAT", # Hepatomegaly
    "ALRM_LIQ", # Fluid Accumulation
]
SEVERE_SYMPTOMS = [
    "DT_ALRM", # Date of Alarm Symptoms
    "GRAV_PULSO", # Weak Pulse
    "GRAV_CONV", # Convergent BP
    "GRAV_ENCH", # Capillary Refill Time
    "GRAV_INSUF", # Respiratory Insufficiency
    "GRAV_TAQUI", # Tachycardia
    "GRAV_EXTRE", # Cold Extremities
    "GRAV_HIPOT", # Late Hypotension
    "GRAV_HEMAT", # Hematemesis
    "GRAV_MELEN", # Melena
    "GRAV_METRO", # Profuse Metrorrhagia
    "GRAV_SANG", # CNS Bleeding
    "GRAV_AST", # AST/ALT > 1000
    "GRAV_MIOC", # Myocarditis
    "GRAV_CONSC", # Altered Consciousness
    "GRAV_ORGAO", # Other Organ Involvement
    "DT_GRAV", # Date of Severe Symptoms
]

DATE_COL = "DT_NOTIFIC"
