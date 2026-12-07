# Digital_Twin
Digital Twin Projects

Literatures: 
- https://ieeexplore.ieee.org/document/9564181
- https://www.nature.com/articles/s41597-022-01877-3#Sec1
- https://www.springerprofessional.de/en/failure-detection-of-an-air-production-unit-in-operational-conte/18754554
- https://arxiv.org/pdf/1607.00148

Structures:
```text
datmetropt+3+dataseta/                  # Dataset.
├── Data Description_Metro.pdf
└── MetroPT3(AirCompressor).csv
output/                                 # Output directory for results.
|── analysis/                           # Outputs for the testing dataset. Excluded for now.
|   |── anomaly/
|   |── reconstruction/
|   └── baseline/
|── anomaly/                            # Outputs for analyzing the effectiveness of the model.
|── autoencoder/                        # The model and training history.
|── baseline/                           # Outputs for analyzing the effectiveness of the baseline approach.
|── gaps/                               # Outputs for analysis before training.
|── reconstruction/                     # Outputs for comparing model prediction and truth.
|── signals/                            # Figures of all the signals in 15 days interval.
|── submission 1/                       # Outputs from submission 1.
└── splits.png  
report/                      
requirements/                           # Environment, packages.
├── environment.yaml
└── requirements.txt
evaluation.py                           # Script for evaluating the testing dataset.
gap_analysis.py                         # Functions for analyszing the data before training.
lstm_autoencoder.py                     # Main script. 
metroPT3.py                             # Code for submission 1.
testing_functions.py                    # Only for testing purposes, should not be called.
utils.py                                # Utility functions.
README.md
```

Usage:
- CUDA is used for training the model, though cpu should be compatible.
- Required packages are listed in `requirements/`. `pytorch` may need to be installed separately with `pip`.
- Calling `lstm_autoencoder.py` will output everything within `output/` except `analysis/` and `submission 1/`.
- If the model is saved in `.kears` format, direcly calling `evaluation.py` will yeild everything inside `analysis/` for the testing dataset, including the outputs from the model and the baseline approach.
- All the file paths can be defined in the beginning of the `lstm_autoencoder.py` (main block) and `evaluation.py`, and are relative to the current working directory.
- All the constants can be defined the same way as the file paths.