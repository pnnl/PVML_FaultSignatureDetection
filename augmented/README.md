# Synthetic Signature Generation for Augmented Dataset

This directory, `augmented`, contains the scripts to generate synthetic signatures to create augmented dataset. 

## Overview

The primary goal of this workflow is to:

1.  Read in the normalized fault signatures data.
2.  Use Synthetic Data Vault (SDV) python library to train a Synthesizer to generate synthetic data.
3.  Generate synthetic data using the trained and validated model.
4.  If needed use a rolling average to smoothen the signatures.

## Directory Structure and Components

The `augmented` module is organized as follows:

```
augmented/
├── CTGAN.ipynb          # Core python script to generate synthetic data.
├── rolling_Avg.ipynb	 # Supplement python script to generate rolling average signatures. 
```

### Key Scripts:

- **`CTGAN.ipynb`**:

  - This is the core python script which uses SDV library to generate synthetic signatures.
  - It reads the normalized fault signatures data which is available in the input folder and creates a metadata for SDV. 
  - Next it creates a synthesizer based on the metadata and trains the synthesizer using the tabular signature data.
  - Once the model is trained, it saves the trained model as .pkl file.
  - Using the trained model, synthetic signatures are generated. 

- **`rolling_Avg.ipynb`**:

  - This script can be used if the user wants to smoothen the generated synthetic signatures.  
