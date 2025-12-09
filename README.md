# Mechanistic Interpretability Study Notebooks

A collection of Jupyter notebooks for learning mechanistic interpretability techniques with TransformerLens and GPT-2.

## Overview

This repository contains step-by-step tutorials for understanding how transformer models work internally. Each notebook focuses on a specific concept in mechanistic interpretability, with hands-on code examples and visualizations.

## Notebooks

### 1. Attention Pattern Explorer (`transformer_analysis.ipynb`)

Learn how to visualize and understand attention patterns in GPT-2. Discover how different attention heads specialize in looking at previous tokens, sentence starts, or specific patterns.

**Key Concepts:**
- Extracting attention patterns from TransformerLens
- Visualizing single heads and comparing multiple heads
- Analyzing last token attention across all heads
- Finding interesting heads by pattern type

### 2. Induction Heads Study (`induction_heads_study.ipynb`)

Study how transformers learn to copy and repeat patterns through induction heads. These heads learn "if I've seen this pattern before, continue it."

**Key Concepts:**
- Constructing classic induction prompts (e.g., "A B C A B")
- Identifying induction head candidates
- Visualizing induction behavior
- Confirming behavior across different patterns

### 3. Linear Probes on Residual Stream (`linear_probes_study.ipynb`)

Learn how simple linear classifiers can recover features like part-of-speech or sentiment from the residual stream.

**Key Concepts:**
- Collecting activations and creating labels
- Training linear probes across all layers
- Visualizing probe accuracy vs layer
- Probing for multiple features (capitalization, punctuation, etc.)

### 4. Activation Patching Study (`activation_patching_study.ipynb`)

Learn how to surgically overwrite activations to understand which layers/heads matter for specific behaviors.

**Key Concepts:**
- Defining clean and corrupted prompts
- Patching activations at different layers
- Measuring patching effects
- Creating heatmaps of layer/head importance

### 5. Superposition in a Tiny MLP (`superposition_study.ipynb`)

Understand how multiple features can share the same neurons/directions through superposition in a small MLP.

**Key Concepts:**
- Creating synthetic features
- Training a tiny MLP with fewer hidden units than features
- Inspecting hidden layer activations
- Visualizing feature-neuron correlations
- Comparing models with different capacities

### 6. Sparse Autoencoder (SAE) Features (`sae_features_study.ipynb`)

Learn how pretrained SAEs can reveal interpretable features at certain layers/hooks.

**Key Concepts:**
- Collecting activations at hook points
- Simulating SAE encoding (conceptual)
- Finding top-activating tokens for each feature
- Visualizing feature activations
- Creating feature dashboards

### 7. Steering Vectors (`steering_vectors_study.ipynb`)

Learn how to add fixed directions to the residual stream to change model behavior (e.g., make it more happy/sad, formal/informal).

**Key Concepts:**
- Collecting paired prompts (happy vs sad)
- Computing steering vectors
- Applying steering during generation
- Comparing steering at different layers
- Visualizing steering effects

### 8. Logit Lens / Direct Logit Attribution (`logit_lens_study.ipynb`)

See what each layer "thinks" the next token is by projecting the residual stream through the output matrix.

**Key Concepts:**
- Extracting residual streams at multiple layers
- Projecting through output matrix
- Tracking predictions across layers
- Visualizing how predictions evolve
- Comparing different prompts

## Setup

### Prerequisites

- Python 3.8 or higher
- Jupyter Notebook or JupyterLab

### Installation

1. Create a virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install --upgrade pip
pip install transformer-lens matplotlib seaborn torch jupyter ipykernel scikit-learn
```

3. Register the virtual environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name=mi-venv --display-name="Python (MI venv)"
```

4. Start Jupyter:

```bash
jupyter notebook
```

5. Select the "Python (MI venv)" kernel when opening notebooks.

## Usage

1. Open any notebook in Jupyter
2. Run cells sequentially from top to bottom
3. Each notebook is self-contained with explanations and code
4. Experiment with the extension challenges at the end of each notebook

## Model Information

All notebooks use GPT-2-small by default:
- 12 layers
- 12 attention heads per layer
- 144 total attention heads
- Model size: ~500MB (downloads automatically on first use)

## Key Libraries

- **TransformerLens**: Library for mechanistic interpretability
- **PyTorch**: Deep learning framework
- **Matplotlib/Seaborn**: Visualization
- **scikit-learn**: Machine learning utilities (for linear probes)

## Learning Path

Recommended order for beginners:

1. Start with `transformer_analysis.ipynb` to understand attention patterns
2. Move to `induction_heads_study.ipynb` to see pattern copying
3. Try `linear_probes_study.ipynb` to learn feature extraction
4. Explore `activation_patching_study.ipynb` for causal analysis
5. Study `superposition_study.ipynb` for feature mixing concepts
6. Advance to `sae_features_study.ipynb` for sparse features
7. Experiment with `steering_vectors_study.ipynb` for behavior modification
8. Finish with `logit_lens_study.ipynb` for prediction analysis

## Notes

- Some notebooks may take a few minutes to run (especially on first run when downloading the model)
- GPU is not required but will speed up execution
- All notebooks include extension challenges for further exploration
- Code is designed to be educational and may not be optimized for production use

## Resources

- [TransformerLens Documentation](https://github.com/neelnanda-io/TransformerLens)
- [Anthropic's Mechanistic Interpretability Research](https://www.anthropic.com/research)
- [Neel Nanda's Blog](https://www.neelnanda.io/)

## License

This educational material is provided as-is for learning purposes.

