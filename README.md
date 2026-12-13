# NLP-Project-2

Abductive Commonsense Reasoning with Transformers

## Project Overview

This project addresses **Abductive Natural Language Inference (αNLI)** on the dataset [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26) (based on ART). Given two observations and two candidate hypotheses, the task is to select the hypothesis that more plausibly explains the transition between the observations.

Three approaches are compared:

1. **BERT Random:** a randomly initialized Transformer trained from scratch on the task.
2. **BERT Pretrained:** the same BERT architecture initialized with pretrained weights and fine-tuned on the task.
3. **Qwen3-8B:** a pretrained large language model evaluated through prompt engineering without weight updates.

The primary evaluation metric is accuracy. Uniform random guessing yields an expected accuracy of 50%. The expectations defined before the experiments are documented in [`EXPECTATIONS.md`](EXPECTATIONS.md).

### AI Declaration

OpenAI ChatGPT was used throughout the project to support project planning, code generation, code review and refactoring, debugging, experiment design, prompt engineering, interpretation of results, and documentation. AI-assisted code and suggestions were adapted and tested during development. The reported metrics are based on executed experiments, not AI-generated estimates. The author is responsible for the submitted code, methodological decisions and conclusions.

Qwen3-8B is the LLM investigated in the experiments and is distinct from the AI assistance used during development.

## Dataset

| Split | Examples | Usage |
| --- | ---: | --- |
| Train | 16,801 | BERT training, selection of few-shot examples |
| Validation | 1,000 | Early stopping, hyperparameter search, prompt comparison and model selection |
| Test | 1,532 | Final evaluation and post-hoc error and dataset analysis |

Each example contains `observation_1`, `observation_2`, `hypothesis_1`, `hypothesis_2` and a label (`1` or `2`). Labels are mapped to `0` / `1` for BERT. The test set is not used for model or prompt selection.

## Preprocessing

The shared BERT preprocessing pipeline is implemented in [`src/preprocessing.py`](src/preprocessing.py):

- **Tokenization:** the same uncased WordPiece tokenizer (30,522 vocabulary entries) is used for both BERT models.
- **Input format:** two sequences are constructed per example, one for each candidate hypothesis:

  ```text
  [CLS] observation_1 hypothesis_1 observation_2 [SEP]
  [CLS] observation_1 hypothesis_2 observation_2 [SEP]
  ```

- **Padding:** dynamic padding to the longest sequence in each batch; attention masks distinguish actual tokens from padding.
- **Truncation:** disabled because the observed training and validation sequence lengths are well below the BERT limit of 512 tokens.
- **Label mapping:** labels 1 and 2 become 0 and 1, respectively.
- **Batching:** input tensors have shape `[batch_size, 2, sequence_length]`; training examples are shuffled while evaluation examples retain their order.

Qwen receives the observations and hypotheses as text in a chat-formatted prompt using its own tokenizer. Its batched inference uses left padding.

## Models

Both BERT variants use [`google/bert_uncased_L-4_H-512_A-8`](https://huggingface.co/google/bert_uncased_L-4_H-512_A-8) with Hugging Face `AutoModelForMultipleChoice`. The shared Transformer and classification head score each candidate sequence; the resulting two logits are optimized with cross-entropy loss.

| Architecture | BERT Random | BERT Pretrained |
| --- | --- | --- |
| Transformer layers | 4 | 4 |
| Hidden size | 512 | 512 |
| Attention heads | 8 | 8 |
| Feed-forward size | 2,048 | 2,048 |
| Parameters | 28,764,161 | 28,764,161 |
| Initialization | Random | Pretrained encoder, new classification head |
| Training | From scratch on ART | Fine-tuning on ART |

[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) has approximately 8.2 billion parameters and is loaded with 8-bit quantization for inference. Thinking and non-thinking modes are compared without fine-tuning the model.

## BERT Experiments

Training is implemented in [`src/training.py`](src/training.py). Manual experiments are documented in notebooks 03 and 04; automated hyperparameter search is implemented in `src/run_sweep.py` using W&B Bayesian sweeps.

- **Optimizer:** AdamW; learning rate scheduling is applied per optimization step.
- **Early stopping:** validation accuracy, patience of 3 epochs in the sweeps, maximum of 20 epochs.
- **Checkpointing:** model weights with the highest validation accuracy are saved to `checkpoints/<run_id>/best.pt`. Optimizer and scheduler states are not saved, so exact training resumption is not supported.
- **Tracking:** training and validation loss and accuracy, learning rate, epoch, and best validation accuracy are logged to W&B.
- **Seed:** 42 for the sweeps.

### Hyperparameter Search

| Hyperparameter | Random search space | Pretrained search space |
| --- | --- | --- |
| Learning rate | 5e-5, 1e-4, 3e-4 | 5e-6, 1e-5, 2e-5, 5e-5, 1e-4 |
| Batch size | 16, 32, 64 | 16, 32, 64 |
| Hidden dropout | 0.05, 0.1, 0.2, 0.3 | 0.05, 0.1, 0.2, 0.3 |
| Attention dropout | 0.05, 0.1, 0.2 | 0.05, 0.1, 0.2 |
| Weight decay | 0, 0.01, 0.1 | 0, 0.01, 0.1 |
| Scheduler | Constant, linear, cosine | Constant, linear, cosine |
| Warmup ratio | 0, 0.05, 0.1 | 0, 0.05, 0.1 |

These are the configured search spaces, not an exhaustive grid of evaluated combinations.

### Selected Configurations

| Hyperparameter | BERT Random | BERT Pretrained |
| --- | --- | --- |
| W&B run ID | `tcq4jiwa` | `h1fx4a5g` |
| Learning rate | 3e-4 | 5e-5 |
| Batch size | 64 | 64 |
| Hidden dropout | 0.05 | 0.30 |
| Attention dropout | 0.05 | 0.10 |
| Weight decay | 0.10 | 0.01 |
| Scheduler | Linear | Linear |
| Warmup ratio | 0.05 | 0.10 |
| Seed | 42 | 42 |
| Best epoch | 3 | 10 |

## LLM Experiments

Notebook [`05_llm.ipynb`](notebooks/05_llm.ipynb) compares the following prompting approaches:

| Prompt variant | Description |
| --- | --- |
| Zero-shot | Short task instruction, no demonstrations |
| Structured zero-shot | Explicit criteria: consistency, temporal order and commonsense plausibility |
| One-shot | One labeled training example |
| Two-shot | Two labeled training examples |
| Four-shot | Four labeled training examples |

| Inference setting | Non-thinking | Thinking (1,024) | Thinking (2,048) |
| --- | --- | --- | --- |
| Max. new tokens | 12 | 1,024 | 2,048 |
| Decoding | Greedy | Sampling | Sampling |
| Temperature / top-p / top-k | — | 0.6 / 0.95 / 20 | 0.6 / 0.95 / 20 |
| Batch size | 32 | 16 | 8 |

The five non-thinking variants were evaluated on all 1,000 validation examples. At the 1,024-token thinking budget, structured zero-shot was evaluated on 1,000 examples and basic zero-shot and four-shot on 250. At 2,048 tokens, all three thinking variants were evaluated on the first 250 validation examples.

### Prompt Comparison

All configurations are compared on the **same first 250 validation examples** for final selection. Invalid responses count as incorrect.

| Prompt variant | Non-thinking | Thinking (1,024) | Thinking (2,048) |
| --- | ---: | ---: | ---: |
| Zero-shot | 74.0% | 85.2% | **90.4%** |
| Structured zero-shot | 84.0% | 76.4% | 88.0% |
| One-shot | 48.4% | — | — |
| Two-shot | 57.6% | — | — |
| Four-shot | 78.8% | 63.6% | 84.0% |

The selected configuration is basic zero-shot with thinking enabled, 2,048 new tokens and batch size 8. Its validation invalid rate is 2.8% on the 250-example subset.

The original response parser rejected some otherwise valid answers containing an `Answer:` prefix. Parser v2 also accepts that format; historical raw responses were re-evaluated without rerunning inference. For thinking outputs, only the final answer after the closing thinking tag is evaluated. Raw predictions and metrics are stored as JSON, with batch-level checkpointing to support resuming interrupted inference.

## Results

Final configurations were selected using validation data before evaluating the complete held-out test set.

| Model | Validation accuracy | Validation examples | Test accuracy | Test invalid rate |
| --- | ---: | ---: | ---: | ---: |
| BERT Random | 67.60% | 1,000 | 53.46% | 0.00% |
| BERT Pretrained | 79.00% | 1,000 | 54.96% | 0.00% |
| Qwen3-8B | 90.40% | 250 | **78.85%** | 3.92% |

All test accuracies use the same 1,532 examples. Qwen's validation accuracy is based on a smaller subset and is not directly comparable to the BERT validation accuracies. Invalid LLM outputs are included in the accuracy denominator.

## Discussion

Pretrained BERT improves validation accuracy by 11.4 percentage points over randomly initialized BERT, but the improvement on the test set is only 1.50 percentage points. The two selected models use different optimized training hyperparameters, so the difference cannot be attributed exclusively to weight initialization.

Qwen3-8B achieves the best test accuracy, outperforming pretrained BERT by 23.89 percentage points without task-specific weight updates. Its larger size, pretraining and inference strategy differ substantially from BERT, so this is a comparison of approaches rather than a controlled architecture ablation.

All models show lower accuracy on test than on validation. Possible explanations include overfitting, optimistic validation-based selection and differences between dataset splits. The accuracy gap alone does not establish a distribution shift. Notebook 06 includes confusion matrices, cross-model error analysis and a post-hoc comparison of label distributions, text and token lengths, training vocabulary overlap and identical inputs across splits. These analyses are descriptive and are not used for additional tuning.

The larger thinking budget is associated with better validation results for the tested thinking variants, but the batch size also changed. The token budget's effect is therefore not isolated. Few-shot prompting did not consistently improve results with the chosen demonstrations.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `notebooks/01_data_exploration.ipynb` | Dataset structure, class distribution and text analysis |
| `notebooks/02_bert_preprocessing.ipynb` | Tokenization, input construction, dynamic padding and batching |
| `notebooks/03_bert_random.ipynb` | Randomly initialized BERT and manual experiments |
| `notebooks/04_bert_pretrained.ipynb` | Pretrained BERT and manual experiments |
| `notebooks/05_llm.ipynb` | Qwen prompting, inference, validation and test evaluation |
| `notebooks/06_final_evaluation.ipynb` | Model comparison, confusion matrices, error analysis and dataset analysis |
| `src/preprocessing.py` | Shared BERT preprocessing and DataLoaders |
| `src/training.py` | Training, evaluation, scheduling and checkpointing |
| `src/run_sweep.py` | Bayesian hyperparameter search script |
| `src/test_batch_size.py` | Optional CUDA memory and batch-size test |
| `checkpoints/` | Two selected BERT checkpoints tracked via Git LFS; other checkpoints excluded |
| `results/qwen3/` | Historical LLM validation and final test results |
| `results/final_evaluation/` | BERT evaluation results and comparative analyses |
| `EXPECTATIONS.md` | Expectations defined before experiments |
| `requirements.txt` | Python dependencies |
| `.gitattributes` | Git LFS configuration for the two selected checkpoints |

## How to Run

1. Install Git LFS, then clone the repository and create a virtual environment:

   ```bash
   git lfs install
   git clone https://github.com/marcoblum/NLP-Project-2.git
   cd NLP-Project-2
   git lfs pull
   python -m venv .venv
   ```

   Activate it on Windows (PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   On macOS/Linux:

   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   Use a CUDA-enabled PyTorch build compatible with your system for GPU experiments. Qwen's 8-bit inference also requires a compatible bitsandbytes environment and sufficient GPU memory. Select the virtual environment as your notebook kernel.

2. For new tracked experiments or optional W&B updates, authenticate and ensure access to the project:

   ```bash
   wandb login
   ```

3. Open the notebooks in order (`01` → `06`). The dataset and required pretrained model assets are downloaded from Hugging Face as needed. The notebooks are designed to reuse saved results and leave expensive experiments disabled by default.

| Notebook | Switch | Purpose |
| --- | --- | --- |
| 03 and 04 | `RUN_TRAINING` | Start a manual BERT training run |
| 05 | `RUN_VALIDATION` | Reproduce historical LLM validation experiments |
| 05 | `RUN_TEST` | Execute the selected LLM test configuration |
| 06 | `RUN_BERT_EVALUATION` | Evaluate the selected BERT checkpoints |
| 06 | `UPDATE_WANDB` | Add final test metrics to existing W&B runs |

### Experiment Environment

The BERT experiments were executed locally, while Qwen3-8B inference was executed on GPUHub because of its GPU memory requirements. GPUHub is not a project dependency: the LLM experiments can also be run locally on suitable hardware.

| Environment | BERT | Qwen3-8B |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU | NVIDIA A16 |
| PyTorch | 2.11.0+cu128 | 2.6.0+cu124 |
| Transformers | 5.24.1 | 5.27.0 |
| Accelerate | — | 1.16.0 |
| Bitsandbytes | — | 0.50.2 |

The shared `requirements.txt` lists dependencies for both approaches. Its pinned versions combine packages from the two experiment environments (including PyTorch 2.11.0 and Transformers 5.27.0); this combined environment has not been tested as a fresh installation. For closer reproduction of the original experiments, use the corresponding versions listed above and a compatible CUDA-enabled PyTorch build.

### Reproducing Experiments

For automated BERT sweeps, run the following commands from the repository root:

```bash
python -m src.run_sweep --initialization random
python -m src.run_sweep --initialization pretrained
```

The optional `--count` argument controls the number of runs (default 20); `--sweep-id` allows an existing sweep to be continued. These commands initiate new training runs. W&B Bayesian search may choose different configurations in a new sweep.

The two selected BERT checkpoints are tracked via Git LFS (approximately 110 MiB each). All other training checkpoints are excluded through `.gitignore`. To reproduce the final BERT predictions without retraining, ensure that Git LFS has downloaded the following files:

```text
checkpoints/tcq4jiwa/best.pt
checkpoints/h1fx4a5g/best.pt
```

If these checkpoints are unavailable, the saved metrics and predictions can still be analyzed without loading model weights. Notebook 06 expects `metrics.json` and `predictions.json` for each BERT run under `results/final_evaluation/<run_id>/` and for Qwen under `results/qwen3/final_test/evaluation/`. Notebook 05 also requires the historical validation JSON files under `results/qwen3/` to reproduce the prompt comparison without inference.

The final Qwen test inference took approximately 19 hours on GPUHub. Re-running it is not necessary to inspect the saved predictions. Exact numerical reproducibility across hardware and software environments is not guaranteed.

## Experiment Tracking

The BERT experiments and LLM evaluation runs are tracked with Weights & Biases in the project `NLP-Project-2`. The saved team view contains the selected BERT training and validation curves (epoch on the x-axis), corrected LLM validation metrics and final test accuracies.

**W&B Saved View:** [NLP Project 2 – Experiment Tracking](https://forge.coreweave.com/wandb/marco-blum-hochschule-luzern/NLP-Project-2?nw=kt9ll1v2xjj)

Access to the saved view depends on the project's W&B permissions.
