# Building Neural Networks and GPT from Scratch

A hands-on exploration of the foundations of modern deep learning and large language models, based on Andrej Karpathy's [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) lecture series.

This repository documents my implementations, experiments, technical notes, and exercise solutions as I progressed from fundamental neural network operations to transformer-based language models.

## What I built

- **Automatic differentiation engine (Micrograd)** — Gradient computation and backpropagation from first principles.
- **Character-level language models (Makemore)** — Bigram models, multilayer perceptrons, and hierarchical neural networks.
- **Neural network training and diagnostics** — Experiments with activations, gradients, batch normalization, and hyperparameter tuning.
- **GPT-style transformer** — Autoregressive language modeling with self-attention.
- **Tokenizer** — Byte pair encoding and text tokenization.
- **GPT-2 implementation** — Further exploration of transformer-based language modeling.

## Technologies

Python · PyTorch · Jupyter Notebooks · NumPy

## Lecture Notes & Labs

Each section contains detailed lecture notes and completed programming exercises, documenting both the implementation and the reasoning behind the underlying concepts.

Within each folder, there's a Jupyter Notebook with my notes from the lectures (e.g. "01-Lecture-Building-micrograd.ipynb") and a separate Jupyter Notebook with my lab/exercise solutions (e.g. "01-Exercises-micrograd.ipynb").

I learned a ton from going through the course and especially appreciated his pedagogical approach where everything is explained and nothing is left as an abstraction for you to just accept at face value.  I learned  more from this approach compared to lectures where you just click "run" on already (or mostly) completed Jupyter Notebooks that heavily leverage frameworks.

| **Lecture** | **Key Concepts** |
| --- | --- |
| [1 - Intro to Neural Networks and Backpropagation](01-Micrograd) | * backpropagation (with scalars) |
| [2 - Intro to Language Modeling](02-Makemore) | * intro to torch.tensor<br/> * language modeling process (training, sampling, loss evaluation)<br/> * numpy tutorial (optional) |
| [3 - MLP](03-MLP) | * multilayer perceptron (MLP) model<br/>* training<br/> * learning rate tuning<br/> * hyperparameters<br/> * evaluation<br/> * splits<br/> * under/overfitting |
| [4 - Activations & Gradients, BatchNorm](04-ActivationsGradientsBatchNorm) | * statistics of forward pass activations, backward pass gradients, pitfalls<br/> * diagnostic and visualization tools to understand network health<br/> * fragility of network training<br/> *  batch normalization |
| [5 - Backprop Ninja!](05-Backprop) | * backpropagation (with tensors)<br/> * intuition for how gradients flow and are computed |
| [6 - WaveNet](06-WaveNet) | * convolutional neural network<br/> * torch.nn<br/> * development process (reading docs, tracking tensor shapes, using notebooks and scripts) |
| [7 - Transformers](07-GPT) [Exercises](07-GPT-Exercises) | * transformer architecture<br/> * self-attention<br/> * build Generatively Pretrained Transformer (GPT) from scratch |
| [8 - Tokenizers](08-Tokenizer) | * character sets (ascii, Unicode)<br/> * encoding<br/> * decoding<br/> * byte-pair encoding (BPE)<br/> * common frameworks (tiktoken, sentencepiece) |
| [9 - Reproduce GPT-2 from scratch](09-GPT2) | * build network matching GPT-2/GPT-3 papers<br/> * intro to GPU chip architecture<br/> * scaling to multi-GPU machines using Distributed Data Parallel (DDP)<br/> * optimizations to speed up training (precision, torch.compile, FlashAttention, nice/ugly numbers)<br/> * hyperparameter tuning (AdamW, gradient clipping, learning rate scheduling, gradient accumulation)<br/> * training on Internet-scale datasets (FineWeb EDU)<br/> * evaluation and benchmarking (using HellaSwag) |

