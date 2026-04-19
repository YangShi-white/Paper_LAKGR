# LAKGR: An End-to-End Knowledge Graph Reasoning Framework for Lactic Acid Fermentation via LLM-GNN Synergy

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## Overview

**LAKGR** (Lactic Acid Knowledge Graph Reasoner) is an end-to-end framework that synergistically integrates Large Language Models (LLMs), Graph Neural Networks (GNNs), and Knowledge Graph (KG) technologies to transform unstructured scientific literature into a reasoning-capable knowledge system.

<p align="center">
  <img src="figures/framework_overview.png" alt="LAKGR Framework Overview" width="800"/>
</p>

### Key Features

- **LLM-driven Extraction**: Automated entity-relation extraction from 53,760 scientific abstracts, yielding 752,343 entities and 511,470 relations
- **GNN-based Completion**: Hyperparameter-optimized RGCN for link prediction (validation AUC = 0.98), uncovering latent associations absent from source literature
- **RAG-powered QA**: Knowledge graph-augmented Retrieval-Augmented Generation system achieving 98.5% accuracy on domain-specific queries
- **Hallucination Elimination**: Effectively mitigates factual biases and citation fabrication prevalent in standalone LLMs

## Repository Structure

```
Paper_LAKGR/
├── 01_data_preprocessing/          # Literature data cleaning and standardization
│   └── Data_clean.ipynb
├── 02_annotation_and_evaluation/   # Gold standard annotation and model evaluation
│   ├── gold_standard/              # Human-annotated ground truth
│   │   └── gold_standard.json
│   ├── kappa_analysis/             # Inter-annotator agreement (Kappa)
│   │   ├── kappa.ipynb
│   │   └── [1-6].json             # Annotations from 6 domain experts
│   └── f1_evaluation/             # LLM extraction quality (F1-score)
│       ├── F1.ipynb
│       └── *.json                 # Outputs from 9 evaluated LLMs
├── 03_entity_extraction/           # LLM-based entity-relation extraction
│   ├── verification_50/           # Verification on 50 publications
│   │   └── Entity_extraction_verification.ipynb
│   └── full_extraction/           # Full-scale extraction (53,760 abstracts)
│       └── All_Entity.ipynb
├── 04_knowledge_graph/             # Knowledge graph construction and analysis
│   ├── graph_construction/        # Entity-relation merging into global KG
│   │   └── merged_knowledge_graph.ipynb
│   └── entity_analysis/           # Statistical analysis and visualization
│       └── Analysis_of_entity_Relationships.ipynb
├── 05_gnn_completion/              # GNN-based knowledge graph completion
│   ├── GNN.ipynb                  # RGCN training, Optuna optimization, link prediction
│   └── predictions_20251122_010415.json
├── 06_literature_traceability/     # Literature provenance enrichment
│   └── Literature_traceability.ipynb
├── 07_rag_system/                  # RAG-based question answering
│   └── RAG.ipynb
├── 08_framework_evaluation/        # Systematic evaluation (KG+LLM vs baseline)
│   ├── Questions_Automatic_Testing.ipynb
│   └── 200_questions.json         # Evaluation benchmark (100 MCQ + 100 TFQ)
├── data/
│   └── sample/
│       └── 50_cleaned.csv         # Sample dataset (50 publications)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Pipeline Overview

The LAKGR framework operates through the following sequential stages:

| Stage | Directory | Description |
|-------|-----------|-------------|
| **1. Data Preprocessing** | `01_data_preprocessing/` | Clean and deduplicate 65,083 WoS records → 53,760 valid publications |
| **2. Gold Standard** | `02_annotation_and_evaluation/` | Manual annotation by 6 experts (Kappa > 0.80), F1 evaluation of 9 LLMs |
| **3. Entity Extraction** | `03_entity_extraction/` | Deploy optimal LLM (qwen_plus, F1=0.883) for large-scale extraction |
| **4. KG Construction** | `04_knowledge_graph/` | Merge extractions into a global knowledge graph, statistical analysis |
| **5. GNN Completion** | `05_gnn_completion/` | RGCN link prediction to discover latent entity associations |
| **6. Traceability** | `06_literature_traceability/` | Enrich KG with source literature metadata (titles, DOIs) |
| **7. RAG System** | `07_rag_system/` | KG-augmented RAG QA system with Llama 3.1-8B |
| **8. Evaluation** | `08_framework_evaluation/` | Benchmark on 200 domain queries: KG+LLM vs standalone LLM |

## Installation

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended for GNN training)
- [Ollama](https://ollama.ai/) (for local LLM inference in RAG and evaluation)

### Setup

```bash
git clone https://github.com/YangShi-white/Paper_LAKGR.git
cd Paper_LAKGR
pip install -r requirements.txt
```

### Additional Setup for PyTorch Geometric

```bash
# Install PyTorch Geometric (adjust CUDA version as needed)
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
pip install torch-geometric
```

### Ollama Setup (for RAG and Evaluation)

```bash
# Install Ollama and pull required models
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

## Data Availability

Due to file size constraints, large intermediate data files are not included in this repository. These can be regenerated by running the pipeline sequentially:

| File | Size | Generated By | Required For |
|------|------|-------------|--------------|
| `all-65083.csv` | ~100 MB | Web of Science export | Stage 1 |
| `all-65083_cleaned.csv` | ~87 MB | `01_data_preprocessing/` | Stage 3 |
| `All_Entity.json` | ~212 MB | `03_entity_extraction/` | Stage 4 |
| `merged_knowledge_graph.json` | ~122 MB | `04_knowledge_graph/` | Stage 5 |
| `completed_knowledge_graph_Finally.json` | ~122 MB | `05_gnn_completion/` | Stage 6 |
| `rag_knowledge_base_compressed_indented.json` | ~438 MB | `06_literature_traceability/` | Stage 7, 8 |
| `best_kg_model_*.pth` | ~351 MB | `05_gnn_completion/` | Model checkpoint |

The raw bibliographic data (`all-65083.csv`) can be obtained from the [Web of Science](https://www.webofscience.com/) using the search query `TS = "lactic acid fermentation"`.

## Entity Schema

The framework defines 7 entity types and 6 relation types:

**Entity Types:**
- `Microorganism` — Microbial strains (e.g., *Lactobacillus*, *Bacillus*)
- `Substrate` — Carbon/nitrogen sources (e.g., glucose, corn stover)
- `Product` — Fermentation products (e.g., lactic acid, L-lactic acid)
- `Production Process` — Fermentation methods (e.g., SSF, fed-batch)
- `Production Conditions` — Operational parameters (e.g., pH, temperature)
- `Yield` — Quantitative outputs (e.g., 120 g/L, 95% conversion)
- `Product Application` — End-use applications (e.g., PLA, food preservative)

**Relation Types:**
- `produced_by` — Product ↔ Microorganism
- `uses_substrate` — Process ↔ Substrate
- `derived_from` — Product ↔ Substrate
- `has_yield` — Process ↔ Yield
- `applied_in` — Product ↔ Application
- `performed_under` — Process ↔ Conditions

## Configuration

For LLM-based extraction (Stages 3), set your API key:

```bash
export DASHSCOPE_API_KEY="your-api-key-here"
```

Then update the API key reference in the extraction notebooks accordingly.

## Citation

If you find this work useful, please cite:

```bibtex
@article{shi2026lakgr,
  title={LAKGR: An End-to-End Knowledge Graph Reasoning Framework for Lactic Acid Fermentation via LLM-GNN Synergy},
  author={Shi, Yang and Wang, Xiaoxia and Wang, Shijie and Jin, Siyu and Zhou, Jiali and Zhang, Yalei and Shen, Zheng},
  journal={Expert Systems with Applications},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- **Yang Shi** — Tongji University
- **Zheng Shen** (Corresponding author) — shenzheng@tongji.edu.cn
