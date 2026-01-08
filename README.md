# GDVA CSI Benchmark

## Clustering Algorithm Evaluation: CSI vs Other Internal Validity Indices

This repository contains a comprehensive benchmark experiment comparing **CSI (Core Separation Index)** with other internal clustering validity indices for optimal delta parameter selection in density-based clustering.

---

## 📋 Overview

The **YadroSegmentation** algorithm is a graph-based density clustering method that uses a `delta` parameter to identify core pixels. Selecting the optimal `delta` value is crucial for achieving high-quality clustering results.

This benchmark evaluates **6 internal validity indices** for their effectiveness in selecting the optimal `delta` parameter:

| Index | Description | Optimization |
|-------|-------------|--------------|
| **CSI** | Core Separation Index (proposed) | Maximize |
| **Silhouette** | Silhouette Coefficient | Maximize |
| **Dunn** | Dunn Index | Maximize |
| **DVI1** | Density Variation Index 1 | Maximize |
| **DVI2** | Density Variation Index 2 | Minimize |
| **DVI3** | Density Variation Index 3 | Minimize |

---

## 📁 Repository Structure

```
gdva_csi_benchmark/
├── csi_benchmark_experiment.py    # Main experiment script
├── segmentation_v1_2.py           # YadroSegmentation algorithm
├── datasets/
│   └── real-world/                # 24 real-world ARFF datasets
│       ├── iris.arff
│       ├── wine.arff
│       ├── glass.arff
│       └── ...
├── results/
│   ├── summary_results.csv        # Summary statistics
│   ├── results_per_dataset.csv    # Per-dataset detailed results
│   ├── statistical_tests.csv      # Friedman test results
│   ├── comparison_bar_chart.png   # Mean ARI/NMI comparison
│   ├── comparison_boxplot.png     # Distribution of scores
│   ├── cd_diagram_ari.png         # Critical Difference diagram (ARI)
│   ├── cd_diagram_nmi.png         # Critical Difference diagram (NMI)
│   └── final_report.txt           # Detailed experiment report
└── README.md
```

---

## 🚀 Getting Started

### Requirements

```bash
pip install numpy pandas scipy scikit-learn matplotlib networkx kneed
```

### Running the Experiment

```bash
python csi_benchmark_experiment.py
```

This will:
1. Load all datasets from `datasets/` directory
2. For each dataset, run the segmentation algorithm with 10 delta values (0.05 to 0.95)
3. Evaluate each delta using all 6 internal validity indices
4. Compare against ground truth using **ARI** (Adjusted Rand Index) and **NMI** (Normalized Mutual Information)
5. Perform statistical analysis (Friedman test)
6. Generate visualizations and save results

---

## 📊 Experiment Methodology

### Algorithm Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `delta` | 0.05 - 0.95 (10 values) | Threshold for core pixel identification |
| `beta` | 5 | Minimum consecutive high R_t values |
| `epsilon` | 0.85 | Graph edge threshold |
| `theta` | 0.1 | Low weight edge threshold |
| `lambda` | 0.5 | Segment expansion similarity threshold |

### Evaluation Metrics

- **ARI (Adjusted Rand Index)**: Measures clustering agreement with ground truth, adjusted for chance
- **NMI (Normalized Mutual Information)**: Measures mutual information between predicted and true labels

### Statistical Analysis

- **Friedman Test**: Non-parametric test for comparing multiple algorithms across multiple datasets
- **Critical Difference Diagram**: Visualizes significant differences using Nemenyi post-hoc test

---

## 📈 Results

### Key Findings

The experiment evaluates which internal validity index is most effective at selecting the optimal delta parameter that leads to the best clustering results (as measured by ARI and NMI against ground truth).

Results are saved in the `results/` directory:

- **summary_results.csv**: Mean, Std, Median for each method
- **results_per_dataset.csv**: Detailed per-dataset results
- **statistical_tests.csv**: Friedman test statistics and p-values

### Visualizations

| File | Description |
|------|-------------|
| `comparison_bar_chart.png` | Bar chart comparing mean ARI/NMI across methods |
| `comparison_boxplot.png` | Box plots showing score distributions |
| `cd_diagram_ari.png` | Critical Difference diagram for ARI ranking |
| `cd_diagram_nmi.png` | Critical Difference diagram for NMI ranking |

---

## 🔬 YadroSegmentation Algorithm

The `segmentation_v1_2.py` file implements the **YadroSegmentation** class with the following key methods:

```python
from segmentation_v1_2 import YadroSegmentation

# Initialize
seg = YadroSegmentation(data, epsilon=0.85)

# Create weighted graph
seg.create_graph_with_weights()

# Compute density variation sequence
seg.compute_density_variation_sequence()

# Identify core pixels
core_pixels = seg.identify_core_pixels(seg.Dt_sequence, seg.Mt_sequence, delta=0.5, beta=5)

# Partition core pixels into segments
core_segments = seg.partition_core_pixels(seg.G, core_pixels, theta=0.1)

# Expand segments to include all points
segments, low_confidence = seg.expand_segments(seg.G, seg.Mt_sequence, core_segments, lambda_value=0.5)

# Compute internal validity indices
csi = seg.compute_CSI(seg.G, core_segments)
dvi1, dvi2, dvi3 = seg.compute_DVI(seg.G, segments)

# Full pipeline
segments, core_segments, low_conf = seg.full_pipeline(delta=0.5, beta=5, visualize=True)

# Find optimal delta using specific metric
optimal_delta = seg.find_optimal_delta(metric='csi')  # or 'silhouette', 'dunn', 'dvi1', 'dvi2', 'dvi3'
```

---

## 📚 Datasets

The benchmark uses **real-world datasets** from the UCI Machine Learning Repository in ARFF format:

| Dataset | Samples | Features | Classes |
|---------|---------|----------|---------|
| iris | 150 | 4 | 3 |
| wine | 178 | 13 | 3 |
| glass | 214 | 9 | 6 |
| ecoli | 336 | 7 | 8 |
| yeast | 1484 | 8 | 10 |
| segment | 2310 | 19 | 7 |
| ... | ... | ... | ... |

**Total**: 24 real-world datasets

---

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@misc{gdva_csi_benchmark,
  title={GDVA CSI Benchmark: Comparing Internal Validity Indices for Density-Based Clustering},
  author={Rifqat},
  year={2025},
  url={https://github.com/rifqat/gdva_csi_benchmark}
}
```

---

## 📄 License

This project is open source and available under the MIT License.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.
