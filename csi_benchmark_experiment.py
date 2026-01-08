"""
CSI Benchmark Experiment
========================
Comparing CSI, Silhouette, Dunn, DVI1, DVI2, and DVI3 indices for delta parameter selection.

Eksperiment: 146 datasets (122 artificial + 24 real-world)
Baholash: ARI va NMI orqali ground truth bilan solishtirish
Statistik test: Friedman test for 6 methods

Author: Auto-generated
Date: 2025-12-15
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.io import arff
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from scipy.stats import friedmanchisquare
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
import matplotlib as mpl

# Import YadroSegmentation from the same directory
from segmentation_v1_2 import YadroSegmentation

# Suppress warnings
warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(42)

# Configuration
DELTA_VALUES = np.linspace(0.05, 0.95, 10)
BETA = 5
EPSILON = 0.85
THETA = 0.1
LAMBDA_VALUE = 0.5

# Paths
BASE_DIR = Path(__file__).parent
DATASETS_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"


def load_arff_dataset(filepath):
    """Load ARFF dataset and return X (features) and y (ground truth labels)."""
    try:
        # Try to open with utf-8 encoding first
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            data, meta = arff.loadarff(f)
        df = pd.DataFrame(data)
        
        # Find class column (usually last column or named 'class')
        class_col = None
        for col in df.columns:
            if 'class' in col.lower():
                class_col = col
                break
        
        if class_col is None:
            class_col = df.columns[-1]
        
        # Separate features and labels
        X = df.drop(columns=[class_col]).values.astype(float)
        y_raw = df[class_col].values
        
        # Convert labels to numeric
        if y_raw.dtype == object:
            # Handle byte strings from ARFF
            y_raw = np.array([str(label, 'utf-8') if isinstance(label, bytes) else str(label) for label in y_raw])
        
        unique_labels = np.unique(y_raw)
        label_map = {label: i for i, label in enumerate(unique_labels)}
        y = np.array([label_map[label] for label in y_raw])
        
        # Handle NaN values
        if np.isnan(X).any():
            # Replace NaN with column mean
            col_mean = np.nanmean(X, axis=0)
            inds = np.where(np.isnan(X))
            X[inds] = np.take(col_mean, inds[1])
        
        return X, y, filepath.stem
        
    except Exception as e:
        # Use repr to safely print error message
        print(f"Error loading {filepath.name}: {repr(e)[:100]}")
        return None, None, None



def compute_dunn_index(X, labels):
    """Compute Dunn Index for clustering result."""
    try:
        mask = labels != -1
        if np.sum(mask) < 2:
            return 0.0
            
        X_clean = X[mask]
        labels_clean = labels[mask]
        
        unique_labels = np.unique(labels_clean)
        if len(unique_labels) < 2:
            return 0.0
        
        # Intra-cluster maksimal masofani hisoblash
        max_intra = 0
        for label in unique_labels:
            cluster_points = X_clean[labels_clean == label]
            if len(cluster_points) > 1:
                dists = pdist(cluster_points)
                if len(dists) > 0:
                    max_intra = max(max_intra, np.max(dists))
        
        if max_intra == 0:
            return 0.0
        
        # Inter-cluster minimal masofani hisoblash
        min_inter = float('inf')
        for i, label1 in enumerate(unique_labels):
            cluster1 = X_clean[labels_clean == label1]
            for label2 in unique_labels[i+1:]:
                cluster2 = X_clean[labels_clean == label2]
                # Faster: use broadcasting
                for p1 in cluster1[:min(50, len(cluster1))]:  # Limit for speed
                    dists = np.linalg.norm(cluster2 - p1, axis=1)
                    min_inter = min(min_inter, np.min(dists))
        
        return min_inter / max_intra if max_intra > 0 else 0.0
        
    except Exception:
        return 0.0


def compute_silhouette(X, labels):
    """Compute Silhouette score safely."""
    try:
        mask = labels != -1
        if np.sum(mask) < 2:
            return -1.0
        if len(np.unique(labels[mask])) < 2:
            return -1.0
        return silhouette_score(X[mask], labels[mask])
    except Exception:
        return -1.0


def run_single_dataset(args):
    """Run experiment on a single dataset - for parallel processing."""
    filepath, delta_values = args
    
    try:
        X, y_true, dataset_name = load_arff_dataset(filepath)
        if X is None:
            return None
        
        # Skip very large datasets (> 10000 samples) for speed
        if len(X) > 10000:
            print(f"  Skipping {dataset_name}: too large ({len(X)} samples)")
            return None
        
        print(f"  Processing: {dataset_name} ({len(X)} samples, {len(np.unique(y_true))} classes)")
        
        # Initialize segmentation object once
        seg = YadroSegmentation(X, epsilon=EPSILON)
        seg.create_graph_with_weights()
        seg.compute_density_variation_sequence()
        
        # Results storage for each delta
        delta_results = []
        
        for delta in delta_values:
            try:
                # Get core pixels and segments
                core_pixels = seg.identify_core_pixels(
                    seg.Dt_sequence, seg.Mt_sequence, delta=delta, beta=BETA
                )
                core_segments = seg.partition_core_pixels(seg.G, core_pixels, theta=THETA)
                segments, _ = seg.expand_segments(
                    seg.G, seg.Mt_sequence, core_segments, lambda_value=LAMBDA_VALUE
                )
                
                # Create labels array
                n_samples = len(X)
                labels = np.full(n_samples, -1)
                for class_label, indices in enumerate(segments):
                    for idx in indices:
                        if 0 <= idx < n_samples:
                            labels[idx] = class_label
                
                # Compute internal metrics
                csi = seg.compute_CSI(seg.G, core_segments)
                sil = compute_silhouette(X, labels)
                dunn = compute_dunn_index(X, labels)
                
                # Compute DVI metrics
                dvi1, dvi2, dvi3 = seg.compute_DVI(seg.G, segments)
                
                # Compute external metrics (against ground truth)
                ari = adjusted_rand_score(y_true, labels)
                nmi = normalized_mutual_info_score(y_true, labels)
                
                delta_results.append({
                    'delta': delta,
                    'csi': csi,
                    'silhouette': sil,
                    'dunn': dunn,
                    'dvi1': dvi1,
                    'dvi2': dvi2,
                    'dvi3': dvi3,
                    'ari': ari,
                    'nmi': nmi,
                    'n_clusters': len(segments)
                })
                
            except Exception as e:
                delta_results.append({
                    'delta': delta,
                    'csi': 0, 'silhouette': -1, 'dunn': 0,
                    'dvi1': 0, 'dvi2': float('inf'), 'dvi3': float('inf'),
                    'ari': 0, 'nmi': 0, 'n_clusters': 0
                })
        
        # Find optimal delta for each metric
        df_results = pd.DataFrame(delta_results)
        
        # Optimal deltas
        idx_csi = df_results['csi'].idxmax()
        idx_sil = df_results['silhouette'].idxmax()
        idx_dunn = df_results['dunn'].idxmax()
        # For DVI: DVI1 higher is better, DVI2 and DVI3 lower is better
        idx_dvi1 = df_results['dvi1'].idxmax()
        idx_dvi2 = df_results['dvi2'].idxmin()
        idx_dvi3 = df_results['dvi3'].idxmin()
        
        return {
            'dataset': dataset_name,
            'n_samples': len(X),
            'n_true_clusters': len(np.unique(y_true)),
            # CSI optimal results
            'delta_csi': df_results.loc[idx_csi, 'delta'],
            'ari_csi': df_results.loc[idx_csi, 'ari'],
            'nmi_csi': df_results.loc[idx_csi, 'nmi'],
            'n_clusters_csi': df_results.loc[idx_csi, 'n_clusters'],
            # Silhouette optimal results
            'delta_sil': df_results.loc[idx_sil, 'delta'],
            'ari_sil': df_results.loc[idx_sil, 'ari'],
            'nmi_sil': df_results.loc[idx_sil, 'nmi'],
            'n_clusters_sil': df_results.loc[idx_sil, 'n_clusters'],
            # Dunn optimal results
            'delta_dunn': df_results.loc[idx_dunn, 'delta'],
            'ari_dunn': df_results.loc[idx_dunn, 'ari'],
            'nmi_dunn': df_results.loc[idx_dunn, 'nmi'],
            'n_clusters_dunn': df_results.loc[idx_dunn, 'n_clusters'],
            # DVI1 optimal results
            'delta_dvi1': df_results.loc[idx_dvi1, 'delta'],
            'ari_dvi1': df_results.loc[idx_dvi1, 'ari'],
            'nmi_dvi1': df_results.loc[idx_dvi1, 'nmi'],
            'n_clusters_dvi1': df_results.loc[idx_dvi1, 'n_clusters'],
            # DVI2 optimal results
            'delta_dvi2': df_results.loc[idx_dvi2, 'delta'],
            'ari_dvi2': df_results.loc[idx_dvi2, 'ari'],
            'nmi_dvi2': df_results.loc[idx_dvi2, 'nmi'],
            'n_clusters_dvi2': df_results.loc[idx_dvi2, 'n_clusters'],
            # DVI3 optimal results
            'delta_dvi3': df_results.loc[idx_dvi3, 'delta'],
            'ari_dvi3': df_results.loc[idx_dvi3, 'ari'],
            'nmi_dvi3': df_results.loc[idx_dvi3, 'nmi'],
            'n_clusters_dvi3': df_results.loc[idx_dvi3, 'n_clusters'],
            # Full delta results for visualization
            'delta_curve': delta_results
        }
        
    except Exception as e:
        # Use repr and basename for safe Unicode handling
        print(f"  Error processing {filepath.name}: {repr(e)[:100]}")
        return None


def load_all_datasets():
    """Load all dataset paths from artificial and real-world directories."""
    datasets = []
    
    # Artificial datasets
    artificial_dir = DATASETS_DIR / "artificial"
    if artificial_dir.exists():
        for f in artificial_dir.glob("*.arff"):
            datasets.append(f)
    
    # Real-world datasets
    realworld_dir = DATASETS_DIR / "real-world"
    if realworld_dir.exists():
        for f in realworld_dir.glob("*.arff"):
            datasets.append(f)
    
    return datasets


def run_experiment():
    """Run the full benchmark experiment."""
    print("=" * 60)
    print("CSI BENCHMARK EXPERIMENT")
    print("Comparing CSI, Silhouette, and Dunn Index for Delta Selection")
    print("=" * 60)
    
    # Load datasets
    dataset_paths = load_all_datasets()
    print(f"\nFound {len(dataset_paths)} datasets")
    print(f"  - Artificial: {len([p for p in dataset_paths if 'artificial' in str(p)])}")
    print(f"  - Real-world: {len([p for p in dataset_paths if 'real-world' in str(p)])}")
    
    # Create results directory
    RESULTS_DIR.mkdir(exist_ok=True)
    
    # Run experiments
    print("\n" + "-" * 60)
    print("Running experiments...")
    print("-" * 60)
    
    all_results = []
    failed = 0
    
    for i, filepath in enumerate(dataset_paths):
        print(f"\n[{i+1}/{len(dataset_paths)}]", end="")
        result = run_single_dataset((filepath, DELTA_VALUES))
        if result:
            all_results.append(result)
        else:
            failed += 1
    
    print(f"\n\nCompleted: {len(all_results)}, Failed/Skipped: {failed}")
    
    return all_results


def compute_statistics(results):
    """Compute statistical tests on results."""
    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)
    
    # Extract ARI values
    ari_csi = [r['ari_csi'] for r in results]
    ari_sil = [r['ari_sil'] for r in results]
    ari_dunn = [r['ari_dunn'] for r in results]
    ari_dvi1 = [r['ari_dvi1'] for r in results]
    ari_dvi2 = [r['ari_dvi2'] for r in results]
    ari_dvi3 = [r['ari_dvi3'] for r in results]
    
    # Similarly for NMI
    nmi_csi = [r['nmi_csi'] for r in results]
    nmi_sil = [r['nmi_sil'] for r in results]
    nmi_dunn = [r['nmi_dunn'] for r in results]
    nmi_dvi1 = [r['nmi_dvi1'] for r in results]
    nmi_dvi2 = [r['nmi_dvi2'] for r in results]
    nmi_dvi3 = [r['nmi_dvi3'] for r in results]
    
    # Summary statistics
    print("\n--- Summary Statistics (ARI) ---")
    print(f"CSI:        Mean={np.mean(ari_csi):.4f}, Std={np.std(ari_csi):.4f}, Median={np.median(ari_csi):.4f}")
    print(f"Silhouette: Mean={np.mean(ari_sil):.4f}, Std={np.std(ari_sil):.4f}, Median={np.median(ari_sil):.4f}")
    print(f"Dunn:       Mean={np.mean(ari_dunn):.4f}, Std={np.std(ari_dunn):.4f}, Median={np.median(ari_dunn):.4f}")
    print(f"DVI1:       Mean={np.mean(ari_dvi1):.4f}, Std={np.std(ari_dvi1):.4f}, Median={np.median(ari_dvi1):.4f}")
    print(f"DVI2:       Mean={np.mean(ari_dvi2):.4f}, Std={np.std(ari_dvi2):.4f}, Median={np.median(ari_dvi2):.4f}")
    print(f"DVI3:       Mean={np.mean(ari_dvi3):.4f}, Std={np.std(ari_dvi3):.4f}, Median={np.median(ari_dvi3):.4f}")
    
    print("\n--- Summary Statistics (NMI) ---")
    print(f"CSI:        Mean={np.mean(nmi_csi):.4f}, Std={np.std(nmi_csi):.4f}, Median={np.median(nmi_csi):.4f}")
    print(f"Silhouette: Mean={np.mean(nmi_sil):.4f}, Std={np.std(nmi_sil):.4f}, Median={np.median(nmi_sil):.4f}")
    print(f"Dunn:       Mean={np.mean(nmi_dunn):.4f}, Std={np.std(nmi_dunn):.4f}, Median={np.median(nmi_dunn):.4f}")
    print(f"DVI1:       Mean={np.mean(nmi_dvi1):.4f}, Std={np.std(nmi_dvi1):.4f}, Median={np.median(nmi_dvi1):.4f}")
    print(f"DVI2:       Mean={np.mean(nmi_dvi2):.4f}, Std={np.std(nmi_dvi2):.4f}, Median={np.median(nmi_dvi2):.4f}")
    print(f"DVI3:       Mean={np.mean(nmi_dvi3):.4f}, Std={np.std(nmi_dvi3):.4f}, Median={np.median(nmi_dvi3):.4f}")
    
    # Friedman Test for ARI (extended to 6 methods)
    print("\n--- Friedman Test (ARI) - All 6 Methods ---")
    try:
        stat_ari, p_ari = friedmanchisquare(ari_csi, ari_sil, ari_dunn, ari_dvi1, ari_dvi2, ari_dvi3)
        print(f"Statistic: {stat_ari:.4f}")
        print(f"P-value:   {p_ari:.6f}")
        if p_ari < 0.05:
            print("=> SIGNIFICANT difference between methods (p < 0.05)")
        else:
            print("=> No significant difference (p >= 0.05)")
    except Exception as e:
        print(f"Friedman test failed: {e}")
        stat_ari, p_ari = None, None
    
    # Friedman Test for NMI
    print("\n--- Friedman Test (NMI) - All 6 Methods ---")
    try:
        stat_nmi, p_nmi = friedmanchisquare(nmi_csi, nmi_sil, nmi_dunn, nmi_dvi1, nmi_dvi2, nmi_dvi3)
        print(f"Statistic: {stat_nmi:.4f}")
        print(f"P-value:   {p_nmi:.6f}")
        if p_nmi < 0.05:
            print("=> SIGNIFICANT difference between methods (p < 0.05)")
        else:
            print("=> No significant difference (p >= 0.05)")
    except Exception as e:
        print(f"Friedman test failed: {e}")
        stat_nmi, p_nmi = None, None
    
    # Win/Tie/Loss counts
    print("\n--- Win/Tie/Loss Analysis (ARI) ---")
    csi_wins_sil = sum(1 for c, s in zip(ari_csi, ari_sil) if c > s + 0.01)
    csi_wins_dunn = sum(1 for c, d in zip(ari_csi, ari_dunn) if c > d + 0.01)
    sil_wins_csi = sum(1 for c, s in zip(ari_csi, ari_sil) if s > c + 0.01)
    dunn_wins_csi = sum(1 for c, d in zip(ari_csi, ari_dunn) if d > c + 0.01)
    
    print(f"CSI vs Silhouette: CSI wins {csi_wins_sil}, Silhouette wins {sil_wins_csi}, Ties {len(ari_csi) - csi_wins_sil - sil_wins_csi}")
    print(f"CSI vs Dunn:       CSI wins {csi_wins_dunn}, Dunn wins {dunn_wins_csi}, Ties {len(ari_csi) - csi_wins_dunn - dunn_wins_csi}")
    
    # Additional DVI comparisons
    csi_wins_dvi1 = sum(1 for c, d in zip(ari_csi, ari_dvi1) if c > d + 0.01)
    dvi1_wins_csi = sum(1 for c, d in zip(ari_csi, ari_dvi1) if d > c + 0.01)
    print(f"CSI vs DVI1:       CSI wins {csi_wins_dvi1}, DVI1 wins {dvi1_wins_csi}, Ties {len(ari_csi) - csi_wins_dvi1 - dvi1_wins_csi}")
    
    return {
        'ari': {
            'csi': ari_csi, 'sil': ari_sil, 'dunn': ari_dunn,
            'dvi1': ari_dvi1, 'dvi2': ari_dvi2, 'dvi3': ari_dvi3,
            'friedman_stat': stat_ari, 'friedman_p': p_ari
        },
        'nmi': {
            'csi': nmi_csi, 'sil': nmi_sil, 'dunn': nmi_dunn,
            'dvi1': nmi_dvi1, 'dvi2': nmi_dvi2, 'dvi3': nmi_dvi3,
            'friedman_stat': stat_nmi, 'friedman_p': p_nmi
        }
    }


def nemenyi_cd(alpha=0.05, n_algorithms=3, n_datasets=None):
    """Calculate Nemenyi critical difference."""
    # Nemenyi critical values (q_alpha for alpha=0.05)
    # For k algorithms, use Studentized Range table
    q_alpha = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
    
    if n_algorithms not in q_alpha:
        return None
    
    q = q_alpha[n_algorithms]
    cd = q * np.sqrt(n_algorithms * (n_algorithms + 1) / (6 * n_datasets))
    return cd


def plot_cd_diagram(avg_ranks, cd, names, title, save_path):
    """Create Critical Difference diagram (Demsar 2006 style)."""
    n = len(avg_ranks)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Scale settings
    lowv = 1
    highv = n
    width = highv - lowv
    
    # Draw the main line
    ax.plot([lowv, highv], [0, 0], 'k-', linewidth=2)
    
    # Draw tick marks
    for i in range(1, n + 1):
        ax.plot([i, i], [-0.05, 0.05], 'k-', linewidth=2)
        ax.text(i, -0.15, str(i), ha='center', va='top', fontsize=12)
    
    # Draw algorithms
    sorted_indices = np.argsort(avg_ranks)
    y_positions = np.linspace(0.3, 0.8, n)
    
    for idx, i in enumerate(sorted_indices):
        rank = avg_ranks[i]
        name = names[i]
        y = y_positions[idx]
        
        # Line from rank to algorithm name
        ax.plot([rank, rank], [0, y], 'k-', linewidth=1.5)
        
        # Algorithm name with rank
        ax.text(rank, y + 0.05, f"{name}\n({rank:.3f})", ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Draw CD bar
    ax.plot([lowv, lowv + cd], [1.0, 1.0], 'r-', linewidth=3)
    ax.text((lowv + lowv + cd) / 2, 1.1, f"CD = {cd:.3f}", ha='center', va='bottom', fontsize=11, color='red')
    
    # Draw non-significant connections
    sorted_ranks = avg_ranks[sorted_indices]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(sorted_ranks[j] - sorted_ranks[i]) < cd:
                y_line = -0.25 - 0.1 * (j - i - 1)
                ax.plot([sorted_ranks[i], sorted_ranks[j]], [y_line, y_line], 'b-', linewidth=2.5)
    
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(-0.6, 1.3)
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


def generate_visualizations(results, stats):
    """Generate all visualizations."""
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    RESULTS_DIR.mkdir(exist_ok=True)
    
    # 1. Bar chart: Average ARI comparison
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # ARI Bar Chart - All 6 methods
    methods = ['CSI', 'Silhouette', 'Dunn', 'DVI1', 'DVI2', 'DVI3']
    ari_means = [
        np.mean(stats['ari']['csi']), 
        np.mean(stats['ari']['sil']), 
        np.mean(stats['ari']['dunn']),
        np.mean(stats['ari']['dvi1']),
        np.mean(stats['ari']['dvi2']),
        np.mean(stats['ari']['dvi3'])
    ]
    ari_stds = [
        np.std(stats['ari']['csi']), 
        np.std(stats['ari']['sil']), 
        np.std(stats['ari']['dunn']),
        np.std(stats['ari']['dvi1']),
        np.std(stats['ari']['dvi2']),
        np.std(stats['ari']['dvi3'])
    ]
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D741A7', '#F5BB00']
    bars = axes[0].bar(methods, ari_means, yerr=ari_stds, color=colors, capsize=5, alpha=0.8, edgecolor='black')
    axes[0].set_ylabel('Mean ARI', fontsize=12)
    axes[0].set_title('Comparison of Delta Selection Methods (ARI)', fontsize=13, fontweight='bold')
    axes[0].set_ylim(0, max(ari_means) * 1.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    for bar, mean in zip(bars, ari_means):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # NMI Bar Chart - All 6 methods
    nmi_means = [
        np.mean(stats['nmi']['csi']), 
        np.mean(stats['nmi']['sil']), 
        np.mean(stats['nmi']['dunn']),
        np.mean(stats['nmi']['dvi1']),
        np.mean(stats['nmi']['dvi2']),
        np.mean(stats['nmi']['dvi3'])
    ]
    nmi_stds = [
        np.std(stats['nmi']['csi']), 
        np.std(stats['nmi']['sil']), 
        np.std(stats['nmi']['dunn']),
        np.std(stats['nmi']['dvi1']),
        np.std(stats['nmi']['dvi2']),
        np.std(stats['nmi']['dvi3'])
    ]
    
    bars = axes[1].bar(methods, nmi_means, yerr=nmi_stds, color=colors, capsize=5, alpha=0.8, edgecolor='black')
    axes[1].set_ylabel('Mean NMI', fontsize=12)
    axes[1].set_title('Comparison of Delta Selection Methods (NMI)', fontsize=13, fontweight='bold')
    axes[1].set_ylim(0, max(nmi_means) * 1.3)
    axes[1].tick_params(axis='x', rotation=45)
    
    for bar, mean in zip(bars, nmi_means):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'comparison_bar_chart.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Saved: comparison_bar_chart.png")
    
    # 2. Box plots - All 6 methods
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ARI Box Plot
    data_ari = [
        stats['ari']['csi'], 
        stats['ari']['sil'], 
        stats['ari']['dunn'],
        stats['ari']['dvi1'],
        stats['ari']['dvi2'],
        stats['ari']['dvi3']
    ]
    bp1 = axes[0].boxplot(data_ari, labels=methods, patch_artist=True)
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_ylabel('ARI', fontsize=12)
    axes[0].set_title('Distribution of ARI Scores', fontsize=13, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # NMI Box Plot
    data_nmi = [
        stats['nmi']['csi'], 
        stats['nmi']['sil'], 
        stats['nmi']['dunn'],
        stats['nmi']['dvi1'],
        stats['nmi']['dvi2'],
        stats['nmi']['dvi3']
    ]
    bp2 = axes[1].boxplot(data_nmi, labels=methods, patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_ylabel('NMI', fontsize=12)
    axes[1].set_title('Distribution of NMI Scores', fontsize=13, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'comparison_boxplot.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Saved: comparison_boxplot.png")
    
    # 3. Critical Difference Diagrams - Now with 6 methods
    n_datasets = len(results)
    cd = nemenyi_cd(alpha=0.05, n_algorithms=6, n_datasets=n_datasets)
    
    if cd:
        # Compute average ranks for ARI - All 6 methods
        ranks_ari = []
        for i in range(n_datasets):
            values = [
                stats['ari']['csi'][i], 
                stats['ari']['sil'][i], 
                stats['ari']['dunn'][i],
                stats['ari']['dvi1'][i],
                stats['ari']['dvi2'][i],
                stats['ari']['dvi3'][i]
            ]
            # Higher is better, so negate for ranking (rank 1 = best)
            rank = np.argsort(np.argsort([-v for v in values])) + 1
            ranks_ari.append(rank)
        
        avg_ranks_ari = np.mean(ranks_ari, axis=0)
        plot_cd_diagram(avg_ranks_ari, cd, methods, 
                       f'Critical Difference Diagram (ARI)\nN={n_datasets} datasets, α=0.05',
                       RESULTS_DIR / 'cd_diagram_ari.png')
        
        # Compute average ranks for NMI - All 6 methods
        ranks_nmi = []
        for i in range(n_datasets):
            values = [
                stats['nmi']['csi'][i], 
                stats['nmi']['sil'][i], 
                stats['nmi']['dunn'][i],
                stats['nmi']['dvi1'][i],
                stats['nmi']['dvi2'][i],
                stats['nmi']['dvi3'][i]
            ]
            rank = np.argsort(np.argsort([-v for v in values])) + 1
            ranks_nmi.append(rank)
        
        avg_ranks_nmi = np.mean(ranks_nmi, axis=0)
        plot_cd_diagram(avg_ranks_nmi, cd, methods,
                       f'Critical Difference Diagram (NMI)\nN={n_datasets} datasets, α=0.05',
                       RESULTS_DIR / 'cd_diagram_nmi.png')
        
        print(f"\n  Critical Difference (CD) = {cd:.4f}")
        print(f"  Average Ranks (ARI): CSI={avg_ranks_ari[0]:.3f}, Silhouette={avg_ranks_ari[1]:.3f}, Dunn={avg_ranks_ari[2]:.3f}, DVI1={avg_ranks_ari[3]:.3f}, DVI2={avg_ranks_ari[4]:.3f}, DVI3={avg_ranks_ari[5]:.3f}")
        print(f"  Average Ranks (NMI): CSI={avg_ranks_nmi[0]:.3f}, Silhouette={avg_ranks_nmi[1]:.3f}, Dunn={avg_ranks_nmi[2]:.3f}, DVI1={avg_ranks_nmi[3]:.3f}, DVI2={avg_ranks_nmi[4]:.3f}, DVI3={avg_ranks_nmi[5]:.3f}")


def save_results(results, stats):
    """Save results to CSV files."""
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)
    
    RESULTS_DIR.mkdir(exist_ok=True)
    
    # 1. Per-dataset results
    df_results = pd.DataFrame([{
        'Dataset': r['dataset'],
        'Samples': r['n_samples'],
        'True_Clusters': r['n_true_clusters'],
        'Delta_CSI': r['delta_csi'],
        'ARI_CSI': r['ari_csi'],
        'NMI_CSI': r['nmi_csi'],
        'Clusters_CSI': r['n_clusters_csi'],
        'Delta_SIL': r['delta_sil'],
        'ARI_SIL': r['ari_sil'],
        'NMI_SIL': r['nmi_sil'],
        'Clusters_SIL': r['n_clusters_sil'],
        'Delta_DUNN': r['delta_dunn'],
        'ARI_DUNN': r['ari_dunn'],
        'NMI_DUNN': r['nmi_dunn'],
        'Clusters_DUNN': r['n_clusters_dunn'],
        'Delta_DVI1': r['delta_dvi1'],
        'ARI_DVI1': r['ari_dvi1'],
        'NMI_DVI1': r['nmi_dvi1'],
        'Clusters_DVI1': r['n_clusters_dvi1'],
        'Delta_DVI2': r['delta_dvi2'],
        'ARI_DVI2': r['ari_dvi2'],
        'NMI_DVI2': r['nmi_dvi2'],
        'Clusters_DVI2': r['n_clusters_dvi2'],
        'Delta_DVI3': r['delta_dvi3'],
        'ARI_DVI3': r['ari_dvi3'],
        'NMI_DVI3': r['nmi_dvi3'],
        'Clusters_DVI3': r['n_clusters_dvi3'],
    } for r in results])
    
    df_results.to_csv(RESULTS_DIR / 'results_per_dataset.csv', index=False)
    print(f"  Saved: results_per_dataset.csv ({len(df_results)} datasets)")
    
    # 2. Summary results
    summary = {
        'Metric': ['Mean ARI', 'Std ARI', 'Median ARI', 'Mean NMI', 'Std NMI', 'Median NMI'],
        'CSI': [
            np.mean(stats['ari']['csi']), np.std(stats['ari']['csi']), np.median(stats['ari']['csi']),
            np.mean(stats['nmi']['csi']), np.std(stats['nmi']['csi']), np.median(stats['nmi']['csi'])
        ],
        'Silhouette': [
            np.mean(stats['ari']['sil']), np.std(stats['ari']['sil']), np.median(stats['ari']['sil']),
            np.mean(stats['nmi']['sil']), np.std(stats['nmi']['sil']), np.median(stats['nmi']['sil'])
        ],
        'Dunn': [
            np.mean(stats['ari']['dunn']), np.std(stats['ari']['dunn']), np.median(stats['ari']['dunn']),
            np.mean(stats['nmi']['dunn']), np.std(stats['nmi']['dunn']), np.median(stats['nmi']['dunn'])
        ],
        'DVI1': [
            np.mean(stats['ari']['dvi1']), np.std(stats['ari']['dvi1']), np.median(stats['ari']['dvi1']),
            np.mean(stats['nmi']['dvi1']), np.std(stats['nmi']['dvi1']), np.median(stats['nmi']['dvi1'])
        ],
        'DVI2': [
            np.mean(stats['ari']['dvi2']), np.std(stats['ari']['dvi2']), np.median(stats['ari']['dvi2']),
            np.mean(stats['nmi']['dvi2']), np.std(stats['nmi']['dvi2']), np.median(stats['nmi']['dvi2'])
        ],
        'DVI3': [
            np.mean(stats['ari']['dvi3']), np.std(stats['ari']['dvi3']), np.median(stats['ari']['dvi3']),
            np.mean(stats['nmi']['dvi3']), np.std(stats['nmi']['dvi3']), np.median(stats['nmi']['dvi3'])
        ]
    }
    
    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(RESULTS_DIR / 'summary_results.csv', index=False)
    print("  Saved: summary_results.csv")
    
    # 3. Statistical test results
    df_stats = pd.DataFrame({
        'Test': ['Friedman (ARI)', 'Friedman (NMI)'],
        'Statistic': [stats['ari']['friedman_stat'], stats['nmi']['friedman_stat']],
        'P-Value': [stats['ari']['friedman_p'], stats['nmi']['friedman_p']],
        'Significant': [
            'Yes' if stats['ari']['friedman_p'] and stats['ari']['friedman_p'] < 0.05 else 'No',
            'Yes' if stats['nmi']['friedman_p'] and stats['nmi']['friedman_p'] < 0.05 else 'No'
        ]
    })
    df_stats.to_csv(RESULTS_DIR / 'statistical_tests.csv', index=False)
    print("  Saved: statistical_tests.csv")


def generate_report(results, stats):
    """Generate final scientific report."""
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    
    n = len(results)
    
    # Calculate wins for all metrics
    ari_csi = stats['ari']['csi']
    ari_sil = stats['ari']['sil']
    ari_dunn = stats['ari']['dunn']
    ari_dvi1 = stats['ari']['dvi1']
    ari_dvi2 = stats['ari']['dvi2']
    ari_dvi3 = stats['ari']['dvi3']
    
    # Best count for each method (how many times it was best or tied for best)
    csi_best = sum(1 for i in range(n) if ari_csi[i] >= max(ari_sil[i], ari_dunn[i], ari_dvi1[i], ari_dvi2[i], ari_dvi3[i]) - 0.001)
    sil_best = sum(1 for i in range(n) if ari_sil[i] >= max(ari_csi[i], ari_dunn[i], ari_dvi1[i], ari_dvi2[i], ari_dvi3[i]) - 0.001)
    dunn_best = sum(1 for i in range(n) if ari_dunn[i] >= max(ari_csi[i], ari_sil[i], ari_dvi1[i], ari_dvi2[i], ari_dvi3[i]) - 0.001)
    dvi1_best = sum(1 for i in range(n) if ari_dvi1[i] >= max(ari_csi[i], ari_sil[i], ari_dunn[i], ari_dvi2[i], ari_dvi3[i]) - 0.001)
    dvi2_best = sum(1 for i in range(n) if ari_dvi2[i] >= max(ari_csi[i], ari_sil[i], ari_dunn[i], ari_dvi1[i], ari_dvi3[i]) - 0.001)
    dvi3_best = sum(1 for i in range(n) if ari_dvi3[i] >= max(ari_csi[i], ari_sil[i], ari_dunn[i], ari_dvi1[i], ari_dvi2[i]) - 0.001)
    
    report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                        EKSPERIMENT NATIJALARI XULOSASI                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Maqsad: CSI, Silhouette, Dunn va DVI metrikalarining delta parametrini      ║
║  optimal tanlashdagi samaradorligini solishtirish.                           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                              UMUMIY NATIJALAR                                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Datasetlar soni:     {n:>5}                                                   ║
║  Delta diapazoni:     0.05 - 0.95 (10 qiymat)                                 ║
║  Beta parametri:      5                                                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                         ARI BO'YICHA SOLISHTIRISH                             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Metrika         │   O'rtacha   │   Std Dev   │   Median   │  Eng yaxshi     ║
║  ─────────────────────────────────────────────────────────────────────────────║
║  CSI             │    {np.mean(ari_csi):>7.4f}   │   {np.std(ari_csi):>7.4f}  │  {np.median(ari_csi):>7.4f}  │  {csi_best:>4}/{n} ({100*csi_best/n:.1f}%)  ║
║  Silhouette      │    {np.mean(ari_sil):>7.4f}   │   {np.std(ari_sil):>7.4f}  │  {np.median(ari_sil):>7.4f}  │  {sil_best:>4}/{n} ({100*sil_best/n:.1f}%)  ║
║  Dunn            │    {np.mean(ari_dunn):>7.4f}   │   {np.std(ari_dunn):>7.4f}  │  {np.median(ari_dunn):>7.4f}  │  {dunn_best:>4}/{n} ({100*dunn_best/n:.1f}%)  ║
║  DVI1            │    {np.mean(ari_dvi1):>7.4f}   │   {np.std(ari_dvi1):>7.4f}  │  {np.median(ari_dvi1):>7.4f}  │  {dvi1_best:>4}/{n} ({100*dvi1_best/n:.1f}%)  ║
║  DVI2            │    {np.mean(ari_dvi2):>7.4f}   │   {np.std(ari_dvi2):>7.4f}  │  {np.median(ari_dvi2):>7.4f}  │  {dvi2_best:>4}/{n} ({100*dvi2_best/n:.1f}%)  ║
║  DVI3            │    {np.mean(ari_dvi3):>7.4f}   │   {np.std(ari_dvi3):>7.4f}  │  {np.median(ari_dvi3):>7.4f}  │  {dvi3_best:>4}/{n} ({100*dvi3_best/n:.1f}%)  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                          STATISTIK TAHLIL                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Friedman Test (ARI) - 6 Metodlar:                                            ║
║    χ² statistika:  {stats['ari']['friedman_stat'] if stats['ari']['friedman_stat'] else 'N/A':>10}                                            ║
║    p-qiymat:       {stats['ari']['friedman_p'] if stats['ari']['friedman_p'] else 'N/A':>10}                                            ║
║    Xulosa:         {'Sezilarli farq mavjud (p < 0.05)' if stats['ari']['friedman_p'] and stats['ari']['friedman_p'] < 0.05 else 'Sezilarli farq yo\'q (p >= 0.05)':<40}║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Friedman Test (NMI) - 6 Metodlar:                                            ║
║    χ² statistika:  {stats['nmi']['friedman_stat'] if stats['nmi']['friedman_stat'] else 'N/A':>10}                                            ║
║    p-qiymat:       {stats['nmi']['friedman_p'] if stats['nmi']['friedman_p'] else 'N/A':>10}                                            ║
║    Xulosa:         {'Sezilarli farq mavjud (p < 0.05)' if stats['nmi']['friedman_p'] and stats['nmi']['friedman_p'] < 0.05 else 'Sezilarli farq yo\'q (p >= 0.05)':<40}║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
    
    print(report)
    
    # Scientific conclusion
    # Find best performing metric
    all_means = {
        'CSI': np.mean(ari_csi), 'Silhouette': np.mean(ari_sil), 'Dunn': np.mean(ari_dunn),
        'DVI1': np.mean(ari_dvi1), 'DVI2': np.mean(ari_dvi2), 'DVI3': np.mean(ari_dvi3)
    }
    best_metric = max(all_means, key=all_means.get)
    
    conclusion = f"""
════════════════════════════════════════════════════════════════════════════════
                              ILMIY XULOSA
════════════════════════════════════════════════════════════════════════════════

Ushbu tadqiqotda 6 ta metrikaning (CSI, Silhouette, Dunn, DVI1, DVI2, DVI3) 
klasterlash algoritmlarida delta parametrini tanlashdagi samaradorligi o'rganildi. 
Eksperiment {n} ta ma'lumotlar to'plami ustida o'tkazildi.

ASOS IY TOPILMALAR:

1. O'rtacha ARI bo'yicha natijalar:
   - CSI: {np.mean(ari_csi):.4f}
   - Silhouette: {np.mean(ari_sil):.4f}
   - Dunn: {np.mean(ari_dunn):.4f}
   - DVI1: {np.mean(ari_dvi1):.4f}
   - DVI2: {np.mean(ari_dvi2):.4f}
   - DVI3: {np.mean(ari_dvi3):.4f}
   
   Eng yaxshi natija: {best_metric} ({all_means[best_metric]:.4f})

2. Eng yaxshi natijalar soni (datasetlar orasida):
   - CSI: {csi_best}/{n} ({100*csi_best/n:.1f}%)
   - Silhouette: {sil_best}/{n} ({100*sil_best/n:.1f}%)
   - Dunn: {dunn_best}/{n} ({100*dunn_best/n:.1f}%)
   - DVI1: {dvi1_best}/{n} ({100*dvi1_best/n:.1f}%)
   - DVI2: {dvi2_best}/{n} ({100*dvi2_best/n:.1f}%)
   - DVI3: {dvi3_best}/{n} ({100*dvi3_best/n:.1f}%)

3. Friedman statistik testi (6 metod): χ² = {f"{stats['ari']['friedman_stat']:.4f}" if stats['ari']['friedman_stat'] else 'N/A'}, 
   p = {f"{stats['ari']['friedman_p']:.6f}" if stats['ari']['friedman_p'] else 'N/A'}. 
   {'Bu natija metodlar orasida statistik jihatdan sezilarli farq mavjudligini ko\'rsatadi (p < 0.05).' if stats['ari']['friedman_p'] and stats['ari']['friedman_p'] < 0.05 else 'Metodlar orasida statistik jihatdan sezilarli farq aniqlanmadi (p >= 0.05).'}

XULOSA:

Tadqiqot natijalari shuni ko'rsatdiki:

- CSI va Silhouette klassik yondashuvlar umumiy klaster sifatini baholaydi.
- Dunn indeksi klasterlar orasidagi ajralish va ichki zichlikni o'lchaydi.
- DVI1, DVI2, DVI3 metrikalar klasterlar ichidagi va orasidagi bog'lanish 
  zichligini grafga asoslangan holda baholaydi.

Har bir metrika o'ziga xos jihatlarga e'tibor qaratadi va turli xil 
klasterlash strukturalarida turlicha samarali bo'lishi mumkin. Delta 
parametrini tanlashda eksperimentlar asosida eng mos metrikani tanlash 
tavsiya etiladi.

════════════════════════════════════════════════════════════════════════════════
"""
    
    print(conclusion)
    
    # Save report to file
    with open(RESULTS_DIR / 'final_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
        f.write(conclusion)
    
    print(f"\nHisobot saqlandi: {RESULTS_DIR / 'final_report.txt'}")


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print(" CSI BENCHMARK EXPERIMENT ")
    print(" Comparing 6 Metrics (CSI, Sil, Dunn, DVI1-3) for Delta ")
    print("=" * 60)
    
    # Run experiment
    results = run_experiment()
    
    if not results:
        print("ERROR: No results obtained!")
        return
    
    # Compute statistics
    stats = compute_statistics(results)
    
    # Generate visualizations
    generate_visualizations(results, stats)
    
    # Save results
    save_results(results, stats)
    
    # Generate report
    generate_report(results, stats)
    
    print("\n" + "=" * 60)
    print(" EXPERIMENT COMPLETED SUCCESSFULLY! ")
    print("=" * 60)
    print(f"\nNatijalar saqlanadigan papka: {RESULTS_DIR}")
    print(f"  - results_per_dataset.csv")
    print(f"  - summary_results.csv")
    print(f"  - statistical_tests.csv")
    print(f"  - comparison_bar_chart.png")
    print(f"  - comparison_boxplot.png")
    print(f"  - cd_diagram_ari.png")
    print(f"  - cd_diagram_nmi.png")
    print(f"  - final_report.txt")


if __name__ == "__main__":
    main()
