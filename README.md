# Homography Synchronization over Graphs

This project provides a framework for synchronizing $3\times3$ projective transformations (homographies) over a graph of pairwise relative measurements. It features the design, implementation, and experimental evaluation of multiple synchronization algorithms.

## Algorithms
The project covers two main families of algorithms:
- **Iterative methods** (based on Madhavan, Fusiello, and Arrigoni): Sphere (L1 geodesic mean), Euclidean, and Direction averaging, equipped with optional IRLS outlier suppression.
- **Spectral methods** (based on Schroeder, Bartoli, Georgel, and Navab): Locally Scaled Homographies (LSH) and Globally Scaled Homographies (GSH).
- **Spanning Tree Baseline**: A simple baseline approach that chains relative homographies along a BFS spanning tree.

## Core Code Components

The source code is located in the `src/` directory and consists of the following key modules:

- **`graph.py`**: The core module implementing the `Graph` class with the adjacency structure, SL(3) normalisation, all iterative averaging functions, IRLS weight computation (using a Cauchy robust function), spectral synchronization methods, and the spanning-tree baseline. It also provides tools for synthetic graph construction (e.g., random Erdős–Rényi, linear, circular, grid, and multi-lane topologies), ground-truth generation, and noise/outlier injection.
- **`mosaic.py`**: A complete image mosaicking pipeline. It handles SIFT feature extraction, GPU/CPU descriptor matching, robust homography estimation via RANSAC, graph construction, synchronization using any of the available methods, and final mosaic rendering using GPU-accelerated perspective warping.
- **`benchmark.py`**: The primary benchmarking script. It executes a suite of experiments evaluating synchronization methods against different graph sizes, noise levels, hole densities, and outlier densities. It provides consistent plotting functionality for evaluation.
- **`benchmark_noise_topology.py`**: Runs a joint noise vs. topology benchmark. It sweeps across various topologies (linear, circular, grid, multilane, random) and produces grid line plots and summary heatmaps to identify the best-performing methods under varying conditions.
- **`compress.py`**: A utility for resizing and JPEG-compressing image datasets to reduce memory usage and accelerate processing during mosaicking.

## Experimental Results

The framework was benchmarked on synthetic graphs and real images.

### 1. Varying Graph Size
As the graph grows, redundant measurements increase. Iterative and spectral methods improve, with **Sphere averaging** consistently achieving the lowest error.

![Varying Graph Size](results/benchmark/exp1_vary_nodes.png)

### 2. Varying Noise Level
With increasing noise, iterative and spectral approaches degrade more gracefully than the spanning tree, since they can exploit all edges to average out errors. Sphere maintains the best performance.

![Varying Noise Level](results/benchmark/exp2_vary_noise.png)

### 3. Varying Hole Density
As edges are removed, redundancy is lost, and all methods converge toward spanning-tree performance.

![Varying Hole Density](results/benchmark/exp3_vary_holes.png)

### 4. Varying Outlier Density
Plain iterative methods fail drastically with outlier edges. The **IRLS** wrapper (especially Sphere-IRLS) proves essential, successfully suppressing outlier influence via Cauchy reweighting.

![Varying Outlier Density](results/benchmark/exp4_vary_outliers.png)

### 5. Real Image Data
Evaluated on a dataset of sequentially captured real images. The spanning tree performs remarkably well here due to the largely linear overlap and lack of gross outliers in RANSAC estimates, minimizing the need for complex cycle correction.

![Real Data Results](results/benchmark/exp5_real_data.png)

### 6. Joint Noise $\times$ Topology Analysis
This experiment reveals that topology plays a crucial role. Linear graphs offer minimal redundancy, favoring tree methods. Grid and circular graphs offer rich loop structures beneficial to iterative/spectral methods. Sphere dominates across random, multilane, and grid topologies.

![Topology Grid](results/benchmark_noise_topology/exp_noise_topology_grid.png)

![Topology Heatmap](results/benchmark_noise_topology/exp_noise_topology_heatmap.png)

### Attempted Experiment: IRLS Norm variation
Replacing the Cauchy loss with an L1 norm (using Weiszfeld's algorithm) resulted in a faster convergence but significantly higher angular error. Due to the Gaussian nature of the underlying noise, the L2-like asymptotic behavior of the Cauchy loss yields a more optimal estimate.

![L1 Noise](results/benchmark%20L_1/l1_exp2_noise.png)

![L1 Outliers](results/benchmark%20L_1/l1_exp1_outliers.png)

### Real-Life Results
A final test using the Sphere averaging method successfully constructed a mosaic of a building in Piacenza.

![Real Life Mosaic](results/real_life_results/real_life_homography.png)

## Summary of Findings
- **Sphere averaging** is the most robust general-purpose method.
- **IRLS is essential** for handling data contaminated with outliers.
- **Graph topology deeply affects performance**: Dense graphs benefit iterative methods, while linear graphs with little redundancy limit their advantage over a spanning tree.
- **Spectral methods** are efficient but fragile to noise and outliers.
