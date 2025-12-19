# 📦 Single Retailer Inventory Optimization (DQN)

This project implements an inventory optimization solution for a single retailer using **Deep Q-Network (DQN)**, a reinforcement learning algorithm. The core objective is to learn an optimal ordering policy to maximize cumulative profit by balancing sales revenue, ordering costs (fixed and variable), and holding costs.

## 🚀 Project Overview

The system is structured around the standard Reinforcement Learning paradigm: an **Agent** interacts with an **Environment**.

* **Environment (`inv_opt_env.py`):** Simulates the retail inventory system, managing inventory levels, orders, demand, and calculating profit (reward).
* **Agent (`agent.py`):** Implements the DQN algorithm to decide the optimal order quantity based on the current state.
* **Q-Network (`q_network.py`):** Defines the neural network architecture used by the Agent to estimate Q-values.
* **Main (`main.py`):** Sets up the simulation, trains the agent, and visualizes the results.

## 📋 Directory Structure

```
SingleRetailer/
├── agent.py               # The DQN Agent implementation (with Replay Buffer)
├── inv_opt_env.py         # The custom Inventory Optimization Environment
├── main.py                # Main script for training and visualization
├── q_network.py           # PyTorch definition of the Q-Network (Deep Neural Network)
└── .gitignore             # Standard Python ignore file

```

---