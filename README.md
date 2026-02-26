# QampLite, an efficient and scalable design for input embedding in quantum machine learning.

This repository contains the source code for our paper introducing the QampLite ansatz. It provides a complete pipeline for loading data, building the QampLite amplitude embedding circuit, and running an end-to-end quantum classification model.

## Project Structure

The project is organized into four main Python files:

* **`input_embedding.py`**: The core contribution of this project. This script builds the QampLite circuit and evaluates it across various data points. It is responsible for measuring ideal fidelity, noisy fidelity, and overall runtime.

* **`e2e_classification.py`**: Contains the end-to-end pipeline for the quantum classifier. This script integrates the data preparation, amplitude embedding, classifier circuit optimization, and test data inferences. 

* **`utils.py`**: A helper module responsible for the data pipeline, including loading, preprocessing, storing, and general data handling.

* **`consts.py`**: The central configuration file. It contains all the hyperparameters and constants used throughout the project. 

## Configuration

Before running the code, you can tweak the experimental setup by modifying the variables inside `consts.py`. 

Two of the most important constants you may want to experiment with are:
* **`NUM_QUBITS`**: Defines the number of qubits used for the amplitude embedding circuit.
* **`COBYLA_MAX_ITER`**: Sets the maximum number of iterations for the COBYLA optimizer when training the classifier circuit.

## Running on Real Quantum Hardware

By default, quantum circuits can be simulated locally. However, if you want to run the classification inference on actual IBM quantum hardware, you will need to set up an IBM Quantum account.

1. Create a free account at [IBM Quantum Platform](https://quantum.cloud.ibm.com/).
2. Locate your API token on your account dashboard.
3. Open `e2e_classification.py`.
4. Find the `setup_ibm_account()` function.
5. Update the `token` and `instance` variables with your specific IBM credentials.

> **Note:** Never commit your actual API token to a public GitHub repository. Always keep it private or use environment variables!

## Installation

To replicate the environment and install the required dependencies, use the provided `requirements.txt` file:

```bash
pip install -r requirements.txt