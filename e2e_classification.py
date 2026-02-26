# this script runs the training loop for basic QML models using amplitude encoding.
# You can change datasets, classes, and model hyperparameters by changing the dictionary config

import pickle
import time
from collections import Counter

import numpy as np
from qiskit import QuantumCircuit, transpile, generate_preset_pass_manager
from qiskit.quantum_info import Pauli, SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.metrics import log_loss, accuracy_score
from sklearn.model_selection import train_test_split

from consts import *
from input_embedding import get_QampLite_qiskit, optimize
from utils import load
from qiskit_ibm_runtime import EstimatorV2 as Estimator

"""We are using the MNIST dataset for this QML classification task. 
we use the two classes 0 and 1. """
data_uploading_times = 2
service = QiskitRuntimeService()
backend = service.backend("ibm_torino")
np.random.seed(RANDOM_STATE)

def qamplite_classifier_circuit(ampl_params, params, num_qubits):
    qc = QuantumCircuit(num_qubits)
    num_classifier_layers = num_qubits
    layer_param_count = num_qubits * num_classifier_layers * 2

    for u_t in range(data_uploading_times):
        qc.compose(get_QampLite_qiskit(ampl_params, num_qubits, do_transpile=False), inplace=True)


        # Do classification
        for j in range(num_classifier_layers):
            for i in range(num_qubits):
                qc.rx(params[layer_param_count * u_t + j * num_qubits + i], i)
                qc.rz(params[layer_param_count * u_t + num_qubits * num_classifier_layers + j * num_qubits + i], i)

            for i in range(num_qubits - 1):
                qc.cx(i, i + 1)

    return qc



def batched_predict(ampls_params, params):
    """
    Builds all circuits for the batch and runs them in ONE simulator job.
    """
    circuits = []

    # 1. Build all circuits in a list
    for ampl_params in ampls_params:
        # Build the circuit using your existing function
        qc = qamplite_classifier_circuit(ampl_params, params, NUM_QUBITS)

        # Add the fast expectation instruction
        qc.save_expectation_value(Pauli('Z'), [target_qubit_index])
        circuits.append(qc)

    # 2. Transpile the whole batch at once (FAST)
    # optimization_level=0 is vital for speed during training
    t_qcs = transpile(circuits, noisy_backend, optimization_level=0)

    # 3. Run ONE job for all images (The massive speedup comes here)
    # The simulator will process these in parallel on your CPU
    job = noisy_backend.run(t_qcs, shots=1)  # shots=1 is fine for density_matrix/save_expectation
    result = job.result()

    predictions = np.zeros(len(ampls_params))

    # 4. Extract results
    for i in range(len(ampls_params)):
        # result.data(i) accesses the i-th circuit's result
        exp_val_z = result.data(i)['expectation_value']

        # Convert <Z> to Prediction
        # Formula: P(1) = (1 - <Z>) / 2
        expVal = (1 - np.real(exp_val_z)) / 2.0

        if activation == "tanh":
            pred = 1 / 2 * np.tanh(10 * (expVal - 1 / 2)) + 1 / 2
        elif activation == "identity":
            pred = expVal

        predictions[i] = pred

    return predictions



def loss(params, ampls_params):
    # Run the batched prediction helper
    predictions = batched_predict(ampls_params, params)

    # Calculate Loss
    output = log_loss(y_train, predictions, labels=[0, 1])

    # Optional: Print less frequently to save time (e.g., every 10th step)
    print(f"Current Loss: {output}")


    return output


def accuracy(ampls_params, params, labels) -> float:
    # Run the batched prediction helper
    predictions = batched_predict(ampls_params, params)

    return accuracy_score(labels, [np.round(e) for e in predictions])


def save_classifier_optimized_params(train_ampls_params, test_ampls_params):
    print("start training ")
    param_count = data_uploading_times * 2 * NUM_CLASSIFIER_LAYERS * NUM_QUBITS
    initial_params = np.random.rand(param_count)

    print("len of initial_params: ", len(initial_params))
    print("accuracy of initial random params:", accuracy(train_ampls_params, initial_params, y_train))

    result = minimize(loss, initial_params, args=(train_ampls_params), method='COBYLA',
                      bounds=[(0, 2 * np.pi) for _ in range(param_count)],
                      options={'maxiter': COBYLA_MAX_ITER})

    print("optimizer result:", result)

    print("optimizer result.x", result.x)

    filename = f"./classifier_opt_params/{NUM_QUBITS}_qubits.npy"

    # Saving the array
    np.save(filename, result.x)

    print("training_acc of optimizer params: ", accuracy(train_ampls_params, result.x, y_train))
    print("test_acc of optimizer params: ", accuracy(test_ampls_params, result.x, y_test))


# Create all the circuits
def get_all_circuits(ampls_params, num_qubits):
    circuits = []
    filename = f"./classifier_opt_params/{num_qubits}_qubits.npy"
    classifier_params = np.load(filename)

    for ampl_params in ampls_params:
        circuits.append(qamplite_classifier_circuit(ampl_params, classifier_params, num_qubits))
    return circuits

def get_all_y_test_and_ampls_params(X_train, y_train, X_test, y_test, qubit_counts):
    y_tests = {}
    train_ampls_params = {}
    test_ampls_params = {}
    for qubit_count in qubit_counts:
        print("starting the num_qubits =", qubit_count)
        # --- 3. Process Training Data (Fit and Transform) ---

        n_components = 2 ** qubit_count
        # 3a. Apply PCA to fit and transform the training data
        print(f"Fitting PCA for {n_components} components on training data...")
        pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
        X_train_pca = pca.fit_transform(X_train)
        print("explained variance", np.sum(pca.explained_variance_ratio_))

        # 3b. Make all PCA features positive
        # Compute the minimum value of each *training* PCA component
        pca_mins = X_train_pca.min(axis=0)

        # Shift PCA features to make all values non-negative
        X_train_shifted = X_train_pca - pca_mins

        # 3c. Normalize each training vector to have unit norm
        # Compute the L2 norm of each PCA vector
        norms_train = np.linalg.norm(X_train_shifted, axis=1, keepdims=True)

        # Avoid division by zero
        norms_train[norms_train == 0] = 1e-8

        # Normalize the PCA vectors
        X_train_processed = X_train_shifted / norms_train

        print("Training data processing complete.")

        # --- 4. Process Test Data (Transform Only) ---

        # 4a. Apply the *same* PCA transformation (no fitting)
        print("Transforming test data using fitted PCA...")
        X_test_pca = pca.transform(X_test)

        # 4b. Shift test data features using the *training* minimums
        X_test_shifted = X_test_pca - pca_mins
        # X_test_shifted = X_test_pca

        # 4c. Clip any remaining negative values to 0 (as requested)
        X_test_shifted_clipped = np.clip(X_test_shifted, a_min=0, a_max=None)
        # X_test_shifted_clipped = X_test_shifted

        # 4d. Normalize each test vector to have unit norm
        norms_test = np.linalg.norm(X_test_shifted_clipped, axis=1, keepdims=True)

        # Avoid division by zero
        norms_test[norms_test == 0] = 1e-8

        # Normalize the PCA vectors
        X_test_processed = X_test_shifted_clipped / norms_test

        print("Test data processing complete.")
        print("-" * 30)

        y_train[y_train == test_classes[0]] = 0
        y_train[y_train == test_classes[1]] = 1

        y_test[y_test == test_classes[0]] = 0
        y_test[y_test == test_classes[1]] = 1

        print("relabeling the classes to 0 and 1 done. ")
        print("-" * 30)

        print("Calculating the QampLite amplitudes for train data ...")
        qamplite_train_ampl_params = []
        for image in X_train_processed:
            _, opt_params = optimize(image, None, qubit_count)
            qamplite_train_ampl_params.append(opt_params)

        print("Calculating the QampLite amplitudes for test data ...")
        QampLite_test_ampl_params = []
        for image in X_test_processed:
            _, opt_params = optimize(image, None, qubit_count)
            QampLite_test_ampl_params.append(opt_params)

        train_ampls_params[qubit_count] = qamplite_train_ampl_params
        test_ampls_params[qubit_count] = QampLite_test_ampl_params
        y_tests[qubit_count] = y_test
        print("ending num qubits =", qubit_count)
    return y_tests, test_ampls_params, train_ampls_params

def send_inference_task_to_ibm_cloud(X_train, y_train, X_test, y_test):
    y_tests, ampls_params, _ = get_all_y_test_and_ampls_params(X_train, y_train, X_test, y_test, [2, 3, 4])
    circuits2 = get_all_circuits(ampls_params[2], 2)
    circuits3 = get_all_circuits(ampls_params[3], 3)
    circuits4 = get_all_circuits(ampls_params[4], 4)

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    circuits2 = [pm.run(circuit) for circuit in circuits2]
    circuits3 = [pm.run(circuit) for circuit in circuits3]
    circuits4 = [pm.run(circuit) for circuit in circuits4]

    pauli_string2 = "Z" + "I" * 1
    observable2 = SparsePauliOp.from_list([(pauli_string2, 1)])

    pauli_string3 = "Z" + "I" * 2
    observable3 = SparsePauliOp.from_list([(pauli_string3, 1)])

    pauli_string4 = "Z" + "I" * 3
    observable4 = SparsePauliOp.from_list([(pauli_string4, 1)])

    all_pubs = []
    for circuit in circuits2:
        mapped_obs = [observable2.apply_layout(circuit.layout)]
        all_pubs.append((circuit, mapped_obs))
    for circuit in circuits3:
        mapped_obs = [observable3.apply_layout(circuit.layout)]
        all_pubs.append((circuit, mapped_obs))
    for circuit in circuits4:
        mapped_obs = [observable4.apply_layout(circuit.layout)]
        all_pubs.append((circuit, mapped_obs))

    # Submit ONE job containing all 240 items
    estimator = Estimator(mode=backend)
    estimator.options.resilience_level = 1
    estimator.options.default_shots = 2000
    job = estimator.run(pubs=all_pubs)
    print(f">>> Job ID: {job.job_id()}")

    print(job.result()[0].data.evs)

def setup_ibm_account():
    QiskitRuntimeService.save_account(
        channel="ibm_cloud",
        token="REPLACE-YOUR-API-TOKEN",
        instance="REPLACE-YOUR-IBM-INSTANCE",
        overwrite=True
    )

def get_job_results(job_id: str, y_tests):
    result = service.job(job_id).result()
    hardware_simulated_res = np.array([result[i].data.evs[0] for i in range(len(result))])

    values = np.round((1 - hardware_simulated_res) / 2)

    print("2 qubits accuracy", accuracy_score(y_tests[2], values[:80]))
    print("3 qubits accuracy", accuracy_score(y_tests[3], values[80:160]))
    print("4 qubits accuracy", accuracy_score(y_tests[4], values[160:240]))
    return hardware_simulated_res

if __name__ == '__main__':
    ibm_backend = FakeBrisbane()
    with open(NOISE_MODEL_PATH, "rb") as f:
        noise_model = pickle.load(f)

    # Configure the backend for speed
    noisy_backend = AerSimulator(noise_model=noise_model, method='density_matrix')
    # warnings.filterwarnings('ignore')

    print("loading the MNIST dataset ...")
    (_, _, mnist_images, mnist_labels, _, _) = load()


    print(f"Original data shape: {mnist_images.shape}")
    print(f"Original label shape: {mnist_labels.shape}")

    # --- 1. Filter Data for Labels in test_classes ---
    print("\nFiltering for classes " + str(test_classes) + " with max dataset length of " + str(max_dataset_length))

    # Create a boolean mask for labels that are either 0 or 1
    mask = np.isin(mnist_labels, test_classes)

    # Apply the mask to both images and labels
    filtered_images = mnist_images[mask][:max_dataset_length]
    filtered_labels = mnist_labels[mask][:max_dataset_length]

    if len(filtered_labels) == 0:
        raise ValueError("No samples with requested labels found in the dataset.")

    print(f"Filtered data shape: {filtered_images.shape}")
    print(f"Filtered label shape: {filtered_labels.shape}")
    print("-" * 30)

    # --- 2. Create Train-Test Split (80/20) ---
    # We use the *filtered* data now
    # Stratify by label to ensure 0s and 1s are in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        filtered_images,
        filtered_labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=filtered_labels
    )

    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape:     {X_test.shape}")


    print("Data Count in training set: ", Counter(y_train))
    print("Data Count in test set: ", Counter(y_test))
    print("-" * 30)

    y_tests, test_ampls_params, train_ampls_params = get_all_y_test_and_ampls_params(X_train, y_train, X_test, y_test, qubit_counts=[NUM_QUBITS])

    # Run this script to save the classifier's optimized parameters to a file
    start_time = time.time()
    print("run experiment for QampLite with data uploading", data_uploading_times)
    save_classifier_optimized_params(train_ampls_params[NUM_QUBITS], test_ampls_params[NUM_QUBITS])
    print("total training time", time.time() - start_time)

    # # Uncomment the following line to send the inference task to the ibm cloud
    # setup_ibm_account()
    # send_inference_task_to_ibm_cloud(X_train, y_train, X_test, y_test)

    ## Uncomment to retrieve the job results from IBM cloud; copy your job id into the function
    # get_job_results("d6drsg954hss73ba3t40", get_all_y_test_and_ampls_params(X_train, y_train, X_test, y_test, qubit_counts=[2, 3, 4])[0])

