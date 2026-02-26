import numpy as np
from sklearn.datasets import fetch_openml
import torchvision.datasets as datasets
from consts import *
import os
from sklearn.decomposition import PCA

def get_images(dataset_type):
    # dataset_type = "CIFAR_10" | "mnist_784" | "Fashion-MNIST"
    if (dataset_type == "CIFAR_10"):

        # Download CIFAR data into the training directory
        cifar10_train = datasets.CIFAR10(root='training_data', train=True, download=True)
        gray_scale_imgs = np.array([np.array(img).mean(axis=2).flatten() / 255 for img, label in cifar10_train])

        return gray_scale_imgs.astype(np.float32), np.array([label for _, label in cifar10_train])
    else:
        # Load the MNIST and F-mnist dataset
        mnist = fetch_openml(dataset_type, version=1)
        return mnist.data.astype(np.float32).to_numpy() / 255.0, mnist.target.astype(int)


def store_three_dataset():
    """
    Checks if datasets exist in DATA_DIR.
    If not, it downloads and stores them as compressed .npz files.
    """

    # Ensure the target directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    # Define the file paths we expect to find
    cifar_path = os.path.join(DATA_DIR, 'cifar10_data.npz')
    mnist_path = os.path.join(DATA_DIR, 'mnist784_data.npz')
    fashion_path = os.path.join(DATA_DIR, 'fashion_mnist_data.npz')

    # Check if all three files already exist
    if all(os.path.exists(p) for p in [cifar_path, mnist_path, fashion_path]):
        print(f"All data files already exist in '{DATA_DIR}'. Skipping download.")
        return

    # --- Download and Store (if files are missing) ---
    print(f"One or more data files not found in '{DATA_DIR}'.")
    print("Downloading and storing data...")

    # --- 1. CIFAR-10 ---
    print("Processing CIFAR-10...")
    CIFAR_10_images, CIFAR_10_labels = get_images(CIFAR_10)
    np.savez_compressed(
        cifar_path,
        images=CIFAR_10_images,
        labels=CIFAR_10_labels
    )
    print("Saved CIFAR-10 data.")

    # --- 2. MNIST-784 ---
    print("Processing MNIST-784...")
    MNIST_784_images, MNIST_784_labels = get_images(MNIST_784)
    np.savez_compressed(
        mnist_path,
        images=MNIST_784_images,
        labels=MNIST_784_labels
    )
    print("Saved MNIST-784 data.")

    # --- 3. Fashion-MNIST ---
    print("Processing Fashion-MNIST...")
    FASHION_MNIST_images, FASHION_MNIST_labels = get_images(FASHION_MNIST)
    np.savez_compressed(
        fashion_path,
        images=FASHION_MNIST_images,
        labels=FASHION_MNIST_labels
    )
    print("Saved Fashion-MNIST data.")

    print("All files saved successfully.")



def load():
    """
    Loads all datasets from DATA_DIR.
    If files are missing, it calls store() first.

    Returns:
        A tuple containing all 6 arrays:
        (cifar_images, cifar_labels,
         mnist_images, mnist_labels,
         fashion_images, fashion_labels)
    """

    # Define file paths
    cifar_path = os.path.join(DATA_DIR, 'cifar10_data.npz')
    mnist_path = os.path.join(DATA_DIR, 'mnist784_data.npz')
    fashion_path = os.path.join(DATA_DIR, 'fashion_mnist_data.npz')

    # --- Check if files exist ---
    files_exist = all(os.path.exists(p) for p in [cifar_path, mnist_path, fashion_path])

    if not files_exist:
        print(f"Data not found in '{DATA_DIR}'.")
        # Call store() to download and save the data
        store_three_dataset()
    else:
        print(f"Found existing data in '{DATA_DIR}'. Loading...")

    # --- Load the data ---
    # At this point, the files are guaranteed to exist.

    cifar_data = np.load(cifar_path)
    cifar_images = cifar_data['images']
    cifar_labels = cifar_data['labels']

    mnist_data = np.load(mnist_path)
    mnist_images = mnist_data['images']
    mnist_labels = mnist_data['labels']

    fashion_data = np.load(fashion_path)
    fashion_images = fashion_data['images']
    fashion_labels = fashion_data['labels']

    print("All datasets loaded into memory.")

    # Return all 6 variables
    return (cifar_images, cifar_labels,
            mnist_images, mnist_labels,
            fashion_images, fashion_labels)


def create_subsample_indices(num_samples=NUM_SUBSAMPLES):
    """
    Creates a set of random indices for each dataset and saves
    them to a file in DATA_DIR.
    """
    indices_path = os.path.join(DATA_DIR, SUBSAMPLE_INDICES_FILE)

    # Check if the file already exists to avoid overwriting
    if os.path.exists(indices_path):
        print(f"Indices file already exists at '{indices_path}'. Skipping creation.")
        print("To re-create, please delete the file first.")
        return

    print("Loading full datasets to determine sizes...")
    # Load() will auto-call store() if data is missing
    (c_img, c_lbl, m_img, m_lbl, f_img, f_lbl) = load()

    print(f"Generating {num_samples} random indices for each dataset...")

    # Get total size of each dataset from its labels
    cifar_len = len(c_lbl)
    mnist_len = len(m_lbl)
    fashion_len = len(f_lbl)

    # Safety check
    if num_samples > min(cifar_len, mnist_len, fashion_len):
        raise ValueError(f"Cannot request {num_samples} samples when "
                         f"the smallest dataset has {min(cifar_len, mnist_len, fashion_len)} items.")

    # Generate unique random indices (replace=False)
    c_idx = np.random.choice(cifar_len, num_samples, replace=False)
    m_idx = np.random.choice(mnist_len, num_samples, replace=False)
    f_idx = np.random.choice(fashion_len, num_samples, replace=False)

    print(f"Saving indices to '{indices_path}'...")
    np.savez_compressed(
        indices_path,
        cifar=c_idx,
        mnist=m_idx,
        fashion=f_idx
    )
    print("Indices saved successfully.")


def load_subsampled_data():
    """
    Loads the saved indices and uses them to return a
    subsampled version of the datasets.
    """
    indices_path = os.path.join(DATA_DIR, SUBSAMPLE_INDICES_FILE)

    # 1. Check if indices file exists
    if not os.path.exists(indices_path):
        print(f"Error: Indices file not found at '{indices_path}'.")
        print("Please run create_subsample_indices() first to generate them.")
        raise FileNotFoundError(f"Indices file not found: {indices_path}")

    print("Loading subsample indices...")
    indices_data = np.load(indices_path)
    c_idx = indices_data['cifar']
    m_idx = indices_data['mnist']
    f_idx = indices_data['fashion']

    # 2. Load the full datasets
    (c_img, c_lbl,
     m_img, m_lbl,
     f_img, f_lbl) = load()

    print("Applying indices to subsample data...")

    # 3. Apply indices to get the subsample
    sub_c_img = c_img[c_idx]
    sub_c_lbl = c_lbl[c_idx]

    sub_m_img = m_img[m_idx]
    sub_m_lbl = m_lbl[m_idx]

    sub_f_img = f_img[f_idx]
    sub_f_lbl = f_lbl[f_idx]

    print("Subsampling complete.")

    # 4. Return the 6 subsampled variables
    return (sub_c_img, sub_c_lbl,
            sub_m_img, sub_m_lbl,
            sub_f_img, sub_f_lbl)


# Apply preprocess to the data
def process_images(image_set, random_state=42):
    """
    Takes an input set of data, and performs PCA to reduce to 2 ** NUM_QUBITS so that the data
    can be embedded on NUM_QUBITS. In order to ensure that the resulting data is a valid quantum state,
    subtract the minimum value of each feature so that all features are positive, and then normalize
    each vector.

    :param image_set: a Numpy array representing the data to be amplitude embedded of shape (n_samples, data_dim).
    :param random_state: an integer representing the random state for PCA.
    :return: a Numpy array representing each data vector as a valid quantum state that can be amplitude embedded on N_QUBITS
    of shape (n_samples, data_dim).
    """
    X_zero_normalized_array = image_set
    # Apply PCA to fit the data on NUM_QUBITS
    pca = PCA(n_components=2 ** NUM_QUBITS, random_state=random_state)
    X_zero_pca = pca.fit_transform(X_zero_normalized_array)
    # Make all PCA features positive
    # Compute the minimum value of each PCA component
    pca_mins = X_zero_pca.min(axis=0)

    # Shift PCA features to make all values positive
    X_zero_pca_shifted = X_zero_pca - pca_mins

    # Normalize each PCA vector to have unit norm
    # Compute the L2 norm of each PCA vector
    norms = np.linalg.norm(X_zero_pca_shifted, axis=1, keepdims=True)

    # Avoid division by zero
    norms[norms == 0] = 1e-8

    # Normalize each PCA vector to have unit norm
    # Reshape norms to (n_samples, 1) for broadcasting
    norms = norms.reshape(-1, 1)

    # Normalize the PCA vectors
    X_zero_pca_normalized = X_zero_pca_shifted / norms

    explained_variance = pca.explained_variance_  # The raw variance (eigenvalues)
    explained_variance_ratio = pca.explained_variance_ratio_  # The percentage of variance

    # 4. Get the cumulative explained variance
    cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
    print("cumulative explained variance ratio: ", cumulative_variance_ratio[-1])
    return X_zero_pca_normalized


def read_experimental_results(file_name):
    # Define the full path to the results file
    results_path = os.path.join("input_embedding_res", file_name)
    print(f"Loading results from '{results_path}'...\n")

    try:
        # 1. Load the .npz file
        results_data = np.load(results_path)

        # 2. Get the list of all array keys
        array_keys = results_data.files

        print("--- Calculating Averages for All Stored Arrays ---")

        # 3. Iterate, calculate, and print
        for key in sorted(array_keys):  # Using sorted() for a cleaner output
            array = results_data[key]
            average_value = np.mean(array)
            # The key is padded to 25 characters to align the numbers
            print(f"avg: {key:<25}: {average_value:.6f}")
            print(f"std: {key:<25}: {np.std(array):.6f}")

        # 4. Close the file
        results_data.close()

    except FileNotFoundError:
        print(f"Error: Results file not found at '{results_path}'")
        print("Please make sure you have run the experiment script first.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    # check store
    # store_three_dataset()

    # check load
    # (cifar_images, cifar_labels,
    #  mnist_images, mnist_labels,
    #  fashion_images, fashion_labels) = load()
    # print(cifar_images.shape)
    # print(mnist_images.shape)
    # print(fashion_images.shape)


    # check create subsample indices
    # create_subsample_indices()

    # Check subsample loading
    # (sub_c_img, sub_c_lbl,
    #  sub_m_img, sub_m_lbl,
    #  sub_f_img, sub_f_lbl) = load_subsampled_data()
    #
    # # Check the pre-process
    # processed_cifar = process_images(sub_c_img)

    read_experimental_results('experiment_results-gradient-free=True.npz')





