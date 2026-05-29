import os
import pickle

from tqdm import tqdm


def merge_pickles(input_dir, output_file):
    """
    Merge all pickle files in input_dir into a single pickle file.

    Args:
        input_dir: Directory containing pickle files
        output_file: Path to save the merged pickle file
    """
    # Ensure the input directory exists
    if not os.path.isdir(input_dir):
        raise ValueError(f"Input directory '{input_dir}' does not exist")

    # Find all pickle files in the directory
    pickle_files = [f for f in os.listdir(input_dir) if f.endswith(".pkl")]

    if not pickle_files:
        print(f"No pickle files found in '{input_dir}'")
        return

    print(f"Found {len(pickle_files)} pickle files")

    # Merge contents
    merged_data = []
    for file in tqdm(pickle_files):
        file_path = os.path.join(input_dir, file)
        print(f"Loading {file_path}")
        with open(file_path, "rb") as f:
            data = pickle.load(f)

            trajectories = data["trajectory"]

            for trajectory in trajectories:

                merged_data.append(trajectory)

    # Save merged data
    with open(output_file, "wb") as f:
        pickle.dump(merged_data, f)

    print(f"Saved merged data to '{output_file}' with {len(merged_data)} total items")


if __name__ == "__main__":

    input_dir = "trajectories"
    output_file = "merged_trajectories.pkl"

    merge_pickles(input_dir, output_file)
