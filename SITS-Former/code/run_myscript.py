# This script runs the finetuning.py script iteratively over multiple training dataset paths and records the total elapsed time.

import os
import subprocess
import time

# Define the base `train_dataset_path` and variations
base_train_path = "/home/ubuntu/CDL_Crop/TRAIN"
train_paths = [base_train_path]
train_paths.extend([f"{base_train_path}_{i}" for i in range(1,50)])

  # Path to the script you want to execute
script_path = "/home/ubuntu/SITS-Former-master/code/finetuning.py"  # Replace with the actual script filename
elapsed_time_file_path = "/home/ubuntu/final_finetunes/sf_new1/total_elapsed_time.txt"  # Replace with your desired path

# Variable to accumulate total elapsed time
total_elapsed_time = 0
  # Iterate over each train dataset path
for i, train_path in enumerate(train_paths):
    print(f"Running iteration {i} with train_dataset_path: {train_path}")
    start_time = time.time()
      # Construct the command with arguments
    command = ["python", script_path,
                                  f"--train_dataset_path={train_path}",
                                  f"--pretrain_path=/home/ubuntu/SITS-Former-master/checkpoints/pretrain_SSL_LULC/",
                                  f"--finetune_path=/home/ubuntu/final_finetunes/sf_new1/finetune_{i}",
                                  f"--no-append_indices",
                                  f"--epochs=100",
				  f"--num_workers=16"]

                                                                      
      
      # Run the script
    try:
        subprocess.run(command, check=True)
        end_time = time.time()
        elapsed_time = end_time - start_time
        total_elapsed_time += elapsed_time
        print(f"Iteration {i} completed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Iteration {i} failed with error: {e}")
with open(elapsed_time_file_path, 'w') as elapsed_time_file:
    elapsed_time_file.write(f"Total time for all 50 iterations: {total_elapsed_time:.2f} seconds.\n")
    
print(f"Total time for all 50 iterations: {total_elapsed_time:.2f} seconds.")

