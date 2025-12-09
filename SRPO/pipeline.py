import subprocess
import os


def run_pipeline():
    # Configuration
    ITERATIONS = 4
    BASE_MODEL_PATH = ""  # 初始 SFT 模型

    # 按照论文：Reference Model 始终是初始的 SFT 模型
    REF_MODEL_PATH = BASE_MODEL_PATH

    # 初始 Policy 是 SFT 模型
    current_policy_path = BASE_MODEL_PATH

    for n in range(1, ITERATIONS + 1):
        print(f"\n{'=' * 10} Starting Iteration {n} {'=' * 10}")

        # Define paths for this iteration
        iter_data_file = f"data_iter_{n}.jsonl"
        iter_output_dir = f"model_iter_{n}"

        # --- Step 1: Self-Refinement Data Generation ---
        # Call generate_data.py as a separate process to clear VRAM afterwards
        print(f">>> Generating data using policy: {current_policy_path}")
        cmd_gen = [
            "python", "generate_data.py",
            current_policy_path,
            iter_data_file
        ]
        subprocess.run(cmd_gen, check=True)

        # Check if data was generated
        if not os.path.exists(iter_data_file) or os.path.getsize(iter_data_file) == 0:
            print("No data generated. Stopping loop.")
            break

        # --- Step 2: Preference Optimization (DPO) ---
        # Update pi_theta_n using D(n)_SR
        print(f">>> Training DPO. Policy: {current_policy_path} | Ref: {REF_MODEL_PATH}")
        cmd_train = [
            "python", "dpo_train.py",
            current_policy_path,  # Current Policy
            REF_MODEL_PATH,  # Frozen Reference
            iter_data_file,  # Dataset D(n)
            iter_output_dir  # Output D(n+1)
        ]
        subprocess.run(cmd_train, check=True)

        # --- Step 3: Update Policy for next iteration ---
        # The trained model becomes the policy for the next round
        current_policy_path = iter_output_dir
        print(f">>> Iteration {n} complete. New policy saved at {current_policy_path}")

    print("\nAll iterations completed.")


if __name__ == "__main__":
    run_pipeline()